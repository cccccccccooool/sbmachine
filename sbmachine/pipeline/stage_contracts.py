"""阶段产物契约校验器（demo / P2）与它们的公共小件。

从 ``pipeline/preflight.py`` 整段搬出：搬出的函数体保持原样，仅导入行与
``PublishContractError`` 的延迟导入是新写的。``PublishContractError`` 留在
preflight 原地（phase_semantic/phase3c_cli/llmc 等导入点不变），因此搬出的
抛错函数在函数内延迟导入它，避免与 preflight 形成模块级循环导入。
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Iterable


def _read_json(path: Path, stage: str) -> Any:
    from sbmachine.pipeline.preflight import PublishContractError
    if not path.is_file():
        raise PublishContractError(stage, f"missing stage output: {path}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PublishContractError(stage, f"invalid stage output: {path}: {exc}") from exc


def _as_list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def _rounds(data: Any) -> list[Any]:
    return _as_list(data.get("rounds")) if isinstance(data, dict) else _as_list(data)


def _require_keys(item: Any, keys: Iterable[str], label: str, errors: list[str]) -> None:
    if not isinstance(item, dict):
        errors.append(f"{label} must be an object")
        return
    for key in keys:
        if key not in item:
            errors.append(f"{label} missing {key}")


def _float_or_none(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def validate_demo_artifacts(data: Any) -> list[str]:
    errors: list[str] = []
    bundle = data if isinstance(data, dict) else {}
    rounds = _as_list(bundle.get("rounds"))
    kills = _as_list(bundle.get("kills"))
    roster = _as_list(bundle.get("roster"))
    if not rounds:
        errors.append("demo.rounds must be a non-empty list")
    if not roster:
        errors.append("demo.roster must be a non-empty list")
    round_nos: set[int] = set()
    for row in rounds:
        if not isinstance(row, dict):
            continue
        try:
            round_nos.add(int(row.get("round_no", 0)))
        except (TypeError, ValueError):
            pass
    for index, item in enumerate(rounds):
        label = f"demo.rounds[{index}]"
        _require_keys(item, ("round_no", "start_tick", "freeze_end_tick", "end_tick"), label, errors)
        if isinstance(item, dict):
            try:
                invalid_bounds = int(item.get("start_tick", 0)) > int(item.get("end_tick", 0))
            except (TypeError, ValueError):
                errors.append(f"{label} tick fields must be integers")
            else:
                if invalid_bounds:
                    errors.append(f"{label} start_tick must be <= end_tick")
    for index, item in enumerate(kills):
        label = f"demo.kills[{index}]"
        _require_keys(item, ("round_no", "tick", "attacker", "victim"), label, errors)
        if isinstance(item, dict) and round_nos:
            try:
                missing_round = int(item.get("round_no", 0)) not in round_nos
            except (TypeError, ValueError):
                errors.append(f"{label}.round_no must be an integer")
            else:
                # round_no 已在前置归局收敛；此处仅保留旧产物的合同校验。
                if missing_round:
                    errors.append(f"{label} references missing round_no")
    return errors


def _timeline_rows(data: Any, *, semantic: Any = None) -> list[Any]:
    rows: list[Any] = []
    has_frames = False
    for round_data in _rounds(data):
        if isinstance(round_data, dict):
            phase2 = round_data.get("_phase2_yolo") or round_data.get("phase2_yolo") or {}
            if isinstance(phase2, dict):
                rows.extend(_as_list(phase2.get("key_frames")))
                has_frames = has_frames or bool(phase2.get("key_frames"))
    if semantic is not None:
        for round_data in _rounds(semantic):
            if not isinstance(round_data, dict):
                continue
            frames = _as_list(round_data.get("frames"))
            rows.extend(frames)
            has_frames = has_frames or bool(frames)
    return rows


def _row_time(row: Any) -> float | None:
    if not isinstance(row, dict):
        return None
    when = row.get("when") if isinstance(row.get("when"), dict) else {}
    return _float_or_none(row.get("video_time", row.get("time_sec", when.get("video_time"))))


def validate_vision_timeline(data: Any, *, semantic: Any = None) -> list[str]:
    rows = _timeline_rows(data, semantic=semantic)
    if not _rounds(data):
        return ["phase2 artifact must contain rounds"]
    if not rows:
        return ["phase2 timeline must contain at least one row"]
    errors: list[str] = []
    last_time = -1.0
    for index, row in enumerate(rows):
        time_value = _row_time(row)
        if time_value is None:
            errors.append(f"phase2.rows[{index}] missing numeric video_time/time_sec")
            continue
        if time_value < last_time:
            errors.append(f"phase2.rows[{index}] time must be monotonic")
        last_time = time_value
    # 比分/C4 冲突保留在回合检测警告中；单片对齐不再阻断整场发布。
    return errors


def _raise_contract_errors(stage: str, errors: list[str]) -> None:
    from sbmachine.pipeline.preflight import PublishContractError
    if errors:
        raise PublishContractError(stage, "; ".join(errors))


def validate_demo_publishable(parsed_dir: Path) -> None:
    from sbmachine.pipeline.preflight import PublishContractError
    from tools.demo.demo_manifest import DemoManifestError, validate_demo_manifest

    try:
        validate_demo_manifest(parsed_dir)
    except (DemoManifestError, OSError, ValueError) as exc:
        raise PublishContractError("demo_parse", str(exc)) from exc
    payload = {
        name: _read_json(parsed_dir / f"{name}.json", "demo_parse")
        for name in ("rounds", "kills", "roster")
    }
    _raise_contract_errors("demo_parse", validate_demo_artifacts(payload))


def validate_phase2_publishable(path: Path, *, semantic_path: Path | None = None) -> None:
    semantic = _read_json(semantic_path, "phase2") if semantic_path is not None else None
    _raise_contract_errors("phase2", validate_vision_timeline(_read_json(path, "phase2"), semantic=semantic))
