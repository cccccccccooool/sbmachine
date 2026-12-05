"""Web 控制台的流水线编排与会话状态控制器。

把 `run_all()` 的 Dry-Run 预检、Pass 1（预处理/粗切片）与 Pass 2~P4
（对轴/剧本/选版/合成/混流）串入同一条人机合流状态机：
`idle -> pass1_running -> awaiting_p2_selection -> pass2_running -> complete/failed`。
"""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime
import json
from pathlib import Path
import re
import sys
from tempfile import NamedTemporaryFile
import threading
import time
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.config_loader import _normalize_demo_path
from model import Run
from sbmachine.common import load_config, require_path
from sbmachine.pipeline.progress_state import (
    STAGE_LABELS,
    PipelineProgressState,
    enabled_stages,
    fmt_size,
    join_stages,
)
from sbmachine.runtime import artifacts


def _load_run_all():
    try:
        from sbmachine.run_all import run_all

        return run_all
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            f"当前 Python 环境 ({sys.executable}) 缺少流水线依赖 {exc.name!r}，"
            "请改用已安装流水线依赖的 Python 启动工作台后再执行运行（P2 选段与 YAML 配置仍可正常使用）。"
        ) from exc

_PASS1_STAGE_KEYS = ("demo_parse", "video_marking", "preprocess_slice")
_PASS2_STAGE_KEYS = (
    "phase2_yolo",
    "phase3a_semantic",
    "phase3b_semantic",
    "phase3c_render",
    "phase4a_synthesize",
    "phase4b_mux",
)
_ALL_PHASE_FLAGS = (
    *_PASS1_STAGE_KEYS,
    "phase1_slice",
    *_PASS2_STAGE_KEYS,
    "phase3_semantic",
)
_SAFE_RUN_RE = re.compile(r"[^A-Za-z0-9_-]+")
_MAX_LOGS = 160


def _sanitize_run_name(raw: str) -> str:
    cleaned = _SAFE_RUN_RE.sub("-", str(raw or "").strip()).strip("-_")
    return cleaned or "run"


def _fill_missing_artifact_paths(cfg: dict) -> Path:
    """用 artifacts.PUBLISHED_FILES 补全缺失的 paths 键，保留用户显式配置。"""
    paths = cfg.setdefault("paths", {})
    demo = cfg.setdefault("demo", {})
    output_root = require_path(paths.get("output_root", "output"), "paths.output_root")
    paths["output_root"] = str(output_root)

    demo_dir = artifacts.demo_output_dir(output_root)
    if not paths.get("demo_output_dir") and not demo.get("parsed_dir"):
        paths["demo_output_dir"] = str(demo_dir)
        demo["parsed_dir"] = str(demo_dir)
    _normalize_demo_path(cfg)

    for key in artifacts.PUBLISHED_FILES:
        if not paths.get(key):
            paths[key] = str(artifacts.published_path(output_root, key))
    return output_root


def _derive_config(
    raw_cfg: dict,
    *,
    pass_kind: str,
    pass2_phases: dict[str, bool] | None = None,
    selection_path: Path | None = None,
) -> tuple[dict, Path]:
    """基于基础 YAML 构造单次 Pass 1 / Pass 2 运行配置，不改写磁盘原配置。"""
    cfg = deepcopy(raw_cfg)
    output_root = _fill_missing_artifact_paths(cfg)
    runtime = cfg.setdefault("runtime", {})
    phases = cfg.setdefault("phases", {})

    if pass_kind in {"pass1", "pass2"}:
        runtime["workbench_line"] = True

    if pass_kind == "pass1":
        runtime["p2_selection_json"] = None
        for key in _ALL_PHASE_FLAGS:
            phases[key] = False
        for key in _PASS1_STAGE_KEYS:
            phases[key] = True
    elif pass_kind == "pass2":
        if selection_path is not None:
            runtime["p2_selection_json"] = str(selection_path)
        for key in (*_PASS1_STAGE_KEYS, "phase1_slice"):
            phases[key] = False
        phases["phase3_semantic"] = False
        defaults = {key: bool(raw_cfg.get("phases", {}).get(key, False)) for key in _PASS2_STAGE_KEYS}
        if not any(defaults.values()):
            defaults["phase2_yolo"] = True
        for key in _PASS2_STAGE_KEYS:
            if pass2_phases and key in pass2_phases:
                phases[key] = bool(pass2_phases[key])
            else:
                phases[key] = defaults[key]
        # 清单模式下仅启用阶段本身不重跑 demo_parse；若 demo 尚不存在则自动开启。
        demo_dir = require_path(cfg["paths"]["demo_output_dir"], "paths.demo_output_dir")
        if not demo_dir.exists():
            phases["demo_parse"] = True
    return cfg, output_root


def _write_temp_yaml(cfg: dict) -> Path:
    with NamedTemporaryFile(
        mode="w",
        suffix=".yaml",
        prefix="wt-ui-run-",
        delete=False,
        encoding="utf-8",
    ) as stream:
        yaml.safe_dump(cfg, stream, allow_unicode=True, sort_keys=False)
        return Path(stream.name)


class PipelineRunner:
    """管理 Web 控制台的单会话运行周期、SSE 推送与运行产物注册。"""

    def __init__(
        self,
        *,
        runs: dict[str, Run],
        runs_lock: threading.Lock,
        configs: Any,
        state_dir: Path,
    ) -> None:
        self._runs = runs
        self._runs_lock = runs_lock
        self._configs = configs
        self._state_dir = state_dir
        self._cond = threading.Condition()
        self._seq = 0
        self._worker: threading.Thread | None = None

        self._phase_mode = "awaiting_p2_selection" if runs else "idle"
        self._run_mode = "full"
        self._config_id: str | None = next(iter(configs.locations), None) if configs else None
        self._pass2_config_id: str | None = self._config_id
        self._active_run_name: str | None = next(iter(runs), None) if runs else None
        self._output_root: Path | None = None
        self._pass2_phases: dict[str, bool] = self._read_default_pass2_phases(self._config_id)
        self._progress: PipelineProgressState | None = None
        self._dry_run_report: dict | None = None
        self._result: dict | None = None
        self._logs: list[str] = []
        self._last_progress_log = 0.0
        self._media_outputs: list[dict[str, Any]] = []
        self._media_dir: Path | None = None
        self._turbo = False
        self._debug_mode = False

    def _read_default_pass2_phases(self, config_id: str | None) -> dict[str, bool]:
        defaults = {key: True if key == "phase2_yolo" else False for key in _PASS2_STAGE_KEYS}
        if not config_id or config_id not in self._configs.locations:
            return defaults
        try:
            loaded = load_config(self._configs.locations[config_id])
        except Exception:
            # 配置加载失败时保留默认阶段选择，不阻塞工作台。
            return defaults
        phases = loaded.get("phases") if isinstance(loaded.get("phases"), dict) else {}
        extracted = {key: bool(phases.get(key, False)) for key in _PASS2_STAGE_KEYS}
        if not any(extracted.values()):
            extracted["phase2_yolo"] = True
        return extracted

    def _bump(self) -> None:
        with self._cond:
            self._seq += 1
            self._cond.notify_all()

    def _append_log(self, message: str) -> None:
        stamp = datetime.now().strftime("%H:%M:%S")
        with self._cond:
            self._logs.append(f"[{stamp}] {message}")
            if len(self._logs) > _MAX_LOGS:
                del self._logs[: len(self._logs) - _MAX_LOGS]
            self._seq += 1
            self._cond.notify_all()

    def _on_progress_change(self, event_kind: str, stage: str, detail: str) -> None:
        label = STAGE_LABELS.get(stage, stage)
        if event_kind == "stage_progress":
            now = time.monotonic()
            if now - self._last_progress_log < 1.2:
                self._bump()
                return
            self._last_progress_log = now
            self._append_log(f"{label}: {detail}" if detail else f"{label}: 更新进度")
            return
        if event_kind == "stage_start":
            self._append_log(f"开始阶段 {stage}（{label}）")
        elif event_kind == "stage_done":
            self._append_log(f"完成阶段 {stage}（{label}）{(' -> ' + detail) if detail else ''}")
        elif event_kind == "error":
            self._append_log(f"阶段错误 {stage}: {detail}")
        elif event_kind == "stage_canceled":
            self._append_log(f"取消阶段 {stage}: {detail}")

    def _is_busy_locked(self) -> bool:
        return self._worker is not None and self._worker.is_alive()

    def _pick_config_path(self, config_id: str | None) -> Path:
        if not config_id or config_id not in self._configs.locations:
            raise ValueError("请选择有效的已登记 YAML 配置文件。")
        return self._configs.locations[config_id]

    def _allocate_run_name(self, base_name: str, output_root: Path) -> str:
        run_obj = Run.load(base_name, output_root)
        draft_path = self._state_dir / f"{base_name}.draft.json"
        if draft_path.exists():
            try:
                saved = json.loads(draft_path.read_text(encoding="utf-8"))
                if not isinstance(saved, dict):
                    raise ValueError("draft root must be a JSON object")
            except (OSError, ValueError, TypeError):
                alt_name = _sanitize_run_name(f"{base_name}-{datetime.now().strftime('%H%M%S')}")
                run_obj = Run.load(alt_name, output_root)
                return self._store_run(run_obj)
        return self._store_run(run_obj)

    def _store_run(self, run_obj: Run) -> str:
        with self._runs_lock:
            self._runs[run_obj.name] = run_obj
        return run_obj.name

    def _scan_media_outputs(self, output_root: Path | None, run_name: str | None) -> tuple[Path | None, list[dict[str, Any]]]:
        if output_root is None:
            return None, []
        rounds_dir = artifacts.published_dir(output_root, "output_dir")
        if not rounds_dir.is_dir():
            return None, []
        items: list[dict[str, Any]] = []
        safe_run = run_name or "output"
        for file in sorted(rounds_dir.iterdir()):
            if not file.is_file():
                continue
            ext = file.suffix.lower()
            if ext not in {".mp4", ".m4v", ".webm", ".wav"}:
                continue
            stat = file.stat()
            items.append({
                "name": file.name,
                "kind": "audio" if ext == ".wav" else "video",
                "size_bytes": stat.st_size,
                "size_text": fmt_size(stat.st_size),
                "url": f"/api/pipeline/media/{safe_run}/{file.name}",
            })
        return rounds_dir.resolve(), items

    def run_dry_run(self, payload: dict[str, Any]) -> dict[str, Any]:
        with self._cond:
            if self._is_busy_locked():
                raise RuntimeError("当前有流水线正在运行，请等待结束后再做预检。")
            config_id = str(payload.get("config_id") or self._config_id or "")
            run_mode = str(payload.get("run_mode") or "single")
        run_all = _load_run_all()
        cfg_path = self._pick_config_path(config_id)
        base_cfg = load_config(cfg_path)
        tmp_path: Path | None = None
        try:
            if run_mode in {"full", "pass1"}:
                derived, _ = _derive_config(base_cfg, pass_kind="pass1")
                tmp_path = _write_temp_yaml(derived)
                report = run_all(tmp_path, dry_run=True)
            else:
                derived = deepcopy(base_cfg)
                _fill_missing_artifact_paths(derived)
                tmp_path = _write_temp_yaml(derived)
                report = run_all(tmp_path, dry_run=True)
        finally:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)

        with self._cond:
            self._config_id = config_id
            self._dry_run_report = report
            self._phase_mode = "dry_run"
            self._result = None
        status_note = "通过" if report.get("config_valid") else "失败"
        self._append_log(f"Dry-Run 预检{status_note}（{config_id}）：{join_stages(report.get('enabled_phases'))}")
        return self.snapshot()

    def start_run(self, payload: dict[str, Any]) -> dict[str, Any]:
        run_all = _load_run_all()
        config_id = str(payload.get("config_id") or self._config_id or "")
        cfg_path = self._pick_config_path(config_id)
        run_mode = str(payload.get("run_mode") or "full")
        if run_mode not in {"full", "pass1", "single"}:
            raise ValueError("不支持的运行模式。")
        pass2_config_id = str(payload.get("pass2_config_id") or config_id)
        if pass2_config_id not in self._configs.locations:
            pass2_config_id = config_id
        requested_name = str(payload.get("run_name") or config_id)
        pass2_phases = payload.get("pass2_phases")
        turbo = bool(payload.get("turbo", False))
        debug_mode = bool(payload.get("debug_mode", False))

        base_cfg = load_config(cfg_path)
        derived, output_root = _derive_config(
            base_cfg,
            pass_kind=("pass1" if run_mode in {"full", "pass1"} else "single"),
        )
        stages = enabled_stages(derived)
        tracker = PipelineProgressState(stages, on_change=self._on_progress_change)

        with self._cond:
            if self._is_busy_locked():
                raise RuntimeError("已有运行任务在执行中。")
            self._config_id = config_id
            self._pass2_config_id = pass2_config_id
            self._run_mode = run_mode
            self._output_root = output_root
            self._turbo = turbo
            self._debug_mode = debug_mode
            if isinstance(pass2_phases, dict):
                self._pass2_phases = {key: bool(pass2_phases.get(key, False)) for key in _PASS2_STAGE_KEYS}
            else:
                self._pass2_phases = self._read_default_pass2_phases(pass2_config_id)
            self._progress = tracker
            self._result = None
            self._media_outputs = []
            self._media_dir = None
            self._logs = []
            self._phase_mode = "pass1_running" if run_mode in {"full", "pass1"} else "pass2_running"

        mode_label = "Pass 1（预处理与粗切片）" if run_mode in {"full", "pass1"} else f"单次配置执行（{config_id}）"
        self._append_log(f"启动运行：{mode_label}")

        def _worker() -> None:
            tmp_path: Path | None = None
            try:
                tmp_path = _write_temp_yaml(derived)
                result = run_all(
                    tmp_path,
                    dry_run=False,
                    callbacks=tracker.callbacks(),
                    debug_mode=debug_mode,
                    turbo=turbo,
                )
            except Exception as exc:
                result = {
                    "status": "failed",
                    "publishable": False,
                    "failed_stage": "runner",
                    "error": f"{type(exc).__name__}: {exc}",
                    "exit_code": 1,
                }
            finally:
                if tmp_path is not None:
                    tmp_path.unlink(missing_ok=True)
            self._finish_worker(
                result=result,
                tracker=tracker,
                output_root=output_root,
                requested_name=_sanitize_run_name(requested_name),
                expect_p2_gate=(run_mode in {"full", "pass1"}),
            )

        with self._cond:
            self._worker = threading.Thread(target=_worker, name="workbench-pipeline", daemon=True)
            self._worker.start()
        return self.snapshot()

    def continue_pass2(self, payload: dict[str, Any]) -> dict[str, Any]:
        run_all = _load_run_all()
        run_name = str(payload.get("run_name") or self._active_run_name or "")
        with self._runs_lock:
            run_obj = self._runs.get(run_name)
        if run_obj is None:
            raise ValueError("当前没有可供 P2 对轴的已加载运行场次。")
        export_path = self._state_dir / f"{run_obj.export_name}.p2-selection.json"
        if not export_path.is_file():
            raise ValueError("请先提交 P2 选段清单，再继续执行 Pass 2。")

        config_id = str(payload.get("config_id") or self._pass2_config_id or self._config_id or "")
        cfg_path = self._pick_config_path(config_id)
        pass2_phases = payload.get("pass2_phases")
        turbo = bool(payload.get("turbo", self._turbo))
        debug_mode = bool(payload.get("debug_mode", self._debug_mode))

        base_cfg = load_config(cfg_path)
        if isinstance(pass2_phases, dict):
            chosen_phases = {key: bool(pass2_phases.get(key, False)) for key in _PASS2_STAGE_KEYS}
        else:
            chosen_phases = dict(self._pass2_phases)
        if not any(chosen_phases.values()):
            chosen_phases["phase2_yolo"] = True

        derived, output_root = _derive_config(
            base_cfg,
            pass_kind="pass2",
            pass2_phases=chosen_phases,
            selection_path=export_path,
        )
        stages = enabled_stages(derived)
        tracker = PipelineProgressState(stages, on_change=self._on_progress_change)

        with self._cond:
            if self._is_busy_locked():
                raise RuntimeError("已有运行任务在执行中。")
            self._pass2_config_id = config_id
            self._pass2_phases = chosen_phases
            self._active_run_name = run_name
            self._output_root = output_root
            self._progress = tracker
            self._result = None
            self._media_outputs = []
            self._media_dir = None
            self._phase_mode = "pass2_running"

        self._append_log(f"已确认 P2 清单（{export_path.name}），开始执行 Pass 2~P4：{join_stages(stages)}")

        def _worker() -> None:
            tmp_path: Path | None = None
            try:
                tmp_path = _write_temp_yaml(derived)
                result = run_all(
                    tmp_path,
                    dry_run=False,
                    callbacks=tracker.callbacks(),
                    debug_mode=debug_mode,
                    turbo=turbo,
                )
            except Exception as exc:
                result = {
                    "status": "failed",
                    "publishable": False,
                    "failed_stage": "runner",
                    "error": f"{type(exc).__name__}: {exc}",
                    "exit_code": 1,
                }
            finally:
                if tmp_path is not None:
                    tmp_path.unlink(missing_ok=True)
            self._finish_worker(
                result=result,
                tracker=tracker,
                output_root=output_root,
                requested_name=run_name,
                expect_p2_gate=False,
            )

        with self._cond:
            self._worker = threading.Thread(target=_worker, name="workbench-pipeline-pass2", daemon=True)
            self._worker.start()
        return self.snapshot()

    def _finish_worker(
        self,
        *,
        result: dict,
        tracker: PipelineProgressState,
        output_root: Path,
        requested_name: str,
        expect_p2_gate: bool,
    ) -> None:
        ok = str(result.get("status", "")) == "complete" and int(result.get("exit_code", 1) or 0) == 0
        if not ok:
            with self._cond:
                self._result = result
                self._phase_mode = "failed"
            self._append_log(
                f"流水线失败（{result.get('failed_stage', '?')}）：{result.get('error', '未知错误')}"
            )
            return

        if expect_p2_gate:
            try:
                assigned_name = self._allocate_run_name(requested_name, output_root)
            except Exception as exc:
                with self._cond:
                    self._result = {
                        "status": "failed",
                        "publishable": False,
                        "failed_stage": "p2_handoff_load",
                        "error": f"Pass 1 已结束，但无法载入 P1 粗切片：{exc}",
                        "exit_code": 1,
                    }
                    self._phase_mode = "failed"
                self._append_log(f"无法进入 P2 工作台：{exc}")
                return
            with self._cond:
                self._active_run_name = assigned_name
                self._result = result
                self._phase_mode = "awaiting_p2_selection"
            self._append_log(f"Pass 1 完成，已加载场次 {assigned_name} 并切换至 P2 人工选段工作台。")
            return

        media_dir, media_items = self._scan_media_outputs(output_root, requested_name)
        with self._cond:
            self._result = result
            self._media_dir = media_dir
            self._media_outputs = media_items
            self._phase_mode = "complete"
        self._append_log(f"全部阶段完成（run_id={result.get('run_id', '?')}，成片数={len(media_items)}）。")

    def open_p2(self, run_name: str | None = None) -> dict[str, Any]:
        with self._cond:
            if self._is_busy_locked():
                raise RuntimeError("运行中不可切换模式。")
            if run_name:
                with self._runs_lock:
                    if run_name not in self._runs:
                        raise ValueError("找不到该运行场次。")
                self._active_run_name = run_name
            elif not self._active_run_name:
                with self._runs_lock:
                    self._active_run_name = next(iter(self._runs), None)
            if not self._active_run_name:
                raise ValueError("当前没有已登记的可选段场次。")
            self._phase_mode = "awaiting_p2_selection"
        self._bump()
        return self.snapshot()

    def set_idle(self) -> dict[str, Any]:
        with self._cond:
            if self._is_busy_locked():
                raise RuntimeError("运行中不可重置。")
            self._phase_mode = "idle"
        self._bump()
        return self.snapshot()

    def resolve_media_file(self, run_name: str, filename: str) -> Path | None:
        with self._cond:
            base = self._media_dir
        if base is None or "/" in filename or "\\" in filename or filename in {"", ".", ".."}:
            return None
        candidate = (base / filename).resolve()
        if not candidate.is_relative_to(base) or not candidate.is_file():
            return None
        return candidate

    def wait_for_update(self, last_seq: int, timeout: float = 10.0) -> int:
        with self._cond:
            if self._seq == last_seq:
                self._cond.wait(timeout=timeout)
            return self._seq

    def snapshot(self) -> dict[str, Any]:
        with self._cond:
            progress_snap = self._progress.snapshot() if self._progress is not None else {
                "total_elapsed_sec": 0.0,
                "total_elapsed_text": "00:00",
                "stages": [],
                "error": None,
            }
            with self._runs_lock:
                run_names = list(self._runs.keys())
            config_items = self._configs.listing() if self._configs else []
            return {
                "seq": self._seq,
                "phase_mode": self._phase_mode,
                "run_mode": self._run_mode,
                "busy": self._is_busy_locked(),
                "config_id": self._config_id,
                "pass2_config_id": self._pass2_config_id,
                "active_run_name": self._active_run_name,
                "runs": run_names,
                "configs": config_items,
                "pass2_phases": dict(self._pass2_phases),
                "progress": progress_snap,
                "dry_run_report": self._dry_run_report,
                "result": self._result,
                "logs": list(self._logs),
                "media_outputs": list(self._media_outputs),
                "stage_labels": STAGE_LABELS,
            }
