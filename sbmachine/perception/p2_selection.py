"""人工选段清单的输入层：严格校验并生成 P2 工作清单。

契约来源：workbench/README.md「P2 输入契约」「人工选段新线启用条件」。
清单模式只消费本文件构造的工作项；自动模式不经过这里。
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

from sbmachine.common import resolve_path
from sbmachine.contracts.match import RoundRecord
from sbmachine.demo.query import DemoQuery


@dataclass(frozen=True)
class SelectionSegment:
    """一段人工选段。selection_index 是全局段序（从 1 起）。"""

    round_no: int
    round_index: int          # 清单 rounds 中的序号（从 1 起）
    segment_index: int        # 该局 segments 中的序号（从 1 起）
    selection_index: int      # 全局段序（从 1 起）
    start_sec: float
    end_sec: float

    @property
    def origin(self) -> str:
        return f"round[{self.round_index}].segment[{self.segment_index}]"


@dataclass(frozen=True)
class P2Selection:
    """已校验的人工清单。"""

    path: Path
    source_video: Path
    segments: tuple[SelectionSegment, ...]

    def to_match_rounds(self) -> list[RoundRecord]:
        """转成 runner 消费的粗片记录；人工局号单独钉死在 demo_round_hint。"""
        return [
            RoundRecord(
                round_no=segment.selection_index,
                start_sec=segment.start_sec,
                end_sec=segment.end_sec,
                kind="p2_selection",
                source_reason=f"p2_selection:{segment.origin}:round_no={segment.round_no}",
                demo_round_hint=segment.round_no,
            )
            for segment in self.segments
        ]

    def origin_by_source_round(self) -> dict[int, str]:
        """源段号（清单全局段序）到清单坐标的回查表。"""
        return {
            segment.selection_index: f"{segment.origin}:round_no={segment.round_no}"
            for segment in self.segments
        }

    def delivery_group_by_source_round(self) -> dict[int, int]:
        """源段号 → 交付分组号（清单 rounds 序号），供装配按组产出主线记录。"""
        return {segment.selection_index: segment.round_index for segment in self.segments}


def _fail(message: str) -> None:
    raise ValueError(f"p2-selection: {message}")


def _require_exact_keys(value: object, allowed: set[str], where: str) -> dict:
    if not isinstance(value, dict):
        _fail(f"{where} 必须是对象")
    keys = set(value)
    unknown = sorted(keys - allowed)
    missing = sorted(allowed - keys)
    if unknown:
        _fail(f"{where} 含未允许字段: {', '.join(unknown)}")
    if missing:
        _fail(f"{where} 缺字段: {', '.join(missing)}")
    return value


def _positive_round_no(value: object, where: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        _fail(f"{where}.round_no 必须是正整数，实际为 {value!r}")
    return int(value)


def _finite_number(value: object, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        _fail(f"{where} 必须是数值，实际为 {value!r}")
    result = float(value)
    if not math.isfinite(result):
        _fail(f"{where} 必须是有限数值，实际为 {value!r}")
    return result


def load_p2_selection(path: Path) -> P2Selection:
    """加载并严格校验清单；任何不合规直接报错，不静默修正。"""
    selection_path = resolve_path(path)
    if selection_path is None or not selection_path.is_file():
        _fail(f"清单文件不存在: {path}")
    try:
        payload = json.loads(selection_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        _fail(f"清单无法读取或不是合法 JSON: {selection_path} ({exc})")
    root = _require_exact_keys(payload, {"source_video", "rounds"}, "顶层")

    raw_video = root["source_video"]
    if not isinstance(raw_video, str) or not raw_video:
        _fail("source_video 必须是非空绝对路径")
    video = Path(raw_video)
    if not video.is_absolute():
        _fail(f"source_video 必须是绝对路径: {raw_video!r}")
    if not video.is_file():
        _fail(f"source_video 文件不存在: {video}")

    raw_rounds = root["rounds"]
    if not isinstance(raw_rounds, list) or not raw_rounds:
        _fail("rounds 必须是非空数组")
    seen_rounds: set[int] = set()
    segments: list[SelectionSegment] = []
    selection_index = 0
    for round_index, raw_round in enumerate(raw_rounds, start=1):
        where = f"rounds[{round_index - 1}]"
        entry = _require_exact_keys(raw_round, {"round_no", "segments"}, where)
        round_no = _positive_round_no(entry["round_no"], where)
        if round_no in seen_rounds:
            _fail(f"round_no 重复: {round_no}")
        seen_rounds.add(round_no)
        raw_segments = entry["segments"]
        if not isinstance(raw_segments, list) or not raw_segments:
            _fail(f"{where}.segments 必须是非空数组")
        for segment_index, raw_segment in enumerate(raw_segments, start=1):
            segment_where = f"{where}.segments[{segment_index - 1}]"
            bounds = _require_exact_keys(raw_segment, {"start_sec", "end_sec"}, segment_where)
            start_sec = _finite_number(bounds["start_sec"], f"{segment_where}.start_sec")
            end_sec = _finite_number(bounds["end_sec"], f"{segment_where}.end_sec")
            if start_sec < 0 or start_sec >= end_sec:
                _fail(f"{segment_where} 必须满足 0 <= start_sec < end_sec，实际为 [{start_sec}, {end_sec})")
            selection_index += 1
            segments.append(SelectionSegment(
                round_no=round_no, round_index=round_index, segment_index=segment_index,
                selection_index=selection_index, start_sec=start_sec, end_sec=end_sec,
            ))
    return P2Selection(path=selection_path, source_video=video, segments=tuple(segments))


def validate_selection_context(
    selection: P2Selection,
    *,
    config_video: Path | None,
    demo: DemoQuery,
) -> None:
    """视频一致性与 DEM 局号校验；DEM 局数多于清单是允许的。"""
    if config_video is None:
        _fail("配置缺少 paths.video，无法核对视频一致性")
    if selection.source_video.resolve() != config_video.resolve():
        _fail(f"清单 source_video 与配置视频不一致: {selection.source_video} != {config_video}")

    demo_rounds: set[int] = set()
    for round_meta in demo.rounds:
        try:
            number = int(round_meta.get("round_no", 0))
        except (TypeError, ValueError):
            continue
        if number > 0:
            demo_rounds.add(number)
    selected = {segment.round_no for segment in selection.segments}
    outside = sorted(selected - demo_rounds)
    if outside:
        _fail(f"清单局号超出本次 DEM 局号集合: {outside}")
