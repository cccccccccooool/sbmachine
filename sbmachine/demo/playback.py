"""按同场 handoff 的粗段边界冻结有来源的连续播放尾界，不扩大事实范围。

正式清单线向下游交付的 P2 交接件是 `p2_handoff.json`；人工选择文件与接口诊断是
上游/调试材料，自动线旧出口 `rounds.json` 在清单模式下不产生（见 docs/modules/perception.md
与 docs/operations.md）。本模块因此把登记来源从 P1 `rounds.json` 换成同一场的 handoff，
借尾口径不动：

- **按清单交付组关联**：P3 回合号与 handoff 的交付组号不同源（P3 把每局事实拆成
  多个事实回合，组号在 P2 装配时按交付号收敛），所以不用号码硬对，而是取**登记
  边界唯一包含事实范围**的那个交付组。没有任何组、或不止一个组包含它，都算依据
  不足，只让该回合回落。
- **借尾要两条依据同时成立**：①连续源——该组登记片段都带可用映射、对齐状态为
  anchored/inferred，组边界等于片段跨度且片段之间没有空档；②下一登记片段起点可
  查——取区间账里该组之后最近一个登记片段的起点，末组才退到源末尾（沿用旧行为，
  并显式记 `basis=source_end`）。
- **借尾是「登记粗段之外」的那一段**：借尾 = min(`phase4.round_tail_padding_sec`
  （现行 8 秒上限），下一登记片段起点 − 组尾，源时长 − 组尾)。组内已经登记的材料
  不算借尾，同组多个事实回合共用同一条组边界与同一笔借尾，不会各自再加 8 秒。
- **头部只有事实起点**：起点一律取事实起点，不向准备期扩。`video_range` 仍是事实
  范围，`playback_range` 只是「真实原片允许播放的范围」，多出的部分仅供收束已有
  事实，不补造后续事件。
- **依据不足即回落**：任一条读不出或对不上，该回合保留 `video_range` 并写明原因
  （`playback_basis.status="unavailable"`），不猜、也不扩大事实范围。
"""
from __future__ import annotations

import math
from typing import Any

from sbmachine.common import read_json, resolve_path
from sbmachine.media.probe import MediaProbeError, probe_media

# 段级映射可作为「连续源」证据的对齐状态；其余（unresolved/空）不构成依据。
_CONTINUOUS_ALIGNMENTS = ("anchored", "inferred")
_BOUND_TOLERANCE_SEC = 1e-6


def _tail_cap_sec(config: dict) -> float:
    """借尾上限：合法值校验与旧口径一致，缺省 0 表示不借尾。"""
    p4 = config.get("phase4") or {}
    padding = p4.get("round_tail_padding_sec", 0)
    if isinstance(padding, bool) or not isinstance(padding, (int, float)) or not math.isfinite(padding) or padding < 0:
        raise ValueError("phase4.round_tail_padding_sec must be finite and non-negative")
    return float(padding)


def _finite_bounds(value: Any, label: str) -> tuple[float, float]:
    """读出有限、起点非负且为正跨度的 {start_sec,end_sec}；坏值一律抛错由调用方记因。"""
    if not isinstance(value, dict):
        raise ValueError(f"{label} bounds must be an object")
    try:
        start = float(value["start_sec"])
        end = float(value["end_sec"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{label} bounds unavailable: {exc}") from exc
    if not (math.isfinite(start) and math.isfinite(end)):
        raise ValueError(f"{label} bounds must be finite")
    if start < 0 or end <= start:
        raise ValueError(f"{label} bounds {start}->{end} are not a non-negative positive span")
    return start, end


def _raw_bounds(value: Any) -> tuple[float | None, float | None]:
    """只取原始边界、不做合法性判断：坏组也要能说明自己覆盖哪一段。"""
    if not isinstance(value, dict):
        return None, None
    result = []
    for key in ("start_sec", "end_sec"):
        try:
            number = float(value[key])
        except (KeyError, TypeError, ValueError):
            number = math.nan
        result.append(number if math.isfinite(number) else None)
    return result[0], result[1]


def _segment_evidence(segment: dict) -> dict:
    """单段边界与连续源证据；边界或映射读不出就抛错，由该组记因回退。"""
    start, end = _finite_bounds(segment, "handoff segment")
    alignment = str(segment.get("alignment") or "")
    if alignment not in _CONTINUOUS_ALIGNMENTS:
        raise ValueError(f"handoff segment alignment {alignment!r} is not continuous-source evidence")
    mapping = segment.get("mapping")
    if not isinstance(mapping, dict) or not mapping:
        raise ValueError("handoff segment lacks a usable mapping")
    try:
        rate = float(mapping["tick_rate"])
        anchor_sec = float(mapping["anchor_video_sec"])
        anchor_tick = float(mapping["anchor_tick"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"handoff segment mapping incomplete: {exc}") from exc
    if not (math.isfinite(rate) and rate > 0 and math.isfinite(anchor_sec) and math.isfinite(anchor_tick)):
        raise ValueError("handoff segment mapping is not finite/positive")
    return {"segment_id": segment.get("segment_id"), "start_sec": start, "end_sec": end,
            "alignment": alignment}


def _handoff_groups(payload: dict) -> list[dict]:
    """登记交付组：组边界、片段级证据、或该组不成立的原因（逐组隔离，不牵连他组）。"""
    groups: list[dict] = []
    seen: set[Any] = set()
    for record in payload.get("rounds") or []:
        if not isinstance(record, dict):
            continue
        number = record.get("round_no")
        try:
            number = int(number)
        except (TypeError, ValueError):
            # 组号读不出就无法按交付组关联任何事实范围，只登记为不可用组。
            raw_start, raw_end = _raw_bounds(record)
            groups.append({"round_no": None, "start_sec": raw_start, "end_sec": raw_end,
                           "segments": [], "reason": "handoff round_no unavailable"})
            continue
        if number in seen:
            raw_start, raw_end = _raw_bounds(record)
            groups.append({"round_no": None, "start_sec": raw_start, "end_sec": raw_end,
                           "segments": [], "reason": f"handoff duplicate delivery group {number}"})
            continue
        seen.add(number)
        try:
            group_start, group_end = _finite_bounds(record, f"handoff group {number}")
            raw_segments = record.get("segments")
            if not isinstance(raw_segments, list) or not raw_segments:
                raise ValueError(f"handoff group {number} has no registered segments")
            segments = [_segment_evidence(item) for item in raw_segments if isinstance(item, dict)]
            if len(segments) != len(raw_segments):
                raise ValueError(f"handoff group {number} has non-object segments")
            segments.sort(key=lambda item: item["start_sec"])
            if (abs(segments[0]["start_sec"] - group_start) > _BOUND_TOLERANCE_SEC
                    or abs(segments[-1]["end_sec"] - group_end) > _BOUND_TOLERANCE_SEC):
                raise ValueError(
                    f"handoff group {number} bounds {group_start}->{group_end} disagree with its "
                    f"segments {segments[0]['start_sec']}->{segments[-1]['end_sec']}"
                )
            for previous, following in zip(segments, segments[1:]):
                if abs(previous["end_sec"] - following["start_sec"]) > _BOUND_TOLERANCE_SEC:
                    raise ValueError(
                        f"handoff group {number} segments are not contiguous at "
                        f"{previous['end_sec']}->{following['start_sec']}"
                    )
        except (ValueError, TypeError, KeyError) as exc:
            # 组仍登记原始边界：关联仍要落在这组上，只是这组自证不成立。
            raw_start, raw_end = _raw_bounds(record)
            groups.append({"round_no": number, "start_sec": raw_start, "end_sec": raw_end,
                           "segments": [], "reason": str(exc)})
            continue
        groups.append({"round_no": number, "start_sec": group_start, "end_sec": group_end,
                       "segments": segments, "reason": None})
    return groups


def _registered_starts(payload: dict, groups: list[dict]) -> list[float]:
    """全部登记片段起点：优先区间账（含未交付到组的段），缺账时退到组内片段。"""
    starts: list[float] = []
    for row in payload.get("intervals") or []:
        if not isinstance(row, dict):
            continue
        try:
            starts.append(float(row["start_sec"]))
        except (KeyError, TypeError, ValueError):
            continue
    if not starts:
        starts = [segment["start_sec"] for group in groups for segment in group["segments"]]
    return sorted(value for value in starts if math.isfinite(value))


def _containing_group(groups: list[dict], start: float, end: float) -> dict:
    """登记边界唯一包含事实范围的交付组；零个、多个或该组自证不成立都算依据不足。"""
    hits = [
        group for group in groups
        if group["start_sec"] is not None and group["end_sec"] is not None
        and group["start_sec"] - _BOUND_TOLERANCE_SEC <= start
        and end <= group["end_sec"] + _BOUND_TOLERANCE_SEC
    ]
    if not hits:
        raise ValueError("no registered handoff delivery group contains the fact range")
    if len(hits) > 1:
        raise ValueError(
            "fact range falls in several handoff delivery groups: "
            f"{sorted(group['round_no'] for group in hits)}"
        )
    group = hits[0]
    if group["reason"] is not None:
        raise ValueError(
            f"handoff delivery group {group['round_no']} is not continuous-source evidence: "
            f"{group['reason']}"
        )
    return group


def _next_registered_start(group: dict, starts: list[float], duration: float) -> tuple[float, str]:
    """下一登记片段起点：区间账里该组之后最近一个登记起点；末组退到源末尾。"""
    following = [value for value in starts if value >= group["end_sec"]]
    if following:
        return following[0], "next_registered_segment"
    return duration, "source_end"


def build_playback_ranges(config: dict, rounds: list[dict]) -> dict[str, dict]:
    """旧配置缺省关闭；来源依据不足时保留事实范围并记录原因。"""
    padding = _tail_cap_sec(config)
    fallback = {
        str(r["round_id"]): {"playback_range": dict(r.get("video_range") or {}),
                             "playback_basis": {"status": "unavailable", "tail_sec": 0.0}}
        for r in rounds
    }
    if padding == 0:
        return {}
    try:
        paths = config.get("paths") or {}
        handoff_path = resolve_path(paths.get("p2_handoff_json"))
        if handoff_path is None:
            raise ValueError("paths.p2_handoff_json is not configured")
        handoff = read_json(handoff_path)
        if not isinstance(handoff, dict):
            raise ValueError("p2_handoff.json is not an object")
        source = resolve_path(handoff.get("video_path"))
        configured_source = resolve_path(paths.get("video"))
        if source is None or not source.is_file():
            raise ValueError("handoff source video unavailable")
        if configured_source is not None and source.resolve() != configured_source.resolve():
            raise ValueError("handoff and configured source video differ")
        probe = probe_media(
            source,
            ffprobe_bin=(((config.get("phase4") or {}).get("media_probe") or {})
                         .get("ffprobe_bin", "ffprobe")),
        )
        duration = float(probe.get("duration_sec") or 0)
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError("source duration unavailable")
        groups = _handoff_groups(handoff)
        if not groups:
            raise ValueError("handoff registers no delivery group (no mainline round delivered)")
        starts = _registered_starts(handoff, groups)
    except (OSError, ValueError, TypeError, KeyError, MediaProbeError) as exc:
        for item in fallback.values():
            item["playback_basis"]["reason"] = str(exc)
        return fallback
    for r in rounds:
        item = fallback[str(r["round_id"])]
        try:
            fact_start, fact_end = _finite_bounds(r.get("video_range"), "fact range")
            group = _containing_group(groups, fact_start, fact_end)
            if group["end_sec"] > duration:
                raise ValueError(
                    f"handoff group {group['round_no']} ends at {group['end_sec']} "
                    f"beyond source duration {duration}"
                )
            next_start, next_basis = _next_registered_start(group, starts, duration)
            # 借尾只往组尾之外延伸，并被下一登记片段起点、8 秒上限与源时长夹住；
            # 组内已登记的粗段材料（含事实尾到组尾这一截）原样保留，不算借尾。
            tail = max(0.0, min(padding, next_start - group["end_sec"],
                                duration - group["end_sec"]))
            # 头部保留事实起点：P2 可能因换锚排除前局或回放，组起点本身不足以证明合法准备期。
            item["playback_range"] = {"start_sec": fact_start,
                                      "end_sec": round(group["end_sec"] + tail, 6)}
            item["playback_basis"] = {
                "status": "source_contiguous", "basis_source": "p2_handoff",
                "handoff_path": str(handoff_path.resolve()),
                "delivery_group_no": group["round_no"],
                "delivery_group_start_sec": group["start_sec"],
                "delivery_group_end_sec": group["end_sec"],
                "delivery_segment_ids": [segment["segment_id"] for segment in group["segments"]],
                "source_video": str(source.resolve()), "source_duration_sec": duration,
                "next_registered_start_sec": next_start, "next_registered_basis": next_basis,
                "tail_cap_sec": padding, "tail_sec": round(tail, 6),
                "registered_tail_sec": round(group["end_sec"] - fact_end, 6),
                "head_policy": "preserve_fact_start",
            }
        except (ValueError, TypeError, KeyError) as exc:
            item["playback_basis"]["reason"] = str(exc)
    return fallback
