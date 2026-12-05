"""P2 单文件出口：按人工清单装配公开交付与完整区间账。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from sbmachine.perception.p2_selection import P2Selection

HANDOFF_FILENAME = "p2_handoff.json"


def _copy_json(value: Any) -> Any:
    return json.loads(json.dumps(value, ensure_ascii=False))


def _pov_observations(frames: list[dict] | None, *, start_sec: float, end_sec: float,
                      is_last_segment: bool) -> list[dict]:
    """只带出确有画面来源的段内观测；空串保留未知/观战语义。

    归属按帧自身的视频时刻判定：清单模式下段号在投影后被重赋为全局段序，投影
    时的 when.segment_id 与 handoff 段号不同源，不能作归属依据。区间沿用 P2 的
    左闭右开口径（末段取闭区间），边界帧只归后一相邻段，不双计、不漏计。
    """
    observations: list[dict] = []
    for frame in frames or []:
        if not isinstance(frame, dict):
            continue
        when = frame.get("when") or {}
        video_time = when.get("video_time")
        if isinstance(video_time, bool) or not isinstance(video_time, (int, float)):
            continue
        video_time = float(video_time)
        if is_last_segment:
            inside = start_sec <= video_time <= end_sec
        else:
            inside = start_sec <= video_time < end_sec
        if not inside:
            continue
        who = frame.get("who") or {}
        if who.get("pov_source") in ("unavailable", "unavailable_demo_only_sample"):
            continue
        observations.append({
            "video_time": round(video_time, 3),
            "pov_player": str(who.get("pov_player") or ""),
        })
    observations.sort(key=lambda item: item["video_time"])
    deduped: list[dict] = []
    for item in observations:
        if deduped and deduped[-1]["video_time"] == item["video_time"]:
            deduped[-1] = item
        else:
            deduped.append(item)
    return deduped


def _rounds_by_no(rounds: list[dict]) -> dict[int, dict]:
    """按交付号索引记录；交付号是本文件的唯一装配关联键。"""
    result: dict[int, dict] = {}
    for entry in rounds or []:
        if not isinstance(entry, dict):
            continue
        try:
            number = int(entry.get("round_no"))
        except (TypeError, ValueError):
            continue
        result.setdefault(number, entry)
    return result


def _round_meta_by_no(rounds: list[dict]) -> dict[int, dict]:
    result: dict[int, dict] = {}
    for entry in rounds or []:
        if not isinstance(entry, dict):
            continue
        nested = entry.get("round_result")
        payload = entry if isinstance(nested, dict) and nested.get("round_no") is None else {
            **entry,
            "round_result": nested,
        }
        round_no = payload.get("round_no", entry.get("demo_round_no"))
        try:
            number = int(round_no)
        except (TypeError, ValueError):
            continue
        if number > 0:
            result.setdefault(number, payload)
    return result


def _round_result(entry: dict | None) -> dict:
    if not entry:
        return {}
    nested = entry.get("round_result")
    return _copy_json(nested) if isinstance(nested, dict) else {}


# 局号是关联键，嵌套 round_result 是交付面容器：两者都不属原始回合字段，补位时不重复带入。
_GAP_STRUCTURE_KEYS = frozenset({"round_no", "demo_round_no", "round_result"})


def _dem_round_result(entry: dict | None) -> dict:
    """补位口径：按人工局号把同场 DEM 已有的原始回合字段原样带入，不解读、不加工。

    输入沿用 `_round_meta_by_no` 认的两种形状：扁平 DEM 回合，或外层记录带
    嵌套 round_result；嵌套时按前者同一规则摊平，避免有原始数据却填成空表。
    """
    if not entry:
        return {}
    payload = entry
    nested = entry.get("round_result")
    if isinstance(nested, dict):
        payload = {**entry, **nested}
    return _copy_json({key: value for key, value in payload.items()
                       if key not in _GAP_STRUCTURE_KEYS})


def _align_segment_ids(segments: list[dict], interval_rows: list[dict],
                        delivery_no: int) -> list[dict]:
    """把语义记录的 segments 段号对齐到区间账：同交付号内按边界唯一配对。

    段号是下游按段回查的唯一键，语义记录侧可能带上游的旧段号。只在边界能唯一
    配对时改写；配不上就保持原样，由调用方按现有口径呈现，不猜。
    """
    # 同交付号内同一组边界可能出现多次（上游投影重叠），此时无法唯一配对：
    # 该边界不参与改写，语义记录的段号保持原样，不静默覆盖成最后一次出现的值。
    ids_by_bounds: dict[tuple[float, float], list] = {}
    for row in interval_rows:
        if not isinstance(row, dict) or row.get("delivery_round_no") != delivery_no:
            continue
        bounds = (round(float(row.get("start_sec") or 0.0), 3),
                  round(float(row.get("end_sec") or 0.0), 3))
        ids_by_bounds.setdefault(bounds, []).append(row.get("segment_id"))
    by_bounds = {bounds: ids[0] for bounds, ids in ids_by_bounds.items() if len(ids) == 1}
    aligned: list[dict] = []
    for segment in segments:
        if not isinstance(segment, dict):
            continue
        bounds = (round(float(segment.get("start_sec") or 0.0), 3),
                  round(float(segment.get("end_sec") or 0.0), 3))
        segment_id = by_bounds.get(bounds)
        aligned.append({**segment, "segment_id": segment_id} if segment_id is not None else segment)
    return aligned


def _segments_by_delivery(semantic_rounds: list[dict]) -> dict[int, list[dict]]:
    grouped: dict[int, list[dict]] = {}
    for record in semantic_rounds or []:
        if not isinstance(record, dict):
            continue
        try:
            delivery_no = int(record.get("round_no"))
        except (TypeError, ValueError):
            continue
        segments = record.get("segments")
        if not isinstance(segments, list):
            continue
        grouped[delivery_no] = [item for item in segments if isinstance(item, dict)]
    return grouped


def _delivery_round(
    record: dict,
    segments: list[dict],
    semantic_round: dict,
    round_meta: dict,
) -> dict:
    semantic_frames = [
        frame for frame in semantic_round.get("frames") or [] if isinstance(frame, dict)
    ]
    delivery: dict[str, Any] = {}
    for key in (
        "round_no", "start_sec", "end_sec", "score_before", "score_after", "kind",
        "source_reason", "demo_round_hint", "align_offset", "align_method", "align_confidence",
    ):
        if key in record:
            delivery[key] = _copy_json(record[key])
    for key in ("map_name", "capabilities", "round_result", "locked_mapping", "sample_interval_sec"):
        if key in semantic_round:
            delivery[key] = _copy_json(semantic_round[key])
    if "round_result" not in delivery and round_meta:
        delivery["round_result"] = _round_result(round_meta)
    output_segments = _copy_json(segments)
    last_index = len(output_segments) - 1
    for index, segment in enumerate(output_segments):
        observations = _pov_observations(
            semantic_frames,
            start_sec=float(segment.get("start_sec") or 0.0),
            end_sec=float(segment.get("end_sec") or 0.0),
            is_last_segment=index == last_index,
        )
        if observations:
            segment["pov_observations"] = observations
    delivery["segments"] = output_segments
    return delivery


def _coarse_gaps_from_diagnostics(
    exit_report: dict | None,
    round_meta_by_no: dict[int, dict],
    selection: P2Selection,
    delivered_segments: set[int],
) -> list[dict]:
    diagnostics = exit_report if isinstance(exit_report, dict) else {}
    gaps = []
    for raw in diagnostics.get("coarse_gaps") or []:
        if not isinstance(raw, dict):
            continue
        try:
            round_no = int(raw.get("demo_round_no"))
        except (TypeError, ValueError):
            continue
        meta = round_meta_by_no.get(round_no)
        gap = {
            "segment_id": None,
            "demo_round_no": round_no,
            "phase": raw.get("phase"),
            "position_evidence": raw.get("position_evidence"),
            "round_result": _dem_round_result(meta),
            "start_sec": raw.get("start_sec"),
            "end_sec": raw.get("end_sec"),
        }
        manual_no = next(
            (segment.selection_index for segment in selection.segments
             if segment.round_no == round_no),
            None,
        )
        if manual_no is not None:
            if manual_no in delivered_segments:
                # 已交付区间不再挂补位：原始回合字段随 rounds 走，补位只留缺口账。
                continue
            gap["segment_id"] = manual_no
        gaps.append(gap)
    return gaps


def _coarse_gaps_from_selection(selection: P2Selection, round_meta_by_no: dict[int, dict],
                                  delivered_segments: set[int]) -> list[dict]:
    """诊断没有落视频秒的粗位时，按人工局号挂回原始回合数据。"""
    gaps = []
    seen: set[tuple[int, int]] = set()
    for segment in selection.segments:
        if segment.selection_index in delivered_segments:
            # 已交付区间不再挂补位：原始回合字段随 rounds 走，补位只留缺口账。
            continue
        key = (segment.selection_index, segment.round_no)
        if key in seen:
            continue
        seen.add(key)
        # 查不到对应 DEM 局时补位行照出，round_result 保持空，不编造数据。
        gaps.append({
            "segment_id": segment.selection_index,
            "demo_round_no": segment.round_no,
            "phase": None,
            "position_evidence": "none",
            "round_result": _dem_round_result(round_meta_by_no.get(segment.round_no)),
            "start_sec": None,
            "end_sec": None,
        })
    return gaps


def build_p2_handoff(
    *,
    selection: P2Selection,
    video_path: str,
    p2_list: list[dict],
    yolo_payload: dict | None,
    semantic_rounds: list[dict],
    demo_rounds: list[dict] | None,
    exit_report: dict | None,
) -> dict:
    """装配单文件交付：公开面只留 rounds/intervals，诊断按显式 debug 旁路输出。"""
    interval_rows = [item for item in p2_list or [] if isinstance(item, dict)]
    yolo_by_no = _rounds_by_no((yolo_payload or {}).get("rounds") or [])
    semantic_by_no = _rounds_by_no(semantic_rounds or [])
    segments_by_delivery = _segments_by_delivery(semantic_rounds)
    round_meta_by_no = _round_meta_by_no(demo_rounds or [])
    rounds_by_delivery: dict[int, dict] = {}
    intervals: list[dict] = []
    delivered_segments: set[int] = set()
    for interval in interval_rows:
        start_sec = round(float(interval.get("start_sec") or 0.0), 3)
        end_sec = round(float(interval.get("end_sec") or 0.0), 3)
        demo_round_no = interval.get("demo_round_no")
        try:
            demo_round_no = int(demo_round_no)
        except (TypeError, ValueError):
            demo_round_no = None
        raw_source_segment_no = interval.get("source_segment_no")
        if isinstance(raw_source_segment_no, bool) or not isinstance(raw_source_segment_no, int):
            try:
                raw_source_segment_no = int(raw_source_segment_no)
            except (TypeError, ValueError):
                raw_source_segment_no = None
        source_origin = selection.origin_by_source_round().get(raw_source_segment_no)
        interval_row = {
            "segment_id": interval.get("segment_id"),
            "source_segment_no": raw_source_segment_no,
            "start_sec": start_sec,
            "end_sec": end_sec,
            "demo_round_no": demo_round_no,
            "playback": interval.get("playback"),
            "alignment": interval.get("alignment"),
            "round_status": interval.get("round_status"),
            "reason": interval.get("reason"),
        }
        if source_origin is not None:
            interval_row["selection_origin"] = source_origin
        delivery_no = interval.get("delivery_round_no")
        if isinstance(delivery_no, bool) or not isinstance(delivery_no, int):
            try:
                delivery_no = int(delivery_no)
            except (TypeError, ValueError):
                delivery_no = None
        if (interval.get("playback") != "mainline" or interval.get("alignment") == "unresolved"
                or delivery_no is None or demo_round_no is None):
            interval_row["playback"] = "uncertain"
            interval_row["alignment"] = "unresolved"
            intervals.append(interval_row)
            continue

        # 装配按交付号关联：区间账、主线记录、语义记录三处共用同一个 delivery_round_no。
        # 区间账本就不带 demo_round_no 之外的边界信息，拿边界三元组回查会必然落空。
        yolo_record = yolo_by_no.get(delivery_no, {})
        semantic_round = semantic_by_no.get(delivery_no, {})
        record = {**yolo_record}
        record.setdefault("round_no", delivery_no)
        record.setdefault("start_sec", start_sec)
        record.setdefault("end_sec", end_sec)
        record.setdefault("demo_round_hint", demo_round_no)
        segments = segments_by_delivery.get(delivery_no, [])
        # 段号以区间账为准：语义记录的 segments 由上游产出，若与区间账不一致，
        # 下游按段号回查会错配。同边界同交付号的段按此对齐段号。
        segments = _align_segment_ids(segments, interval_rows, delivery_no)
        # 记录边界取组边界：首段起点 → 末段终点。同一交付号的多段共用一条记录，
        # 逐区间覆盖会让末段边界顶掉整组范围，故按已见边界收敛。
        previous = rounds_by_delivery.get(delivery_no)
        if previous is None:
            record["start_sec"] = start_sec
            record["end_sec"] = end_sec
        else:
            record["start_sec"] = min(float(previous["start_sec"]), start_sec)
            record["end_sec"] = max(float(previous["end_sec"]), end_sec)
        rounds_by_delivery[delivery_no] = _delivery_round(
            record, segments, semantic_round, round_meta_by_no.get(demo_round_no, {}))
        interval_row["delivery_round_no"] = delivery_no
        # 源段号缺失时不写回：None 进集合会污染缺口判定，把「没有源段号」错算成
        # 已交付的段。
        if raw_source_segment_no is not None:
            delivered_segments.add(raw_source_segment_no)
        intervals.append(interval_row)

    rounds = [rounds_by_delivery[key] for key in sorted(rounds_by_delivery)]
    rounds.sort(key=lambda item: float(item.get("start_sec") or 0.0))
    handoff: dict[str, Any] = {
        "video_path": str(video_path),
        "rounds": rounds,
        "intervals": intervals,
    }
    gaps = _coarse_gaps_from_diagnostics(
        exit_report, round_meta_by_no, selection, delivered_segments)
    if not gaps:
        gaps = _coarse_gaps_from_selection(selection, round_meta_by_no, delivered_segments)
    if gaps:
        handoff["coarse_gaps"] = gaps
    return handoff


def write_p2_handoff(output_path: Path, payload: dict) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return output_path
