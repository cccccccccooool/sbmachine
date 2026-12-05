"""P2 事实注入与产物组装：按保留区间注入 DEM、组织真实回合与现有格式导出。

spec：docs/plan/p2-reload-spec-20261025.md 第 8-9 节。

每个保留区间独立执行视频时间到 tick 的换算；事件受真实局号、回合边界和区间
tick 范围约束，采用左闭右开分配——区间起点处的事件归入第一条覆盖记录，同一
DEM 事件因区间接边重复触达时只保留一次；回放/外场/跳过的中间时间不注入。
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
import math

from sbmachine.contracts.match import KeyFrame, RoundRecord, Score, YoloData
from sbmachine.perception.background import build_background_info
from sbmachine.perception.quality import coalesce_yolo_gaps, timer_status_counts
from sbmachine.perception.segment_alignment import observation_time

_INCREMENTAL_EVENT_KINDS = (
    "kills", "utilities", "damages", "flashes",
    "weapon_fires", "item_equips", "event_snapshots",
)

_ROUND_RESULT_KEYS = (
    "start_tick", "freeze_end_tick", "end_tick",
    "bomb_planted_tick", "bomb_exploded_tick", "bomb_defused_tick",
    "bomb_begin_defuse_tick", "defuser_has_kit",
    "winner", "reason", "bomb_site",
    "ct_alive_end", "t_alive_end", "ct_score", "t_score",
)


@dataclass
class ProjectionConfig:
    spectator_min_frames: int = 3
    pov_match_min_score: float = 0.6
    interval_sec: float = 1.0


def _pov_source_of(obs) -> str:
    return str(obs.pov_obs.get("pov_source_tag") or "yolo_pov_region")


def _event_round_of(item: dict) -> int | None:
    try:
        value = item.get("round_no")
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _event_tick_of(item: dict) -> int | None:
    for key in ("tick", "throw_tick", "event_tick", "start_tick", "det_tick"):
        value = item.get(key)
        if value is not None:
            try:
                return int(value)
            except (TypeError, ValueError):
                continue
    return None


def _scope_events_to_round(events: dict, round_no: int, lo_tick: int, hi_tick: int,
                           *, round_lo_tick: int, round_hi_tick: int, evidence: dict) -> dict:
    """事件同时属于目标局号且位于其实际覆盖范围（spec v2 §7.1）。

    优先按事件自带局号过滤；没有局号的事件用 DEM 所属回合的时间范围归属，
    不让全局查询把下一局事件带入。c4 为状态块不在此列。
    """
    scoped = {}
    for kind, items in events.items():
        if not isinstance(items, list):
            scoped[kind] = items
            continue
        kept = []
        for item in items:
            if not isinstance(item, dict):
                continue
            event_round = _event_round_of(item)
            if event_round is not None and event_round != round_no:
                continue
            tick = _event_tick_of(item)
            is_state = kind in {"smokes_active", "infernos_active"}
            if tick is None:
                evidence["unattributed_legacy_events"] = evidence.get("unattributed_legacy_events", 0) + 1
                continue
            if is_state:
                if not round_lo_tick <= tick <= round_hi_tick:
                    continue
            elif not lo_tick <= tick < hi_tick:
                continue
            kept.append(item)
        scoped[kind] = kept
    return scoped


class FactProjector:
    """只向保留实况区间注入 DEM 事实（spec v2 §7）。"""

    def __init__(self, demo, config: ProjectionConfig) -> None:
        self.demo = demo
        self.config = config
        self._emitted: set[tuple[str, int]] = set()

    def project(self, interval) -> list[dict]:
        clock = interval.clock
        if interval.playback != "mainline" or clock is None or interval.demo_round_no is None:
            return []
        round_meta = self.demo.round_by_no(int(interval.demo_round_no))
        from sbmachine.perception.clock import freeze_end_tick, round_end_tick

        round_no = int(interval.demo_round_no)
        round_lo = int(round_meta.get("start_tick", freeze_end_tick(round_meta)))
        round_hi = round_end_tick(round_meta)
        if round_hi is None:
            round_hi = clock.to_tick(interval.end_sec)
        lo_tick = max(round_lo, math.ceil(interval.start_sec * clock.tick_rate + clock.offset_tick - 1e-6))
        hi_tick = min(round_hi + 1, math.ceil(interval.end_sec * clock.tick_rate + clock.offset_tick - 1e-6))
        # 左闭右开：prev 从 start_tick-1 起，区间起点处的事件归入第一条覆盖记录。
        prev_tick = lo_tick - 1
        interval.observations = sorted(interval.observations, key=observation_time)
        if interval.observations:
            # 片头和采样尾部的零碎覆盖仍需事实帧，明确标记无解码画面。
            first = interval.observations[0]
            last = interval.observations[-1]
            for sec, template in ((interval.start_sec, first), (interval.end_sec - 0.001, last)):
                if sec < interval.start_sec or any(abs(observation_time(obs) - sec) < 1e-4 for obs in interval.observations):
                    continue
                inferred = deepcopy(template)
                inferred.video_sec = inferred.frame_video_sec = sec
                inferred.has_frame, inferred.yolo_bg = False, None
                inferred.yolo_tags, inferred.yolo_confidence = [], 0.0
                inferred.gate_reason, inferred.time_source = "dem_coverage_boundary", "inferred"
                inferred.timer_obs, inferred.score_obs = {}, None
                inferred.round_text_obs, inferred.roster_state = None, None
                interval.observations.append(inferred)
            interval.observations.sort(key=observation_time)
        frames: list[dict] = []
        consecutive_unmatched = 0
        for obs in interval.observations:
            sec = observation_time(obs)
            obs.tick = clock.to_tick(sec)
            tick = int(obs.tick)
            bg, _ = build_background_info(
                demo=self.demo,
                round_meta=round_meta,
                align=clock,
                video_time=sec,
                pov_ocr_result=obs.pov_obs,
                timer_ocr_result=obs.timer_obs,
                score_ocr_result=obs.score_obs,
                prev_tick=prev_tick,
                pov_crop_source=_pov_source_of(obs),
                consecutive_unmatched=consecutive_unmatched,
                spectator_min_frames=self.config.spectator_min_frames,
                pov_match_min_score=self.config.pov_match_min_score,
                timer_crop_source=str(obs.timer_obs.get("roi_source", "")),
                align_warnings=[],
                segment_id=interval.segment_id,
                time_source=obs.time_source,
            )
            if obs.has_frame and bg["who"]["pov_source"] in ("unmatched", "spectator"):
                consecutive_unmatched += 1
            elif obs.has_frame:
                consecutive_unmatched = 0
            events = dict(bg.get("events") or {})
            events = _scope_events_to_round(events, round_no, lo_tick, hi_tick,
                                           round_lo_tick=round_lo, round_hi_tick=round_hi, evidence=interval.evidence)
            # 事实帧保留 has_frame（spec §9.4）：False = 该秒无解码帧，仅 DEM 事实。
            bg["has_frame"] = bool(obs.has_frame)
            # 同一 DEM 事件因保留区间接边重复触达时只在本次实际覆盖位置保留一次。
            for kind in _INCREMENTAL_EVENT_KINDS:
                kept = []
                for item in events.get(kind, []) or []:
                    key = (kind, id(item))
                    if key in self._emitted:
                        continue
                    self._emitted.add(key)
                    kept.append(item)
                events[kind] = kept
            bg["events"] = events
            prev_tick = tick
            frames.append(bg)
        unattributed = interval.evidence.get("unattributed_legacy_events", 0)
        if unattributed and interval.diagnostics is not None:
            notes = interval.diagnostics.setdefault("alignment_notes", {})
            notes.setdefault("unattributed_legacy_events_by_segment", {})[str(interval.segment_id)] = unattributed
        return frames


def build_alignment_quality_warning(
    interval,
    *,
    stats_summary: dict,
    score_pairs_accepted: int = 0,
    c4_evidence: str = "unsupported",
) -> dict:
    """每条交付记录只写一条已采纳的 ocr_alignment（spec §9.5）。"""
    timer_observations = [obs.timer_obs for obs in interval.observations]
    clock = interval.clock
    return {
        "type": "ocr_alignment",
        "status": "locked",
        "alignment_quality": interval.alignment,  # anchored / inferred
        "round_status": interval.round_status,    # confirmed / inferred / unresolved（spec v2 §8.1）
        "source_segment_no": interval.source_segment_no,
        "segment_id": interval.segment_id,
        "delivery_round_no": interval.delivery_round_no,
        "playback": interval.playback,
        "reason": interval.reason,
        "round_evidence": interval.evidence.get("round_evidence", ""),
        "mapping": {
            "slope_tick_per_sec": round(clock.tick_rate, 6) if clock else None,
            "offset_tick": round(clock.delivery_offset(), 3) if clock else None,
        },
        "anchor": clock.as_mapping() | {
            "anchors": interval.evidence.get("anchors", 0),
            "residual_median_sec": interval.evidence.get("residual_median_sec"),
        } if clock else None,
        "timer": timer_status_counts(timer_observations),
        "score": {
            "pair_accepted": score_pairs_accepted,
            "pair_incomplete": sum(
                1 for obs in interval.observations
                if isinstance(obs.score_obs, dict) and obs.score_obs.get("pair_status") == "incomplete"
            ),
            "conflicts": interval.evidence.get("score_conflicts", []),
        },
        "c4_evidence": c4_evidence,
        "ocr_calls": dict(stats_summary),
    }


def _shared_locked_mapping(intervals: list, warnings: list[dict] | None
                          ) -> tuple[dict | None, list[dict]]:
    """组级 locked 映射：只有组内每个已交付段共用同一条换算时才给出。

    组级映射表示「一条视频秒 → DEM tick 换算」，适用于各段并集；锚点可以不同，
    故只按现有输出精度比较 slope 与 offset 两项。缺任一有效映射、或两项不全相同
    时不给组级映射，并返回差异明细供 debug 留痕——不在多义时替下游择取。

    单段记录沿用旧口径：一条记录只覆盖一段时，段内出现两条 locked 属数据自相
    矛盾，按 `_locked_mapping_from_warnings` 原样 fail-closed。
    """
    if len(intervals) == 1:
        return _locked_mapping_from_warnings(warnings), []
    by_segment: dict[int, list[dict]] = {}
    for warning in warnings or []:
        if not isinstance(warning, dict):
            continue
        if warning.get("type") != "ocr_alignment" or warning.get("status") != "locked":
            continue
        try:
            key = int(warning.get("segment_id"))
        except (TypeError, ValueError):
            continue
        by_segment.setdefault(key, []).append(warning)
    mappings: list[dict] = []
    for interval in intervals:
        own = by_segment.get(int(interval.segment_id), [])
        if len(own) != 1:
            # 缺锁定映射或同一段出现多条：不给组级映射，只留差异明细。
            return None, [{"segment_id": interval.segment_id,
                             "reason": ("missing_locked_mapping" if not own
                                        else "multiple_locked_mapping")}]
        mapping = own[0].get("mapping") or {}
        try:
            mappings.append({
                "segment_id": interval.segment_id,
                "slope_tick_per_sec": float(mapping["slope_tick_per_sec"]),
                "offset_tick": float(mapping["offset_tick"]),
            })
        except (KeyError, TypeError, ValueError):
            return None, [{"segment_id": interval.segment_id,
                             "reason": "incomplete_locked_mapping"}]
    first = mappings[0]
    if all(item["slope_tick_per_sec"] == first["slope_tick_per_sec"]
           and item["offset_tick"] == first["offset_tick"] for item in mappings):
        return {"offset_tick": first["offset_tick"],
                "slope_tick_per_sec": first["slope_tick_per_sec"]}, []
    return None, mappings


def _locked_mapping_from_warnings(warnings: list[dict]) -> dict | None:
    """从本回合告警中挑出唯一 locked ocr_alignment 映射；多义时拒绝。

    只用于单段记录：一条记录只覆盖一段时，段内出现两条不同映射属数据自相矛盾，
    按旧口径 fail-closed。多段记录的组级映射由 `_shared_locked_mapping` 按段判定。
    """
    locked = [
        warning for warning in warnings or []
        if isinstance(warning, dict)
        and warning.get("type") == "ocr_alignment"
        and warning.get("status") == "locked"
    ]
    if not locked:
        return None
    if len(locked) > 1:
        raise ValueError("round has multiple locked ocr_alignment records")
    mapping = locked[0].get("mapping") or {}
    try:
        return {
            "offset_tick": float(mapping["offset_tick"]),
            "slope_tick_per_sec": float(mapping["slope_tick_per_sec"]),
        }
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"locked mapping is incomplete or invalid: {exc}") from exc


def _serialize_yolo_data(record: RoundRecord) -> dict:
    """debug 旁路用：完整还原旧主产物的 _phase2_yolo 内容。"""
    if record.phase2_yolo is None:
        return {}
    data = asdict(record.phase2_yolo)
    data["key_frames"] = [
        {**frame, "background_info": dict(frame.get("background_info") or {})}
        for frame in data.get("key_frames") or []
    ]
    return data


def _score_before_round(round_meta: dict) -> Score:
    try:
        ct_after = int(round_meta["ct_score"])
        t_after = int(round_meta["t_score"])
    except (KeyError, TypeError, ValueError):
        return Score()
    winner = str(round_meta.get("winner") or "").upper()
    if winner not in {"CT", "T"}:
        return Score()
    return Score(ct=max(0, ct_after - int(winner == "CT")), t=max(0, t_after - int(winner == "T")))


def _score_after_round(round_meta: dict) -> Score:
    try:
        return Score(ct=int(round_meta["ct_score"]), t=int(round_meta["t_score"]))
    except (KeyError, TypeError, ValueError):
        return Score()


def _segment_yolo_payload(interval, frames: list[dict], *, sample_interval_sec: float,
                          max_gap_sec: float, roster_diagnostics: dict[int, dict] | None) -> dict:
    """抽取单段的 YOLO 旁路材料与缺口统计；分组记录按段合并这些贡献。"""
    key_frames: list[KeyFrame] = []
    background: list[dict] = []
    total_yolo_frames = 0
    yolo_missing_times: list[float] = []
    for obs, bg in zip(interval.observations, frames):
        key_frames.append(KeyFrame(
            time_sec=round(observation_time(obs), 3),
            gate_reason=str(obs.gate_reason),
            yolo_tags=list(obs.yolo_tags),
            yolo_confidence=float(obs.yolo_confidence),
            ui_regions=list((obs.yolo_bg or {}).get("regions") or []),
            background_info=bg,
            has_frame=bool(obs.has_frame),
        ))
        if isinstance(obs.yolo_bg, dict):
            background.append(dict(obs.yolo_bg))
            total_yolo_frames += 1
        if obs.gate_reason == "no_ui_yolo_signal":
            yolo_missing_times.append(float(obs.video_sec))
    score_pairs_accepted = sum(
        1 for obs in interval.observations
        if isinstance(obs.score_obs, dict) and obs.score_obs.get("pair_status") == "accepted_for_alignment"
    )
    return {
        "key_frames": key_frames,
        "background": background,
        "total_yolo_frames": total_yolo_frames,
        "missing_times": [
            t for t in yolo_missing_times
            if interval.start_sec - 1e-6 <= t < interval.end_sec - 1e-6
        ],
        "score_pairs_accepted": score_pairs_accepted,
        "roster_diagnostic": (roster_diagnostics or {}).get(interval.source_segment_no),
    }


def _group_intervals(intervals, delivery_groups: dict[int, int] | None) -> dict[int, list]:
    """按交付号归组可交付区间。

    ``delivery_groups`` 给出「源段号 → 交付号」时按清单分组号归组（清单模式：同一
    人工回合的多段合成一条主线记录）；不给出时逐段顺序编号（自动模式原行为）。
    源段号在清单模式下就是清单全局段序，故可直接回查。

    返回 (grouped, expected_sizes)：expected_sizes 是该交付号在清单里的段数，用来
    判断组内是否真有段没能交付——只有 clock 缺失的段会被过滤掉，组级映射须据此
    判定缺段，不能只看过滤后剩几段。
    """
    grouped: dict[int, list] = {}
    expected: dict[int, int] = {}
    next_no = 0
    for interval in sorted(intervals, key=lambda item: item.start_sec):
        if delivery_groups is None:
            if (interval.playback != "mainline" or interval.clock is None
                    or interval.demo_round_no is None):
                continue
            next_no += 1
            delivery_no = next_no
        else:
            try:
                delivery_no = int(delivery_groups[interval.source_segment_no])
            except KeyError as exc:
                raise ValueError(
                    f"清单模式缺少源段号 {interval.source_segment_no} 的分组号，无法归组") from exc
            expected[delivery_no] = expected.get(delivery_no, 0) + 1
            if (interval.playback != "mainline" or interval.clock is None
                    or interval.demo_round_no is None):
                continue
        interval.delivery_round_no = delivery_no
        grouped.setdefault(delivery_no, []).append(interval)
    return dict(sorted(grouped.items())), expected
def build_delivery_records(
    *,
    intervals,
    frames_by_interval: dict[int, list[dict]],
    round_meta_by_round: dict[int, dict],
    yolo_model: str,
    yolo_enabled: bool,
    sample_interval_sec: float,
    stats_summary: dict,
    roster_diagnostics: dict[int, dict] | None = None,
    max_gap_sec: float = 1.25,
    delivery_groups: dict[int, int] | None = None,
) -> tuple[list[RoundRecord], dict[int, dict]]:
    """一条交付记录覆盖一组保留实况区间（spec §9.5）。

    自动模式不给 ``delivery_groups``：每个区间各自一条记录，交付号逐段顺序递增，
    行为与此前一致。清单模式传入「源段号 → 人工清单分组号」，同一人工回合的多段
    合成一条记录，交付号即分组号；每段仍各自保留边界、时钟映射与事实帧，段间
    空隙不纳入覆盖。

    返回 (records, yolo_data)：yolo_data 是原 _phase2_yolo 的完整旁路副本，
    仅在 debug 开关打开时写出；主产物不再携带 YOLO 原始数据。
    """
    records: list[RoundRecord] = []
    yolo_data: dict[int, dict] = {}
    grouped, expected_sizes = _group_intervals(intervals, delivery_groups)
    for delivery_no, group in grouped.items():
        key_frames: list[KeyFrame] = []
        background: list[dict] = []
        total_yolo_frames = 0
        missing_times: list[float] = []
        warnings: list[dict] = []
        score_pairs_accepted = 0
        for interval in group:
            payload = _segment_yolo_payload(
                interval, frames_by_interval.get(interval.segment_id, []),
                sample_interval_sec=sample_interval_sec, max_gap_sec=max_gap_sec,
                roster_diagnostics=roster_diagnostics)
            key_frames.extend(payload["key_frames"])
            background.extend(payload["background"])
            total_yolo_frames += payload["total_yolo_frames"]
            missing_times.extend(payload["missing_times"])
            score_pairs_accepted += payload["score_pairs_accepted"]
            # 名单诊断按来源粗片携带（spec §9.5：保留现有检测信息）。
            if payload["roster_diagnostic"] is not None:
                warnings.append(dict(payload["roster_diagnostic"]))
        # 段间空隙不纳入覆盖：缺口只在本段自己的起止范围内统计。
        warnings[:0] = coalesce_yolo_gaps(
            missing_times, max_gap_sec=max(1.0, max_gap_sec * sample_interval_sec))
        first, last = group[0], group[-1]
        for interval in group:
            warnings.append(build_alignment_quality_warning(
                interval, stats_summary=stats_summary,
                score_pairs_accepted=sum(
                    1 for obs in interval.observations
                    if isinstance(obs.score_obs, dict)
                    and obs.score_obs.get("pair_status") == "accepted_for_alignment")))
        # 组级映射与组级 align_offset 同生同灭：组内各段共用同一条换算时才给，
        # 否则两者一并省略，各段按自身对齐结果交付（段级映射仍在 segments[] 里）。
        group_mapping, mapping_conflicts = _shared_locked_mapping(group, warnings)
        if len(group) != expected_sizes.get(delivery_no, len(group)):
            # 组内确有段没能交付（缺时钟/非主线）：组级映射与组级 align_offset 一并省略。
            mapping_conflicts = mapping_conflicts or [
                {"delivery_round_no": delivery_no, "reason": "incomplete_group",
                 "expected_segments": expected_sizes[delivery_no],
                 "delivered_segments": len(group)}]
            group_mapping = None
        if mapping_conflicts:
            for interval in group:
                if interval.diagnostics is not None:
                    interval.diagnostics["locked_mapping_conflicts"] = deepcopy(mapping_conflicts)
        round_meta = (round_meta_by_round.get(int(first.demo_round_no), {})
                      if first.demo_round_no is not None else {})
        record = RoundRecord(
            round_no=delivery_no,
            start_sec=round(float(first.start_sec), 3),
            end_sec=round(float(last.end_sec), 3),
            score_before=_score_before_round(round_meta) if isinstance(round_meta, dict) else Score(),
            score_after=_score_after_round(round_meta) if isinstance(round_meta, dict) else Score(),
            kind="live_round",
            source_reason=str(first.reason),
            demo_round_hint=int(first.demo_round_no),
            align_offset=(round(float(first.clock.delivery_offset()), 3)
                          if group_mapping is not None else None),
            # 一条记录一个顶层对齐档：组内取最弱档，不把未锚定的段说成 anchored。
            align_method=("p2_local_anchored" if all(
                item.alignment == "anchored" for item in group) else "p2_local_inferred"),
            align_confidence=0.9 if all(item.alignment == "anchored" for item in group) else 0.5,
            phase2_yolo=YoloData(
                background=background,
                key_frames=key_frames,
                yolo_required=yolo_enabled,
                yolo_model=str(yolo_model),
                detector_mode="p2_local_fixed_rate",
                sample_interval_sec=float(sample_interval_sec),
                total_yolo_frames=total_yolo_frames,
                detection_warnings=warnings,
            ),
        )
        yolo_data[delivery_no] = _serialize_yolo_data(record)
        records.append(record)
    return records, yolo_data


def _interval_segment_summary(interval) -> dict:
    return {
        "segment_id": interval.segment_id,
        "start_sec": round(float(interval.start_sec), 3),
        "end_sec": round(float(interval.end_sec), 3),
        "alignment": interval.alignment,
        "mapping": interval.mapping,
    }


def build_semantic_frames(
    *,
    records: list[RoundRecord],
    intervals,
    frames_by_interval: dict[int, list[dict]],
    demo,
    round_meta_by_round: dict[int, dict],
) -> list[dict]:
    """现有精简产物：round_no/demo_round_no/map_name/capabilities/round_result/frames
    + 该条连续区间的 segments 信息（spec §9.5）。"""
    intervals_by_delivery: dict[int, list] = {}
    delivery_intervals = [
        interval for interval in intervals
        if interval.delivery_round_no is not None
    ]
    for interval in delivery_intervals:
        intervals_by_delivery.setdefault(interval.delivery_round_no, []).append(interval)
    rounds_out: list[dict] = []
    for record in records:
        frames_raw = []
        for interval in intervals_by_delivery.get(record.round_no, []):
            frames_raw.extend(frames_by_interval.get(interval.segment_id, []))
        frames: list[dict] = []
        round_meta = round_meta_by_round.get(record.demo_round_hint, {}) if record.demo_round_hint else {}
        score_before = _score_before_round(round_meta) if round_meta else None
        for bg in frames_raw:
            enriched = dict(bg)
            events = dict(enriched.get("events") or {})
            events.pop("score_ocr", None)
            enriched["events"] = events
            if score_before is not None:
                when = dict(enriched.get("when") or {})
                when["score_before"] = {"ct": score_before.ct, "t": score_before.t}
                if str(when.get("phase") or "") == "post_round":
                    when["winner"] = round_meta.get("winner")
                    when["reason"] = round_meta.get("reason")
                    when["score_after"] = {"ct": round_meta.get("ct_score"), "t": round_meta.get("t_score")}
                enriched["when"] = when
            frames.append(enriched)
        semantic_round = {"round_no": record.round_no, "frames": frames}
        # 组级 locked 映射按段判定：组内各段共用同一条换算才给出组级映射；
        # 缺映射或映射不一致时省略组级映射（各段映射仍在 segments[] 里）。
        group_intervals = intervals_by_delivery.get(record.round_no, [])
        locked_mapping, mapping_conflicts = _shared_locked_mapping(
            group_intervals,
            (record.phase2_yolo.detection_warnings or []) if record.phase2_yolo else [])
        if locked_mapping is not None and record.align_offset is None:
            # 记录侧已判定该组不完整（段数不足），组级映射随之省略，保持一致。
            locked_mapping = None
        if locked_mapping is not None:
            semantic_round["locked_mapping"] = locked_mapping
        elif mapping_conflicts:
            # 组内差异只进 debug，不改公开面字段。
            for interval in group_intervals:
                if interval.diagnostics is not None:
                    interval.diagnostics["locked_mapping_conflicts"] = deepcopy(mapping_conflicts)
        if record.phase2_yolo is not None:
            semantic_round["sample_interval_sec"] = float(record.phase2_yolo.sample_interval_sec)
        if demo is not None and record.demo_round_hint is not None:
            meta = round_meta_by_round.get(record.demo_round_hint, {})
            semantic_round.update({
                "demo_round_no": record.demo_round_hint,
                "map_name": demo.map_name,
                "capabilities": dict(demo.capabilities),
                "round_result": {key: meta.get(key) for key in _ROUND_RESULT_KEYS},
            })
        semantic_round["segments"] = [
            _interval_segment_summary(interval)
            for interval in intervals_by_delivery.get(record.round_no, [])
        ]
        rounds_out.append(semantic_round)
    return rounds_out


def build_dem_data_rounds_list(
    *,
    video_path: str,
    intervals,
    frames_by_interval: dict[int, list[dict]],
    demo,
    round_meta_by_round: dict[int, dict],
) -> dict:
    """按真实 DEM 回合组织保留区间与事实帧。"""
    # 投影帧按投影时的 segment_id 登记；清单出口随后会重编号，payload 必须在
    # 重编号前装配，并显式保留两套段号，避免多段或非连续区间丢帧。
    grouped: dict[int, list] = {}
    for interval in intervals:
        if interval.playback != "mainline" or interval.clock is None or interval.demo_round_no is None:
            continue
        grouped.setdefault(int(interval.demo_round_no), []).append(interval)
    rounds_out: list[dict] = []
    for demo_round_no in sorted(grouped):
        meta = round_meta_by_round.get(demo_round_no, {})
        segments = sorted(grouped[demo_round_no], key=lambda item: item.start_sec)
        frames: list[dict] = []
        for interval in segments:
            frames.extend(frames_by_interval.get(interval.segment_id, []))
        rounds_out.append({
            "round_no": demo_round_no,
            "demo_round_no": demo_round_no,
            "capabilities": dict(demo.capabilities) if demo is not None else {},
            "round_result": {key: meta.get(key) for key in _ROUND_RESULT_KEYS},
            "segments": [_interval_segment_summary(interval) for interval in segments],
            "frames": frames,
        })
    return {"video_path": str(video_path), "map_name": demo.map_name if demo is not None else "", "rounds": rounds_out}


def build_p2_rounds_list(intervals) -> list[dict]:
    """P2 分段清单：全部区间按视频顺序（spec §9.3）。"""
    return [interval.to_list_json(debug=False) for interval in intervals]
