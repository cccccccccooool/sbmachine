"""自动线对齐器：局号推断、身份解释、回放审计与区间收束。
本文件属自动线（实验性、不稳定），手工线不经过这里。

`AutoAligner` 是 `segment_alignment.SegmentAligner` 的自动线实现：共用基底
保留观测前奏、gap/roster 追踪、run 封口与重放；本文件承载身份推断、比分与
补充 Round 来源的消费、回放审计、M1/M2/M3 三门与区间收束。搬自
`sbmachine/perception/segment_alignment.py` 的 block 3（Claude spec 1.1），
方法体逐字不动，只改所属类。清单线不 import 本文件。
"""
from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass, field
import hashlib
import json
import math
import statistics

from sbmachine.common import CS2_ROUND_DURATION_SEC
from sbmachine.perception.auto_line.config import as_auto_line_config
from sbmachine.perception.clock import (
    ClockBuilder,
    classify_tick_phase,
    freeze_end_tick,
    round_end_tick,
    timer_implied_tick,
)
from sbmachine.perception.observation_sampling import _merge_timer_reading
from sbmachine.perception.segment_alignment import (
    AlignmentContext,
    ConfirmedProgress,
    FinalizeObserver,
    RunState,
    SealedInterval,
    SegmentAligner,
    Suspicion,
    _timer_usable,
    choose_finalize_timestamps,
    observation_time,
)


# 直读类身份证据：主 HUD Round 与补充来源 Round 走同一套身份判据，
# 二者只是不同的实际读取路径，不是两种不同规则。
_ROUND_DIRECT_EVIDENCE = frozenset({"round_text", "cluster_round_text"})
# Round 分母对不上常规总局数的两种未决原因（等于每轮加时局数／两者都不是）。
_ROUND_DENOMINATOR_REASONS = frozenset({"round_denominator_matches_overtime_without_ot",
                                        "round_denominator_matches_no_rule"})


def _basis_id(kind, target, read_ids, *, consensus_id=None, extra=None) -> str:
    """依据 ID 只由实际来源材料生成；标签、片段号与遍历位置不参与。"""
    payload = {"kind": str(kind), "target": None if target is None else int(target),
               "read_ids": sorted({str(item) for item in read_ids or () if item}),
               "consensus_id": consensus_id, "extra": extra or {}}
    return "basis:" + hashlib.sha256(json.dumps(
        payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str,
    ).encode("utf-8")).hexdigest()


def _read_ref_path(ref) -> tuple:
    """一条读数的实际读取路径：同一裁剪来源就是同一条路径。

    只认区域来源（哪块 ROI、哪条通道），不认方法/变体名称——同一裁剪上的不同
    识别方法不构成独立旁证，跨帧裁剪框抖动也不算另一条路径。
    """
    raw = (ref or {}).get("raw_ref") or {}
    region = raw.get("region") if isinstance(raw.get("region"), dict) else {}
    return (str((ref or {}).get("channel") or ""),
            str(region.get("roi_source") or region.get("source") or ""),
            str(region.get("label") or ""))


def _usable_refs(refs) -> list:
    """可核来源的读数引用：实际解析成功、未被复用、能回指真实裁剪与识别路径。"""
    return [deepcopy(ref) for ref in (refs or [])
            if isinstance(ref, dict) and ref.get("read_id")
            and ref.get("parse_status") == "parsed" and not ref.get("is_reused")
            and (ref.get("raw_ref") or {}).get("recognition_path")]


def _reading_refs(reading, channel=None) -> list:
    """通道读数自带的来源引用（本轮实际调用或复用保留的原调用）。"""
    refs = (reading or {}).get("read_refs") or []
    return [ref for ref in refs if isinstance(ref, dict)
            and (channel is None or ref.get("channel") == channel)]


# ── M3 非切分资格结论的消费契约（RG 第三轮 G2 / sol-rg2 Q2）──
# 产出侧（M3 资格结论，冻结 schema）写：
#   {"verdict": "negated" | "unresolved", "scope_sec": [lo, hi],
#    "target": "identity" | "anchor_inheritance", "basis": [...], "reason": str}
# 无结论为 null。本侧只做消费：negated 且作用范围可核 → 交合成层把该范围隔离为
# uncertain（不改判回放、不伪造内部切点、不动段界）；unresolved 只留痕不隔离。
_M3_QUALIFICATION_VERDICTS = frozenset({"negated", "unresolved"})
_M3_QUALIFICATION_TARGETS = frozenset({"identity", "anchor_inheritance"})


def m3_qualification_of(source, *, start_sec, end_sec) -> dict | None:
    """从 M3 输出中取出资格结论并按冻结 schema 规整（不合格一律记 null 留痕）。

    ``source`` 可以是 M3 检查结果字典或任何带同名键的容器；按
    ``m3_qualification`` → ``qualification`` 顺序取第一份带 ``verdict`` 的记录。
    作用范围必须落在候选运行的硬界内（判决不跨原段硬界）；越界/倒置的范围
    不据此隔离——按 unresolved 记账并写明原因，不静默放行也不擅自扩张。
    """
    record = None
    if isinstance(source, dict):
        candidate = source.get("m3_qualification")
        if isinstance(candidate, dict) and candidate.get("verdict") is not None:
            record = candidate
        elif isinstance(source.get("qualification"), dict) \
                and source["qualification"].get("scope_sec") is not None:
            # 兼容把资格结论直接放在 qualification 键下的产出实现：必须带作用范围，
            # 否则会与身份资格摘要（status/reason 结构）混淆。
            record = source["qualification"]
    if not isinstance(record, dict):
        return None
    verdict = str(record.get("verdict") or "")
    target = record.get("target")
    result = {"verdict": verdict if verdict in _M3_QUALIFICATION_VERDICTS else "unresolved",
              "target": target if target in _M3_QUALIFICATION_TARGETS else None,
              "scope_sec": None, "basis": list(record.get("basis") or []),
              "reason": record.get("reason"), "usable": False,
              "schema_ok": verdict in _M3_QUALIFICATION_VERDICTS}
    scope = record.get("scope_sec")
    if isinstance(scope, (list, tuple)) and len(scope) == 2:
        try:
            lo, hi = float(scope[0]), float(scope[1])
        except (TypeError, ValueError):
            lo = hi = None
        if lo is not None and hi is not None and hi > lo + 1e-5:
            clipped_lo = max(lo, float(start_sec))
            clipped_hi = min(hi, float(end_sec))
            within = abs(clipped_lo - lo) <= 1e-5 and abs(clipped_hi - hi) <= 1e-5
            result["scope_sec"] = [round(clipped_lo, 5), round(clipped_hi, 5)]
            result["usable"] = bool(within and verdict == "negated")
            if not within:
                result["verdict"] = "unresolved"
                result["reason"] = "scope_outside_candidate_run"
    if result["verdict"] == "negated" and not result["usable"]:
        result["verdict"] = "unresolved"
        result["reason"] = result["reason"] or "scope_sec_missing_or_invalid"
    if not result["schema_ok"]:
        result["reason"] = result["reason"] or "verdict_outside_frozen_schema"
    result["isolates"] = bool(result["usable"] and result["verdict"] == "negated")
    return result


def m3_qualification_gap(*, m3_check, record, start_sec, end_sec) -> dict | None:
    """M3 身份/锚定资格缺口记账（通用规则，无病例特例）。

    M3 的**非切分**资格路径（sol-rg2 Q2）允许在切点不成立时对既有片的身份、
    钟生命周期或跨界继承给出有范围的资格结论。本函数只做**记账**：当段内确实
    出现了身份变化候选、但它落在段界（F2 要求合法切点严格内部，不得伪造内部
    切点、不得挪边界），且资格结论不足以证明该片资格无效时，如实记一笔
    ``identity_or_anchor_qualification_gap``——写明缺什么证据，不隔离、不改判
    回放、不沿连续性链级联。

    记录 ``m3_identity_change`` 字段名、切点落段终点、``anchor_count=1`` 或单条
    残差的拼接**不构成**证明（sol-rg2 Q2 明文）；本函数不据此产出隔离动作。
    """
    check = m3_check if isinstance(m3_check, dict) else {}
    candidates = ((check.get("identity_change") or {}).get("candidates") or [])
    non_interior = []
    for item in candidates:
        try:
            cut = float(item.get("cut_sec"))
        except (TypeError, ValueError):
            continue
        if not (float(start_sec) + 1e-5 < cut < float(end_sec) - 1e-5):
            non_interior.append({"between_sec": item.get("between_sec"),
                                 "targets_from": item.get("targets_from"),
                                 "targets_to": item.get("targets_to"),
                                 "cut_sec": round(cut, 4),
                                 "cut_at": ("segment_end" if cut >= float(end_sec) - 1e-5
                                            else "segment_start")})
    if not non_interior:
        return None
    verdict = (record or {}).get("verdict")
    resolved = bool((record or {}).get("isolates"))
    if resolved:
        # 已有可核的资格否定作用范围：走合成层隔离路径，不再是缺口。
        return None
    return {
        "kind": "identity_or_anchor_qualification_gap",
        "identity_change_candidates": non_interior,
        "qualification_verdict": verdict,
        "qualification_reason": (record or {}).get("reason"),
        "missing_evidence": [
            "independent_original_evidence_negating_piece_identity_or_anchor_inheritance",
            "evidence_side_of_boundary_and_revoked_qualification_scope",
            "why_legitimate_score_delay_pause_freeze_drop_or_normal_round_transition "
            "cannot_explain_the_attachment",
        ],
        "not_proof": ["m3_identity_change_field_name", "cut_at_segment_end",
                      "anchor_count_1", "single_residual_stitching"],
        "action": "none: 不隔离、不改判回放、不伪造内部切点、不沿连续性链级联",
        "note": "如实记资格缺口；受影响产物的隔离义务仍未结清，验收不得据此写通过",
    }


def qualification_provenance_audit(*, start_sec, end_sec, anchor_secs, identity_frames,
                                   independent_support_count=0, revoked_ranges=(),
                                   piece_checks=(), identity_change_cuts=()) -> dict:
    """confirmed 交付的资格来源审计（RG 第三轮 G3 / sol-rg2 Q3，通用规则）。

    只审**已确认交付所依赖的事实从哪来**，不开病例特例、不设时间窗：

    - 锚：本片内的锚位是片内证据；全部落在片外＝钟线全靠继承；
    - 身份依据：读数的实际帧是否落在本片内、是否落在**已被撤销的片**里；
    - 独立旁证：锚集合之外、非 floor 的独立兼容读数条数；
    - 片内未决冲突：片内存在门判定的冲突读数而该门结论未成立（混合/证据不足）。

    结论分级（``status``）：
    - ``own_evidence``：片内有锚且片内有身份依据帧；
    - ``inherited_clock``：片内无锚，钟线全继承（来源未失效）；
    - ``source_revoked``：**全部**来源事实（锚与身份依据帧）都落在已撤销片内
      ——资格只由已失效来源继承，按通用依赖失效阻断（隔离为 uncertain）。

    后两种都记 ``gap``：缺口写明缺什么证据，不阻断、不改判回放，供验收按实际
    原因记账（能力边界如实声明，不强迫门凭空判决）。
    """
    lo, hi = float(start_sec), float(end_sec)
    eps = 1e-5
    anchors = [float(sec) for sec in (anchor_secs or [])]
    frames = [float(sec) for sec in (identity_frames or [])]
    revoked = [(float(a), float(b)) for a, b in (revoked_ranges or [])]

    def _in(value, a, b):
        return a - eps <= value <= b + eps

    def _in_piece(value):
        return _in(value, lo, hi)

    def _in_revoked(value):
        # 子片范围按本仓既有半开约定 [起, 止)：起点侧属于本片、终点侧属于下一片，
        # 与合成层的「子片完整落入」判定同一边界约定。
        return any(float(a) - eps <= float(value) < float(b) - eps for a, b in revoked)

    anchors_in = [sec for sec in anchors if _in_piece(sec)]
    anchors_revoked = [sec for sec in anchors if not _in_piece(sec) and _in_revoked(sec)]
    identity_in = [sec for sec in frames if _in_piece(sec)]
    identity_revoked = [sec for sec in frames if not _in_piece(sec) and _in_revoked(sec)]
    pending_conflicts = sorted(
        round(float(item["video_sec"]), 5) for item in (piece_checks or [])
        if item.get("verdict") in {"negative_conflict", "positive_conflict"}
        and _in_piece(float(item["video_sec"])))
    changes_at_edge = [
        {"cut_sec": round(float(item["cut_sec"]), 4),
         "at": ("segment_start" if float(item["cut_sec"]) <= lo + eps else "segment_end")}
        for item in (identity_change_cuts or [])
        if abs(float(item["cut_sec"]) - lo) <= eps or abs(float(item["cut_sec"]) - hi) <= eps]

    facts = anchors + frames
    all_revoked = bool(facts) and not anchors_in and not identity_in \
        and all(_in_revoked(value) for value in facts)
    if all_revoked:
        status = "source_revoked"
    elif anchors_in and identity_in:
        status = "own_evidence"
    else:
        status = "inherited_clock"

    gaps: list = []
    if status == "inherited_clock":
        if not anchors_in:
            gaps.append("no_in_piece_anchor_clock_fully_inherited")
        if not identity_in:
            gaps.append("identity_basis_frames_outside_piece")
        if not independent_support_count:
            gaps.append("no_independent_side_support")
        if pending_conflicts:
            gaps.append("unresolved_conflict_readings_in_piece")
        if changes_at_edge:
            gaps.append("identity_change_candidate_at_piece_edge")
    if status == "source_revoked":
        gaps.append("qualification_only_inherited_from_revoked_pieces")
    if status == "identity_source_revoked":
        gaps.append("identity_basis_inherited_only_from_revoked_pieces")

    if status != "source_revoked" and frames and not identity_in and bool(revoked) \
            and all(_in_revoked(value) for value in frames):
        # 身份依据全部来自已被否定判决隔离的片：钟线即便片内自锚，confirmed 交付
        # 所需的身份/映射资格仍只由失效来源继承 → 同属通用依赖失效阻断
        # （已否定假设不能经重锚、换标签或后续建钟恢复）。
        status = "identity_source_revoked"

    return {
        "kind": "qualification_provenance_audit",
        "status": status,
        "scope_sec": [round(lo, 5), round(hi, 5)],
        "anchors_total": len(anchors), "anchors_in_piece": anchors_in,
        "anchors_outside_piece": [sec for sec in anchors if not _in_piece(sec)],
        "anchors_inside_revoked_pieces": anchors_revoked,
        "identity_frames_total": len(frames), "identity_frames_in_piece": identity_in,
        "identity_frames_inside_revoked_pieces": identity_revoked,
        "independent_support_count": int(independent_support_count or 0),
        "unresolved_conflict_readings_in_piece": pending_conflicts,
        "identity_change_candidates_at_edge": changes_at_edge,
        "revoked_ranges_examined": [[round(a, 5), round(b, 5)] for a, b in revoked],
        "gaps": gaps,
        "blocks_delivery": status in {"source_revoked", "identity_source_revoked"},
        "action": ("isolate_as_uncertain: 资格只由已失效来源继承（通用依赖失效规则）"
                   if status in {"source_revoked", "identity_source_revoked"}
                   else "none: 记资格缺口，不改判回放、不强迫门凭空判决"),
    }


LIVE_CLOCK_CONFLICT_REASON = "live_clock_phase_conflict"


def _live_clock_supports(support_clock, video_sec: float) -> bool:
    """支撑钟是否覆盖该视频时刻（支撑钟自身的锚点范围即其独立证据范围）。"""

    if getattr(support_clock, "is_progress_line", False):
        return True
    anchors = sorted(float(sec) for sec in (getattr(support_clock, "_anchor_offsets", {}) or {}))
    sec = float(video_sec)
    if len(anchors) >= 2:
        return anchors[0] - 1e-5 <= sec <= anchors[-1] + 1e-5
    if anchors:
        return abs(sec - anchors[0]) <= 1e-5
    return (float(support_clock.anchor_video_sec) - 1e-5 <= sec
            <= float(getattr(support_clock, "last_anchor_video_sec", support_clock.anchor_video_sec)) + 1e-5)


class _ProgressLiveLine:
    """由前序粗片的合格进度事件建立的固定速率直播线。

    ``confirmed_progress`` 只由已过复核的身份＋位置写入，跨粗片继承；它不含
    本段任何候选锚，因而可用于投影本段锚点而不构成自证。
    """

    is_progress_line = True

    def __init__(self, round_no, tick, video_sec, tick_rate) -> None:
        self.demo_round_no = int(round_no)
        self.tick_rate = float(tick_rate)
        self.video_sec = float(video_sec)
        self.anchor_video_sec = float(video_sec)
        self.anchor_tick = float(tick)
        self.offset_tick = float(tick) - float(video_sec) * self.tick_rate
        self.anchor_count = 1
        self._anchor_offsets = {round(float(video_sec), 5): self.offset_tick}

    def to_tick(self, video_time: float) -> int:
        return int(round(self.anchor_tick + (float(video_time) - self.video_sec) * self.tick_rate))


def validate_live_clock_anchor(video_sec, timer_sec, round_meta, tick_rate, live_clocks, *,
                               tolerance_sec: float = 2.0,
                               max_extrapolation_sec: float = 25.0) -> dict:
    """候选钟锚准入前的独立直播线阶段校验（sol-r9c 正向连续性证据版）。

    ``live_clocks`` 只含本段候选之外、不同锚点建立的独立直播钟；候选锚及同段
    候选钟都不得进这个集合。逐锚先找覆盖该时刻的独立钟；无覆盖时只从最近合格
    钟线的端点按 64 tick/秒投影，端点到锚的距离不得超过 ``max_extrapolation_sec``
    （本轮 25 秒统一上限）。25 秒上限、±128 tick 误差带、整带落入同一冻局窗、
    多线一致性四条门禁全部保留。

    正向连续性证据逐线检查：支撑钟必须与待检锚位于同一 P1 连续解码片；从
    已确认端点到待检锚的完整区间不得出现 P1 切点、不得跨粗片边界，区间内
    逐秒解码时间戳（P1 时间轴 / 观测 frame_video_sec）须按 interval_sec 连续
    递进，且不得有已知跳转、拼接或视频—DEM 映射断裂证据。只给相同片号或
    只有两端时间戳不足以采信，证据不足保留 pending、不硬剔锚。HUD 不可读
    只是缺时钟观测，不构成反证据。

    ``live_clocks`` 项可为 ``(start, stop, clock, timeline)``；timeline 是
    ``{video_sec, frame_video_sec, seg, gate_reason, mapping_break, discontinuity}``
    的逐秒记录，由 P2 观测流按实际解码帧构造，不在这里凭片号或 DEM tick 伪造。
    """

    sec, value = float(video_sec), float(timer_sec)
    rate = float(tick_rate)
    tolerance = float(tolerance_sec)
    max_extrap = max(0.0, float(max_extrapolation_sec))
    half = int(round(tolerance * rate))
    covered, projected = [], []
    for support in live_clocks or []:
        clock = support[2] if isinstance(support, (tuple, list)) and len(support) >= 3 else support
        timeline = list(support[3] or ()) if isinstance(support, (tuple, list)) and len(support) >= 4 else []
        if clock is None:
            continue
        # 覆盖优先：覆盖该时刻的独立 confirmed 钟线直接投影，不要求外推证据。
        if _live_clock_supports(clock, sec):
            covered.append({"clock": clock, "tick": float(clock.to_tick(sec)),
                            "distance": 0.0, "timeline": timeline})
            continue
        try:
            anchors = sorted(float(item) for item in
                             (getattr(clock, "_anchor_offsets", {}) or {}))
        except (TypeError, ValueError):
            anchors = [float(getattr(clock, "anchor_video_sec", sec))]
        if not anchors:
            continue
        endpoint = anchors[-1] if sec > anchors[-1] else anchors[0]
        distance = abs(sec - endpoint)
        if distance <= 1e-5 or distance > max_extrap + 1e-5:
            continue
        projected.append({"clock": clock, "tick": float(clock.to_tick(sec)),
                          "endpoint_sec": endpoint, "distance": distance,
                          "timeline": timeline,
                          "continuity": _continuity_evidence(endpoint, sec, timeline)})

    if covered:
        candidates, mode = covered, "covered"
    else:
        # 逐线独立判定：只有具备正向连续性证据的钟线才参与外推裁决。
        usable = [item for item in projected if item["continuity"]["ok"]]
        if not projected:
            return {"status": "no_independent_live_line", "admit": True, "conflict": False,
                    "reason": "no_independent_live_line_covering_anchor"}
        if not usable:
            return {"status": "continuity_evidence_missing", "admit": True, "conflict": False,
                    "reason": "no_positive_video_dem_continuity_evidence",
                    "support_count": len(projected),
                    "continuity_details": [item["continuity"] for item in projected]}
        candidates, mode = usable, "extrapolated"

    supports = []
    for item in candidates:
        clock = item["clock"]
        tick = float(item["tick"])
        supports.append({"clock": clock, "offset_sec": float(clock.offset_tick) / rate,
                         "tick": tick, "tick_lo": tick - half, "tick_hi": tick + half,
                         "endpoint_sec": float(item.get("endpoint_sec", sec)),
                         "distance": float(item["distance"]),
                         "anchor_secs": sorted(float(value) for value in
                                                (getattr(clock, "_anchor_offsets", {}) or {}))})
    if not supports:
        return {"status": "no_independent_live_line", "admit": True, "conflict": False,
                "reason": "no_independent_live_line_covering_anchor"}

    offsets = [float(item["offset_sec"]) for item in supports]
    if max(offsets) - min(offsets) > tolerance:
        return {"status": "ambiguous_live_line", "admit": True, "conflict": False,
                "reason": "independent_live_lines_disagree",
                "offset_spread_sec": max(offsets) - min(offsets),
                "support_count": len(supports)}
    # 冻局相位结论在多线投影区间上必须一致；交集为空时不硬判。
    tick_lo = max(int(item["tick_lo"]) for item in supports)
    tick_hi = min(int(item["tick_hi"]) for item in supports)
    freeze = freeze_end_tick(round_meta)
    start = int((round_meta or {}).get("start_tick", freeze) or freeze)
    # 每条参与判定的钟线都须独立落在同一个 DEM 冻局窗：逐线完整误差带
    # [tickLo, tickHi] 均须落入 [start_tick, freeze_end_tick)，不能只看多线交集。
    complete_in_freeze = all(
        start <= freeze and int(item["tick_lo"]) >= start and int(item["tick_hi"]) < freeze
        for item in supports)
    base = {"support_count": len(supports), "support_mode": mode,
            "projection_interval": [tick_lo, tick_hi] if tick_lo <= tick_hi else None,
            "projection_distances_sec": [round(float(item["distance"]), 5) for item in supports]}
    if tick_lo > tick_hi:
        return {"status": "ambiguous_live_line", "admit": True, "conflict": False,
                "reason": "projection_intervals_disjoint", **base}
    if complete_in_freeze:
        delta = abs(value - float(CS2_ROUND_DURATION_SEC))
        result = {
            # 冻局窗内的读数两种情形都不能进主线钟：冲突锚剔除；相容的 115 秒
            # 只能作冻局状态证据，反推不出冻局内唯一 tick。
            "status": "freeze_window", "admit": False, "conflict": delta > tolerance,
            "reason": LIVE_CLOCK_CONFLICT_REASON if delta > tolerance else "freeze_state_evidence_only",
            "freeze_range": [start, freeze], "projected_tick_range": [tick_lo, tick_hi],
            "expected_timer_sec": float(CS2_ROUND_DURATION_SEC), "timer_sec": value,
            "delta_sec": delta, **base}
        return result
    return {"status": "not_freeze_window", "admit": True, "conflict": False,
            "reason": "projected_tick_range_crosses_phase_boundary",
            "projected_tick_range": [tick_lo, tick_hi], **base}


def _continuity_evidence(endpoint_sec, anchor_sec, timeline, *, interval_sec: float = 1.0) -> dict:
    """核实一段 video↔DEM 映射的正向连续性证据（sol-r9c）。

    timeline 是逐秒观测记录，不是片号摘要：每条记录须给出真实解码时间
    ``frame_video_sec`` 与其所属 P1 粗片 ``seg``；区间内不得出现 P1 切点、
    粗片边界、跳转/拼接/映射断裂证据。逐秒解码时间须按 interval_sec 递增，
    完整区间都核实才算证据成立；只有两端时间戳不够。HUD/UI 不可读只记
    ``clock_observation=False``，不算反证据。
    """
    lo, hi = float(endpoint_sec), float(anchor_sec)
    if lo > hi:
        lo, hi = hi, lo
    info = {"ok": False, "reason": "incomplete_timeline", "endpoint_sec": lo,
            "anchor_sec": hi, "samples": 0, "segment": None, "hud_observations": 0}
    points = []
    for row in timeline or []:
        if not isinstance(row, dict):
            continue
        sec = row.get("video_sec")
        if sec is None or not lo - 1e-5 <= float(sec) <= hi + 1e-5:
            continue
        frame_sec = row.get("frame_video_sec", sec)
        if frame_sec is None:
            return {**info, "reason": "no_decoded_timestamp"}
        points.append({"sec": float(sec), "frame_sec": float(frame_sec),
                       "seg": row.get("seg"), "row": row})
    points.sort(key=lambda item: item["sec"])
    info["samples"] = len(points)
    info["hud_observations"] = sum(1 for point in points if point["row"].get("clock_observation"))
    if len(points) < 2:
        return {**info, "reason": "endpoints_only"}
    # 完整区间逐秒有解码时间戳：缺任意采样点（含只有两端）都不算正向证据。
    # 逐秒采样受帧率/浮点影响存在亚秒偏移，按采样网格吸附后再核实是否全覆盖。
    step = float(interval_sec)
    first = points[0]["sec"]
    aligned = [first + round((point["sec"] - first) / step) * step for point in points]
    if any(abs(value - point["sec"]) > 1e-3 for value, point in zip(aligned, points)):
        return {**info, "reason": "timestamp_jump"}
    expected = aligned[0]
    for value in aligned:
        if abs(value - expected) > 1e-5:
            return {**info, "reason": "timeline_gap"}
        expected += step
    if abs(aligned[-1] - hi) > 1e-3:
        return {**info, "reason": "timeline_gap"}
    # 同一 P1 连续片：片号必须存在且全程一致。
    seg = points[0]["seg"]
    if seg is None or any(point["seg"] != seg for point in points):
        return {**info, "reason": "segment_boundary_crossed"}
    info["segment"] = seg
    for point in points:
        row = point["row"]
        if row.get("mapping_break") or row.get("discontinuity") \
                or row.get("p1_cut") or row.get("segment_break"):
            return {**info, "reason": "known_mapping_break"}
    # 逐秒解码时间戳按预期连续递进：不用片号相等代替时间戳核实。
    for previous, current in zip(points, points[1:]):
        delta = current["frame_sec"] - previous["frame_sec"]
        if not math.isfinite(delta) or abs(delta - float(interval_sec)) > 1e-3:
            return {**info, "reason": "timestamp_jump"}
    return {**info, "ok": True, "reason": "verified_continuous_decode"}


def _p2_timeline(run, *, start, end, segment_finish_secs) -> list[dict]:
    """从 P2 观测流构造逐秒解码时间轴（唯一的真实时间戳来源）。

    ``video_sec`` 是 P1 时间轴采样秒，``frame_video_sec`` 来自 OpenCV 实际
    解码帧的 POS_MSEC；``seg`` 是该观测所属的 P1 粗片。segment_finish_secs
    给出相邻粗片边界，边界由观测时刻归属，不把片号相等冒充连续证据。
    """
    boundaries = sorted(float(value) for value in (segment_finish_secs or ()))
    timeline = []
    observations = run if isinstance(run, (list, tuple)) else (getattr(run, "observations", None) or [])
    for obs in observations:
        sec = observation_time(obs)
        if not float(start) - 1e-5 <= sec <= float(end) + 1e-5:
            continue
        seg = getattr(obs, "p1_segment_no", None)
        observed_seg = getattr(obs, "source_segment_no", getattr(obs, "round_no", None))
        if seg is None and observed_seg is not None:
            seg = int(observed_seg)
        if seg is None:
            seg = next((index for index, boundary in enumerate(boundaries)
                        if sec < boundary - 1e-5), len(boundaries))
        timeline.append({"video_sec": round(sec, 5),
                          "frame_video_sec": getattr(obs, "frame_video_sec", obs.video_sec),
                          "seg": seg,
                          "p1_cut": bool(getattr(obs, "p1_cut", False)),
                          "mapping_break": bool(getattr(obs, "mapping_break", False)),
                          "discontinuity": bool(getattr(obs, "discontinuity", False)),
                          "clock_observation": _timer_usable(obs)})
    return sorted(timeline, key=lambda item: item["video_sec"])


def _before_return_position(reference, round_no, tick, tolerance) -> bool:
    """当前画面是否仍在回看前位置之前（MVP 214aff2 移植）。

    跨局比较按"局序+局内位置"，不比绝对 tick：更小的局一律算还在回看前；
    同局比 tick 减容差。函数返回 false 不等于已经证明恢复直播，只说明
    位置不再落在回看前——恢复还需后续一致读数。
    """
    if reference is None or reference.round_no is None or round_no is None:
        return False
    if int(round_no) < int(reference.round_no):
        return True
    if int(round_no) > int(reference.round_no):
        return False
    if reference.tick is None:
        return False
    return int(tick) < int(reference.tick) - int(tolerance)


def advance_confirmed_progress(progress, intervals):
    """从本轮因果进度事件推进进度；不从最终区间标签或最后一条 accepted timer 反推。

    只消费本 run 当时真正产出过的合格事件（``evidence.causal_progress_events``），
    并按事件 ``available_at`` 与各自资格复核；最终回填的区间不在此列。
    """
    events = []
    for interval in intervals:
        qualification = interval.evidence.get("qualification") or {}
        if qualification.get("status") != "qualified" and not interval.evidence.get("causal_progress_events"):
            continue
        for event in interval.evidence.get("causal_progress_events") or []:
            if event.get("target_round") is None or event.get("tick") is None:
                continue
            if event.get("available_at") is None:
                continue
            events.append(event)
    for event in sorted(events, key=lambda item: float(item["available_at"])):
        progress.update(int(event["target_round"]), int(round(float(event["tick"]))),
                        float(event["available_at"]), str(event.get("basis_id") or "causal_progress"))


def _finalize_demands(observations, *, max_timestamps, interval_sec, intervals=None):
    """finalize 的统一需求队列：每条 (video_sec, channels, reason, recheck)。

    channels=None 沿旧义按缺项补 timer/Round；含 "score" 的条目走比分
    补读。需求只报时刻、通道与原因，不带目标局号。比分需求只对身份
    未定范围（uncertain / 疑点未决 / 未 confirmed）内、采样确实读过
    比分却没凑齐完整对或出现冲突的时刻提出——该刻无 HUD 可读时补读
    也无从下手，不提。
    """
    demands = {}
    for sec in choose_finalize_timestamps(observations, max_timestamps=max_timestamps,
                                          interval_sec=interval_sec, intervals=intervals):
        demands[round(float(sec), 5)] = (float(sec), None, None, False)
    pending = [item for item in (intervals or [])
               if item.playback == "uncertain" or item.round_status != "confirmed"
               or item.evidence.get("pending_suspicion") or item.evidence.get("score_jump_pending")]
    if pending:
        for obs in observations:
            if not obs.has_frame or not obs.score_obs:
                continue
            moment = observation_time(obs)
            if not any(item.start_sec <= moment < item.end_sec for item in pending):
                continue
            score = obs.score_obs
            status = score.get("pair_status")
            if status not in {"conflict", "incomplete", "pending_votes"}:
                continue
            if status != "conflict" and not any(
                    isinstance(score.get(side), dict) and score[side].get("value") is not None
                    for side in ("left", "right")):
                continue
            key = round(float(moment), 5)
            reason = "score_conflict" if status == "conflict" else "score_incomplete"
            if key in demands:
                demands[key] = (demands[key][0], ("timer", "round", "score"),
                                reason, status == "conflict")
            else:
                demands[key] = (float(moment), ("score",), reason, status == "conflict")
    return [demands[key] for key in sorted(demands)]


def _cluster_round_demands(observations, *, intervals=None, limit=None):
    """补充 Round 来源的需求队列：(video_sec, channels, reason, recheck)。

    只在"该范围缺合格身份依据、老路这条读取路径没能提供所需材料、并且该帧
    确实有真实读数预算"时提出；这条队列本身不判断身份，也不指定局号。
    """
    if not observations:
        return []
    scoped = [item for item in (intervals or [])
              if item.playback == "uncertain" or item.round_status != "confirmed"
              or item.evidence.get("pending_suspicion") or item.evidence.get("score_jump_pending")]
    if not scoped:
        return []
    demands: dict[float, tuple] = {}
    for obs in observations:
        if not obs.has_frame:
            continue
        moment = observation_time(obs)
        if not any(item.start_sec <= moment < item.end_sec for item in scoped):
            continue
        already = obs.cluster_round_obs
        if isinstance(already, dict):
            continue
        trace = obs.cluster_round_trace or {}
        if trace and trace.get("status") not in {"budget_exhausted", "no_frame"}:
            # 该帧已经用这条来源读过（成功或有限弃权），不再重复发起。
            continue
        reason = "identity_basis_missing"
        pending_suspicion = next((item for item in scoped
                                  if item.start_sec <= moment < item.end_sec
                                  and item.evidence.get("pending_suspicion")), None)
        if pending_suspicion is not None:
            reason = "identity_conflict_needs_round"
        key = round(float(moment), 5)
        demands[key] = (float(moment), ("cluster_round",), reason, False)
    ordered = [demands[key] for key in sorted(demands)]
    return ordered[:limit] if limit is not None else ordered


def cluster_rereads(merged, *, observations, intervals, allowance, spent, observer) -> None:
    """补充 Round 来源的补读执行：与老路那次有限处理共用同一份预算。

    搬自 `finalize_pending_segment` 的补充来源分支，语句与顺序逐句不变；
    预算记账仍用调用方的 `spent`/`allowance`，合并结果追加到 `merged`。
    """
    cluster_reader = getattr(observer, "read_cluster_round_at", None)
    if cluster_reader is not None:
        cluster_demands = _cluster_round_demands(observations, intervals=intervals,
                                                 limit=allowance)
        for sec, channels, reason, _recheck in cluster_demands:
            if len(observer.reread_times) - spent >= allowance:
                break
            outcome = cluster_reader(float(sec), reason=reason)
            if not isinstance(outcome, dict):
                continue
            original = next((obs for obs in observations
                             if abs(observation_time(obs) - sec) <= 1e-5), None)
            if original is None:
                continue
            # 补充读数与老路原读数并存：老路的拒绝读数不擦掉，新读数走自己的字段。
            revision = deepcopy(original)
            revision.cluster_round_obs = deepcopy(outcome.get("round_text_obs"))
            revision.cluster_round_trace = {
                key: deepcopy(value) for key, value in outcome.items()
                if key not in {"raw", "timer_obs", "round_text_obs"}
            }
            if outcome.get("timer_obs"):
                revision.timer_obs = _merge_timer_reading(
                    revision.timer_obs, outcome["timer_obs"],
                    adopt=not _timer_usable(revision)
                    and outcome["timer_obs"].get("timer_sec") is not None,
                )
            # 快照与新读数一起定格：补读时点这份原解析就带着这条来源，
            # 后续重放还原不再把它当"快照没读过"洗回 None。
            if isinstance(revision.raw_parse_snapshot, dict):
                revision.raw_parse_snapshot["cluster_round_obs"] = deepcopy(revision.cluster_round_obs)
                revision.raw_parse_snapshot["cluster_round_trace"] = deepcopy(revision.cluster_round_trace)
            merged.append(revision)


class _SealedCadence:
    def on_locked(self, video_sec):
        pass


class SealedFinalizeObserver(FinalizeObserver):
    """自动线重放观察者：重放不产生新读取，只保留自动线会调用的需求口。"""

    def __init__(self) -> None:
        self.timer_cadence = _SealedCadence()

    def request_timer_dense(self, video_sec):
        pass

    def request_round_text_read(self, video_sec):
        pass

    def request_score_read(self, video_sec):
        pass


class AutoAligner(SegmentAligner):
    """自动线：从读数推断局号与身份，审计回放并收束区间。实验性、不稳定。"""

    def __init__(self, *, config, observer, boundary_clocks=(), score_jump_support=(),
                 review_generation=0, input_revision=0, segment_finish_secs=(), **kwargs) -> None:
        super().__init__(config=as_auto_line_config(config), observer=observer, **kwargs)
        self._boundary_clocks = list(boundary_clocks)
        self._segment_finish_secs = list(segment_finish_secs or ())
        self._score_jump_support = deepcopy(list(score_jump_support))
        self._review_generation = int(review_generation)
        self._input_revision = int(input_revision)
        self._run.review_generation = self._review_generation
        self._run.input_revision = self._input_revision

    @staticmethod
    def boundary_clocks_from_intervals(intervals) -> list[tuple]:
        """复用钟只取主线已确认且锚数足够的钟，避免复核已挂起的依据。"""
        return [(item.start_sec, item.end_sec, deepcopy(item.clock)) for item in (intervals or [])
                if item.playback == "mainline" and item.round_status == "confirmed"
                and item.clock is not None and item.clock.alignment == "anchored"
                and item.clock.anchor_count >= 2 and not item.evidence.get("pending_suspicion")
                and not item.evidence.get("score_jump_pending")
                and (item.evidence.get("identity_basis") or {}).get("review") != "pending"]

    @classmethod
    def finalize_kwargs(cls, *, intervals, score_jump_support=(), review_generation=0,
                        input_revision=0, segment_finish_secs=()) -> dict:
        """把封存自动线的重放构造参数集中在本类内，不进共享基底。"""
        return {
            "observer": SealedFinalizeObserver(),
            "boundary_clocks": cls.boundary_clocks_from_intervals(intervals),
            "score_jump_support": score_jump_support,
            "review_generation": int(review_generation),
            "input_revision": int(input_revision),
            "segment_finish_secs": segment_finish_secs,
        }

    def _new_run(self, start_sec, *, classified=None, reason="", round_no=None, round_evidence=""):
        previous = self._run
        pending = deepcopy(previous.score_jump_pending)
        self._run = RunState(float(start_sec), classified=classified, reason=reason,
                             observations=list(self._carry),
                             demo_round_no=round_no,
                             strong_round=round_no if round_evidence in {"round_text", "score", "score_pair"} else None,
                             round_evidence=round_evidence,
                             round_status="inferred" if round_no is not None else "unresolved",
                             score_jump_pending=pending,
                             review_generation=self._review_generation,
                             input_revision=self._input_revision)
        self._adopt_previous_identity(previous, pending, start_sec, round_no, round_evidence)
        for obs in self._run.observations:
            obs.tick, obs.time_source = None, "inferred"
            self._annotate_carried_identity(obs, round_no)
        self._carry = []
        self._stamp_replay_reference(self._run)
        self.observer.reset_channels_for_run(float(start_sec))

    def _observe_segment(self, obs, sec) -> None:
        if self._run.classified != "foreign":
            self._handle_round_text(obs, self._run)
            # 主读数处理完之后才谈补充来源：老路先自己读一次，读不到合格证据
            # 且本次用途确实缺身份时，才在预算内换一条实际读取路径。
            self._demand_cluster_round(obs, sec)
            if isinstance(obs.cluster_round_obs, dict):
                self._accept_cluster_round(obs, self._run, sec)
            if (obs.score_obs or {}).get("pair_status") == "accepted_for_alignment":
                self._handle_score(obs, self._run)
            run = self._run
            if run.suspicion is not None and run.suspicion.kind == "round_change":
                # 即使没有 timer，有限复核窗口也要正常到期。
                self._expire_round_change_suspicion(run, sec)
                run = self._run
            if obs.timer_obs.get("alignment_status") != "scope_deferred":
                self._confirm_timer_correction(obs, run)
            if _timer_usable(obs) and obs.timer_obs.get("alignment_status") != "scope_deferred":
                self._handle_timer(obs, run)
            run = self._run
            if run.first_to_pending and self._first_to_identity_resolved(run, sec):
                run.first_to_pending = False
            if (run.clock is not None and run.suspicion is None and not run.identity_conflict
                    and obs.timer_obs.get("alignment_status") != "scope_deferred"):
                obs.tick = run.clock.to_tick(sec)
                self._evaluate_playback(obs, run)
        run = self._run
        persistent_identity_conflict = (run.suspicion is not None and len(run.suspicion.observations) >= 2) or (
            run.identity_conflict and sum(note.get("status") in {"conflict", "outside_demo_rounds"}
                                         for note in run.round_text_notes[-3:]) >= 2)
        if persistent_identity_conflict and not run.score_requested:
            self.observer.request_score_read(sec + self.config.interval_sec)
            run.score_requested = True
        # T1.5：回放状态本身不再续开 timer 密读（防加时嵌套拖垮预算）；
        # 回放期的身份改写由持续 Round/双侧比分承担。
        need_timer = run.clock is None or run.suspicion is not None
        round_reading = obs.round_text_obs or {}
        ot_identity_pending = bool(round_reading.get("round_ot")) and (
            round_reading.get("identity_resolution") or {}).get("status") != "resolved"
        self.observer.set_alignment_needs(
            timer=need_timer, round_text=run.round_status != "confirmed" or run.suspicion is not None
            or run.identity_conflict or ot_identity_pending or self.context.playback_state == "replay",
            round_text_urgent=run.suspicion is not None or run.identity_conflict or persistent_identity_conflict,
            score=run.strong_round is None or persistent_identity_conflict or run.first_to_pending
            or ot_identity_pending or run.round_evidence in {"score_pair", "timer"} or run.round_status == "inferred"
            or self.context.round_display_mode == "first_to"
            or self.context.playback_state == "replay")
        if need_timer:
            self.observer.request_timer_dense(sec + self.config.interval_sec)

    def _finish_segment(self):
        run = self._run
        # 段收尾补一次触发评估：有些身份情形只在收束时才显形（如 run 已隐含
        # 落在某局但整段没有任何合格身份依据），段内逐帧评估时还看不出缺口，
        # 到这里帧不再进内存，机会就永远错过。判断与读取完全复用主循环的
        # _demand_cluster_round：fork-r11 收紧口径、冷却、同刻总账都一致；
        # 落点在 _seal_run 之前，run.observations 仍可用，读数能当场被身份
        # 路径消费，不产生新的 finalize 重读需求。
        last_sec = observation_time(run.observations[-1]) if run.observations else None
        if last_sec is not None:
            probe = deepcopy(run.observations[-1])
            self._demand_cluster_round(probe, last_sec)
            if isinstance(probe.cluster_round_obs, dict):
                target = next((obs for obs in run.observations
                              if observation_time(obs) == last_sec), None)
                if target is not None and target.cluster_round_obs is None:
                    target.cluster_round_obs = deepcopy(probe.cluster_round_obs)
                    target.cluster_round_trace = deepcopy(probe.cluster_round_trace)
                    # probe 是本帧的完整副本，cluster 合并进 timer 的结果在 probe 上：
                    # 直接回拷，不再从 trace 里拼凑。快照同样随读数定格。
                    target.timer_obs = deepcopy(probe.timer_obs)
                    snapshot = getattr(target, "raw_parse_snapshot", None)
                    if isinstance(snapshot, dict):
                        snapshot["cluster_round_obs"] = deepcopy(target.cluster_round_obs)
                        snapshot["cluster_round_trace"] = deepcopy(target.cluster_round_trace)
                    self._accept_cluster_round(target, run, last_sec)
        if run.suspicion is not None:
            suspicion = run.suspicion
            self._notes.append({"video_sec": suspicion.video_sec, "transition": "unresolved_suspicion",
                                "kind": suspicion.kind, "verdict": suspicion.verdict,
                                "detail": suspicion.detail})
            run.suspicion = None
            self._seal_run(suspicion.video_sec)
            self._new_run(suspicion.video_sec, classified="uncertain", reason="unresolved_boundary_range")
            self._run.round_text_notes = [deepcopy(note) for note in run.round_text_notes if note["video_sec"] >= suspicion.video_sec]
        self._close_gap(self.end_sec, recovered=False)
        self._seal_run(self.end_sec)
        return self._build_intervals()

    def _adopt_previous_identity(self, previous, pending, start_sec, round_no, round_evidence) -> None:
        if round_no is not None and round_evidence in {"round_text", "score", "score_pair"}:
            inherited = (previous.round_status == "confirmed" and previous.demo_round_no == round_no
                         and self._run.score_jump_pending is None)
            if (inherited or self._confirmation_allowed(self._run, round_no, round_evidence, sec=float(start_sec),
                                                        pair=(previous.score_interpretations or {}).get("observed_pair"))):
                self._run.round_status = "confirmed"
                if (round_evidence in {"score", "score_pair"} and pending
                        and pending["round_no"] == round_no):
                    self._run.score_jump_pending = None
                # 继承沿用同一份依据记录（含来源与范围），不添票、不新造证据。
                carried = previous.identity_basis if isinstance(previous.identity_basis, dict) else None
                if carried is not None and int(carried.get("target_round") or -1) == int(round_no):
                    self._run.identity_basis = deepcopy(carried)
                    self._run.identity_bases.append(deepcopy(carried))
                # 同一身份延续：首次过复核时刻沿用原值，不因换 run 而后移。
                first = (previous.identity_first_qualified or {}).get(int(round_no))
                self._run.identity_first_qualified.setdefault(
                    int(round_no), float(first if first is not None else start_sec))
        self._run.score_states = [deepcopy(item) for item in previous.score_states
                                  if item["video_sec"] >= float(start_sec) - 1e-5]
        self._run.score_jump_conflicts = [deepcopy(item) for item in previous.score_jump_conflicts
                                          if item["round_text_sec"] >= float(start_sec) - 1e-5]

    def _annotate_carried_identity(self, obs, round_no) -> None:
        identity = self._round_identity(obs)
        number = identity.get("global_round_no") if identity.get("status") == "resolved" else None
        reading = obs.round_text_obs or {}
        if (number is not None or reading.get("round_ot") or reading.get("candidate_round_nos")
                or reading.get("round_semantic") == "unresolved"
                or identity.get("reason") == "outside_demo_rounds"):
            self._run.round_identity_history.append(deepcopy(identity))
        if number is not None:
            sec = observation_time(obs)
            if identity.get("independent") is True:
                self._run.round_identity_frames.setdefault(int(number), {})[round(sec, 5)] = deepcopy(identity)
            if number == round_no:
                self._run.last_identity_sec = sec
                self._run.direct_round_frames.setdefault(int(number), {})[round(sec, 5)] = obs.round_text_obs

    def _resolve_round_identity(self, obs) -> dict:
        """解释当前实际帧；基址只来自规则与该读数的明确加时轮次。"""
        return self._resolve_round_identity_reading(obs.round_text_obs or {}, observation_time(obs))

    def _resolve_round_identity_reading(self, reading: dict, sec: float) -> dict:
        """按给定读数与其真实帧时刻解释身份；来源不同不改判据。"""
        reading = reading or {}
        confidence = float(reading.get("confidence", 0.0))
        minimum = float(reading.get("min_confidence", 0.35))
        semantic = reading.get("round_semantic", "global")
        direct = reading.get("round_no")
        if (semantic == "global" and direct is not None and not reading.get("round_ot")
                and reading.get("parse_status") != "conflict" and confidence >= minimum):
            number = int(direct)
            if number not in self._demo_round_set:
                return {"status": "unresolved", "global_round_no": None, "raw_round_no": number,
                        "source": "round_text", "independent": False, "video_sec": sec,
                        "round_denominator": reading.get("round_denominator"), "reason": "outside_demo_rounds"}
            denominator = self._round_denominator_verdict(reading.get("round_denominator"))
            if denominator.get("unresolved"):
                # 分母信号：N/M 的 M 对不上常规总局数时，N 不是全局局号的直读。
                # 不从上下文推加时轮次换算；能换算的只有同次读数里 OT 关联成立那条路。
                return {"status": "unresolved", "global_round_no": None, "raw_round_no": number,
                        "source": "round_text", "independent": False, "video_sec": sec,
                        "round_denominator": reading.get("round_denominator"),
                        "reason": denominator["reason"], "raw_text": reading.get("raw_text"),
                        "denominator_rule": denominator.get("rule")}
            result = {"status": "resolved", "global_round_no": number, "raw_round_no": number,
                      "source": "round_text", "independent": True, "video_sec": sec,
                      "round_denominator": reading.get("round_denominator")}
            if denominator.get("note"):
                result["denominator_note"] = denominator["note"]
            return result
        if semantic != "ot_local":
            return {"status": "unresolved", "global_round_no": None, "independent": False,
                    "source": "round_text", "video_sec": sec,
                    "reason": "round_semantic_unresolved" if semantic == "unresolved" else "no_global_round",
                    "round_ot": deepcopy(reading.get("round_ot"))}
        ot = reading.get("round_ot") or {}
        rules = self.context.competition_rules or {}
        result = {"status": "unresolved", "global_round_no": None, "base_round": None,
                  "source": "round_ot_rule", "independent": False, "video_sec": sec,
                  "round_ot": deepcopy(ot), "raw_round_no": ot.get("index"),
                  "round_total": ot.get("total"), "overtime_no": ot.get("overtime_no"),
                  "rules_source": rules.get("source"), "rules_config_path": rules.get("config_path"),
                  "base_acquisition": None}
        if reading.get("parse_status") != "parsed" or confidence < minimum:
            result["reason"] = "round_reading_unusable"
            return result
        ot_evidence = ot.get("evidence") or {}
        association = ot_evidence.get("association")
        if association not in {"same_line", "adjacent_lines"}:
            result["reason"] = "round_ot_association_unresolved"
            return result
        if association == "adjacent_lines":
            region = ot_evidence.get("region") or {}
            round_line = ot_evidence.get("round_line") or {}
            ot_line = ot_evidence.get("ot_line") or {}
            frame_sec = ot_evidence.get("video_time")
            if (not isinstance(region, dict) or len(region.get("box") or []) != 4
                    or len(ot_evidence.get("crop_box") or []) != 4
                    or len(round_line.get("box") or []) != 4 or len(ot_line.get("box") or []) != 4
                    or not isinstance(frame_sec, (int, float)) or abs(float(frame_sec) - sec) > 1e-5):
                result["reason"] = "round_ot_provenance_unresolved"
                return result
        if rules.get("status") != "ready" or not isinstance(rules.get("source"), str) or not rules["source"].strip():
            result["reason"] = "competition_rules_unresolved"
            return result
        index, total, overtime_no = ot.get("index"), ot.get("total"), ot.get("overtime_no")
        half, ot_half = rules.get("regular_half_rounds"), rules.get("overtime_half_rounds")
        if not all(isinstance(value, int) and not isinstance(value, bool) and value > 0
                   for value in (index, total, overtime_no, half, ot_half)) or index > total:
            result["reason"] = "ot_round_number_or_rules_unresolved"
            return result
        regular_rounds, overtime_rounds = 2 * half, 2 * ot_half
        if total != overtime_rounds:
            result.update(reason="hud_overtime_total_conflicts_with_rules", expected_overtime_rounds=overtime_rounds)
            return result
        base_round = regular_rounds + (overtime_no - 1) * overtime_rounds
        global_round = base_round + index
        result.update(candidate_base_round=base_round, candidate_global_round_no=global_round,
                      regular_rounds=regular_rounds, overtime_rounds=overtime_rounds,
                      rule_parameters={"regular_half_rounds": half, "overtime_half_rounds": ot_half})
        max_real = max(self._real_rounds_ordered, default=0)
        if global_round > max_real:
            result.update(reason="dem_target_round_missing",
                          dem_compatibility={"status": "unresolved", "required_round": global_round,
                                             "last_complete_round": max_real})
            return result
        missing = [number for number in range(1, global_round + 1) if number not in self._real_rounds_ordered]
        missing_scores = [number for number in range(1, global_round + 1) if number not in self.tables.after_pair]
        boundaries = [regular_rounds + offset * overtime_rounds for offset in range(overtime_no)]
        checks = [{"round_no": boundary, "after_pair": list(self.tables.after_pair[boundary])
                   if boundary in self.tables.after_pair else None} for boundary in boundaries]
        compatibility = {"status": "compatible", "checked_boundary_rounds": checks,
                         "target_round": global_round, "following_round_present": base_round + 1 in self._real_rounds_ordered}
        if missing or missing_scores:
            compatibility.update(status="unresolved", missing_rounds=missing, missing_scores=missing_scores)
            result.update(reason="dem_rounds_or_scores_missing", dem_compatibility=compatibility)
            return result
        for number in range(1, global_round + 1):
            pair = self.tables.after_pair[number]
            if sum(pair) != number:
                compatibility.update(status="conflict", conflict_round=number, observed_pair=list(pair),
                                     expected_score_total=number)
                result.update(reason="dem_round_score_total_conflict", dem_compatibility=compatibility)
                return result
        for offset, boundary in enumerate(boundaries):
            expected = half + offset * ot_half
            pair = tuple(self.tables.after_pair[boundary])
            if pair != (expected, expected):
                compatibility.update(status="conflict", conflict_round=boundary, observed_pair=list(pair),
                                     expected_boundary_tie=[expected, expected])
                result.update(reason="dem_boundary_score_conflict", dem_compatibility=compatibility)
                return result
        previous = self.context.overtime_bases.get(overtime_no)
        if previous is not None and previous.get("round_no") != base_round:
            result.update(reason="overtime_base_conflict", dem_compatibility=compatibility)
            return result
        result.update(status="resolved", independent=True, global_round_no=global_round, base_round=base_round,
                      base_acquisition="declared_rules_and_explicit_hud_overtime_no",
                      dem_compatibility=compatibility)
        return result

    def _round_denominator_verdict(self, denominator) -> dict:
        """Round 分母信号：常规总局数 R 与每轮加时局数 L 都由声明的赛制规则现算。"""
        if denominator is None or isinstance(denominator, bool):
            return {}
        try:
            value = int(denominator)
        except (TypeError, ValueError):
            return {}
        rules = self.context.competition_rules or {}
        half, ot_half = rules.get("regular_half_rounds"), rules.get("overtime_half_rounds")
        ready = (rules.get("status") == "ready"
                 and all(isinstance(item, int) and not isinstance(item, bool) and item > 0
                         for item in (half, ot_half)))
        if not ready:
            return {"note": "competition_rules_unresolved_denominator_unchecked"}
        regular, overtime = 2 * half, 2 * ot_half
        rule = {"regular_rounds": regular, "overtime_rounds": overtime, "denominator": value}
        if value == regular:
            return {}
        if value == overtime:
            return {"unresolved": True, "rule": rule,
                    "reason": "round_denominator_matches_overtime_without_ot"}
        return {"unresolved": True, "rule": rule, "reason": "round_denominator_matches_no_rule"}

    def _round_identity(self, obs) -> dict:
        """解释当前实际帧；只读该帧自己的读数，不因作用域用途改写标签。"""
        identity = self._resolve_round_identity(obs)
        reading = obs.round_text_obs
        previous = (reading or {}).get("identity_resolution") or {}
        sec = observation_time(obs)
        if (identity.get("status") != "resolved" and previous.get("status") == "resolved"
                and identity.get("reason") not in _ROUND_DENOMINATOR_REASONS
                and previous.get("source") == "round_text_correction"
                and reading.get("round_semantic", "global") == "global"
                and not reading.get("round_ot") and reading.get("parse_status") != "conflict"
                and previous.get("global_round_no") in reading.get("candidate_round_nos", [])
                and abs(float(previous.get("video_sec", sec)) - sec) <= 1e-5
                and any(float(frame) < sec - 1e-5 for frame in previous.get("independent_frame_times", []))):
            identity = deepcopy(previous)
        if reading is not None:
            reading["identity_resolution"] = deepcopy(identity)
        if identity.get("status") == "resolved" and identity.get("source") == "round_ot_rule":
            overtime_no = identity["overtime_no"]
            previous = self.context.overtime_bases.get(overtime_no)
            if previous is None or identity["video_sec"] < previous["video_sec"]:
                self.context.overtime_bases[overtime_no] = {
                    "round_no": identity["base_round"], "video_sec": identity["video_sec"],
                    "source": identity["base_acquisition"], "rules_source": identity["rules_source"],
                    "dem_compatibility": deepcopy(identity["dem_compatibility"]),
                }
        return identity

    def _cluster_round_identity(self, obs) -> dict | None:
        """解释补充来源读到的那份 Round；与主读数各自独立判，不互相代言。"""
        reading = obs.cluster_round_obs
        if not isinstance(reading, dict):
            return None
        identity = self._resolve_round_identity_reading(reading, observation_time(obs))
        reading["identity_resolution"] = deepcopy(identity)
        return identity

    def _cluster_round_needed(self, run, sec) -> tuple[bool, str]:
        """补充来源的触发判断：只看"本次用途是否缺合格身份依据"。

        ``round_text`` 全 parse_rejected 只是某条读取路径没出字，不等于身份没成立；
        靠完整双侧比分合法成立的身份、以及只是 timer 不足的身份都不触发。
        """
        if not self._cluster_round_available():
            return False, "source_unavailable"
        existing = self._nearest_cluster_round(sec)
        if existing is not None:
            # 本刻已经用这条来源读过：同刻不重复发起第二次。
            return False, "already_read_at_frame"
        last = self._last_cluster_round_sec(run)
        if last is not None and float(sec) - last < self._cluster_round_cooldown():
            # 有界节流：沿用老路 Round 补读的低频节奏，不按秒反复起第二模型。
            return False, "cooldown"
        if run.suspicion is None and not run.identity_conflict and self._score_identity_established(run, sec):
            # 完整双侧比分已合法定位当前身份：不因 Round 路径没读到而启动第二模型。
            return False, "identity_established_by_score"
        old_basis = self._ensure_identity_basis(run, at_sec=sec)
        if old_basis is not None and old_basis.get("review") == "pass":
            if run.suspicion is None and run.identity_conflict is not True:
                pending = run.score_jump_pending
                if pending is None or int(pending["round_no"]) != int(run.demo_round_no or -1):
                    # 身份已经成立：不因 Round 路径没读到而启动第二模型。
                    return False, "identity_established"
        if run.suspicion is not None and run.suspicion.target_round is not None:
            return True, "identity_conflict_needs_round"
        if run.score_jump_pending is not None:
            return True, "score_jump_pending_needs_round"
        if old_basis is None:
            return True, "identity_basis_missing"
        if old_basis.get("review") != "pass":
            return True, "identity_basis_not_qualified"
        return False, "no_demand"

    def _score_identity_established(self, run, sec) -> bool:
        """当前 run 是否已由完整双侧共识合法定位身份（与标签无关）。

        只看实际材料：完整双侧共识、唯一局前命中、阶段相容、必要跳局复核已过。
        这类身份不因为缺一条 Round 就转成补充来源的救援需求。
        """
        if run.demo_round_no is None:
            return False
        target = int(run.demo_round_no)
        if self._score_jump_requires_support(target):
            return False
        for state in reversed(run.score_states):
            if target not in (state.get("targets") or []):
                continue
            if float(state["video_sec"]) > float(sec) + 1e-5:
                continue
            evidence = state.get("consensus_evidence") or {}
            refs = _usable_refs(evidence.get("read_refs"))
            pair = tuple(evidence.get("pair") or ())
            if len(pair) != 2 or not evidence.get("consensus_id") or not refs:
                continue
            matches = self.tables.match_pair(int(pair[0]), int(pair[1]), settled=False).get("exact") or []
            if set(int(item) for item in matches) != {target}:
                continue
            if state.get("phase") != "in_round":
                continue
            return True
        return False

    def _cluster_round_cooldown(self) -> float:
        """补充来源的最低间隔：沿用老路 Round 补读的低频节奏，不另立新阈值。"""
        return float(getattr(self.config, "round_text_slow_sec", 15.0))

    def _last_cluster_round_sec(self, run) -> float | None:
        for obs in reversed(run.observations):
            if obs.cluster_round_obs is not None or obs.cluster_round_trace:
                return observation_time(obs)
        return None

    def _cluster_round_available(self) -> bool:
        reader = getattr(self.observer, "cluster_round_reader", None)
        return bool(reader is not None and getattr(reader, "enabled", False))

    def _nearest_cluster_round(self, sec) -> dict | None:
        """本 run 内同一实际帧已读过的补充 Round；同刻不重复发起。"""
        for obs in reversed(self._run.observations):
            if abs(observation_time(obs) - float(sec)) <= 1e-5:
                return obs.cluster_round_obs
            if observation_time(obs) < float(sec) - 1e-5:
                break
        return None

    def _demand_cluster_round(self, obs, sec) -> None:
        """按身份需求触发一次补充来源读取；同刻只发起一次，预算不足就不读。"""
        run = self._run
        need, reason = self._cluster_round_needed(run, sec)
        if not need:
            if reason not in {"source_unavailable", "no_demand", "already_read_at_frame", "cooldown"}:
                # 只记"为什么没触发"的首次出现，同因由不按秒重复刷留痕。
                self._note_once(run, ("cluster_round_skip", reason), {
                    "video_sec": float(sec), "transition": "cluster_round_not_triggered",
                    "reason": reason, "progress_round": self.progress.round_no,
                })
            return
        reader = getattr(self.observer, "read_cluster_round_at", None)
        if reader is None:
            return
        outcome = reader(float(sec), reason=reason)
        if not isinstance(outcome, dict):
            return
        status = str(outcome.get("status") or "")
        if status != "read":
            self._note_once(run, ("cluster_round_status", status), {
                "video_sec": float(sec), "transition": "cluster_round_skipped",
                "status": status, "trigger_reason": reason,
                "hud_calls_spent": outcome.get("hud_calls_spent"),
                "detection_elapsed_sec": outcome.get("detection_elapsed_sec"),
                "score_cluster_count": outcome.get("score_cluster_count"),
                "progress_round": self.progress.round_no,
            })
            obs.cluster_round_trace = {
                key: deepcopy(value) for key, value in outcome.items()
                if key not in {"raw", "timer_obs", "round_text_obs"}
            }
            # 快照与读取现场一起定格：采样快照 capture 在本判定之前，不同步
            # 会在重放还原时把触发留痕洗回"没读过"。
            snapshot = getattr(obs, "raw_parse_snapshot", None)
            if isinstance(snapshot, dict):
                snapshot["cluster_round_obs"] = deepcopy(obs.cluster_round_obs)
                snapshot["cluster_round_trace"] = deepcopy(obs.cluster_round_trace)
            return
        obs.cluster_round_obs = outcome.get("round_text_obs")
        obs.cluster_round_trace = {
            key: deepcopy(value) for key, value in outcome.items()
            if key not in {"raw", "timer_obs", "round_text_obs"}
        }
        # 快照与读取现场一起定格：采样快照 capture 在本判定之前，不同步会在
        # 重放还原时把这条读数洗回 None。
        snapshot = getattr(obs, "raw_parse_snapshot", None)
        if isinstance(snapshot, dict):
            snapshot["cluster_round_obs"] = deepcopy(obs.cluster_round_obs)
            snapshot["cluster_round_trace"] = deepcopy(obs.cluster_round_trace)
        # 同次 T 区若还读出 timer，各字段独立成立：保留原文与来源，不因 Round 成败连带。
        if outcome.get("timer_obs"):
            obs.timer_obs = _merge_timer_reading(
                obs.timer_obs, outcome["timer_obs"],
                adopt=not _timer_usable(obs) and outcome["timer_obs"].get("timer_sec") is not None,
            )

    def _accept_cluster_round(self, obs, run, sec) -> bool:
        """把补充来源的合格 Round 走既有身份路径消费。

        新来源只是另一条实际读取路径：语义判据、统一资格、冲突消歧都与老路
        完全一致，不因为模型新而放宽，也不先造 score_jump_pending。
        """
        identity = self._cluster_round_identity(obs)
        if identity is None:
            return False
        key = ("cluster_round_consumed", round(float(sec), 5))
        if (run.noted_reviews or {}).get(key):
            return False
        run.noted_reviews[key] = True
        reading = obs.cluster_round_obs or {}
        note = {"video_sec": sec, "round_no": identity.get("global_round_no"),
                "status": "cluster_round_text", "raw_text": reading.get("raw_text"),
                "round_identity": deepcopy(identity),
                "source_channel": "cluster_round_text",
                "model_fingerprint": (obs.cluster_round_trace or {}).get("model_fingerprint"),
                "trigger_reason": (obs.cluster_round_trace or {}).get("trigger_reason")}
        if identity.get("status") != "resolved":
            run.round_text_notes.append({**note, "status": "cluster_round_unresolved",
                                         "reason": identity.get("reason")})
            if identity.get("reason") == "outside_demo_rounds":
                run.identity_conflict = True
            return False
        number = int(identity["global_round_no"])
        run.round_text_notes.append(note)
        # 与老路一致：这份实际直读也要进身份历史，供既有优先级/阶段判断消费。
        run.round_identity_history.append(deepcopy(identity))
        # 补充来源的读数单独记帧：它是另一条实际读取路径，不与老路读数混算一帧。
        # 记录里带上本帧来源引用，后续依据重建才能追回这条路径的实际读数。
        run.cluster_round_frames.setdefault(number, {})[round(sec, 5)] = {
            **deepcopy(note),
            "read_refs": deepcopy(_reading_refs(reading, "cluster_round_text")),
            "parse_status": reading.get("parse_status"),
            "round_semantic": reading.get("round_semantic"),
            "round_denominator": reading.get("round_denominator"),
            "reused": bool(reading.get("reused")),
            "correction": bool(reading.get("correction")),
        }
        self._accept_identity(obs, run, number, "cluster_round_text", note)
        return True

    def _score_jump_requires_support(self, number) -> bool:
        if number is None or self.progress.round_no is None:
            return False
        following = next((item for item in self._real_rounds_ordered if item > int(self.progress.round_no)), None)
        if int(number) <= int(self.progress.round_no):
            return False
        return following is None or int(number) > following

    def _score_jump_supported(self, run, number, *, at_sec=None) -> bool:
        """比分进展后证是否已绑定原命题；只读已收集的原事实记录。"""
        pending = run.score_jump_pending
        if pending is None or int(pending["round_no"]) != int(number):
            return False
        first = pending["video_sec"]
        pair = tuple(pending["observed_pair"])
        for item in self._score_jump_support:
            if item.get("relation", "support") != "support":
                continue
            if item["round_no"] != int(number) or tuple(item["observed_pair"]) != pair:
                continue
            if not (item["start_sec"] - 1e-5 <= first < item["end_sec"] + 1e-5):
                continue
            if at_sec is not None and item.get("available_at") is not None:
                # causal 查询：支持必须在此刻之前实际可用，晚到后证不提前放行。
                if float(item["available_at"]) > float(at_sec) + 1e-5:
                    continue
            return True
        return False

    def _round_identity_basis(self, run, obs, identity, *, at_sec=None, reading=None,
                              channel="round_text") -> dict | None:
        """按实际 Round 读数建立身份依据；解析标签本身不构成依据。

        ``channel`` 只说明是哪条实际读取路径（主 HUD 或补充来源）读到这份原文；
        判据、可用时刻与作用范围的算法完全相同，来源不同不改变资格规则。
        """
        reading = (obs.round_text_obs if reading is None else reading) or {}
        at_sec = observation_time(obs) if at_sec is None else float(at_sec)
        if identity.get("status") != "resolved" or identity.get("global_round_no") is None:
            return None
        refs = _usable_refs(_reading_refs(reading, channel))
        source_recorded = "read_refs" in reading
        target = int(identity["global_round_no"])
        basis_id = _basis_id("round_text", target, [ref["read_id"] for ref in refs],
                             extra={"source": identity.get("source"), "channel": channel,
                                    "independent_frames": sorted(
                                        float(item) for item in identity.get("independent_frame_times") or []),
                                    "correction": bool(reading.get("correction") or identity.get("correction"))})
        ot = identity.get("round_ot") or {}
        return {
            "basis_id": basis_id, "kind": "round_text", "target_round": target,
            "observed_pair": None, "read_refs": refs, "consensus_id": None,
            "source_recorded": source_recorded, "source_channel": channel,
            "identity_source": identity.get("source"),
            "independent": bool(identity.get("independent")),
            "evidence_at": min([at_sec] + [float(item) for item in identity.get("independent_frame_times") or []
                                           if float(item) <= at_sec + 1e-5]) if identity.get("independent_frame_times") else at_sec,
            "available_at": at_sec, "discovered_in": "causal_reread",
            "causal_scope": [at_sec, None], "delivery_scope": [at_sec, None],
            "round_semantics": {
                "raw_round_no": identity.get("raw_round_no"),
                "global_round_no": target,
                "semantic": "local_ot" if ot else "global",
                "overtime_no": identity.get("overtime_no"),
                "base_round": identity.get("base_round"),
                "base_acquisition": identity.get("base_acquisition"),
                "rules_source": identity.get("rules_source"),
                "correction": bool(reading.get("correction")),
            },
        }

    def _score_identity_basis(self, run, target, *, at_sec, pair=None) -> dict | None:
        """按本轮完整双侧共识建立比分身份依据；票来源缺失就不建依据。"""
        target = int(target)
        state = next((item for item in reversed(run.score_states)
                      if int(target) in (item.get("targets") or [])
                      and float(item["video_sec"]) <= float(at_sec) + 1e-5), None)
        evidence = deepcopy((state or {}).get("consensus_evidence"))
        if not isinstance(evidence, dict) or not evidence.get("vote_read_ids"):
            # 旧材料没有共识快照：仍如实建依据，但明确「来源未记录」，
            # 只供普通采纳，不可用于冲突消歧或独立性证明。
            if state is None or len(tuple(state.get("pair") or ())) != 2:
                return None
            pair = tuple((state or {}).get("pair") or pair or ())
            if len(pair) != 2:
                return None
            return {
                "basis_id": _basis_id("score_pair", target, [], extra={"pair": list(pair)}),
                "kind": "score_pair", "target_round": target, "observed_pair": pair,
                "read_refs": [], "consensus_id": None, "source_recorded": False,
                "evidence_at": float((state or {}).get("video_sec") or at_sec),
                "available_at": float(at_sec),
                "discovered_in": "causal_reread",
                "causal_scope": [float((state or {}).get("video_sec") or at_sec), None],
                "delivery_scope": [float((state or {}).get("video_sec") or at_sec), None],
                "phase": (state or {}).get("phase"),
                "phase_evidence": deepcopy((state or {}).get("phase_evidence")),
                "round_semantics": None,
            }
        refs = _usable_refs(evidence.get("read_refs"))
        selected = set(str(item) for item in evidence.get("vote_read_ids") or ())
        if not refs or not selected.issubset({ref["read_id"] for ref in refs}):
            return None
        observed_pair = tuple(evidence.get("pair") or pair or ())
        basis_id = _basis_id("score_pair", target, [ref["read_id"] for ref in refs],
                             consensus_id=evidence.get("consensus_id"),
                             extra={"pair": list(observed_pair)})
        evidence_at = float(evidence.get("evidence_at") or (state or {}).get("video_sec") or at_sec)
        return {
            "basis_id": basis_id, "kind": "score_pair", "target_round": target,
            "observed_pair": observed_pair, "read_refs": refs,
            "consensus_id": evidence.get("consensus_id"), "source_recorded": True,
            "evidence_at": evidence_at, "available_at": max(evidence_at, float(at_sec)),
            "discovered_in": "causal_reread",
            "causal_scope": [float(at_sec), None], "delivery_scope": [float(at_sec), None],
            "phase": (state or {}).get("phase"),
            "phase_evidence": deepcopy((state or {}).get("phase_evidence")),
            "round_semantics": None,
        }

    def _ensure_identity_basis(self, run, *, at_sec=None) -> dict | None:
        """从本 run 已记录的实际读数补齐依据；没有可核来源就如实留空。

        重建只认这些读数自带的来源引用；标签不参与生成。``at_sec`` 给定时只用
        已处理到的帧，避免拿后续读数回头改写更早时刻的竞争身份判断。
        """
        if isinstance(run.identity_basis, dict):
            return run.identity_basis
        number = run.demo_round_no
        if number is None:
            return None
        readings = (run.direct_round_frames or {}).get(int(number)) or {}
        cluster = (run.cluster_round_frames or {}).get(int(number)) or {}
        if at_sec is not None:
            readings = {key: value for key, value in readings.items()
                        if float(key) <= float(at_sec) + 1e-5}
            cluster = {key: value for key, value in cluster.items()
                       if float(key) <= float(at_sec) + 1e-5}
        channel = "round_text"
        reading = readings[max(readings)] if readings else None
        # 老路没有可核读数时，补充来源的帧同样是"本 run 实际读到过"的材料。
        if reading is None and cluster:
            channel = "cluster_round_text"
            reading = cluster[max(cluster)]
        if reading is not None:
            refs = _usable_refs(_reading_refs(reading, channel))
            if refs:
                evidence_at = max(ref["frame_sec"] for ref in refs)
                reviewed = run.round_status == "confirmed" and not run.identity_conflict
                run.identity_basis = {
                    "basis_id": _basis_id("round_text", int(number), [ref["read_id"] for ref in refs]),
                    "kind": "round_text", "target_round": int(number), "observed_pair": None,
                    "read_refs": refs, "consensus_id": None, "source_recorded": True,
                    "source_channel": channel,
                    "evidence_at": evidence_at, "available_at": evidence_at,
                    "causal_scope": [evidence_at, None], "delivery_scope": [evidence_at, None],
                    "review": "pass" if reviewed else "pending",
                    "review_reason": "basis_rebuilt_from_recorded_frames",
                    "round_semantics": None,
                }
                return run.identity_basis
        score = self._score_identity_basis(
            run, int(number), at_sec=float(run.last_identity_sec or run.start_video_sec),
            pair=(run.score_interpretations or {}).get("observed_pair"))
        if score is not None:
            score["review"] = "pass" if run.round_status == "confirmed" else "pending"
            score["review_reason"] = "basis_rebuilt_from_recorded_frames"
            run.identity_basis = score
        return run.identity_basis

    def _active_confirmed_basis(self, run, *, at_sec=None) -> dict | None:
        """当前仍在有效范围内的已确认身份依据（经来源复核，不以标签定义）。"""
        basis = self._ensure_identity_basis(run, at_sec=at_sec)
        if not isinstance(basis, dict) or run.round_status != "confirmed":
            return None
        if basis.get("review") not in {"pass", "pending"}:
            return None
        if run.demo_round_no is None or int(basis.get("target_round") or -1) != int(run.demo_round_no):
            return None
        if basis.get("review") == "pending":
            # 原命题本身还没过复核：它不是可争夺归属的「仍有效身份」。
            return None
        return basis

    def _scope_overlap(self, first, second) -> bool:
        """两个身份作用范围是否争夺同一段视频（None 端视为延伸到当前）。"""
        start_a, end_a = (first or (0.0, None))[0], (first or (0.0, None))[1]
        start_b, end_b = (second or (0.0, None))[0], (second or (0.0, None))[1]
        low = max(float(start_a), float(start_b))
        high = min(float("inf") if end_a is None else float(end_a),
                   float("inf") if end_b is None else float(end_b))
        return low <= high + 1e-5

    def _identity_qualification(self, run, basis, *, at_sec, purpose, review_reference=None) -> dict:
        """统一资格：同一套事实、来源、时序与范围判断，按用途返回资格与原因。"""
        at_sec = float(at_sec)
        result = {"status": "unqualified", "purpose": purpose, "reason": "", "at_sec": at_sec,
                  "basis_id": (basis or {}).get("basis_id"),
                  "target_round": (basis or {}).get("target_round"),
                  "available_at": None, "conflict": None}
        if not isinstance(basis, dict) or basis.get("target_round") is None:
            result["reason"] = "no_basis"
            return result
        target = int(basis["target_round"])
        refs = _usable_refs(basis.get("read_refs"))
        legacy = not refs and basis.get("source_recorded") is False
        if not refs and not legacy:
            result["reason"] = "source_unavailable"
            return result
        pending = run.score_jump_pending
        evidence_at = float(basis.get("evidence_at") if basis.get("evidence_at") is not None else at_sec)
        if evidence_at > at_sec + 1e-5:
            result["reason"] = "evidence_not_available"
            result["evidence_at"] = evidence_at
            return result
        result["evidence_at"] = evidence_at
        if purpose == "causal_position":
            return self._position_qualification(run, basis, at_sec=at_sec, result=result)
        available = max(evidence_at, float(basis.get("available_at") or evidence_at))
        result["available_at"] = available
        old = self._active_confirmed_basis(run, at_sec=at_sec)
        conflict = None
        old_reviewed = old is not None and bool(_usable_refs(old.get("read_refs")))
        if (old_reviewed and int(old["target_round"]) != target
                and self._scope_overlap(old.get("causal_scope"), basis.get("causal_scope"))):
            # 只有经来源复核、仍在同范围有效的旧身份才构成要消歧的归属冲突。
            conflict = old
        if legacy:
            # 旧材料未记录来源：只沿原规则做普通采纳；不能消歧冲突、解除待核或充当旁证。
            if conflict is not None or (pending is not None and int(pending["round_no"]) == target):
                reason = ("source_not_recorded_legacy_input" if conflict is not None
                          else "source_not_recorded_pending_round")
                result["status"], result["reason"] = "pending", reason
                if conflict is not None:
                    result["conflict"] = {"with_round": int(conflict["target_round"]),
                                          "with_basis_id": conflict.get("basis_id"),
                                          "route": "none", "resolved": False, "reason": reason}
                return result
            if (old is not None and int(old["target_round"]) == target):
                result["status"], result["reason"] = "qualified", "same_identity_supported"
                return result
            result["status"] = "qualified"
            result["reason"] = "direct_read_legacy_source_not_recorded"
            return result
        if conflict is not None:
            resolution = self._conflict_resolution(
                run, target=target, at_sec=at_sec, scope=basis.get("causal_scope"),
                basis=basis, competing=conflict)
            result["conflict"] = {"with_basis_id": conflict.get("basis_id"),
                                  "with_round": int(conflict["target_round"]),
                                  "scope": list(basis.get("causal_scope") or [at_sec, None]),
                                  "route": resolution.get("route"), "resolved": bool(resolution.get("resolved")),
                                  "reason": resolution.get("reason")}
            if not resolution.get("resolved"):
                result["status"], result["reason"] = "pending", "identity_conflict_pending"
                return result
            result["available_at"] = max(available, float(resolution.get("available_at") or available))
            result["status"], result["reason"] = "qualified", resolution.get("route") or "conflict_resolved"
            return result
        if purpose == "final_delivery":
            # 最终交付可引用晚到支持，但同一冲突消歧条件与连续性要求不降低。
            result["status"], result["reason"] = "qualified", "final_delivery_scope"
            return result
        if basis.get("kind") == "round_text" and pending is not None and int(pending["round_no"]) == target:
            scoped = self._pending_scope_matches(pending, basis, at_sec)
            if not scoped:
                result["status"], result["reason"] = "pending", "pending_scope_mismatch"
                return result
            if self._round_semantics_depend_on_pending(basis, pending):
                result["status"], result["reason"] = "pending", "round_semantics_depend_on_pending"
                return result
            result["status"], result["reason"] = "qualified", "pending_resolved_by_round"
            return result
        if old is None:
            result["status"] = "qualified"
            result["reason"] = "direct_read_no_prior_identity" if run.demo_round_no is None else "prior_scope_ended"
            return result
        if int(old["target_round"]) == target:
            result["status"], result["reason"] = "qualified", "same_identity_supported"
            return result
        result["status"], result["reason"] = "qualified", "direct_read_other_scope"
        return result

    def _position_qualification(self, run, basis, *, at_sec, result) -> dict:
        """位置资格：身份已合格、同身份、截至当前时刻可用且已达双锚。"""
        identity = self._identity_qualification(
            run, basis, at_sec=at_sec, purpose="causal_identity")
        if identity.get("status") != "qualified":
            result.update(status="unqualified", reason="identity_not_qualified",
                          identity_reason=identity.get("reason"))
            return result
        clock = run.clock
        if clock is None or int(clock.demo_round_no) != int(basis["target_round"]):
            result.update(status="unqualified", reason="no_clock_for_identity",
                          available_at=identity.get("available_at"))
            return result
        anchors = sorted(float(item) for item in (getattr(clock, "_anchor_offsets", {}) or {}))
        if len(anchors) < 2:
            result.update(status="unqualified", reason="single_anchor_inferred",
                          available_at=identity.get("available_at"))
            return result
        clock_available = max(anchors[1], float(identity.get("available_at") or anchors[1]))
        if float(at_sec) + 1e-5 < clock_available:
            result.update(status="unqualified", reason="clock_not_available_yet",
                          available_at=clock_available)
            return result
        result.update(status="qualified", reason="identity_and_position_qualified",
                      available_at=clock_available, clock_id=clock.as_mapping(),
                      anchor_frames=anchors[:2])
        return result

    def _pending_scope_matches(self, pending, basis, at_sec) -> bool:
        """相符 Round 必须落在原命题所指范围内，而不是在别处读到同一局号。"""
        scope = (pending or {}).get("subject_scope") or [pending.get("video_sec"), None]
        start = scope[0] if scope else None
        end = scope[1] if len(scope) > 1 else None
        if start is None:
            return True
        identity_start = float((basis.get("causal_scope") or [at_sec, None])[0] or at_sec)
        if identity_start < float(start) - 1e-5:
            # 早于待核命题的读数早已可用，不构成对这条命题的新支持。
            return False
        if end is not None and identity_start > float(end) + 1e-5:
            # 越出原范围：那是之后一段的独立定位，不是支持原命题。
            return False
        return True

    def _round_semantics_depend_on_pending(self, basis, pending) -> bool:
        """Round 语义若靠同一份待核比分选出的 OT 基址，就不能反过来解除它。"""
        semantics = basis.get("round_semantics") or {}
        if not semantics.get("overtime_no"):
            return False
        return bool((pending or {}).get("basis_id")) and semantics.get("base_source_basis_id") == pending.get("basis_id")

    def _conflict_resolution(self, run, *, target, at_sec, scope, basis=None, competing=None,
                             suspicion=None, collection=None) -> dict:
        """本次归属冲突是否已按统一资格消歧（唯一事实判定入口）。"""
        target = int(target)
        if collection is None:
            collection = self._conflict_support(run, target=target, at_sec=at_sec,
                                                suspicion=suspicion, lower=(scope or [None])[0])
        decision = {"resolved": False, "route": "none", "reason": collection.get("reason") or "no_support",
                  "available_at": None, "round_frames": collection.get("round_frames"),
                  "score_candidates": collection.get("score_candidates")}
        round_frames = collection.get("round_frames") or []
        if len(round_frames) >= 2 and collection.get("round_unambiguous"):
            decision.update(resolved=True, route="repeat_round",
                            available_at=max(item["evidence_at"] for item in round_frames),
                            reason="two_distinct_actual_frames")
            return decision
        independent = self._independent_identity_support(
            run, target=target, at_sec=at_sec, basis=basis, competing=competing,
            exclude_paths=collection.get("round_paths") or set())
        if independent.get("ok"):
            decision.update(resolved=True, route="independent_identity",
                            available_at=independent.get("available_at"),
                            reason=independent.get("reason"))
            return decision
        if round_frames and not collection.get("round_unambiguous"):
            decision["reason"] = "round_source_ambiguous"
        elif len(round_frames) == 1:
            decision["reason"] = independent.get("reason") or "single_round_frame"
        return decision

    def _round_readings_of(self, obs) -> list[tuple[str, dict, dict]]:
        """一帧上所有独立的 Round 读取路径及其身份解释。

        主 HUD 与补充来源各自是一条实际读取路径：同帧两者都存在时，两条都
        参与支持收集，但按帧去重（同帧不增票）；一条路径失败不影响另一条。
        """
        result: list[tuple[str, dict, dict]] = []
        reading = obs.round_text_obs or {}
        if reading:
            result.append(("round_text", reading, self._round_identity(obs)))
        reading = obs.cluster_round_obs
        if isinstance(reading, dict):
            identity = self._cluster_round_identity(obs) or {}
            result.append(("cluster_round_text", reading, identity))
        return result

    def _conflict_support(self, run, *, target, at_sec, suspicion=None, lower=None) -> dict:
        """收集本次冲突范围内未被撤销的实际支持；只记事实，不产出放行。"""
        target = int(target)
        if suspicion is not None:
            lower = suspicion.video_sec if lower is None else min(float(lower), suspicion.video_sec)
        frames: dict[float, dict] = {}
        score_candidates: list[dict] = []
        paths: set = set()
        ambiguous = False
        observations = (suspicion.observations.values() if suspicion is not None
                        else run.observations)
        for obs in observations:
            sec = observation_time(obs)
            if sec > float(at_sec) + 1e-5:
                continue
            if lower is not None and sec < float(lower) - 1e-5:
                continue
            for channel, reading, identity in self._round_readings_of(obs):
                if reading.get("reused"):
                    # 复用读数不增票；它保留的原帧由原读数自己算。
                    continue
                if reading.get("correction"):
                    # 纠字副本不额外凑票；其异帧支持由原纠字命题承担。
                    continue
                if reading.get("parse_status") == "conflict":
                    ambiguous = True
                    continue
                if not (identity.get("status") == "resolved"
                        and identity.get("independent") is True
                        and identity.get("global_round_no") == target):
                    continue
                refs = _usable_refs(_reading_refs(reading, channel))
                if not refs:
                    # 读数在但没有可核来源：如实记为歧义，不当成一票。
                    ambiguous = True
                    continue
                # 重复 Round 路线按"不同实际帧"计数；两条读取路径在同一帧
                # 只算一帧，引用只用于留痕与去重。
                key = round(sec, 5)
                current = frames.get(key) or {"video_sec": sec, "evidence_at": sec,
                                              "read_ids": [], "channels": [],
                                              "source_recorded": False, "paths": []}
                current["read_ids"] = list(dict.fromkeys(
                    [*current["read_ids"], *[ref["read_id"] for ref in refs]]))
                current["channels"] = list(dict.fromkeys([*current["channels"], channel]))
                current["paths"] = [*current["paths"], *[_read_ref_path(ref) for ref in refs]]
                current["source_recorded"] = bool(current["source_recorded"] or "read_refs" in reading)
                frames[key] = current
                paths.update(_read_ref_path(ref) for ref in refs)
            score = obs.score_obs or {}
            if score.get("pair_status") != "accepted_for_alignment" or score.get("reused"):
                continue
            evidence = score.get("consensus_evidence") or {}
            refs = _usable_refs(evidence.get("read_refs"))
            pair = tuple(evidence.get("pair") or ())
            if len(pair) != 2 or not refs:
                continue
            matches = self.tables.match_pair(int(pair[0]), int(pair[1]), settled=False).get("exact") or []
            if set(int(item) for item in matches) != {target}:
                continue
            phase, phase_evidence = self._score_phase_verdict(run, before_sec=sec)
            if phase != "in_round":
                continue
            score_candidates.append({
                "video_sec": sec, "consensus_id": evidence.get("consensus_id"),
                "pair": list(pair), "evidence_at": float(evidence.get("evidence_at") or sec),
                "read_ids": [ref["read_id"] for ref in refs],
                "paths": [_read_ref_path(ref) for ref in refs],
                "phase_evidence": phase_evidence,
            })
        ordered = [frames[key] for key in sorted(frames)]
        return {"round_frames": ordered, "score_candidates": score_candidates,
                "round_paths": paths,
                "round_unambiguous": bool(ordered) and not ambiguous}

    def _independent_identity_support(self, run, *, target, at_sec, basis=None, competing=None,
                                      exclude_paths=()) -> dict:
        """另一条有效读取路径的实际读数，能否独立排除当前冲突解释。

        这里只采信完整双侧共识，且必须换到另一条实际读取路径；同一裁剪上的
        进展读数、复用票、由同份比分派生的基址都不参与。
        """
        target = int(target)
        pending = run.score_jump_pending
        requires_support = self._score_jump_requires_support(target)
        for state in reversed(run.score_states):
            if int(target) not in (state.get("targets") or []):
                continue
            if float(state["video_sec"]) > float(at_sec) + 1e-5:
                continue
            evidence = state.get("consensus_evidence") or {}
            refs = _usable_refs(evidence.get("read_refs"))
            pair = tuple(evidence.get("pair") or ())
            if len(pair) != 2 or not evidence.get("consensus_id") or not refs:
                return {"ok": False, "reason": "score_source_unavailable"}
            paths = {_read_ref_path(ref) for ref in refs}
            if exclude_paths and paths and paths.issubset(set(exclude_paths)):
                return {"ok": False, "reason": "same_read_path_not_independent"}
            if not self._scoring_paths_distinct(evidence, competing):
                # 与争夺同一范围的那份依据走同一条比分裁剪路径时，不取得旁证资格。
                return {"ok": False, "reason": "score_path_independence_unverified"}
            matches = self.tables.match_pair(int(pair[0]), int(pair[1]), settled=False).get("exact") or []
            if set(int(item) for item in matches) != {target}:
                return {"ok": False, "reason": "score_pair_not_unique"}
            if state.get("phase") != "in_round":
                return {"ok": False, "reason": "score_phase_not_in_round"}
            if requires_support and not self._score_jump_supported(run, target):
                return {"ok": False, "reason": "score_jump_not_supported"}
            if pending is not None and int(pending["round_no"]) == target:
                scoped = self._pending_scope_matches(
                    pending, {"causal_scope": [float(state["video_sec"]), None]}, at_sec)
                if not scoped:
                    return {"ok": False, "reason": "pending_scope_mismatch"}
            return {"ok": True, "reason": "independent_score_consensus",
                    "available_at": float(evidence.get("evidence_at") or state["video_sec"]),
                    "consensus_id": evidence.get("consensus_id")}
        return {"ok": False, "reason": "no_independent_identity_evidence"}

    def _scoring_paths_distinct(self, evidence, competing) -> bool:
        """本条比分证据是否来自与竞争依据不同的读取路径。

        竞争依据本身就是比分时，必须换到另一条实际读取路径（同一条比分裁剪上
        的进展不自行取得旁证）；竞争依据是 Round 直读时，两条通道本就不同，
        这里只要求本方证据自带可核引用。
        """
        mine = {_read_ref_path(ref) for ref in _usable_refs((evidence or {}).get("read_refs"))}
        if not mine:
            return False
        if not isinstance(competing, dict) or competing.get("kind") != "score_pair":
            return True
        other = {_read_ref_path(ref) for ref in _usable_refs(competing.get("read_refs"))}
        if not other:
            return False
        return mine != other

    def _confirmation_allowed(self, run, number, evidence, *, sec=None, pair=None, basis=None) -> bool:
        """现有确认入口：按统一资格决定这一用途能否放行，并登记待核。

        所有来源路径（Round、比分、继承、后证）都从这里取结论；不再按来源名
        或 ``confirmed`` 标签提前返回，也不再各写一套互相矛盾的放行规则。
        """
        if number is None:
            return True
        at_sec = float(sec) if sec is not None else float(run.last_identity_sec or run.start_video_sec)
        if evidence not in {"score", "score_pair"}:
            if not (isinstance(basis, dict) and basis.get("kind") == "round_text"
                    and int(basis.get("target_round") or -1) == int(number)):
                basis = run.identity_basis
            if not (isinstance(basis, dict) and basis.get("kind") == "round_text"
                    and int(basis.get("target_round") or -1) == int(number)):
                basis = self._latest_round_basis(run, int(number), at_sec=at_sec)
            if basis is None:
                # 无来源依据的标签不能放行与待核目标同号的命题。
                return not (run.score_jump_pending
                            and int(run.score_jump_pending["round_no"]) == int(number))
            qual = self._identity_qualification(run, basis, at_sec=at_sec, purpose="causal_identity")
            run.last_qualification = qual
            self._note_qualification(run, qual, evidence=evidence)
            return qual.get("status") == "qualified"
        if not isinstance(basis, dict) or basis.get("kind") not in {"score", "score_pair"}:
            basis = self._score_identity_basis(run, number, at_sec=at_sec, pair=pair)
        pending = run.score_jump_pending
        if basis is None:
            if (pending is not None and int(pending["round_no"]) == int(number)
                    and (pair is None or tuple(pair) == tuple(pending["observed_pair"]))):
                return self._score_jump_supported(run, number, at_sec=at_sec)
            return False
        if (pending is not None and int(pending["round_no"]) == int(number)
                and (pair is None or tuple(pair) == tuple(pending["observed_pair"]))):
            if self._score_jump_supported(run, number, at_sec=at_sec):
                return True
            self._note_qualification(run, {
                "status": "pending", "purpose": "causal_identity",
                "reason": "score_jump_pending_support_missing", "at_sec": at_sec,
                "basis_id": basis["basis_id"], "target_round": int(number), "conflict": None,
            }, evidence=evidence)
            return False
        if not self._score_jump_requires_support(number):
            qual = self._identity_qualification(run, basis, at_sec=at_sec, purpose="causal_identity")
            run.last_qualification = qual
            self._note_qualification(run, qual, evidence=evidence)
            return qual.get("status") == "qualified"
        if pair is None:
            pair = (run.score_interpretations or {}).get("observed_pair")
        if pair is None or sec is None:
            return False
        state = next((item for item in reversed(run.score_states)
                      if item["pair"] == [int(pair[0]), int(pair[1])]
                      and int(number) in item["targets"] and item["video_sec"] <= float(sec)), None)
        first_sec = state["video_sec"] if state is not None else float(sec)
        run.score_jump_pending = {
            "round_no": int(number), "video_sec": first_sec,
            "observed_pair": [int(pair[0]), int(pair[1])],
            "basis_id": basis["basis_id"], "origin_basis_id": basis["basis_id"],
            "evidence_at": basis["evidence_at"], "available_at": basis["available_at"],
            "subject_scope": [first_sec, None],
        }
        if self._score_jump_supported(run, number, at_sec=at_sec):
            return True
        self._notes.append({"video_sec": float(sec), "transition": "score_jump_pending",
                            "progress_round": self.progress.round_no,
                            "pending": deepcopy(run.score_jump_pending)})
        self.observer.request_round_text_read(float(sec) + self.config.interval_sec)
        self.observer.request_score_read(float(sec) + self.config.interval_sec)
        return False

    def _latest_round_basis(self, run, number, *, at_sec) -> dict | None:
        """本 run 已建立的 Round 依据里，指向该目标且此刻已可用的最新一份。"""
        candidates = [basis for basis in (run.identity_bases or [])
                      if basis.get("kind") == "round_text"
                      and int(basis.get("target_round") or -1) == int(number)
                      and float(basis.get("evidence_at") or 0.0) <= float(at_sec) + 1e-5]
        return max(candidates, key=lambda item: item.get("evidence_at") or 0.0) if candidates else None

    def _note_once(self, run, key, payload) -> None:
        """同一条目在同一 run 内只留一次，避免每秒重算把留痕刷成噪声。"""
        seen = (run.noted_reviews if isinstance(run.noted_reviews, dict) else {})
        if seen.get(key):
            return
        seen[key] = True
        run.noted_reviews = seen
        self._notes.append(payload)

    def _note_qualification(self, run, qual, *, evidence) -> None:
        """资格结果留痕：谁依据什么在何时获得（或没获得）资格。"""
        key = ("identity", qual.get("basis_id"), qual.get("purpose"), qual.get("status"),
               qual.get("reason"))
        if (run.noted_reviews or {}).get(key):
            return
        self._note_once(run, key, {
            "video_sec": float(qual.get("at_sec") or run.start_video_sec),
            "transition": "identity_review",
            "basis_id": qual.get("basis_id"), "kind": evidence,
            "target_round_no": qual.get("target_round"), "purpose": qual.get("purpose"),
            "status": qual.get("status"), "reason": qual.get("reason"),
            "evidence_at": qual.get("evidence_at"), "available_at": qual.get("available_at"),
            "conflict": deepcopy(qual.get("conflict")),
            "progress_round": self.progress.round_no,
        })

    def _round_evidence_rank(self, run, number) -> int:
        """⑥ 第二刀：候选局的局号证据强度（高→低），与 timer 走时无关。

        round_text（画面直读局号）> score_pair（双侧比分精确命中，镜像读数降一级）
        > 进度邻局 > seed／表内猜测。只用来给 ``_candidate_rounds`` 排序、给
        ``_try_lock`` 做证据分档；timer 零残差只证明走时一致，不入此表。
        """
        number = int(number)
        if run.strong_round is not None and number == int(run.strong_round):
            return 4 if run.round_evidence == "round_text" else 3
        tables = run.score_interpretations or {}
        if number in (tables.get("pair_exact") or []):
            return 3
        if number in (tables.get("pair_reversed") or []):
            return 2
        if self.progress.round_no is not None and number == int(self.progress.round_no):
            return 1
        return 0

    def _has_phase_conflict(self, number, cluster) -> bool:
        """候选局 DEM 阶段能否解释聚簇读数：活动期 timer 与冻结倒计时互斥。

        正常回合显示（> freeze_countdown_max_sec）落在候选局的局前/结算后，
        或冻结倒计时（或下包后）读数被当成活动期解析——两种都是阶段不符，
        该候选的 timer 证据不能独立支撑局号。
        """
        meta = self._round_meta(number)
        if not meta:
            return True
        threshold = self.config.freeze_countdown_max_sec
        for item in cluster:
            phase = classify_tick_phase(meta, item.implied_tick)
            if item.timer_sec > threshold and phase not in {"in_round", "postplant"}:
                return True
            if item.timer_sec <= threshold and phase not in {"pre_round", "post_round"}:
                return True
        return False

    def _score_phase_verdict(self, run, *, before_sec=None) -> tuple[str, dict]:
        """⑥ 第三刀片 2：给比分查表定"局内"还是"结算后"的小范围阶段解释。

        只认最明确的一类证据：正常回合 timer（> freeze_countdown_max_sec）在
        本 run 的近期读数里连续递减（每秒掉 1，残差在容差内）——这说明读数
        取自局内活动期，比分应查局前表（settled=False）。冻结倒计时、下包后、
        结算面板与低值（< 阈值）读数一律分不出阶段，返回 unknown，调用方继续
        保留局前／局后两表。

        独立证据边界：只看读数本身的数值与前后差值，绝不读当前候选钟算出的
        ``phase_display``（那是错误身份在自证），也不回写共享观测。
        """
        samples: list[tuple[float, float]] = []
        observations = run.observations if before_sec is None else [
            item for item in run.observations if observation_time(item) <= before_sec + 1e-5]
        for item in observations[-6:]:
            if not _timer_usable(item):
                continue
            c4 = item.c4_obs or {}
            if c4.get("planted") is True or c4.get("phase") == "postplant":
                # 下包后 timer 不再按固定速率掉，阶段既有局内也有末段两种，保留两表。
                return "unknown", {"status": "postplant_ambiguous"}
            value = float(item.timer_obs["timer_sec"])
            if value <= self.config.freeze_countdown_max_sec:
                # 低值只可能是冻结倒计时或残局末段，分不出阶段，不据此定表。
                return "unknown", {"status": "low_value_ambiguous", "timer_sec": value}
            samples.append((observation_time(item), value))
        running = 0
        for (previous_sec, previous), (sec, value) in zip(samples, samples[1:]):
            elapsed = sec - previous_sec
            if elapsed <= 1e-5:
                continue
            if abs(previous - value - elapsed) > self.config.residual_tolerance_sec:
                running = 0
                continue
            if value >= previous:
                # ⑥ 第五刀片 3：递减必须真的下降。相隔 1 秒的相同高位读数（如
                # 113→113）在容差内也满足"每秒掉 1"，但那是平坦读数、不是活动
                # 期走时；上跳更不是。两者都不能定为 in_round，保持 unknown 让
                # 调用方继续保留局前／局后两表。真正的递减（113→112、111→109）
                # 仍按容差判定。
                running = 0
                continue
            running += 1
        if running >= 1:
            return "in_round", {"status": "timer_running", "samples": len(samples)}
        return "unknown", {"status": "timer_not_running", "samples": len(samples)}

    def _candidate_rounds(self, run):
        # D10：strong_round 不再独占、八个只是首轮批量；明确 Round／比分解释
        # 与进度邻局永远在列。扩展到全部实际 DEM 局是惰性的——首轮批量试锁
        # 失败且处于 First to 加时/身份冲突时才一次性闩存扩展（_try_lock），
        # 避免每秒在 42 份候选材料上重算拖垮 P2 预算。
        ordered: list[int] = []
        if run.strong_round is not None:
            ordered.append(run.strong_round)
        if run.demo_round_no is not None:
            ordered.append(run.demo_round_no)
        if self.progress.round_no is not None:
            # ⑥ 第四刀：进度邻局要先过"该局是否已走完"这一关，进度指向的局在
            # 本段开场前就按固定速率越过 DEM 回合结束时，它不再是候选（否则已
            # 走完的 r32 会被一路延续成 mainline）。
            ordered.extend((self.progress.round_no, self.progress.round_no + 1))
        ordered.extend(self.seed.candidates)
        ordered = list(dict.fromkeys(
            number for number in ordered
            if number is not None and int(number) in self._demo_round_set))
        # ⑥ 比分候选保底：双侧比分精确命中（pair_exact）或被识破的镜像读数
        # （pair_reversed）指向的局是真实证据，不得被 seed 截断挤出候选——
        # 先并入、再按原上限截断，截断优先级仍按上述顺序。
        for key in ("pair_exact", "pair_reversed"):
            for number in (run.score_interpretations or {}).get(key) or []:
                try:
                    number = int(number)
                except (TypeError, ValueError):
                    continue
                if number in self._demo_round_set and number not in ordered:
                    ordered.append(number)
        if run.candidates_extended:
            # ⑥ 第四刀：已确认边界走完的局不再回填——扩展候选不允许把已过时的
            # 进度邻局重新塞回队尾（重选仍只在证据指得出局号的候选里进行）。
            ordered.extend(int(number) for number in self.tables.rounds_ordered
                           if int(number) not in ordered)
        # ⑥ 第二刀：证据先行排序。候选先按局号证据分档（round_text > 双侧比分
        # 精确 > 进度邻局 > seed），同档保留原先后；timer 走时一致不进排序——
        # 走时只证明"这段钟能对上"，不能单独定局号。稳定排序，等价候选不因
        # 遍历顺序被当成已证实。
        ordered = sorted(ordered, key=lambda number: -self._round_evidence_rank(run, number))
        if run.candidates_extended:
            return ordered
        return ordered[:self.config.max_candidate_rounds]

    def _first_to_identity_resolved(self, run, sec):
        """本 run 已有实际身份依据时，First to 只改变显示模式。"""
        number = run.demo_round_no
        if (number is None or run.round_status != "confirmed" or run.identity_conflict
                or run.suspicion is not None or run.score_jump_pending is not None):
            return False
        if run.round_evidence == "round_text":
            for obs in run.observations:
                reading = obs.round_text_obs or {}
                if (run.start_video_sec - 1e-5 <= observation_time(obs) <= sec
                        and not reading.get("reused") and not reading.get("correction")):
                    identity = self._round_identity(obs)
                    if (identity.get("status") == "resolved" and identity.get("independent") is True
                            and identity.get("source") in {"round_text", "round_ot_rule"}
                            and identity.get("global_round_no") == int(number)
                            and (run.first_to_sec is None or identity.get("video_sec", -1) >= run.first_to_sec - 1e-5)):
                        return True
            return False
        if run.round_evidence not in {"score", "score_pair"}:
            return False
        # 只采纳本 run 的双侧比分共识；重用的共识仍须对应实际帧及唯一局前命中。
        candidates = [obs for obs in run.observations
                      if run.start_video_sec - 1e-5 <= observation_time(obs) <= sec
                      and (obs.score_obs or {}).get("pair_status") == "accepted_for_alignment"
                      and not (obs.score_obs or {}).get("reused")]
        if not candidates:
            return False
        obs = max(candidates, key=observation_time)
        score = obs.score_obs or {}
        left, right = (score.get("left") or {}).get("value"), (score.get("right") or {}).get("value")
        if left is None or right is None:
            return False
        targets = self.tables.match_pair(int(left), int(right), settled=False).get("exact") or []
        if set(targets) != {int(number)}:
            return False
        # 不从最终确认标签反推资格：阶段、采纳时刻及进度跳局门仍须在本 run 内成立。
        score_sec = observation_time(obs)
        phase, _ = self._score_phase_verdict(run, before_sec=score_sec)
        return phase == "in_round" and not self._score_jump_requires_support(number)

    def _handle_round_text(self, obs, run):
        reading = obs.round_text_obs or {}
        sec = observation_time(obs)
        confidence = float(reading.get("confidence", 0.0))
        minimum = float(reading.get("min_confidence", 0.35))
        if confidence < minimum:
            return
        identity = self._round_identity(obs)
        if reading.get("first_to") is not None and identity.get("status") != "resolved":
            self.context.round_display_mode = "first_to"
            if run.first_to_sec is None:
                run.first_to_sec = sec
            if not run.first_to_pending:
                run.round_text_notes.append({"video_sec": sec, "status": "overtime_first_to",
                                             "first_to": int(reading["first_to"])})
            if not self._first_to_identity_resolved(run, sec):
                run.first_to_pending = True
                self.observer.request_score_read(sec)

        number = identity.get("global_round_no") if identity.get("status") == "resolved" else None
        corrected = False
        if identity.get("reason") in _ROUND_DENOMINATOR_REASONS:
            # 语义未决：不确认、不享有 Round 直读优先、不压比分；原文、N、M 留痕，补读一次。
            run.round_identity_history.append(deepcopy(identity))
            run.round_text_notes.append({"video_sec": sec, "status": "round_denominator_unresolved",
                                         "round_no": identity.get("raw_round_no"),
                                         "round_denominator": identity.get("round_denominator"),
                                         "raw_text": reading.get("raw_text"), "reason": identity.get("reason"),
                                         "round_identity": deepcopy(identity)})
            key = ("round_denominator_reread", identity.get("reason"))
            if not (run.noted_reviews or {}).get(key):
                run.noted_reviews = {**(run.noted_reviews or {}), key: True}
                self.observer.request_round_text_read(sec + self.config.interval_sec)
            return
        if (number is None and identity.get("reason") != "outside_demo_rounds"
                and reading.get("round_semantic", "global") == "global"
                and not reading.get("round_ot") and len(reading.get("candidate_round_nos", [])) == 1
                and reading.get("correction")):
            denominator = self._round_denominator_verdict(reading.get("round_denominator"))
            if denominator.get("unresolved"):
                # 纠字候选与普通读数走同一条分母判断：M 对不上常规总局数时，
                # 候选 N 同样落语义未决，不采用为局号；原文、N、M 留痕，补读一次。
                run.round_identity_history.append(deepcopy(identity))
                run.round_text_notes.append({"video_sec": sec, "status": "round_denominator_unresolved",
                                             "round_no": int(reading["candidate_round_nos"][0]),
                                             "round_denominator": reading.get("round_denominator"),
                                             "raw_text": reading.get("raw_text"), "reason": denominator["reason"],
                                             "candidate_round_nos": list(reading["candidate_round_nos"]),
                                             "round_identity": deepcopy(identity)})
                key = ("round_denominator_reread", denominator["reason"])
                if not (run.noted_reviews or {}).get(key):
                    run.noted_reviews = {**(run.noted_reviews or {}), key: True}
                    self.observer.request_round_text_read(sec + self.config.interval_sec)
                return
            corrected = True
            number = int(reading["candidate_round_nos"][0])
            frames = run.correction_frames.setdefault(number, set())
            frames.add(round(sec, 5))
            direct_frames = run.round_identity_frames.get(number, {})
            prior_frames = [frame_sec for frame_sec in direct_frames if abs(frame_sec - sec) > 1e-5]
            correction_frames = [frame_sec for frame_sec in frames if abs(frame_sec - sec) > 1e-5]
            independent_times = sorted(set(prior_frames) | set(correction_frames))
            if not independent_times:
                run.round_identity_history.append(deepcopy(identity))
                run.round_text_notes.append({"video_sec": sec, "round_no": number, "status": "correction_pending",
                                             "round_identity": deepcopy(identity),
                                             "candidate_round_nos": list(reading["candidate_round_nos"]),
                                             "raw_text": reading.get("raw_text")})
                return
            if number in self._demo_round_set:
                identity = {"status": "resolved", "global_round_no": number, "raw_round_no": None,
                            "source": "round_text_correction", "independent": True, "video_sec": sec,
                            "correction": reading.get("correction"),
                            "independent_frame_times": independent_times}
            else:
                identity = {"status": "unresolved", "global_round_no": None, "raw_round_no": number,
                            "source": "round_text_correction", "independent": False, "video_sec": sec,
                            "reason": "outside_demo_rounds", "independent_frame_times": independent_times}
                number = None
        if (number is not None or reading.get("round_ot") or reading.get("candidate_round_nos")
                or reading.get("round_semantic") == "unresolved" or identity.get("reason") == "outside_demo_rounds"):
            run.round_identity_history.append(deepcopy(identity))
        if number is None:
            if identity.get("reason") == "outside_demo_rounds":
                run.identity_conflict = True
                run.round_text_notes.append({"video_sec": sec, "round_no": identity.get("raw_round_no"),
                                             "status": "outside_demo_rounds", "raw_text": reading.get("raw_text"),
                                             "round_identity": deepcopy(identity)})
                if self.context.round_display_mode != "first_to":
                    self.observer.request_round_text_read(sec + self.config.interval_sec)
            elif reading.get("round_ot") or reading.get("candidate_round_nos") or reading.get("round_semantic") == "unresolved":
                status = "conflict" if reading.get("candidate_round_nos") else "round_identity_unresolved"
                run.round_text_notes.append({"video_sec": sec, "status": status,
                                             "raw_text": reading.get("raw_text"), "reason": identity.get("reason"),
                                             "candidates": list(reading.get("candidate_round_nos") or []),
                                             "round_identity": deepcopy(identity)})
                if reading.get("candidate_round_nos"):
                    run.identity_conflict = True
            return
        number = int(number)
        note = {"video_sec": sec, "round_no": number, "status": "confirmed", "corrected": corrected,
                "raw_text": reading.get("raw_text"), "round_identity": deepcopy(identity)}
        run.round_text_notes.append(note)
        run.direct_round_frames.setdefault(number, {})[round(sec, 5)] = reading
        if identity.get("independent") is True:
            run.round_identity_frames.setdefault(number, {})[round(sec, 5)] = deepcopy(identity)
        if corrected and obs.round_text_obs is not None:
            obs.round_text_obs["identity_resolution"] = deepcopy(identity)
        self._accept_identity(obs, run, number, "round_text", note)
        if identity.get("independent") is True and self._first_to_identity_resolved(self._run, sec):
            self._run.first_to_pending = False

    def _record_identity_basis(self, run, basis, *, review, reason, at_sec) -> dict:
        """登记本轮依据：basis 保留来源、时刻与范围，标签只是它的摘要。"""
        if not isinstance(basis, dict):
            return {}
        record = deepcopy(basis)
        record["review"] = review
        record["review_reason"] = reason
        record["review_at"] = float(at_sec)
        record["review_generation"] = int(run.review_generation)
        record["input_revision"] = int(run.input_revision)
        if review == "pass" and record.get("target_round") is not None:
            run.identity_first_qualified.setdefault(int(record["target_round"]), float(at_sec))
        if review == "pass":
            # 资格成立时刻不早于所需证据与本次复核；作用范围从依据自身起点算起。
            record["available_at"] = max(float(record.get("available_at") or at_sec), float(at_sec))
            scope_start = float((record.get("causal_scope") or [at_sec, None])[0] or at_sec)
            previous = run.identity_basis
            if isinstance(previous, dict) and previous.get("basis_id") == record["basis_id"]:
                scope_start = min(scope_start, float(previous.get("causal_scope", [scope_start])[0]))
            record["causal_scope"] = [scope_start, None]
            record["delivery_scope"] = [scope_start, None]
        if not any(item.get("basis_id") == record["basis_id"] for item in run.identity_bases):
            run.identity_bases.append(deepcopy(record))
        # 只有当前身份的同一目标才接管 identity_basis；未过复核的另一目标只留历史，
        # 否则一条未决冲突读数会把仍在有效范围内的旧身份从竞争里挤掉。
        previous = run.identity_basis
        same_target = run.demo_round_no is not None and int(record["target_round"]) == int(run.demo_round_no)
        if review == "pass" or same_target or previous is None:
            run.identity_basis = record
        return record

    def _identity_basis_for(self, run, obs, number, evidence, note) -> dict | None:
        """按来源种类取本轮实际依据；两条来源不互相洗白。"""
        if evidence in _ROUND_DIRECT_EVIDENCE:
            identity = (note or {}).get("round_identity") or self._round_identity(obs)
            reading = (obs.cluster_round_obs if evidence == "cluster_round_text"
                       else obs.round_text_obs)
            return self._round_identity_basis(run, obs, identity, reading=reading,
                                             channel=("cluster_round_text"
                                                      if evidence == "cluster_round_text" else "round_text"))
        return self._score_identity_basis(
            run, number, at_sec=observation_time(obs), pair=(note or {}).get("observed_pair"))

    def _accept_identity(self, obs, run, number, evidence, note):
        sec = observation_time(obs)
        run.identity_conflict = False
        basis = self._identity_basis_for(run, obs, number, evidence, note)
        if evidence in _ROUND_DIRECT_EVIDENCE:
            if evidence == "round_text":
                self.context.round_display_mode = "round_text"
            if run.score_jump_pending is not None and run.score_jump_pending["round_no"] != number:
                # 不同目标的 Round 是新范围的独立定位：原命题留在原范围，只归档不判成立。
                pending = deepcopy(run.score_jump_pending)
                self._notes.append({"video_sec": sec, "transition": "pending_score_archived_by_round_text",
                                    "pending": pending, "round_no": int(number),
                                    "note": "本次 Round 指向别处，原待核命题归档回它自己的范围，不据此判成立"})
                run.score_jump_conflicts.append({**pending, "round_text_sec": sec, "round_text_no": int(number)})
                run.score_jump_pending = None
            # 相符的单份回合解除对应待核；不得顺手清掉与它无关的旧命题。
            for state in run.score_states:
                if state["video_sec"] <= sec:
                    state["round_text"] = True
        if not self._confirmation_allowed(run, number, evidence, sec=sec,
                                          pair=note.get("observed_pair"), basis=basis):
            note["status"] = "score_jump_pending"
            qualification = run.last_qualification or {}
            self._record_identity_basis(run, basis, review="pending",
                                        reason=qualification.get("reason") or "not_qualified",
                                        at_sec=sec)
            if run.round_status == "confirmed" and run.demo_round_no != number:
                self._raise_suspicion(run, "round_change", obs,
                                      {"target_round": number, "round_evidence": evidence,
                                       "basis_id": (basis or {}).get("basis_id")})
                return
            if run.round_status != "confirmed":
                changed = run.demo_round_no is not None and run.demo_round_no != number
                run.demo_round_no = run.strong_round = int(number)
                run.round_status = "inferred"
                run.round_evidence = ("round_text" if evidence in _ROUND_DIRECT_EVIDENCE else evidence)
                run.round_evidence_channel = evidence
                self.context.inferred_positions.pop(int(number), None)
                run.last_identity_sec = sec
                if changed:
                    run.clock, run.builders = None, {}
                if run.clock is None:
                    self._seed_clock(run)
            return
        if (evidence in {"score", "score_pair"} and run.score_jump_pending is not None
                and run.score_jump_pending["round_no"] == number):
            run.score_jump_pending = None
        if run.demo_round_no is None or run.round_status != "confirmed":
            changed = run.demo_round_no is not None and run.demo_round_no != number
            run.demo_round_no = run.strong_round = number
            run.round_status, run.last_identity_sec = "confirmed", sec
            run.round_evidence = ("round_text" if evidence in _ROUND_DIRECT_EVIDENCE else evidence)
            run.round_evidence_channel = evidence
            self._record_identity_basis(run, basis, review="pass", reason="identity_confirmed", at_sec=sec)
            if changed:
                run.clock, run.builders = None, {}
                note["status"] = "corrected_inferred_identity"
            if run.clock is None:
                self._seed_clock(run)
            return
        if number == run.demo_round_no:
            run.last_identity_sec = sec
            if evidence in _ROUND_DIRECT_EVIDENCE or run.round_evidence != "round_text":
                # 摘要按"直读 Round"归类（既有优先序/建钟/继承都按这条判），
                # 实际读取路径另记一栏，二者不混。
                run.round_evidence = ("round_text" if evidence in _ROUND_DIRECT_EVIDENCE
                                      else evidence)
                run.round_evidence_channel = evidence
            self._record_identity_basis(run, basis, review="pass", reason="same_identity_supported", at_sec=sec)
            if run.suspicion is not None and run.suspicion.kind == "round_change":
                self._notes.append({"video_sec": sec, "transition": "identity_conflict_revoked"})
                run.suspicion = None
            return
        note["status"] = "conflict_pending"
        self._record_identity_basis(run, basis, review="pending",
                                    reason="identity_conflict_pending", at_sec=sec)
        self._raise_suspicion(run, "round_change", obs, {"target_round": number, "round_evidence": evidence,
                                                         "basis_id": (basis or {}).get("basis_id")})

    def _round_text_predates_first_to(self, run) -> bool:
        """⑥ 第五刀片 4：当前 Round 直读身份是否来自 First to 之前的旧阶段。

        只比对时刻：Round 直读确认的时刻早于 First to 首次出现，那段身份就是历史
        阶段的读数，不能永久否决后续阶段的比分解释。同阶段内的直读仍最高优先。
        """
        entered = getattr(run, "first_to_sec", None)
        if entered is None:
            entered = self.context.round_display_mode == "first_to" and run.start_video_sec
        if entered is None:
            return False
        times = [float(identity["video_sec"]) for identity in run.round_identity_history
                 if identity.get("status") == "resolved" and identity.get("independent") is True
                 and identity.get("global_round_no") == run.demo_round_no
                 and identity.get("video_sec") is not None]
        return bool(times) and max(times) < float(entered) - 1e-5

    def _round_text_has_priority(self, run) -> bool:
        """仅本 run 已成立且实际采纳的全局 Round 身份可压比分。"""
        return (run.round_evidence == "round_text" and run.round_status == "confirmed"
                and run.demo_round_no is not None
                and any(identity.get("status") == "resolved" and identity.get("independent") is True
                        and identity.get("global_round_no") == int(run.demo_round_no)
                        and identity.get("video_sec", -1.0) >= run.start_video_sec - 1e-5
                        for identity in run.round_identity_history))

    def _rescore_after_first_to(self, obs, run, targets, stale_text, phase, phase_evidence):
        """⑥ 第五刀片 4：First to 新阶段里用比分重启定位（保留独立帧佐证要求）。

        ``targets`` 是双侧比分精确命中集合；只有唯一指向、与当前身份不同、且该
        指向有 ≥2 个不同时刻的独立帧读数时才改写。改写走 ``_accept_identity``：
        confirmed 身份得到 ``round_change`` 疑点（需要后续一致观测才落地），
        inferred 身份直接修正。零命中／多指向／单帧一律不动，只留冲突记录。
        """
        if not stale_text or not targets:
            return
        unique = {int(number) for number in targets}
        if len(unique) != 1:
            return
        target = unique.pop()
        if run.demo_round_no is not None and target == int(run.demo_round_no):
            return
        frames = (run.score_target_frames or {}).get(target) or set()
        if len(frames) < 2:
            self._notes.append({
                "video_sec": observation_time(obs), "transition": "first_to_rescore_deferred",
                "target_round": target, "frames": len(frames), "phase": phase,
                "note": "First to 新阶段比分指向另一局，但独立帧不足两帧，等补读不改写身份",
            })
            return
        sec = observation_time(obs)
        self._notes.append({
            "video_sec": sec, "transition": "first_to_rescore",
            "previous_round": int(run.demo_round_no) if run.demo_round_no is not None else None,
            "target_round": target, "frames": len(frames),
            "phase": phase, "phase_evidence": phase_evidence,
            "note": "First to 新阶段的比分解释越过历史 Round 直读，按既有换局路径重定位",
        })
        self._accept_identity(obs, run, target, "score_pair",
                              {"video_sec": sec, "round_no": target, "observed_pair": None,
                               "phase": phase, "phase_evidence": phase_evidence,
                               "status": "first_to_rescore"})

    def _handle_score(self, obs, run):
        score = obs.score_obs or {}
        left, right = (score.get("left") or {}).get("value"), (score.get("right") or {}).get("value")
        if left is None or right is None:
            return
        # T2：双侧比分对定身份——``12:16`` 与 ``14:14`` 总和同、含义不同，
        # 必须比较两侧数字。阶段未知时局前/局后两表都参与精确匹配；总和
        # 只作粗候选诊断，不再单独确认身份（推翻"总和唯一 → confirmed"）。
        # ⑥ 第三刀片 2：观测阶段决定查局前还是局后表。只有"高位正常 timer 连续
        # 递减"这类最明确的读数才给出 in_round；冻结／下包／结算／低值读数保留
        # 两表（phase="" 走 phase_pair_candidates 的双表分支）。阶段判断只读读数
        # 本身，不读当前候选钟算出的 phase_display，避免错误身份自证。
        phase, phase_evidence = self._score_phase_verdict(run)
        phase = "in_round" if phase == "in_round" else ""
        # ⑥ 第六刀片 1：局前／局后两表分别匹配，保留来源。阶段未知时，只有能解释
        # "当前正在进行的局"的局前命中可作活动身份证据；仅局后表的命中只是"某局
        # 已经结束"的解释，不能确认当前活动身份、不能解除 First to 待定，也不能
        # 给候选 rank 3（否则一条已结束局的比分就能把整段认领成该局活动期）。
        before = self.tables.match_pair(int(left), int(right), settled=False)
        after = self.tables.match_pair(int(left), int(right), settled=True)
        before_exact = [int(number) for number in before.get("exact") or []]
        after_exact = [int(number) for number in after.get("exact") or []]
        if phase == "in_round":
            # 局内活动期的确定性读数只查局前表。
            active_exact, settled_exact = list(before_exact), []
        else:
            # 阶段未知：局前命中才讲得通"该局正在进行"；命中局后表的那些局在视频里
            # 已经结束，只能当已结束局的解释留档（见 _revise_settled_score_identity）。
            active_exact = list(before_exact)
            settled_exact = [number for number in after_exact if number not in before_exact]
        active_reversed = [int(number) for number in before.get("orientation_reversed") or []]
        # 阶段明确与阶段未知都走同一入口、同一套键名（pair_exact / pair_reversed /
        # observed_pair）。这里再用分开的两表结果覆盖 pair_exact / pair_reversed，
        # 只把可作活动身份证据的局前命中留给候选排序与采纳，局后命中单独留档。
        tables = self.tables.phase_pair_candidates(int(left), int(right), phase)
        tables = {
            **tables,
            "pair_exact": sorted(set(active_exact)),
            "pair_reversed": sorted(set(active_reversed)),
            "pair_exact_before": sorted(set(before_exact)),
            "pair_exact_after": sorted(set(after_exact)),
            "pair_settled": sorted(set(settled_exact)),
        }
        run.score_interpretations = {
            **tables, "phase": phase or "unknown", "phase_evidence": phase_evidence}
        targets = tables.get("pair_exact") or []
        sec = observation_time(obs)
        run.score_pair_reads[round(sec, 5)] = (int(left), int(right))
        consensus_evidence = deepcopy(score.get("consensus_evidence"))
        state = {"video_sec": sec, "pair": [int(left), int(right)],
                 "phase": phase or "unknown", "phase_evidence": deepcopy(phase_evidence),
                 "targets": list(targets), "consensus_evidence": consensus_evidence,
                 "round_text": self._round_text_has_priority(run)}
        if not run.score_states or run.score_states[-1]["pair"] != state["pair"]:
            run.score_states.append(state)
        else:
            # 同一比分状态只保留首次出现时刻与首份共识；晚到的快照不回写原票。
            current = run.score_states[-1]
            if phase == "in_round":
                current["phase"] = "in_round"
                current["phase_evidence"] = deepcopy(phase_evidence)
            if current.get("consensus_evidence") is None and consensus_evidence is not None:
                current["consensus_evidence"] = consensus_evidence
        if run.score_states and state["round_text"]:
            run.score_states[-1]["round_text"] = True
        # 只被局后表命中的局记档：那是"某局已经结束"的解释，不是活动期证据。
        run.settled_score_rounds = set(run.settled_score_rounds or set())
        run.settled_score_rounds.update(settled_exact)
        run.settled_score_rounds.difference_update(before_exact)
        if settled_exact and not targets:
            self._notes.append({
                "video_sec": sec, "transition": "settled_score_only",
                "observed_pair": [int(left), int(right)], "settled_rounds": sorted(set(settled_exact)),
                "phase": phase or "unknown", "phase_evidence": phase_evidence,
                "note": "比分只命中局后表（已结束局的解释），不作活动身份证据",
            })
        for target in targets:
            run.score_target_frames.setdefault(int(target), set()).add(round(sec, 5))
        if run.demo_round_no is not None and run.demo_round_no in targets:
            # ⑥ 第三刀片 1：堵住"当前候选自动确认"的旁路。当前候选命中的是分辨
            # 不出的多局（_pair_tie），不能因为"当前局也在里面"就把 inferred
            # 升成 confirmed、更不能据此解除 First to 待定——那是以待证身份自证。
            ambiguous = self._pair_tie(run, targets)
            if ambiguous:
                self._score_revisit(run, obs, targets, "candidate_in_ambiguous_pair")
                return
            # 相同候选的比分也必须通过跳局确认护栏。
            if run.round_status != "confirmed" or (run.suspicion is not None
                                                 and run.suspicion.kind == "round_change"):
                self._accept_identity(obs, run, int(run.demo_round_no), "score_pair",
                                      {"video_sec": sec, "observed_pair": tables.get("observed_pair")})
            if self._first_to_identity_resolved(self._run, sec):
                self._run.first_to_pending = False
            return
        if self._round_text_has_priority(run):
            # Round 直读身份优先；双侧比分不符记冲突（回放时刻或单侧误读），
            # 不改写身份，也不据此判回放——回放由位置比较处理。
            run.score_conflicts.append({"video_sec": sec, "status": "round_text_has_priority", **tables})
            # ⑥ 第五刀片 4：进入 First to 新阶段之后，历史 Round 不能永远压住后续
            # 明确的比分解释。原 Round 身份是旧阶段读到的；新阶段没有 Round N 可读
            # （只报 First to），若此刻多帧比分一致指向另一局，就按既有的换局疑点
            # 路径走——不直接清空进度、不指定某局 mainline，由 _accept_identity／
            # suspicion 用独立帧佐证决定改写。仍单帧、零命中或指向当前局时保持原样。
            stale_text = self._round_text_predates_first_to(run)
            self._rescore_after_first_to(obs, run, targets, stale_text, phase or "unknown", phase_evidence)
            return
        if len(targets) == 1:
            # 唯一双侧比分精确命中：真实证据，无论跳到哪一局都按既有采纳/
            # 换局路径（confirmed 走 suspicion 佐证，inferred 直接修正）。
            self._accept_identity(obs, run, int(targets[0]), "score_pair",
                                  {"video_sec": sec, "round_no": int(targets[0]),
                                   "observed_pair": tables.get("observed_pair"),
                                   "phase": phase or "unknown", "phase_evidence": phase_evidence})
            if self._first_to_identity_resolved(self._run, sec):
                self._run.first_to_pending = False
            return
        # 零命中或多个候选：保留解释等 Round/timer 推进消歧，不强选。
        if targets:
            self._score_revisit(run, obs, targets, "pair_targets_ambiguous")

    def _activity_anchor(self, obs, number, *, write_phase: bool = True):
        """候选锚点试算。``write_phase=False`` 时只读共享观测、只把阶段判断
        返回给调用方，绝不写 ``obs.timer_obs``——候选试错（多个候选局逐次
        试探）不得把某次候选的阶段结论留在共享观测里污染后续候选与正式
        判定。默认 True 保留原有写回语义（试算→被采纳后确认阶段），冻结
        保护在两种模式下都生效。"""
        if not _timer_usable(obs) or obs.timer_obs.get("phase_display") == "freeze":
            return False
        value = float(obs.timer_obs["timer_sec"])
        if not 0 <= value <= 115:
            return False
        meta = self._round_meta(number)
        phase = classify_tick_phase(meta, timer_implied_tick(meta, self.demo.tick_rate, value))
        c4 = obs.c4_obs or {}
        if phase != "in_round" or c4.get("planted") is True or c4.get("phase") == "postplant":
            if write_phase:
                obs.timer_obs["phase_display"] = "postplant" if c4.get("planted") else phase
            return False
        if write_phase:
            obs.timer_obs.pop("phase_display", None)
        return True

    def _builder(self, run, number):
        if number not in run.builders:
            run.builders[number] = ClockBuilder(number, self._round_meta(number), self.demo.tick_rate,
                                                residual_tolerance_sec=self.config.residual_tolerance_sec)
        return run.builders[number]

    def _seed_clock(self, run):
        for number in self._candidate_rounds(run):
            existing = run.builders.get(number)
            builder = self._builder(run, number)
            if existing is not None:
                # 已有 builder 已吸收过历史观测，不随换局反复重放（成本 42×N）。
                continue
            for previous in run.observations:
                if (previous.timer_obs.get("alignment_status") != "scope_deferred"
                        and self._activity_anchor(previous, number, write_phase=False)):
                    builder.submit(observation_time(previous), float(previous.timer_obs["timer_sec"]))
        self._try_lock(run)

    def _try_lock(self, run):
        # ⑥ 第二刀：先比证据再建时间映射。候选按局号证据分档投票——只有
        # 分档最高（round_text／双侧比分）且唯一的候选才允许按 anchor_count
        # 判定 confirmed；等价候选（同档多局或全都只有 timer 走时一致）一律落
        # inferred，并在 notes 里留下可解释证据，缺证据时请求补读而不是猜局号。
        ordered = self._candidate_rounds(run)
        ranks = {number: self._round_evidence_rank(run, number) for number in ordered}
        # ⑥ 第五刀片 2：最高档候选被"过时／边界矛盾"拒掉后，不许靠 seed 遍历顺序
        # 改让下一个 rank 0 局接替身份。接替必须来自新的解释——Round 直读、双侧
        # 比分精确命中、既有正常换局（forward/backward/relocate 疑点）或进度邻局的
        # 连续性；否则本段局部待定位，timer 材料继续积累并请求身份补读。
        rejected = {int(number) for number in (run.rejected_succession or {})}
        top = max(ranks.values(), default=0)
        top_rounds = [number for number in ordered if ranks[number] == top]
        # ⑥ 第五刀片 2：是否允许"弱候选接替"。最高档候选已因过时／边界矛盾被拒、
        # 且本 run 没有任何新的局号解释时，rank 0 的 seed 候选不得仅凭遍历顺序
        # 接替身份——那只会把"拒 r32 → 猜 r33 → 再猜更远局"变成"拒 r32 → 猜 r34"。
        # 允许接替的来源：Round 直读／双侧比分精确命中（rank ≥ 3）、已有正常换局
        # 疑点（forward/backward/relocate）、进度邻局的连续性（同局或相邻局）。
        # 只在"候选因与已确认边界矛盾被拒"（片 1 的新拒因）时收紧接替：第四刀
        # 早已存在的过时／越界拒收保持原样，不牵连回放段的正常延续。
        succession_open = (run.clock is not None or not self._boundary_blocked(run)
                           or self._succession_supported(run, ordered, rejected))
        if not succession_open:
            self._note_blocked_succession(run, ordered)
            return
        deferred: dict[int, dict] = {}
        # ⑥ 第三刀片 3：低值读数的阶段歧义不能靠"最近候选先试"的遍历顺序解决。
        # 先把低值聚簇逐候选判一遍：低值钟要么是残局末段（候选局的 DEM 阶段区间
        # 能覆盖），要么是冻结倒计时；两样都讲不通的候选直接退选，别用它去接
        # 低值读数。否则某个远局"能套出一段普通活动期钟"就会抢在强比分候选之前
        # 被采纳（m2 seg31：记录比分候选 [31,32] 却采纳 rank 0 的局 4）。
        low_value_dropped: dict[int, dict] = {}
        low_value_holding: dict[int, dict] = {}
        blocked_succession: list[int] = []
        for number in ordered:
            builder = run.builders.get(number)
            if builder is None:
                continue
            cluster, _ = builder.best_cluster()
            if not cluster or any(item.timer_sec > self.config.freeze_countdown_max_sec for item in cluster):
                continue
            carry = self._low_value_continues_progress(run, number, cluster)
            explainable = self._low_value_phase_explainable(number, cluster)
            rank_here = ranks.get(number, 0)
            if explainable or carry:
                # 阶段讲得通（候选局残局末段，或该局的钟正延续到这里）：照常建钟。
                continue
            if rank_here > 0:
                # 已有局号证据（Round／双侧比分／进度邻局）的候选：低值读数解释不了
                # 不等于候选错——保留候选等阶段定位，只是不许把低值当锚点建钟。
                low_value_holding[number] = {"ranks": rank_here, "anchors": len(cluster),
                                             "phase_conflict": self._has_phase_conflict(number, cluster)}
                continue
            # 零证据的远局：低值钟既非残局末段也不在延续，它的"普通活动期"解释
            # 不能越过强比分候选被采纳（m2 seg31 的局 4），直接退选。
            low_value_dropped[number] = {"ranks": rank_here, "anchors": len(cluster),
                                        "phase_conflict": self._has_phase_conflict(number, cluster)}
        if low_value_dropped:
            ordered = [number for number in ordered if number not in low_value_dropped]
            ranks = {number: ranks[number] for number in ordered}
            top_rounds = [number for number in ordered if ranks[number] == top]
            self._notes.append({
                "video_sec": run.start_video_sec, "transition": "low_value_candidates_dropped",
                "candidates": [{"round_no": int(number), **info} for number, info in low_value_dropped.items()],
                "score_pair": (run.score_interpretations or {}).get("observed_pair"),
                "note": "低值读数用候选局阶段讲不通（既非残局末段也非延续中的钟），停止退选与强比分矛盾的远局",
            })
        if low_value_holding:
            self._notes.append({
                "video_sec": run.start_video_sec, "transition": "low_value_candidates_held",
                "candidates": [{"round_no": int(number), **info} for number, info in low_value_holding.items()],
                "score_pair": (run.score_interpretations or {}).get("observed_pair"),
                "note": "低值读数解释不了的强比分候选保留，等阶段定位；不把低值当活动期锚点",
            })
        for number in ordered:
            builder = run.builders.get(number)
            if builder is None:
                continue
            evidence = run.round_evidence if number == run.strong_round else self.seed.describe(number)
            cluster, _ = builder.best_cluster()
            if not cluster:
                continue
            low_only = all(item.timer_sec <= self.config.freeze_countdown_max_sec for item in cluster)
            if low_only:
                # S1：低值只作阶段歧义提示。已高位延续到残局低值的钟（同一局、位置
                # 连续）照常使用；其余候选必须由 DEM 阶段区间解释——解释不了的要么
                # 上面已退选，要么是有局号证据、留待阶段定位的（不拿低值建钟）。
                if number in low_value_holding:
                    continue
                if not self._low_value_continues_progress(run, number, cluster):
                    continue
            preferred = max(2, self.config.lock_min_samples)
            rank = ranks[number]
            # ⑥ 第五刀片 2：同一遍遍历里，最高档候选刚因边界矛盾被拒之后，后面的
            # 弱候选（无新解释）不得接着顶替——拒 r32 之后不能立刻改猜下一个 seed
            # 局。只拦 rank ≤ 1 且无独立解释的候选；rank ≥ 3（Round／双侧比分）、
            # 进度邻局连续性、正常换局疑点照常接替。回看解释在拿到钟之后再判。
            # 只拦"换成另一个局"的弱接替：确认进度指向的那一局本身（含其回看
            # 解释）不在拦截面内，那是既有 stale／回放规则的判断范围。
            succession_gate = (rank <= 1 and self._boundary_blocked(run)
                               and not self._succession_allowed(run, number)
                               and not self._keeps_progress_round(run, number))
            # 证据先行：分档最高的局若不是唯一（或根本没有局号证据），这里
            # 只允许建 inferred 钟——timer 残差再小也不能冒充 confirmed。
            unique_top = rank > 0 and top_rounds == [number]
            confirmed_ok = (unique_top and not low_only and not self._has_phase_conflict(number, cluster)
                            and rank >= 3)
            if confirmed_ok:
                # 任何准备升成 confirmed 的候选都过同一资格门；rank 高不等于资格高。
                # 已经是该身份的 confirmed 段只重建钟，不在这里改身份标签。
                if not (run.round_status == "confirmed" and run.demo_round_no is not None
                        and int(run.demo_round_no) == int(number)):
                    confirmed_ok = self._confirmation_allowed(
                        run, number, "round_text" if rank >= 4 else "score_pair",
                        sec=(run.last_identity_sec if run.last_identity_sec is not None else run.start_video_sec))
            if confirmed_ok:
                minimum = preferred if len(cluster) >= preferred else 2 if len(cluster) >= 2 else 1 if number == run.strong_round else 2
            else:
                # 等价候选（含唯一分档但阶段不符／只剩单锚）保留 inferred 解释，
                # 需要至少两个一致锚才建钟，不做单读数猜局。
                if len(cluster) < 2:
                    deferred[number] = {"anchors": len(cluster), "rank": rank,
                                       "phase_conflict": self._has_phase_conflict(number, cluster)}
                    continue
                minimum = preferred if len(cluster) >= preferred else 2
            clock = builder.try_lock(minimum, alignment="anchored" if len(cluster) >= 2 else "inferred", round_evidence=evidence)
            if clock is not None and succession_gate and not self._replay_explanation(run, number, clock):
                # 弱接替被拦：保留候选材料，本段待定位。
                blocked_succession.append(int(number))
                continue
            if clock is not None:
                # ⑥ 锁局不提前放弃：_adopt_clock 可能因强身份保护拒收弱锁，
                # 此时继续推进下一个候选，只有全部候选都被拒才算试锁失败。
                if self._adopt_clock(run, number, clock, evidence):
                    if not confirmed_ok:
                        run.round_status = "inferred"
                        if run.score_jump_pending and run.score_jump_pending["round_no"] == int(number):
                            self.context.inferred_positions.pop(int(number), None)
                        self._notes.append({
                            "video_sec": run.start_video_sec, "transition": "evidence_equivalent_inferred",
                            "round_no": int(number), "evidence_rank": rank,
                            "evidence": evidence, "anchor_count": clock.anchor_count,
                            "top_candidates": list(top_rounds),
                            "score_pair": (run.score_interpretations or {}).get("observed_pair"),
                            "note": "timer 走时一致或局号证据等价，局号保留 inferred，等 Round/比分补读消歧",
                        })
                    return
        # D10 惰性扩展：首轮批量试锁失败且处于加时/冲突时，本 run 内一次性
        # 扩展到全部 DEM 局并重试一次；闩存后不再反复重建候选材料。
        if (run.clock is None and not run.candidates_extended
                and (run.first_to_pending or run.round_evidence == "score_pair"
                     or run.identity_conflict or run.suspicion is not None)):
            run.candidates_extended = True
            self._try_lock(run)
        if run.clock is None and blocked_succession:
            self._note_blocked_succession(run, blocked_succession)
        if run.clock is None and (deferred or low_value_holding):
            # ⑥ 补读而非猜局：某候选只剩单锚、局号证据又不唯一，或强比分候选的低值
            # 读数还在等阶段定位时，留可解释记录并请求 Round／比分补读（只点通道）。
            merged = {**low_value_holding, **deferred}
            self._notes.append({
                "video_sec": run.start_video_sec, "transition": "evidence_deferred_reread",
                "candidates": [{"round_no": int(number), **info} for number, info in merged.items()],
                "score_pair": (run.score_interpretations or {}).get("observed_pair"),
                "note": "局号证据等价或低值阶段待定位且锚点不足，保留 inferred，按需补读 Round/比分",
            })

    def _replay_explanation(self, run, number, clock) -> bool:
        """⑥ 第五刀片 2：候选钟是否在解释"回看里的同一局"（位置后退）。

        与边界矛盾的弱接替不同，同一局的钟把确认位置映射到更早的 tick 是回放内容
        的正常解释，既有 ``_evaluate_playback`` 会据此把该段判成 replay。这种解释
        不冒充新局身份，因此接替门槛不拦它——否则回放状态建不起来，后面的回看段
        会被远局当成 mainline 接走（m2 快照 4820–5300）。
        """
        reference = self.progress
        if reference.round_no is None or int(number) != int(reference.round_no):
            return False
        if reference.tick is None or reference.video_sec is None:
            return False
        mapped = clock.to_tick(float(reference.video_sec))
        return mapped < float(reference.tick) - self.config.residual_tolerance_sec * clock.tick_rate

    def _boundary_blocked(self, run) -> bool:
        """⑥ 第五刀片 2：本 run 是否已有候选因与确认边界矛盾被拒（实时判定，
        逐候选重算——同一次遍历里刚被拒的候选也要立刻挡住后面的弱接替）。

        回放期不受此限：回看内容的身份只由 Round 直读／双侧比分改写，那里的弱
        钟仅用于返回位置跟踪，停掉它反而会让回放状态掉回 mainline。
        """
        if self._in_replay(run):
            return False
        return any(reason == "boundary_contradicted"
                   for reason in (run.rejected_succession or {}).values())

    def _keeps_progress_round(self, run, number) -> bool:
        """⑥ 第五刀片 2：候选是否就是确认进度那一局（不动身份，只解释同一局）。"""
        reference = self.progress.round_no
        return reference is not None and int(number) == int(reference)

    def _succession_allowed(self, run, number) -> bool:
        """⑥ 第五刀片 2：单个候选能否作为"被拒之后的接替者"。

        三条独立解释任一成立即可：Round 直读／双侧比分精确命中（rank ≥ 3）、
        进度邻局（同局或下一局）的连续性、已有正常换局疑点（forward/backward/
        relocate）。timer 走时一致不算——它只证明钟能套上，不证明局号。
        """
        if run.suspicion is not None and run.suspicion.kind in {"forward", "backward", "relocate"}:
            return True
        if self._round_evidence_rank(run, number) >= 3:
            return True
        reference = self.progress.round_no
        if reference is not None and int(number) in {int(reference), int(reference) + 1}:
            return True
        return False

    def _note_blocked_succession(self, run, ordered) -> None:
        """⑥ 第五刀片 2：弱候选接替被拦时留一次可解释记录并请求 Round 补读。"""
        if run.succession_reread_requested:
            return
        run.succession_reread_requested = True
        self._notes.append({
            "video_sec": run.start_video_sec, "transition": "weak_succession_blocked",
            "rejected": [{"round_no": int(number), "reason": reason}
                         for number, reason in (run.rejected_succession or {}).items()],
            "candidates": [int(number) for number in ordered],
            "score_pair": (run.score_interpretations or {}).get("observed_pair"),
            "note": "最高档候选因边界矛盾被拒且无新的局号解释，本段待定位，不用 seed 顺序顺次接替",
        })
        self.observer.request_round_text_read(run.start_video_sec + self.config.interval_sec)

    def _succession_supported(self, run, ordered, rejected) -> bool:
        """⑥ 第五刀片 2：被拒候选之后，是否有"新的局号解释"支撑接替。

        判定只看身份证据，不看 timer 走时：任一新候选具备 round_text／双侧比分
        精确命中（rank ≥ 3），或存在正常的换局疑点（forward/backward/relocate），
        或候选本身是确认进度的邻局（同局或相邻局）时，接替成立——这些都是独立
        解释。反过来，只剩 seed 顺序的 rank 0 候选时接替不成立：此时本段应局部
        待定位，timer 材料继续积累并请求身份补读，而不是顺次猜更远的局。
        """
        if run.suspicion is not None and run.suspicion.kind in {"forward", "backward", "relocate"}:
            return True
        reference = self.progress.round_no
        for number in ordered:
            if int(number) in rejected:
                continue
            if self._round_evidence_rank(run, number) >= 3:
                return True
            if reference is not None and int(number) in {int(reference), int(reference) + 1}:
                return True
        return False

    def _low_value_phase_explainable(self, number, cluster) -> bool:
        """S1：候选局的 DEM 阶段区间能否解释全部低值读数（残局末段或冻结
        倒计时）。解释不了就保留候选继续读后方，不硬造活动期。"""
        meta = self._round_meta(number)
        if not meta:
            return False
        rate = self.demo.tick_rate
        end = round_end_tick(meta)
        start = int(meta.get("start_tick", 0) or 0)
        upper = (int(end) if end is not None else start) + 2 * rate
        return all(start - 2 * rate <= item.implied_tick <= upper for item in cluster)

    def _low_value_continues_progress(self, run, number, cluster) -> bool:
        """⑥ 第三刀片 3：低值读数是否只是同一局的钟延续到残局末段。

        两条路径都要求"同一局 + 位置连续"：已锁住该局且锚点充分的钟，低值读数
        落在钟的末段（与钟换算位置一致、不超过回合结束）；或跨粗片的历史进度
        就在该局且距离本片开场不超过两拍、低值读数与它按固定速率衔接。
        两种情况都不是"随便一个远局套出普通活动期钟"——因此可以继续使用。
        """
        last = max(cluster, key=lambda item: item.video_sec)
        rate = self.demo.tick_rate
        clock = run.clock
        if clock is not None and int(number) == int(clock.demo_round_no) and clock.anchor_count >= 2:
            tick = clock.to_tick(last.video_sec)
            end = round_end_tick(clock.round_meta)
            if (end is not None
                    and abs(last.implied_tick - tick) / rate <= self.config.residual_tolerance_sec
                    and tick <= int(end) + 2 * rate):
                return True
        reference = self.progress
        return bool(
            reference.round_no == number and reference.tick is not None and reference.video_sec is not None
            and 0 <= run.start_video_sec - reference.video_sec <= 2 * self.config.interval_sec
            and abs(last.implied_tick - reference.tick - (last.video_sec - reference.video_sec) * rate)
            / rate <= self.config.residual_tolerance_sec)

    def _pair_tie(self, run, targets) -> bool:
        """⑥ 第三刀片 1：双侧比分是否分辨不出局号（多个 pair_exact 命中）。

        多个精确命中说明这份比分能同时解释好几局（例如相邻两局的局前表同值，
        或阶段不清时局前/局后两表都给命中）。此时"当前候选也在里面"不是新证据：
        既不能把 inferred 升成 confirmed，也不能据此解除 First to 待定。
        """
        unique = {int(number) for number in targets or []}
        return len(unique) > 1

    def _score_revisit(self, run, obs, targets, reason):
        """⑥ 第三刀片 1：比分解释变了，就让已有 inferred 钟重新参与选局。

        旧行为只有 ``clock is None`` 才会重新选局，导致早先由 seed/timer 猜出来的
        钟把整段固定死，后续比分换了指向也纠正不了。这里在**比分解释本身发生
        变化**且当前钟的局不在新解释里时，丢掉身份结论（保留候选材料）重排一次；
        比分零命中或指向未变时不动钟，避免一次误读就把已锁的段推倒重来。
        只在非 Round 直读确认的身份上生效——直读仍是最高证据。
        """
        sec = observation_time(obs)
        unique = tuple(sorted({int(number) for number in targets or []}))
        signature = (unique, (run.score_interpretations or {}).get("phase", "unknown"))
        changed = run.score_signature is not None and run.score_signature[0] != signature[0]
        run.score_signature = signature
        locked = run.clock.demo_round_no if run.clock is not None else None
        if run.round_evidence == "round_text" and run.round_status == "confirmed":
            return
        if not unique or locked is None or int(locked) in unique:
            if changed:
                self._notes.append({
                    "video_sec": sec, "transition": "score_interpretation_changed",
                    "reason": reason, "pair_exact": list(unique),
                    "locked_round": int(locked) if locked is not None else None,
                    "status": "kept",
                    "note": "比分解释变了，但当前钟的局仍在新解释内或暂无解释，不动钟",
                })
            return
        if not changed:
            return
        # 比分解释换了指向：让已有 inferred 钟重新参与选局（保留已吸收的锚点材料）。
        previous_round = int(locked)
        run.clock, run.suspicion = None, None
        run.round_status, run.demo_round_no = "unresolved", None
        self._notes.append({
            "video_sec": sec, "transition": "score_interpretation_changed",
            "reason": reason, "pair_exact": list(unique), "previous_round": previous_round,
            "status": "reselect",
            "note": "比分解释换了指向，旧 inferred 钟的局不在其中，重新参与选局",
        })
        self._try_lock(run)

    def _boundary_conflicts_with_clock(self, run, number, clock) -> bool:
        """⑥ 第四刀：新确认边界是否与旧 inferred 身份冲突。

        旧 inferred 钟只证明"某一段读数与某局走时一致"。新确认边界一经锚定（该局
        从锚点时刻起），同一时间范围被不同局号认领、或旧钟把新边界锚点映射到该局
        DEM 回合区间之外，旧钟就还在向后解释属于新局的段，旧身份即失效。
        已由 Round 直读确认的旧身份不在此列——直读仍是最高证据。
        """
        previous = run.clock
        if previous is None or int(previous.demo_round_no) == int(number):
            return False
        if run.round_status == "confirmed" and run.strong_round is not None:
            return False
        rate = float(clock.tick_rate)
        claimed = float(previous.last_anchor_video_sec) >= run.start_video_sec - 1e-5
        mapped = previous.to_tick(max(float(clock.anchor_video_sec), run.start_video_sec))
        meta = self._round_meta(number)
        start = int(meta.get("start_tick", 0) or 0)
        end = round_end_tick(meta)
        outside = end is not None and not (start - 2 * rate <= mapped <= int(end) + 2 * rate)
        return claimed or outside

    def _stale_boundary_inference(self, run, number, rate=None) -> bool:
        """⑥ 第四刀：候选局是否已被已确认边界走完（进度邻局推断已过时）。

        进度（``self.progress``）只由 Round 直读／双侧比分确认的身份推进，它锚定了
        某局在某一视频时刻的局内位置。若按固定速率推进到本段开场已越过该局 DEM
        回合结束 tick，这个局的钟在视频里早已走完，"进度邻局"不再构成把本段算作
        该局的证据（m2 快照：r32 在 3877s 确认后仍被一路延续到 4822s，累计 584s，
        而 DEM 里 r32 只有 195.9s）。
        """
        if run.round_status == "confirmed" and run.strong_round is not None:
            return False
        known = None
        if self.progress.round_no is not None and int(self.progress.round_no) == int(number):
            known = (self.progress.video_sec, self.progress.tick)
        elif (int(number) in self.context.inferred_positions
              and not (run.score_jump_pending and run.score_jump_pending["round_no"] == int(number))):
            known = self.context.inferred_positions[int(number)]
        if known is None or known[0] is None or known[1] is None:
            return False
        end = round_end_tick(self._round_meta(number))
        if end is None:
            return False
        rate = float(rate if rate is not None else self.demo.tick_rate)
        projected = float(known[1]) + (run.start_video_sec - float(known[0])) * rate
        return projected > float(end) + 2 * rate

    def _in_replay(self, run) -> bool:
        """回放期身份只由直读／双比分改写，continuation 的 stale 规则不参与。"""
        return run.classified == "replay" or self.context.playback_state == "replay"

    def _passed_by_progress(self, run, number) -> bool:
        """⑥ 第四刀：该局是否已被确认进度走过（进度比它更靠后）。"""
        if run.classified == "replay" and self._round_evidence_rank(run, number) > 1:
            return False
        reference = self.progress.round_no
        return reference is not None and int(number) < int(reference)

    def _contradicts_confirmed_boundary(self, run, number, clock) -> bool:
        """⑥ 第四刀：候选局的钟是否与已确认边界的位置矛盾。

        确认进度给出"某局在某一视频时刻已在局内某一位置"。候选局若是进度之后的
        局，它的钟把该时刻映射到早于确认位置的 tick，就意味着"新局已被确认后还
        往回走"，该推断不成立（m2 快照：r33 在各段反复以 254s／93s／-21s 的偏移
        认领，把 4039–4822 累计 518s 都算成 r33）。只否掉推断，不改写确认身份。
        """
        if run.round_status == "confirmed" and run.strong_round is not None:
            return False
        reference = self.progress
        if reference.round_no is None or number <= int(reference.round_no):
            return False
        if reference.tick is None or reference.video_sec is None:
            return False
        rate = float(clock.tick_rate)
        mapped = clock.to_tick(float(reference.video_sec))
        return mapped < float(reference.tick) - self.config.residual_tolerance_sec * rate

    def _invalidate_inferred_identity(self, run, number, evidence, transition) -> None:
        """⑥ 第四刀：作废与冲突的旧 inferred 身份，回到待定位由证据重选。

        只丢身份与旧钟（以及受旧钟污染的 tick／阶段结论），保留候选材料；不预设
        任何段属于某局，重选仍走 ``_try_lock`` 的证据分档。
        """
        previous = run.demo_round_no
        self._notes.append({
            "video_sec": run.start_video_sec, "transition": transition,
            "previous_round": int(previous) if previous is not None else None,
            "target_round_no": int(number), "evidence": evidence,
            "boundary_sec": run.start_video_sec,
            "note": "新确认边界后旧 inferred 身份失效，回到待定位由证据重选",
        })
        if previous is not None:
            self.context.inferred_positions.pop(int(previous), None)
        run.clock, run.suspicion = None, None
        run.demo_round_no = run.strong_round = None
        run.round_status, run.round_evidence = "unresolved", ""
        run.score_signature = None
        run.last_timer, run.last_good_sec = None, None
        for previous_obs in run.observations:
            previous_obs.tick, previous_obs.time_source = None, "inferred"

    def _adopt_clock(self, run, number, clock, evidence):
        # T2.5 另一半：Round/双侧比分直读确认的身份（strong_round）不得被
        # seed 猜测局 4 的钟践踏，随即 backward→replay 粘死整段）。弱锁直接
        # 丢弃，等强身份局的锚点积累后再落钟。
        # ⑥ 锁局不提前放弃：确实落钟返回 True；因强身份保护拒收弱锁返回
        # False，交回 _try_lock 继续尝试下一个候选（防止第一次拒收就锁局失败）。
        if run.round_status == "confirmed" and run.strong_round is not None and int(number) != int(run.strong_round):
            return False
        if (run.round_status == "confirmed" and run.strong_round is not None
                and int(number) == int(run.strong_round) and evidence not in {"round_text", "score", "score_pair"}):
            evidence = run.round_evidence
        # ⑥ 第五刀片 1：与已确认边界位置矛盾的推断候选不得写进新钟。这一关独立
        # 前置：放在下面所有失效清理分支之前，避免"清理把旧身份抹掉后矛盾候选
        # 借空身份过审"。只拒收该候选并保留全部观测材料（builders 不丢），让后续
        # 证据（Round／双侧比分）继续积累；不改写任何确认身份。
        if (not self._in_replay(run)
                and self._round_evidence_rank(run, number) <= 1
                and self._contradicts_confirmed_boundary(run, number, clock)):
            self._notes.append({
                "video_sec": run.start_video_sec, "transition": "boundary_contradicted_candidate_rejected",
                "round_no": int(number), "evidence": evidence,
                "evidence_rank": self._round_evidence_rank(run, number),
                "progress_round": (int(self.progress.round_no)
                                   if self.progress.round_no is not None else None),
                "boundary_sec": self.progress.video_sec, "boundary_tick": self.progress.tick,
                "anchor_video_sec": clock.anchor_video_sec,
                "anchor_count": clock.anchor_count,
                "mapped_tick": clock.to_tick(float(self.progress.video_sec)),
                "note": "候选局的钟把确认位置映射到更早的 tick，与已确认边界矛盾，拒收该候选、保留观测材料",
            })
            run.rejected_succession[int(number)] = "boundary_contradicted"
            return False
        # ⑥ 第四刀：新确认边界出现时，与之冲突的旧 inferred 身份必须失效——
        # 否则旧钟继续向后解释本该属于新局的段（m2 快照 r32 越界 584s）。只做
        # 冲突失效，不预设某段归某局：丢掉身份与旧钟，由 _seed_clock 从证据重推。
        if self._boundary_conflicts_with_clock(run, number, clock):
            self._invalidate_inferred_identity(run, number, evidence, "inferred_identity_invalidated")
        elif (not self._in_replay(run)
              and self._round_evidence_rank(run, number) <= 1
              and self._stale_boundary_inference(run, number, clock.tick_rate)):
            # 该局自己的钟已被确认过的边界走完（进度或此前采纳的 inferred 位置按
            # 固定速率越过 DEM 回合结束）：不许再用 seed／timer 走时把它延续下去。
            run.round_evidence, run.strong_round = "", None
            run.rejected_succession[int(number)] = "stale_boundary"
            return False
        elif (not self._in_replay(run)
              and self._round_evidence_rank(run, number) <= 1
              and self._passed_by_progress(run, number)):
            # 进度已确认走过的局不得由 seed／timer 走时重新认领：那是旧 inferred
            # 身份把已结束的局往后延续，再退回更早的局还会造成局号回退。真回放
            # 仍由 Round 直读／双侧比分改写身份，不受此限。
            run.rejected_succession[int(number)] = "passed_by_progress"
            return False
        run.clock, run.demo_round_no, run.round_evidence = clock, int(number), evidence
        if run.strong_round is None:
            run.round_status = "inferred"
            if not (run.score_jump_pending and run.score_jump_pending["round_no"] == int(number)):
                self.context.inferred_positions[int(number)] = (
                    float(clock.anchor_video_sec), float(clock.to_tick(clock.anchor_video_sec)))
        for previous in run.observations:
            previous.tick = clock.to_tick(observation_time(previous))
            # 正式采纳路径（唯一写回点）：阶段判断随钟一起落定到共享观测。
            if (previous.timer_obs.get("alignment_status") != "scope_deferred"
                    and self._activity_anchor(previous, number, write_phase=True)):
                implied = timer_implied_tick(clock.round_meta, clock.tick_rate, float(previous.timer_obs["timer_sec"]))
                if abs(implied - previous.tick) / clock.tick_rate <= self.config.residual_tolerance_sec:
                    previous.timer_obs["alignment_status"] = "accepted"
                    previous.time_source = "observed"
        self.observer.timer_cadence.on_locked(clock.last_anchor_video_sec)
        return True

    def _active_score_support(self, run) -> set:
        """⑥ 第六刀片 2：本 run 实际读到的比分里，局前（活动期）表能讲通的局。

        只读本 run 已发生的比分读数，不借当前钟的阶段结论自证；同一份比分在局前
        表里指向的局，才讲得通"该局正在视频里进行"。读数按时刻累积保留，不因最近
        若干帧的窗口滑动而丢掉早先仍能解释本段身份的读数。
        """
        support: set[int] = set()
        for _sec, pair in (run.score_pair_reads or {}).items():
            try:
                left, right = int(pair[0]), int(pair[1])
            except (TypeError, ValueError, IndexError):
                continue
            matched = self.tables.match_pair(left, right, settled=False)
            support.update(int(number) for number in matched.get("exact") or [])
        return support

    def _revise_settled_score_identity(self, run, sec, phase_evidence):
        """⑥ 第六刀片 2：活动期解释已成立时，重判先前由比分建立的局内身份。

        只在"新 timer 已让 ``_score_phase_verdict`` 得出活动期解释"时调用。若当前
        身份只来自比分解释、且本 run 实际读到的比分里局前表再也讲不通该局（先前
        的采纳靠的是局后表命中，即"某局已结束"），就撤销该段身份与钟、保留观测
        材料与候选，回到既有候选定位；同时点一次身份补读，不必等下一次完整比分。
        Round 直读身份不在此列，进度也不会被人为清空或抬高。
        """
        if run.round_status == "confirmed" and run.round_evidence == "round_text":
            return False
        if run.demo_round_no is None or run.round_evidence != "score_pair":
            return False
        previous = int(run.demo_round_no)
        settled = {int(number) for number in (run.settled_score_rounds or set())}
        if previous not in settled:
            # 该局身份有局前（活动期）比分命中支撑，活动期解释与它相容，不动身份。
            return False
        if previous in self._active_score_support(run):
            # 后续读到过局前表能讲通该局的比分：先前身份同样有活动期依据。
            return False
        self._notes.append({
            "video_sec": sec, "transition": "settled_score_identity_revoked",
            "previous_round": previous,
            "score_pair_reads": [
                {"video_sec": read_sec, "pair": list(pair)}
                for read_sec, pair in sorted(run.score_pair_reads.items())[-6:]],
            "phase": "in_round", "phase_evidence": phase_evidence,
            "anchor_video_sec": run.clock.anchor_video_sec if run.clock is not None else None,
            "note": "活动期解释成立后，局前表不再支持先前仅由局后比分建立的局内身份，撤销身份与钟、保留观测材料",
        })
        self._invalidate_inferred_identity(run, previous, "score_pair", "settled_score_identity_revoked")
        self.observer.request_score_read(sec + self.config.interval_sec)
        self.observer.request_round_text_read(sec + self.config.interval_sec)
        return True

    def _handle_timer(self, obs, run):
        sec, value = observation_time(obs), float(obs.timer_obs["timer_sec"])
        if run.suspicion is not None and run.suspicion.kind == "round_change":
            # 只给换局目标收集候选锚点；计时读数不承担身份确认。
            self._expire_round_change_suspicion(run, sec)
            if self._run is not run:
                return
            if run.suspicion is not None and run.suspicion.kind == "round_change":
                target = run.suspicion.target_round
                # ⑤ 候选试算：只读共享观测，阶段判断不留在共享状态里。
                if target is not None and int(target) != run.demo_round_no and self._activity_anchor(obs, int(target), write_phase=False):
                    self._builder(run, int(target)).submit(sec, value)
                run.last_timer = (sec, value)
                return
        # ⑥ 第六刀片 2：新的 timer 读数已经让阶段判断得出活动期解释时，立刻重判先前
        # 只由局后比分建立的局内身份，不等下一次完整比分 OCR。撤销只丢身份与钟，
        # 观测材料、候选与进度都保留，后续仍按既有候选定位重建。
        phase, phase_evidence = self._score_phase_verdict(run)
        if phase == "in_round":
            self._revise_settled_score_identity(run, sec, phase_evidence)
        if run.demo_round_no is not None and self._is_freeze_reset(run, sec, value):
            run.clock, run.builders, run.suspicion = None, {}, None
            for previous in run.observations:
                if observation_time(previous) < sec:
                    previous.timer_obs["phase_display"] = "freeze"
                    previous.timer_obs["alignment_status"] = "state_rejected"
            self._builder(run, run.demo_round_no).submit(sec, value)
            self._try_lock(run)
        if run.clock is None:
            for number in self._candidate_rounds(run):
                # ⑤ 多候选逐次试算：只读共享观测，严禁互相污染阶段判断。
                if self._activity_anchor(obs, number, write_phase=False):
                    self._builder(run, number).submit(sec, value)
            self._try_lock(run)
            if run.clock is None:
                self._check_raw_timer_movement(obs, run, value)
        else:
            self._check_timer_against_clock(obs, run, value)
        if self._run is run:
            run.last_timer = (sec, value)

    def _is_freeze_reset(self, run, sec, value):
        if run.last_timer is None or value < self.config.reset_high_sec:
            return False
        previous_sec, previous = run.last_timer
        if previous > self.config.freeze_countdown_max_sec or sec - previous_sec > self.config.reset_gap_sec:
            return False
        return run.clock is None or run.clock.relative_sec_for_tick(run.clock.to_tick(sec)) < self.config.late_round_reset_min_elapsed_sec

    def _check_timer_against_clock(self, obs, run, value):
        clock, sec = run.clock, observation_time(obs)
        if clock.phase_at(sec) == "postplant" and value <= 45.0:
            obs.timer_obs["phase_display"] = "postplant"
            obs.timer_obs["alignment_status"] = "state_rejected"
            return
        if not self._activity_anchor(obs, clock.demo_round_no):
            obs.timer_obs["alignment_status"] = "state_rejected"
            return
        implied = timer_implied_tick(clock.round_meta, clock.tick_rate, value)
        delta = (implied - clock.to_tick(sec)) / clock.tick_rate
        if abs(delta) <= self.config.residual_tolerance_sec:
            if run.suspicion is not None and run.suspicion.kind != "round_change":
                self._notes.append({"video_sec": sec, "transition": "clock_conflict_revoked"})
                run.suspicion = None
            clock.absorb(sec, value)
            obs.tick, obs.time_source = clock.to_tick(sec), "observed"
            obs.timer_obs["alignment_status"], run.last_good_sec = "accepted", sec
            return
        obs.timer_obs["alignment_status"] = "state_rejected"
        kind = "backward" if delta < -self.config.jump_backward_sec else "forward" if delta > self.config.jump_forward_sec else "relocate"
        self._raise_suspicion(run, kind, obs, {"delta_sec": delta})

    def _check_raw_timer_movement(self, obs, run, value):
        if run.last_timer is None or run.demo_round_no is None:
            return
        sec = observation_time(obs)
        previous_sec, previous = run.last_timer
        if sec <= previous_sec + 1e-5:
            return
        delta = previous - value - (sec - previous_sec)
        if delta < -self.config.raw_backward_tolerance_sec:
            self._raise_suspicion(run, "backward", obs, {"raw_delta_sec": delta})
        elif delta > self.config.raw_increase_tolerance_sec:
            self._raise_suspicion(run, "forward", obs, {"raw_delta_sec": delta})

    def _round_change_moment(self, suspicion, run) -> float:
        """本次冲突已处理到的视频时刻：本条疑点内最新的实际读数。"""
        times = [observation_time(obs) for obs in (suspicion.observations or {}).values()]
        if times:
            return max(times)
        for value in (suspicion.verdict_sec, suspicion.video_sec, run.last_identity_sec):
            if value is not None:
                return float(value)
        return float(run.start_video_sec)

    def _round_change_support(self, suspicion, run):
        """收集本次冲突范围内未被撤销的实际支持（事实层，不产出放行）。

        只取疑点期间的实际读数：复用、纠字派生副本、撤销过的旧票都不累计；
        没有可核来源的读数如实记为歧义，而不是当成一票。
        """
        target = suspicion.target_round
        if target is None:
            return [], []
        collection = self._conflict_support(
            run, target=int(target), at_sec=self._round_change_moment(suspicion, run),
            suspicion=suspicion)
        suspicion.support_collection = collection
        round_frames = [round(item["video_sec"], 5) for item in collection.get("round_frames") or []]
        score_frames = [round(item["video_sec"], 5) for item in collection.get("score_candidates") or []]
        suspicion.detail["score_candidates"] = sorted(score_frames)
        suspicion.detail["round_candidates"] = sorted(round_frames)
        suspicion.detail["round_source_ambiguous"] = not collection.get("round_unambiguous", False)
        return sorted(round_frames), sorted(score_frames)

    def _round_change_supported(self, suspicion, run):
        """薄适配：本次仍有效的归属冲突是否已按统一资格消歧。

        只调用统一事实判定 ``_conflict_resolution``，不另存一套放行公式；重复
        Round 路线仍要求至少两个不同实际帧，其他独立身份证据路线按统一资格
        消歧，不为凑该函数而伪造冲突。
        """
        target = suspicion.target_round
        if target is None:
            return False
        round_frames, score_frames = self._round_change_support(suspicion, run)
        decision = self._conflict_resolution(
            run, target=int(target), at_sec=self._round_change_moment(suspicion, run),
            scope=[float(suspicion.video_sec), None], suspicion=suspicion,
            collection=suspicion.support_collection or None)
        decision["score_frames"] = list(score_frames)
        suspicion.detail["identity_support"] = {
            "round_frames": list(round_frames), "score_frames": list(score_frames),
            "round_source_ambiguous": not decision.get("round_frames") or bool(
                suspicion.detail.get("round_source_ambiguous")),
        }
        suspicion.detail["support_decision"] = deepcopy(decision)
        return bool(decision.get("resolved"))

    def _expire_round_change_suspicion(self, run, sec):
        """有限复核到期：只有本次冲突的有效身份证据能确认目标。"""
        suspicion = run.suspicion
        if suspicion is None or suspicion.kind != "round_change":
            return
        if sec - suspicion.video_sec <= self.config.boundary_window_sec:
            return
        if self._round_change_supported(suspicion, run):
            self._resolve_confirmed(run, "round_change")
            return
        # 无法证明旧钟延续时保留局部未决，并结束本轮疑点。
        self._notes.append({"video_sec": sec, "transition": "round_change_unresolved",
                            "target_round_no": suspicion.target_round,
                            "identity_support": deepcopy(suspicion.detail.get("identity_support"))})
        run.suspicion = None
        self._seal_run(suspicion.video_sec)
        self._new_run(suspicion.video_sec, classified="uncertain", reason="unresolved_boundary_range")
        self._run.round_text_notes = [deepcopy(note) for note in run.round_text_notes
                                       if note.get("video_sec", -1) >= suspicion.video_sec - 1e-5]
        for carried in self._run.observations:
            if observation_time(carried) <= sec + 1e-5:
                carried.timer_obs["alignment_status"] = "scope_deferred"

    def _jump_matches(self, kind, jump) -> bool:
        """⑦ 疑点更新：一致跳变量的方向与量级是否配得上该类疑点。

        沿用既有分档口径，不加新阈值：backward／forward 仍以各自的跳变阈值为界，
        relocate 本就是"跳得不够大到算突然跳"的那一档，只看读数是否一致。
        """
        if kind == "backward":
            return jump < 0 and abs(jump) > self.config.jump_backward_sec
        if kind == "forward":
            return jump > 0 and abs(jump) > self.config.jump_forward_sec
        return True

    def _conflict_mapping(self, run, entries):
        """⑦ 疑点更新：一组同类读数能否落在同一条固定速率映射上。

        返回这批读数相对当前钟的跳变量（秒）；读数彼此不一致、缺钟或含不可用
        读数时返回 None。只把读数本身换算成候选锚点，不读阶段结论、不借 DEM
        的局号答案——否则就成了用答案反推观测。
        """
        clock = run.clock
        if clock is None or len(entries) < 2:
            return None
        offsets = []
        for sec, obs in entries:
            if not _timer_usable(obs):
                return None
            implied = timer_implied_tick(clock.round_meta, clock.tick_rate, float(obs.timer_obs["timer_sec"]))
            offsets.append(implied - float(sec) * clock.tick_rate)
        center = statistics.median(offsets)
        if not all(abs(offset - center) / clock.tick_rate <= self.config.residual_tolerance_sec
                   for offset in offsets):
            return None
        return (center - float(clock.offset_tick)) / clock.tick_rate

    def _update_suspicion(self, run, suspicion, kind, entries, jump):
        """⑦ 疑点更新：异类读数自己构成一致跳变时，把疑点改判为那一类。

        旧类别、旧目标与它已累积的观测只作留档（``detail['superseded']``），新的
        观测累积从这批读数起算，之后仍走既有的 ``_consistent_suspicion``／
        ``_resolve_confirmed`` 判定：不预设回放、不改写任何确认身份、不动进度。
        """
        superseded = {"kind": suspicion.kind, "target_round": suspicion.target_round,
                      "video_sec": suspicion.video_sec, "readings": sorted(suspicion.observations),
                      "contradictions": len(suspicion.detail.get("contradictions") or [])}
        detail = {key: value for key, value in suspicion.detail.items() if key != "contradictions"}
        detail.setdefault("superseded", []).append(superseded)
        suspicion.detail = detail
        suspicion.kind = kind
        suspicion.video_sec = min(sec for sec, _ in entries)
        suspicion.observations = {sec: obs for sec, obs in entries}
        suspicion.conflicts = {}
        suspicion.verdict, suspicion.verdict_sec = "updated", max(sec for sec, _ in entries)
        self._notes.append({
            "video_sec": suspicion.video_sec, "transition": "suspicion_updated",
            "previous_kind": superseded["kind"], "kind": kind, "jump_sec": jump,
            "readings": [{"video_sec": sec,
                          **({"timer_sec": float(obs.timer_obs["timer_sec"])} if _timer_usable(obs) else {})}
                         for sec, obs in entries],
            "note": "后续有效读数自己构成一致跳变，疑点改判为该类别，按新读数继续既有判定",
        })

    def _raise_suspicion(self, run, kind, obs, detail):
        sec, target = observation_time(obs), detail.get("target_round", run.demo_round_no)
        suspicion = run.suspicion
        if suspicion is None:
            suspicion = Suspicion(kind, sec, target_round=target, detail=dict(detail))
            run.suspicion = suspicion
        elif suspicion.kind == kind and suspicion.target_round == target:
            # ⑦ 疑点更新：同一疑点上又读到一条有效读数——这是支持，不是又一条
            # 待查。旧实现走到这里与首次触发无区别，``observations`` 只增不减，
            # 疑点既不被后续读数确认成结论、也不因后续读数反向撤销。
            suspicion.verdict, suspicion.verdict_sec = "support", sec
            suspicion.detail.update(detail)
        elif suspicion.kind != kind or suspicion.target_round != target:
            if kind == "round_change" and suspicion.kind in {"backward", "forward", "relocate"}:
                # 局号文字是直接证据（spec §5.1），压过走时骤降/骤升的猜测：
                # 替换弱疑点，开始 round_change 观测累积——否则 Round 6 直读
                # 被 forward 疑点的矛盾分支吞掉，重定位永不触发。
                suspicion = Suspicion(kind, sec, target_round=target, detail=dict(detail))
                run.suspicion = suspicion
            else:
                # ⑦ 疑点更新：类别不同的后续有效读数不再只往 ``contradictions``
                # 追加一行文字。同类读数攒够既有 relocate 冲突上限（不新增阈值）
                # 且落在同一条固定速率映射上、跳变量确实过阈时，疑点改判为那一
                # 类并带着这批读数继续走既有判定；否则维持原疑点，只留可截断
                # 的冲突材料。
                suspicion.conflicts[round(sec, 5)] = (kind, obs)
                same = sorted((key, item[1]) for key, item in suspicion.conflicts.items() if item[0] == kind)
                jump = (self._conflict_mapping(run, same)
                        if len(same) >= self.config.relocate_after_conflicts else None)
                if jump is not None and self._jump_matches(kind, jump):
                    self._update_suspicion(run, suspicion, kind, same, jump)
                else:
                    contradictions = suspicion.detail.setdefault("contradictions", [])
                    contradictions.append({"video_sec": sec, "kind": kind, **detail})
                    del contradictions[:-2 * self.config.relocate_after_conflicts]
                    return
        suspicion.observations[round(sec, 5)] = obs
        self.observer.request_timer_dense(sec + self.config.interval_sec)
        if kind == "round_change":
            self.observer.request_round_text_read(sec + self.config.interval_sec)
        minimum = (self.config.relocate_after_conflicts if kind == "relocate" else
                   max(self.config.boundary_confirm_samples, self.config.reset_confirm_samples)
                   if kind == "backward" and run.last_timer is not None
                   and run.last_timer[1] <= self.config.reset_low_sec
                   and float(obs.timer_obs.get("timer_sec") or 0) >= self.config.reset_high_sec
                   else self.config.boundary_confirm_samples)
        if sec - suspicion.video_sec > self.config.boundary_window_sec:
            suspicion.detail["confirmation_window_elapsed"] = True
        if kind == "round_change" and self._round_change_supported(suspicion, run):
            self._resolve_confirmed(run, kind)
        elif len(suspicion.observations) >= max(2, minimum) and self._consistent_suspicion(suspicion, run):
            self._resolve_confirmed(run, kind)

    def _consistent_suspicion(self, suspicion, run):
        number = suspicion.target_round
        if number not in self._demo_round_set:
            return False
        if suspicion.kind == "round_change":
            return self._round_change_supported(suspicion, run)
        anchors = [obs for obs in suspicion.observations.values()
                   if self._activity_anchor(obs, number, write_phase=False)]
        if len(anchors) < 2:
            return False
        if suspicion.kind in {"backward", "forward"} and self._run.clock is not None:
            run = self._run
            # ⑦ 第二刀：``suspicion.observations`` 的键是 round(sec, 5)，与观测的真实
            # 时刻差不到 1e-5，直接用键比大小会把疑点自己的首条读数算进"之前的读数"，
            # 于是 before 取得自己（高位值），低值→高位重新计时的签名永远认不出来。
            # 这里一律换成真实时刻比较，并要求严格早于疑点首条读数。
            first_obs = min(suspicion.observations.values(), key=observation_time)
            first_sec = observation_time(first_obs)
            preceding = [reading for reading in run.observations
                         if observation_time(reading) < first_sec - 1e-5 and _timer_usable(reading)]
            if preceding:
                previous = max(preceding, key=observation_time)
                before, after = float(previous.timer_obs["timer_sec"]), float(anchors[0].timer_obs["timer_sec"])
                elapsed = run.clock.relative_sec_for_tick(run.clock.to_tick(first_sec))
                if before <= self.config.reset_low_sec and after >= self.config.reset_high_sec and elapsed >= self.config.late_round_reset_min_elapsed_sec:
                    # 缺 Round 的正常换局先用 DEM 后继局解释，身份保持 inferred。
                    # 下包后读数不能按活动期公式当成换局重置；交后续真实身份分界。
                    previous_c4 = previous.c4_obs or {}
                    if previous_c4.get("planted") is True or previous_c4.get("phase") == "postplant":
                        return False
                    following = [number for number in self.tables.rounds_ordered if number > run.demo_round_no]
                    if following:
                        suspicion.kind = "round_change"
                        suspicion.target_round = following[0]
                        suspicion.detail["round_evidence"] = "confirmed_progress_adjacent"
                        return True
        offsets = [timer_implied_tick(self._round_meta(number), self.demo.tick_rate, float(obs.timer_obs["timer_sec"]))
                   - observation_time(obs) * self.demo.tick_rate for obs in anchors]
        latest = offsets[-1]
        compatible = [(reading, offset) for reading, offset in zip(anchors, offsets)
                      if abs(offset - latest) / self.demo.tick_rate <= self.config.residual_tolerance_sec]
        if len(compatible) < 2:
            return False
        center = statistics.median(offset for _, offset in compatible)
        if not all(abs(offset - center) / self.demo.tick_rate <= self.config.residual_tolerance_sec for _, offset in compatible):
            return False
        suspicion.detail["first_suspected_video_sec"] = suspicion.video_sec
        suspicion.video_sec = min(observation_time(reading) for reading, _ in compatible)
        return True

    def _locate_boundary(self, run, suspicion, *, following_clock=None):
        if following_clock is not None:
            clock, rate = following_clock, following_clock.tick_rate
            reference = self.context.replay_return_position or self.progress
            right, compatible = suspicion.video_sec, []
            identity_frames = set()
            observations = sorted({round(observation_time(obs), 5): obs for obs in run.observations
                                   if observation_time(obs) <= right + 1e-5}.values(), key=observation_time)
            for obs in reversed(observations):
                sec, c4 = observation_time(obs), obs.c4_obs or {}
                reading, score = obs.round_text_obs or {}, obs.score_obs or {}
                if (not obs.has_frame or obs.in_gap or right - sec > self.config.gap_open_after_sec
                        or (obs.roster_state or {}).get("status") == "foreign_match"
                        or c4.get("planted") is True or c4.get("phase") == "postplant"
                        or obs.timer_obs.get("parse_status") == "conflict"
                        or _before_return_position(reference, suspicion.target_round, clock.to_tick(sec),
                                                   int(self.config.residual_tolerance_sec * rate))):
                    break
                identity = self._round_identity(obs)
                identity_no = identity.get("global_round_no") if identity.get("status") == "resolved" else None
                if identity_no is not None and identity_no != suspicion.target_round:
                    break
                if identity_no == suspicion.target_round and identity.get("independent") is True:
                    identity_frames.add(sec)
                if score.get("pair_status") == "accepted_for_alignment":
                    left_value = (score.get("left") or {}).get("value")
                    right_value = (score.get("right") or {}).get("value")
                    if left_value is not None and right_value is not None:
                        targets = self.tables.match_pair(int(left_value), int(right_value), settled=False).get("exact") or []
                        if set(targets) != {suspicion.target_round}:
                            break
                        identity_frames.add(sec)
                if _timer_usable(obs):
                    value = float(obs.timer_obs["timer_sec"])
                    implied = timer_implied_tick(clock.round_meta, rate, value)
                    if (value <= self.config.freeze_countdown_max_sec
                            or classify_tick_phase(clock.round_meta, clock.to_tick(sec)) != "in_round"
                            or abs(implied - clock.to_tick(sec)) / rate > self.config.residual_tolerance_sec
                            or (compatible and value <= compatible[-1][1])):
                        break
                    compatible.append((sec, value))
                right = sec
            preceding = [sec for sec, _ in compatible if sec < suspicion.video_sec - 1e-5]
            if len(preceding) >= 2:
                start = min(preceding)
                identity_support = sorted(sec for sec in identity_frames if start <= sec <= suspicion.video_sec)
                if not identity_support:
                    return self._locate_boundary(run, suspicion)
                suspicion.detail["clock_backfill"] = {
                    "range": [start, suspicion.video_sec], "mapping": clock.as_mapping(),
                    "independent_timer_frames": len(preceding),
                    "unique_identity_frames": identity_support,
                }
                return start, start
        right = suspicion.video_sec
        left = run.last_good_sec if run.last_good_sec is not None else run.last_identity_sec
        if left is None or left >= right:
            return right, right
        reread = getattr(self.observer, "reread_observation", None)
        resolution = self.config.interval_sec + 0.05
        while right - left > resolution and suspicion.rereads < self.config.max_rereads_per_suspicion:
            target_sec = (left + right) / 2.0
            known = [reading for reading in self._all_observations.values()
                     if left + 1e-5 < observation_time(reading) < right - 1e-5]
            reading = min(known, key=lambda reading: abs(observation_time(reading) - target_sec)) if known else None
            identity = self._round_identity(reading) if reading is not None else {}
            identity_no = identity.get("global_round_no") if identity.get("status") == "resolved" else None
            if reading is None or (not _timer_usable(reading) and identity_no is None):
                if reread is None:
                    break
                read_sec = observation_time(reading) if reading is not None else target_sec
                reading = reread(read_sec, original=reading)
                suspicion.rereads += 1
            if reading is None:
                break
            sec = observation_time(reading)
            if not left + 1e-5 < sec < right - 1e-5:
                break
            self._all_observations[round(sec, 5)] = reading
            for index, previous in enumerate(run.observations):
                if abs(observation_time(previous) - sec) <= 1e-5:
                    run.observations[index] = reading
                    break
            else:
                run.observations.append(reading)
            identity = self._round_identity(reading)
            number = identity.get("global_round_no") if identity.get("status") == "resolved" else None
            if suspicion.kind == "round_change" and number == run.demo_round_no:
                left = sec
            elif suspicion.kind == "round_change" and number == suspicion.target_round:
                right = sec
            elif _timer_usable(reading) and run.clock is not None:
                implied = timer_implied_tick(run.clock.round_meta, run.clock.tick_rate, float(reading.timer_obs["timer_sec"]))
                if abs(implied - run.clock.to_tick(sec)) / run.clock.tick_rate <= self.config.residual_tolerance_sec:
                    left = sec
                else:
                    right = sec
            else:
                break
        if right - left <= resolution:
            return right, right
        return left, right

    def _record_resolved_basis(self, run, suspicion, evidence, allowed) -> None:
        """冲突解决后登记新依据：只记本次实际支持与作用范围，不洗早段来源。"""
        target = suspicion.target_round
        if target is None:
            return
        basis = None
        if evidence in {"score", "score_pair"}:
            basis = self._score_identity_basis(run, int(target), at_sec=float(suspicion.video_sec),
                                               pair=(suspicion.detail or {}).get("observed_pair"))
        if basis is None:
            basis = self._latest_round_basis(run, int(target), at_sec=self._round_change_moment(suspicion, run))
        if basis is None:
            self._notes.append({"video_sec": float(suspicion.video_sec), "transition": "qualification_record_missing",
                                "target_round_no": int(target),
                                "note": "冲突已消歧但当前无带来源依据可登记，按未过复核保留"})
            return
        self._record_identity_basis(run, basis, review="pass" if allowed else "pending",
                                    reason="identity_conflict_resolved" if allowed else "identity_conflict_unresolved",
                                    at_sec=float(suspicion.video_sec))

    def _resolve_confirmed(self, run, kind):
        suspicion = run.suspicion
        kind = suspicion.kind
        if (run.score_jump_pending and suspicion.target_round == run.score_jump_pending["round_no"]
                and suspicion.detail.get("round_evidence", run.round_evidence) != "round_text"):
            suspicion.detail["round_evidence"] = "score_pair"
        following_clock = None
        if (kind == "round_change" and run.reason == "waiting_playback_confirmation"
                and not run.identity_conflict and self.context.playback_state != "replay"):
            for start, end, clock in self._boundary_clocks:
                if (clock.demo_round_no == suspicion.target_round
                        and start - 1e-5 <= suspicion.video_sec < end
                        and end <= self.end_sec + 1e-5):
                    following_clock = clock
                    break
        low, high = self._locate_boundary(run, suspicion, following_clock=following_clock)
        backfill = suspicion.detail.get("clock_backfill")
        evidence = suspicion.detail.get("round_evidence", run.round_evidence)
        previous_round = run.demo_round_no
        prior_identity_frames = set(run.direct_round_frames.get(previous_round, {}))
        prior_identity_frames.update(run.score_target_frames.get(previous_round, set()))
        has_prior_identity_support = any(
            frame_sec < suspicion.video_sec - 1e-5 for frame_sec in prior_identity_frames)
        if (not backfill and kind == "round_change" and run.round_status != "confirmed"
                and (run.clock is None or run.clock.anchor_count < 2)
                and len(run.direct_round_frames.get(previous_round, {})) <= 1
                and not has_prior_identity_support):
            # 入口孤立错号没有抬高过进度，后续明确身份可以修正整个连续范围。
            run.suspicion, run.clock, run.builders = None, None, {}
            run.demo_round_no = run.strong_round = suspicion.target_round
            allowed = self._confirmation_allowed(run, suspicion.target_round, evidence, sec=suspicion.video_sec)
            run.round_status, run.round_evidence = ("confirmed" if allowed else "inferred"), evidence
            if (allowed and evidence in {"score", "score_pair"} and run.score_jump_pending
                    and run.score_jump_pending["round_no"] == suspicion.target_round):
                run.score_jump_pending = None
            self._record_resolved_basis(run, suspicion, evidence, allowed)
            self._seed_clock(run)
            self._notes.append({"video_sec": run.start_video_sec, "transition": "isolated_entry_identity_corrected",
                                "support_decision": deepcopy(suspicion.detail.get("support_decision")),
                                "identity_support": deepcopy(suspicion.detail.get("identity_support"))})
            return
        reference = deepcopy(self.progress)
        if (reference.round_no is None and run.clock is not None and run.round_status == "confirmed"
                and run.clock.anchor_count >= 2 and not (run.score_jump_pending
                and run.score_jump_pending["round_no"] == run.demo_round_no)):
            sec = run.last_good_sec if run.last_good_sec is not None else low
            reference = ConfirmedProgress(run.demo_round_no, run.clock.to_tick(sec), sec, run.round_evidence)
        run.suspicion = None
        self._seal_run(low)
        if backfill:
            run.clock = None
            for number, frames in run.score_target_frames.items():
                run.score_target_frames[number] = {sec for sec in frames if sec < low - 1e-5}
        if high > low + 1e-5:
            self._new_run(low, classified="uncertain", reason="unresolved_boundary_range")
            self._seal_run(high)
        if kind == "backward" and reference.round_no is not None:
            self.context.replay_return_position, self.context.playback_state = reference, "replay"
        classified = "replay" if self.context.playback_state == "replay" else None
        self._new_run(high, classified=classified, reason="replay_reanchor" if classified else "boundary_reanchor",
                      round_no=suspicion.target_round, round_evidence=evidence)
        self._run.round_text_notes = [
            dict(note, status="confirmed") if note.get("round_no") == suspicion.target_round
            and (note.get("round_identity") or {}).get("status") == "resolved" else deepcopy(note)
            for note in run.round_text_notes if note["video_sec"] >= high
        ]
        if backfill:
            self._run.reason = "clock_backfilled_in_continuous_range"
            for obs in self._run.observations:
                obs.timer_obs.pop("phase_display", None)
                score = obs.score_obs or {}
                if score.get("pair_status") == "accepted_for_alignment":
                    left, right = (score.get("left") or {}).get("value"), (score.get("right") or {}).get("value")
                    if left is not None and right is not None:
                        self._run.score_pair_reads[round(observation_time(obs), 5)] = (int(left), int(right))
                        targets = self.tables.match_pair(int(left), int(right), settled=False).get("exact") or []
                        for target in targets:
                            self._run.score_target_frames.setdefault(int(target), set()).add(
                                round(observation_time(obs), 5))
            self._adopt_clock(self._run, suspicion.target_round, deepcopy(following_clock), evidence)
            self._notes.append({"video_sec": high, "transition": "confirmed_clock_backfilled", **backfill,
                                "target_round_no": suspicion.target_round})
        else:
            self._seed_clock(self._run)
        self._notes.append({"video_sec": high, "transition": kind, "uncertain_range": [low, high],
                            "target_round_no": suspicion.target_round, "independent_frames": len(suspicion.observations),
                            "suspicion_verdict": suspicion.verdict,
                            "support_decision": deepcopy(suspicion.detail.get("support_decision")),
                            "identity_support": deepcopy(suspicion.detail.get("identity_support")),
                            "superseded_kinds": [item["kind"] for item in suspicion.detail.get("superseded") or []]})

    def _evaluate_playback(self, obs, run):
        clock, sec = run.clock, observation_time(obs)
        if (run.round_status != "confirmed" or run.suspicion is not None or run.identity_conflict
                or (run.score_jump_pending and run.score_jump_pending["round_no"] == run.demo_round_no)):
            return
        tick, tolerance = clock.to_tick(sec), int(self.config.residual_tolerance_sec * clock.tick_rate)
        if clock.anchor_count < 2:
            if self.progress.is_backward(run.demo_round_no, tick, tolerance_ticks=tolerance):
                run.classified, run.reason = "uncertain", "waiting_playback_confirmation"
            return
        if run.reason == "waiting_playback_confirmation":
            run.classified, run.reason = None, ""
        if run.first_to_pending:
            # First to 加时局比分与历史局同构，backward 判定在比分相加
            # 确认身份前不可靠——保持 waiting 而不是判 replay。
            if self.progress.is_backward(run.demo_round_no, tick, tolerance_ticks=tolerance):
                run.classified, run.reason = "uncertain", "waiting_playback_confirmation"
            return
        if self.context.playback_state != "replay" and self.progress.is_backward(run.demo_round_no, tick, tolerance_ticks=tolerance):
            self.context.replay_return_position = deepcopy(self.progress)
            self.context.playback_state = "replay"
            run.replay_reference = deepcopy(self.progress.__dict__)
            run.classified, run.reason = "replay", "confirmed_backward_seek"
            self._notes.append({"video_sec": run.start_video_sec, "transition": "replay_enter",
                                "return_position": deepcopy(self.progress.__dict__)})
        if self.context.playback_state == "replay":
            run.classified = "replay"
            self._stamp_replay_reference(run)
            # 回看期不按 timer 猜局号（回放内容天然符合旧局）；身份只由
            # 持续读取的 Round/双侧比分改写。位置比较按"局序+局内位置"。
            reference = self.context.replay_return_position
            if reference is not None and _before_return_position(
                    reference, run.demo_round_no, tick, tolerance):
                run.return_observations.clear()
                return
            for previous in run.observations:
                previous_sec = observation_time(previous)
                previous_tick = clock.to_tick(previous_sec)
                # ⑤ 回看期候选试算：只读共享观测，不写阶段结论。
                if not _timer_usable(previous) or not self._activity_anchor(previous, run.demo_round_no, write_phase=False):
                    continue
                implied = timer_implied_tick(clock.round_meta, clock.tick_rate, float(previous.timer_obs["timer_sec"]))
                if ((reference is None or not _before_return_position(
                        reference, run.demo_round_no, previous_tick, tolerance))
                        and abs(implied - previous_tick) / clock.tick_rate <= self.config.residual_tolerance_sec):
                    run.return_observations[round(previous_sec, 5)] = previous
            if len(run.return_observations) < 2:
                return
            first = min(run.return_observations)
            self._seal_run(first)
            self.context.playback_state, self.context.replay_return_position = "tracking", None
            self._new_run(first, reason="reanchored_after_replay", round_no=run.demo_round_no, round_evidence=run.round_evidence)
            self._seed_clock(self._run)
            run = self._run
            if run.clock is None:
                return
            clock, tick = run.clock, run.clock.to_tick(sec)
            self._notes.append({"video_sec": first, "transition": "replay_exit"})
        # T2.5：timer 多锚一致不证明局号——inferred（seed 猜测）时钟不得
        # 推进全局进度，否则开局错猜（astana-m3 局 4 毒化）会让真实后续局
        # 全部"倒退"成回放。进度只由合格身份与有效位置共同成立时推进；
        # 当前帧没有 accepted timer 也不影响已有钟＋新身份的位置产出。
        self._advance_confirmed_progress(run, sec)

    def _position_at(self, run, at_sec, *, purpose="causal_position") -> dict:
        """本时刻的位置资格：先要身份合格，再要同身份、已到双锚的有效位置。"""
        basis = self._ensure_identity_basis(run, at_sec=at_sec)
        if basis is None:
            return {"status": "unqualified", "reason": "no_identity_basis", "tick": None}
        qual = self._identity_qualification(run, basis, at_sec=at_sec, purpose=purpose)
        self._note_position(run, qual)
        if qual.get("status") != "qualified" or run.clock is None:
            return {"status": "unqualified", "reason": qual.get("reason"), "tick": None,
                    "available_at": qual.get("available_at")}
        return {"status": "qualified", "reason": qual.get("reason"), "clock": run.clock,
                "tick": run.clock.to_tick(float(at_sec)),
                "available_at": qual.get("available_at")}

    def _note_position(self, run, qual) -> None:
        """位置资格结果只在实际涉及位置用途时留痕，不写入身份审核表。"""
        if qual.get("purpose") != "causal_position":
            return
        key = ("position", qual.get("basis_id"), qual.get("status"), qual.get("reason"))
        if (run.noted_reviews or {}).get(key):
            return
        self._note_once(run, key, {
            "video_sec": float(qual.get("at_sec") or run.start_video_sec),
            "transition": "position_review", "basis_id": qual.get("basis_id"),
            "status": qual.get("status"), "reason": qual.get("reason"),
            "available_at": qual.get("available_at"),
            "progress_round": self.progress.round_no,
        })

    def _advance_confirmed_progress(self, run, sec) -> bool:
        """唯一进度更新门：只在身份与位置均合格的当时状态推进进度。"""
        if run.classified in {"foreign", "uncertain", "replay"} or self.context.match_state == "foreign_match":
            return False
        if run.suspicion is not None or run.identity_conflict:
            return False
        position = self._position_at(run, sec)
        if position.get("status") != "qualified":
            # 单锚沿用既有 inferred 对齐许可：只解释位置，不提升成 confirmed progress。
            return False
        before = (self.progress.round_no, self.progress.tick, self.progress.video_sec)
        self.progress.update(run.demo_round_no, position["tick"], sec,
                             (run.identity_basis or {}).get("kind") or run.round_evidence)
        after = (self.progress.round_no, self.progress.tick, self.progress.video_sec)
        if before == after:
            return False
        run.progress_events.append({
            "target_round": run.demo_round_no, "tick": position["tick"],
            "clock_alignment": position.get("alignment") or (run.clock.alignment if run.clock else None),
            "position_video_sec": float(sec), "available_at": float(position.get("available_at") or sec),
            "basis_id": (run.identity_basis or {}).get("basis_id"),
            "clock_id": run.clock.as_mapping() if run.clock is not None else None,
            "progress_before": {"round_no": before[0], "tick": before[1], "video_sec": before[2]},
            "progress_after": {"round_no": after[0], "tick": after[1], "video_sec": after[2]},
        })
        return True

    def _settle_waiting_before_replay(self) -> None:
        """⑦ 第三刀：把紧邻已成立回放之前的等待段收束进该回放。

        ``waiting_playback_confirmation`` 只说明"当前还不能判"——位置比较给出
        后退、但判定依据不足。它本身没有解除路径，一旦后面的读数把回放坐实，
        这几秒就会永远挂在 uncertain，而画面内容其实属于那段回看（m3
        3577–3582 是高光回看开头，紧随其后的 3582–3591 已判 replay）。

        收束只做一件事：等待段的读数与紧邻的后方回放段之间**没有**任何已成立
        的实况或未决疑点隔断，且该回放段的返回位置不比等待段更靠后时，把等待
        段并入回放。不做无条件吞并——没有后方回放、中间隔着实况段、或返回位置
        对不上的等待段一律原样保留为 uncertain。
        """
        runs = self._runs
        for index, run in enumerate(runs):
            if run.classified != "uncertain" or run.reason != "waiting_playback_confirmation":
                continue
            # 连续等待段一起收束：先跨过与之相连的其他等待段，再看后方是不是已
            # 成立的回放。中间夹着实况／未决疑点的等待段仍原样保留。
            cursor = index + 1
            while (cursor < len(runs) and runs[cursor].classified == "uncertain"
                   and runs[cursor].reason == "waiting_playback_confirmation"):
                cursor += 1
            if cursor >= len(runs):
                continue
            following = runs[cursor]
            if following.classified != "replay":
                continue
            # 区间接缝必须连续：中间夹了空白（没识别的帧）就不当同一段内容收束。
            edges = [runs[position].start_video_sec for position in range(index + 1, cursor + 1)]
            if any(edge < 0 for edge in edges):
                continue
            reference = self.context.replay_return_position
            # 返回位置比等待段更靠后的回放不解释等待段（那是另一段内容）。
            if (reference is not None and reference.video_sec is not None
                    and float(reference.video_sec) > run.end_video_sec + self.config.residual_tolerance_sec):
                continue
            settled = [runs[position] for position in range(index, cursor)]
            if any(item.score_jump_pending for item in settled):
                continue
            self._notes.append({
                "video_sec": run.start_video_sec, "transition": "waiting_settled_into_replay",
                "uncertain_range": [run.start_video_sec, following.start_video_sec],
                "round_no": run.demo_round_no, "replay_start_sec": following.start_video_sec,
                "settled_ranges": [[item.start_video_sec, item.end_video_sec] for item in settled],
                "replay_return_position": (deepcopy(reference.__dict__) if reference is not None else None),
                "note": "等待段紧邻已成立的回放且无实况隔断，随该回放收束，不再单独挂 uncertain",
            })
            for item in settled:
                item.classified, item.reason = "replay", "waiting_settled_into_replay"

    def _collect_live_independent(self, run, *, end, include_late=False, review=False):
        """收集本 run 之外的独立主线钟（含可晚到的后侧钟）及其连续性时间轴。"""
        clocks = []
        timeline = _p2_timeline(run, start=self.start_sec, end=self.end_sec,
                                segment_finish_secs=self._segment_finish_secs)
        for start, stop, item in self._boundary_clocks:
            if item is run.clock or item.anchor_count < 2:
                continue
            clocks.append((start, stop, item, timeline))
        progress = self.context.confirmed_progress
        if (progress.round_no is not None and progress.tick is not None
                and progress.video_sec is not None
                and int(progress.round_no) == int(run.demo_round_no)
                and (include_late or float(progress.video_sec) < float(run.start_video_sec) + 1e-5)):
            line = _ProgressLiveLine(progress.round_no, progress.tick,
                                     progress.video_sec, run.clock.tick_rate)
            end_sec = end if float(progress.video_sec) < float(end) else float(progress.video_sec) + 1e-3
            clocks.append((progress.video_sec, end_sec, line, timeline))
        return clocks

    def _revoke_run_live_clock(self, run, validation) -> None:
        """撤销冲突锚所在的整条候选钟线，落不确定；不改段界、不级联。"""
        run.clock = None
        run.builders = {}
        run.reason = LIVE_CLOCK_CONFLICT_REASON
        run.classified = "uncertain"
        run.live_clock_conflict = deepcopy(validation["conflicts"])
        run.live_clock_support_count = int(validation["support_count"])
        if isinstance(run.identity_basis, dict):
            run.identity_basis["review"] = "pending"
            run.identity_basis["review_reason"] = LIVE_CLOCK_CONFLICT_REASON
        for basis in (run.identity_bases or []):
            if (isinstance(basis, dict)
                    and int(basis.get("target_round") or -1) == int(run.demo_round_no)):
                basis["review"] = "pending"
                basis["review_reason"] = LIVE_CLOCK_CONFLICT_REASON
        for obs in run.observations:
            obs.tick, obs.time_source = None, "inferred"
            if _timer_usable(obs):
                obs.timer_obs["alignment_status"] = "state_rejected"

    def _validate_run_live_clock_anchors(self, run, *, end, allow_review=True) -> dict:
        """成段确认前的直播线锚校验：只借本 run 之外的独立主线钟。

        支撑钟必须满足既有主线钟来源（confirmed、anchored、多锚、无待核），
        覆盖缺失时按本轮 25 秒上限从最近端点投影，外推须有正向连续性证据。
        候选锚本身与同段候选钟从不入支撑集。首轮缺证时只挂待复核，等独立
        钟线收集完成后、主线 confirmed 定案前复判；后侧钟线可参与复判，
        confirmed_progress 单点与 93101 类单点不算独立钟线。
        """
        result = {"checked": False, "support_count": 0, "conflicts": [], "dropped": [], "gaps": [],
                  "qualification_revoked": False, "reason": "no_independent_live_line",
                  "review_status": "none"}
        if (run.reason == LIVE_CLOCK_CONFLICT_REASON
                or (run.classified == "uncertain" and getattr(run, "live_clock_conflict", None))):
            return {"checked": True, "support_count": int(getattr(run, "live_clock_support_count", 0) or 0),
                    "conflicts": deepcopy(getattr(run, "live_clock_conflict", None) or []),
                    "dropped": [item["video_sec"] for item in (getattr(run, "live_clock_conflict", None) or [])],
                    "gaps": [], "qualification_revoked": True, "reason": LIVE_CLOCK_CONFLICT_REASON,
                    "review_status": "resolved"}
        clock = run.clock
        if clock is None or run.demo_round_no is None:
            return result
        round_meta = self._round_meta(run.demo_round_no)
        if not round_meta:
            result["reason"] = "no_round_meta"
            return result
        independent = self._collect_live_independent(run, end=end, include_late=False)
        if not independent:
            result.update(checked=True, reason="missing_independent_live_line",
                          review_status="pending" if allow_review else "none")
            if allow_review:
                run.live_clock_review = {"checked": False, "reason": "missing_independent_live_line"}
            return result
        result["checked"] = True
        pending = False
        own_anchors = sorted(float(sec) for sec in (getattr(clock, "_anchor_offsets", {}) or {}))
        for anchor_sec in own_anchors:
            timer = next((obs.timer_obs for obs in run.observations
                          if abs(observation_time(obs) - anchor_sec) <= 1e-5), None)
            if not isinstance(timer, dict) or timer.get("timer_sec") is None:
                continue
            clock_refs = list(independent)
            verdict = validate_live_clock_anchor(
                anchor_sec, float(timer["timer_sec"]), round_meta, clock.tick_rate,
                clock_refs, tolerance_sec=self.config.residual_tolerance_sec,
                max_extrapolation_sec=self.config.live_clock_extrapolation_max_sec)
            if verdict.get("support_count"):
                result["support_count"] = max(result["support_count"], int(verdict["support_count"]))
            status = verdict.get("status")
            if status in {"no_independent_live_line", "ambiguous_live_line",
                          "continuity_evidence_missing"}:
                result.setdefault("gaps", []).append({"video_sec": anchor_sec,
                                                      "reason": verdict.get("reason")})
                if allow_review and status in {"continuity_evidence_missing", "no_independent_live_line"}:
                    pending = True
            own_stage = classify_tick_phase(round_meta, timer_implied_tick(
                round_meta, clock.tick_rate, float(timer["timer_sec"])))
            if verdict.get("conflict") and own_stage != "in_round":
                verdict = dict(verdict, conflict=False, admit=False,
                               reason="freeze_state_evidence_only")
            if verdict.get("conflict"):
                result["conflicts"].append({"video_sec": anchor_sec,
                                            "timer_sec": float(timer["timer_sec"]),
                                            **verdict})
                result["dropped"].append(anchor_sec)
        if not result["conflicts"]:
            result["reason"] = "no_live_clock_conflict"
            result["review_status"] = "pending" if pending and allow_review else "none"
            if pending and allow_review:
                run.live_clock_review = {"checked": True, "reason": "continuity_evidence_missing",
                                         "anchor_secs": own_anchors}
            return result
        remaining = [sec for sec in own_anchors if sec not in result["dropped"]]
        if len(remaining) < 2:
            result["qualification_revoked"] = True
            result["review_status"] = "resolved"
        result["reason"] = LIVE_CLOCK_CONFLICT_REASON
        return result

    def _validate_run_with_independent(self, run, *, end, independent) -> dict:
        """对给定独立钟线集合执行一次完整锚校验（不改 run 状态）。"""
        result = {"checked": False, "support_count": 0, "conflicts": [], "dropped": [], "gaps": [],
                  "qualification_revoked": False, "reason": "no_independent_live_line",
                  "review_status": "none"}
        clock = run.clock
        if clock is None or run.demo_round_no is None:
            return result
        round_meta = self._round_meta(run.demo_round_no)
        if not round_meta:
            result["reason"] = "no_round_meta"
            return result
        if not independent:
            result.update(checked=True, reason="missing_independent_live_line")
            return result
        result["checked"] = True
        clock_refs = list(independent)
        own_anchors = sorted(float(sec) for sec in (getattr(clock, "_anchor_offsets", {}) or {}))
        for anchor_sec in own_anchors:
            timer = next((obs.timer_obs for obs in run.observations
                          if abs(observation_time(obs) - anchor_sec) <= 1e-5), None)
            if not isinstance(timer, dict) or timer.get("timer_sec") is None:
                continue
            verdict = validate_live_clock_anchor(
                anchor_sec, float(timer["timer_sec"]), round_meta, clock.tick_rate,
                clock_refs, tolerance_sec=self.config.residual_tolerance_sec,
                max_extrapolation_sec=self.config.live_clock_extrapolation_max_sec)
            if verdict.get("support_count"):
                result["support_count"] = max(result["support_count"], int(verdict["support_count"]))
            if verdict.get("status") in {"no_independent_live_line", "ambiguous_live_line",
                                          "continuity_evidence_missing"}:
                result.setdefault("gaps", []).append({"video_sec": anchor_sec,
                                                      "reason": verdict.get("reason")})
            own_stage = classify_tick_phase(round_meta, timer_implied_tick(
                round_meta, clock.tick_rate, float(timer["timer_sec"])))
            if verdict.get("conflict") and own_stage != "in_round":
                verdict = dict(verdict, conflict=False, admit=False,
                               reason="freeze_state_evidence_only")
            if verdict.get("conflict"):
                result["conflicts"].append({"video_sec": anchor_sec,
                                            "timer_sec": float(timer["timer_sec"]),
                                            **verdict})
                result["dropped"].append(anchor_sec)
        if not result["conflicts"]:
            result["reason"] = "no_live_clock_conflict"
            return result
        result["qualification_revoked"] = True
        result["reason"] = LIVE_CLOCK_CONFLICT_REASON
        return result

    def recheck_live_clock_reviews(self, *, all_intervals) -> dict:
        """独立钟线收集完成后、主线 confirmed 定案前的统一延后复判。

        首轮只登记待复核、不改判；复判纳入后侧独立实况钟与全部已收集锚点。
        仍缺证或证据矛盾时保留待判（不硬剔锚）；一致性成立时按冻局相位
        硬判，撤销冲突段的主线／anchored／confirmed。
        """
        summary = {"checked": 0, "rechecked": 0, "revoked": 0, "pending": 0, "reviews": []}
        by_segment = defaultdict(list)
        for interval in all_intervals:
            by_segment[int(interval.source_segment_no)].append(interval)
        for run in self._runs:
            if run.live_clock_review is None:
                continue
            summary["checked"] += 1
            sibling_clocks = []
            for interval in by_segment.get(int(self.source_segment_no), []):
                clock = getattr(interval, "clock", None)
                if clock is None or clock is run.clock:
                    continue
                if (interval.playback != "mainline" or interval.round_status != "confirmed"
                        or clock.anchor_count < 2):
                    continue
                sibling_clocks.append((interval.start_sec, interval.end_sec, clock,
                                       _p2_timeline(run, start=self.start_sec, end=self.end_sec,
                                                    segment_finish_secs=self._segment_finish_secs)))
            external = [(start, stop, item,
                         _p2_timeline(run, start=self.start_sec, end=self.end_sec,
                                      segment_finish_secs=self._segment_finish_secs))
                        for start, stop, item in self._boundary_clocks if item is not run.clock]
            independent = self._collect_live_independent(run, end=run.end_video_sec or self.end_sec,
                                                         include_late=True)
            candidates = []
            for item in external + sibling_clocks + independent:
                if all(item[2] is not existing[2] for existing in candidates):
                    candidates.append(item)
            if not candidates:
                record = {"source_segment_no": self.source_segment_no,
                          "range": [run.start_video_sec, run.end_video_sec],
                          "status": "pending", "reason": "no_independent_live_line_after_collection"}
                summary["reviews"].append(record)
                summary["pending"] += 1
                continue
            validation = self._validate_run_with_independent(run, end=run.end_video_sec or self.end_sec,
                                                                  independent=candidates)
            record = {"source_segment_no": self.source_segment_no,
                      "range": [run.start_video_sec, run.end_video_sec],
                      "status": "resolved" if validation["conflicts"] else "pending",
                      "support_count": validation["support_count"],
                      "conflicts": deepcopy(validation["conflicts"])}
            summary["reviews"].append(record)
            summary["rechecked"] += 1
            if validation["conflicts"]:
                self._revoke_run_live_clock(run, validation)
                summary["revoked"] += 1
            else:
                summary["pending"] += 1
        return summary

    def _m2_feasibility_check(self, run, *, end) -> dict:
        """M2 可行域排除性检查：候选「局号＋钟型＋映射」的普通局内钟下界检验。

        只检验候选钟线交付的 in_round 读数；冻局/下包/结算阶段 not_applicable。
        前提不成立（局元数据缺失、字段不明）记 unavailable，其他门继续。
        执法关闭时仅留痕；开启时由 _build_intervals 据此撤销主线资格。
        """
        from sbmachine.perception.auto_line.feasibility import FeasibilityConfig, m2_check_candidates
        clock = run.clock
        config = FeasibilityConfig(
            m2_enabled=bool(getattr(self.config, "m2_enabled", True)),
            m2_enforcement=bool(getattr(self.config, "m2_enforcement", False)),
            m2_q_max=float(getattr(self.config, "m2_q_max", 1.0)),
            m2_display_err_sec=float(getattr(self.config, "m2_display_err_sec", 1.0)),
            m2_tick_err_ticks=float(getattr(self.config, "m2_tick_err_ticks", 1.0)),
            m2_min_conflict_reads=int(getattr(self.config, "m2_min_conflict_reads", 1)),
        )
        empty = {"gate": "m2_feasibility", "checked": False, "excluded": False,
                 "unavailable_reason": "no_candidate_clock"}
        if not config.m2_enabled or clock is None or run.demo_round_no is None:
            return empty
        round_meta = self._round_meta(run.demo_round_no)
        mapped_tick_by_sec: dict = {}
        reading_sec_by_sec: dict = {}
        for obs in run.observations:
            sec = round(observation_time(obs), 5)
            if not obs.timer_parsed or obs.timer_obs.get("timer_sec") is None:
                continue
            # 用候选钟线自身的映射预测 tick；真实读数与预测分属两侧，
            # 不让观测喂给判定再自证。
            mapped_tick_by_sec[sec] = clock.to_tick(observation_time(obs))
            reading_sec_by_sec[sec] = float(obs.timer_obs["timer_sec"])
        if not mapped_tick_by_sec:
            return {**empty, "unavailable_reason": "no_qualified_timer_reads", "checked": True}
        result = m2_check_candidates(round_meta, clock.tick_rate, mapped_tick_by_sec,
                                     reading_sec_by_sec, config)
        result["enforcement"] = config.m2_enforcement
        return result

    def _m3_boundary_check(self, run, *, end) -> dict:
        """M3 局界与段内变点检查：原子片不得跨局界、段内无解释跳变成变点。

        三类触发（R2-M3/R4）：DEM 局界带与段范围的位置判定（crosses/outside）；
        in_round 读数间与时间流逝不相容的跌幅（变点）；独立比分解释指向互斥
        局集的切换（身份变化）。切点取最早可证者。执法关闭时仅留痕。
        """
        from sbmachine.perception.auto_line.round_boundary import (
            BoundaryConfig, NORMAL_ROUND_TIMER_SEC, boundary_band, boundary_conflict,
            detect_change_points, first_cut, identity_change_points,
        )
        clock = run.clock
        from sbmachine.perception.auto_line.feasibility import (
            M3QualificationConfig, m3_qualification, m3_reading_verdicts,
        )
        config = BoundaryConfig(
            m3_enabled=bool(getattr(self.config, "m3_enabled", True)),
            m3_enforcement=bool(getattr(self.config, "m3_enforcement", False)),
            m3_display_err_sec=float(getattr(self.config, "m3_display_err_sec", 1.0)),
            m3_tick_err_ticks=float(getattr(self.config, "m3_tick_err_ticks", 1.0)),
            m3_pair_slack_sec=float(getattr(self.config, "m3_pair_slack_sec", 0.0)),
        )
        q_config = M3QualificationConfig(
            m3q_enabled=bool(getattr(self.config, "m3q_enabled", True)),
            m3q_min_independent=int(getattr(self.config, "m3q_min_independent", 2)),
            m3q_adjacent_gap_sec=float(getattr(self.config, "m3q_adjacent_gap_sec", 2.5)),
            m3q_edge_margin_sec=float(getattr(self.config, "m3q_edge_margin_sec", 1.0)),
        )
        result: dict = {"gate": "m3_boundary", "checked": False, "cut_sec": None,
                        "trigger": None, "m3_qualification": None}
        if not config.m3_enabled or clock is None or run.demo_round_no is None:
            result["unavailable_reason"] = "no_candidate_clock"
            return result
        round_meta = self._round_meta(run.demo_round_no)
        mapped_tick_by_sec: dict = {}
        reading_sec_by_sec: dict = {}
        for obs in run.observations:
            if not obs.timer_parsed or obs.timer_obs.get("timer_sec") is None:
                continue
            sec = round(observation_time(obs), 5)
            mapped_tick_by_sec[sec] = clock.to_tick(observation_time(obs))
            reading_sec_by_sec[sec] = float(obs.timer_obs["timer_sec"])
        # 局界带：用候选钟线的实际投影（含锚偏移）；映射残差入区间宽度。
        # 该投影只用于「本候选局的活动段终点是否落在段内」的存在性判定，
        # 不把受质疑外推线的投影当切分真值——真值由变点/身份证据定位（R2-M3）。
        band = boundary_band(round_meta, clock.tick_rate,
                             residual_tolerance_sec=float(self.config.residual_tolerance_sec),
                             display_err_sec=config.m3_display_err_sec,
                             tick_err_ticks=config.m3_tick_err_ticks)
        if band.get("usable"):
            # to_video_time(tick)：锚定直线的逆变换——把 DEM tick 换回视频时间；
            # 投影含锚偏移与映射残差。提前终局局（display_horizon_beyond_end_tick_
            # early_round_end）为单边带：b− 推导前提不成立，显式保持 None，
            # 不产出倒置区间（E2 勘误；判定只用 b+，不受影响）。
            b_plus = clock.to_video_time(int(round_meta["end_tick"] + config.m3_tick_err_ticks))
            if band.get("band_shape") == "plus_only":
                band = {**band, "b_minus_sec": None, "b_plus_sec": round(b_plus, 4),
                        "projection": "candidate_clock"}
            else:
                b_minus = clock.to_video_time(int(round_meta["freeze_end_tick"]
                                                + (NORMAL_ROUND_TIMER_SEC - 1.0 - config.m3_display_err_sec) * clock.tick_rate))
                band = {**band, "b_minus_sec": round(b_minus, 4), "b_plus_sec": round(b_plus, 4),
                        "projection": "candidate_clock"}
        boundary = boundary_conflict(run.start_video_sec, end, band)
        changes = detect_change_points(run.observations, mapped_tick_by_sec=mapped_tick_by_sec,
                                       reading_sec_by_sec=reading_sec_by_sec,
                                       round_meta=round_meta, config=config)
        identity = identity_change_points(run.score_states, None)
        cut, trigger = first_cut(boundary, changes, identity)
        # RG 第三轮拆分 A（sol-rg2 Q2）：不切分的资格结论。自读原始读数判定，
        # 不消费 M1/M2 结论，也不把切点/单锚/单条残差当证明；作用范围就是本
        # 候选片自身范围，不外扩。结论与切点各自独立产出，互不替代。
        reads = m3_reading_verdicts(
            round_meta, clock.tick_rate, mapped_tick_by_sec, reading_sec_by_sec,
            display_err_sec=float(config.m3_display_err_sec),
            tick_err_ticks=float(config.m3_tick_err_ticks),
            residual_median_sec=float(getattr(clock, "residual_median_sec", 0.0) or 0.0))
        delivery = run.delivery_basis if isinstance(run.delivery_basis, dict) else {}
        inherited = bool(delivery.get("clock_from") is not None
                         or delivery.get("kind") in {"continuity_with_following_mainline",
                                                     "replay_reanchor"})
        own_support = sorted(float(sec) for number, frames in (run.score_target_frames or {}).items()
                             if run.demo_round_no is not None and int(number) == int(run.demo_round_no)
                             for sec in frames)
        result.update({"checked": True, "boundary": boundary, "change_points": changes,
                       "identity_change": identity, "cut_sec": cut, "trigger": trigger,
                       "reading_verdicts": reads,
                       "m3_qualification": m3_qualification(
                           [run.start_video_sec, end],
                           identity_change=identity,
                           identity_states=run.score_states,
                           own_identity_secs=own_support,
                           inherited_clock=inherited,
                           conflicting_reads=reads.get("conflicts"),
                           compatible_reads=reads.get("compatibles"),
                           anchor_count=(clock.anchor_count if clock is not None else None),
                           anchor_secs=sorted(float(item) for item in
                                              (getattr(clock, "_anchor_offsets", {}) or {})),
                           own_mapping=(run.clock is not None),
                           config=q_config),
                       "enforcement": config.m3_enforcement})
        return result

    def _m1_consistency_check(self, run, *, end) -> dict:
        """M1 读数—交付钟一致性门：区间化核对＋R3 系统性判据＋锚独立证据。

        对候选交付钟线的每条合格 in_round 读数算 O_i/P_i 区间差方向；
        块级合并后算 N/N+/N−/D/R/W；锚集合外的兼容读数为独立旁证，
        锚逐个剔除留出核验。系统性冲突执法时撤销主线资格落 uncertain。
        """
        from sbmachine.common import CS2_ROUND_DURATION_SEC
        from sbmachine.perception.auto_line.consistency import (
            ConsistencyConfig, anchor_support_report, classify_conflict,
            predicted_interval, reading_interval, segment_statistics, systematic_conflict,
        )
        from sbmachine.perception.clock import classify_tick_phase
        clock = run.clock
        config = ConsistencyConfig(
            m1_enabled=bool(getattr(self.config, "m1_enabled", True)),
            m1_enforcement=bool(getattr(self.config, "m1_enforcement", False)),
            m1_display_err_sec=float(getattr(self.config, "m1_display_err_sec", 1.0)),
            m1_tick_err_ticks=float(getattr(self.config, "m1_tick_err_ticks", 1.0)),
            m1_extrapolation_growth_sec_per_sec=float(getattr(
                self.config, "m1_extrapolation_growth_sec_per_sec", 0.0)),
            m1_supported_extrapolation_sec=float(getattr(
                self.config, "m1_supported_extrapolation_sec", 15.0)),
            m1_n_min=int(getattr(self.config, "m1_n_min", 1)),
            m1_d_min=float(getattr(self.config, "m1_d_min", 0.8)),
            m1_r_min=float(getattr(self.config, "m1_r_min", 0.2)),
            m1_w_min=float(getattr(self.config, "m1_w_min", 0.3)),
            m1_gap_sec=float(getattr(self.config, "m1_gap_sec", 8.0)),
        )
        empty = {"gate": "m1_consistency", "checked": False, "excluded": False,
                 "unavailable_reason": "no_candidate_clock"}
        if not config.m1_enabled or clock is None or run.demo_round_no is None:
            return empty
        round_meta = self._round_meta(run.demo_round_no)
        checks = []
        reading_secs_by_sec: dict = {}
        for obs in run.observations:
            if not obs.timer_parsed or obs.timer_obs.get("timer_sec") is None:
                continue
            sec = round(observation_time(obs), 5)
            reading_secs_by_sec[sec] = float(obs.timer_obs["timer_sec"])
            phase = classify_tick_phase(round_meta, clock.to_tick(observation_time(obs)))
            if phase != "in_round":
                # 冻局/下包/结算读数不适用普通局内钟预测：豁免并留痕（R3）。
                checks.append({"video_sec": sec, "verdict": "not_applicable", "phase": phase})
                continue
            o_interval = reading_interval(float(obs.timer_obs["timer_sec"]), config)
            p = predicted_interval(clock, observation_time(obs), config,
                                   normal_timer_sec=float(CS2_ROUND_DURATION_SEC))
            verdict = classify_conflict(o_interval, p["interval"])
            offset = float(obs.timer_obs["timer_sec"]) - p["predicted_sec"]
            checks.append({"video_sec": sec, "verdict": verdict,
                           "reading": float(obs.timer_obs["timer_sec"]),
                           "predicted": p["predicted_sec"], "error": p["error_sec"],
                           "offset": round(offset, 4),
                           "extrapolation": p["extrapolation_sec"],
                           "beyond_support": p["beyond_support"]})
        if not any(item["verdict"] != "not_applicable" for item in checks):
            return {**empty, "unavailable_reason": "no_qualified_timer_reads", "checked": True}
        stats = segment_statistics(
            [item for item in checks if item["verdict"] != "not_applicable"],
            start_sec=run.start_video_sec, end_sec=end, config=config)
        verdict = systematic_conflict(stats, config)
        support = anchor_support_report(clock, reading_secs_by_sec, config,
                                        normal_timer_sec=float(CS2_ROUND_DURATION_SEC))
        # 触发判定（执法裁决 E1）：多块系统性冲突与强单块冲突都可撤销当前
        # 候选映射（受控执法验收范围内、默认 uncertain 不自动定回放），
        # 但记账类别不同——产物按 category 与 statistics.N 读出实际支持量，
        # 不得凭 verdict 名宣称多块独立统计支持。
        triggered = verdict.get("category") in {"systematic_conflict",
                                                "strong_single_block_conflict"}
        return {"gate": "m1_consistency", "checked": True, "checks": checks,
                "statistics": stats, "verdict": verdict, "anchor_support": support,
                "excluded": bool(triggered), "enforcement": config.m1_enforcement}

    def _interval_qualification(self, run, *, end) -> dict:
        """区间身份资格摘要：依据、位置证明、可用时刻、作用范围与原因。"""
        self._ensure_identity_basis(run, at_sec=end)
        basis = run.identity_basis if isinstance(run.identity_basis, dict) else None
        if basis is None:
            return {"status": "no_basis", "reason": "no_identity_basis_recorded",
                    "basis_id": None, "target_round": run.demo_round_no,
                    "causal_available_at": None, "final_available_at": None,
                    "identity_first_qualified_at": None,
                    "scope": [run.start_video_sec, end], "review": None}
        qual = run.last_qualification if isinstance(run.last_qualification, dict) else {}
        clock = run.clock
        clock_proof = None
        if clock is not None and basis.get("review") == "pass":
            anchors = sorted(float(item) for item in (getattr(clock, "_anchor_offsets", {}) or {}))
            clock_proof = {"clock_id": clock.as_mapping(), "identity_basis_id": basis.get("basis_id"),
                           "anchor_secs": anchors, "anchor_count": clock.anchor_count,
                           "available_at": (max(anchors[1], float(basis.get("available_at") or anchors[0]))
                                            if len(anchors) >= 2 else None),
                           "valid_range": [run.start_video_sec, end],
                           "reused_from_clock_id": (run.delivery_basis or {}).get("clock_from")}
        causal_ok = basis.get("review") == "pass" and clock_proof is not None and \
            clock_proof.get("available_at") is not None
        return {
            "status": "qualified" if causal_ok else "pending" if basis.get("review") == "pending" else "unqualified",
            "reason": basis.get("review_reason") or qual.get("reason"),
            "basis_id": basis.get("basis_id"), "kind": basis.get("kind"),
            "target_round": basis.get("target_round"),
            "causal_available_at": clock_proof.get("available_at") if causal_ok else None,
            "final_available_at": basis.get("available_at"),
            "scope": [run.start_video_sec, end],
            "declared_scope": deepcopy(basis.get("causal_scope")),
            "review": basis.get("review"), "review_at": basis.get("review_at"),
            "identity_first_qualified_at": self._first_qualified_at(run),
            "conflict": deepcopy((run.last_qualification or {}).get("conflict")),
            "review_generation": int(run.review_generation), "input_revision": int(run.input_revision),
            "clock_proof": clock_proof,
        }

    def _causal_progress_events(self, run, *, end) -> list:
        """本 run 实际产出过的因果进度事件（不回填、不从最终区间倒推）。"""
        return [deepcopy(item) for item in (run.progress_events or [])
                if run.start_video_sec - 1e-5 <= float(item.get("available_at") or -1.0) <= end + 1e-5]

    def _playback_proof(self, run, *, end) -> dict | None:
        """本 run 的播放证明：只记自己的触发依据与返回参照，不写全场同一参照。"""
        if run.classified != "replay":
            return None
        proof = deepcopy(run.replay_proof) or {}
        return {"entered_at": run.start_video_sec, "replay_range": [run.start_video_sec, end],
                "round_no": run.demo_round_no,
                "return_position": deepcopy(proof.get("return_position") or run.replay_reference),
                "backward_evidence": proof or None,
                "identity_first_qualified_at": self._first_qualified_at(run)}

    def _first_qualified_at(self, run) -> float | None:
        """当前身份第一次得到 qualified 的时刻；没过过复核就是 None。"""
        if run.demo_round_no is None:
            return None
        value = (run.identity_first_qualified or {}).get(int(run.demo_round_no))
        if value is None and isinstance(run.identity_basis, dict) \
                and run.identity_basis.get("review") == "pass" \
                and int(run.identity_basis.get("target_round") or -1) == int(run.demo_round_no):
            # 从已记录帧重建的依据没走登记入口：取它自己的复核／证据时刻，写回后不再变。
            value = run.identity_basis.get("review_at")
            if value is None:
                value = run.identity_basis.get("evidence_at")
            if value is not None:
                run.identity_first_qualified[int(run.demo_round_no)] = float(value)
        return None if value is None else float(value)

    def _qualified_identity(self, run) -> bool:
        """本 run 是否带着已过复核的身份，且首次过复核不晚于本 run 结束。"""
        if run.demo_round_no is None or run.round_status != "confirmed" or run.identity_conflict:
            return False
        pending = run.score_jump_pending
        if pending is not None and int(pending["round_no"]) == int(run.demo_round_no):
            return False
        first = self._first_qualified_at(run)
        end = run.end_video_sec if run.end_video_sec is not None else self.end_sec
        return first is not None and first <= float(end) + 1e-5

    def _own_backward_proof(self, run) -> dict | None:
        """本 run 自己内容的后向证据：合格身份＋位置，倒退于返回参照。

        局号早于参照局即为后向；同局要本 run 范围内至少两个计时锚把位置定在参照
        之前。范围外的锚、冻局读数、全场状态都不算。
        """
        reference = run.replay_reference
        if not isinstance(reference, dict) or reference.get("round_no") is None:
            return None
        if not self._qualified_identity(run):
            return None
        number, ref_round = int(run.demo_round_no), int(reference["round_no"])
        base = {"return_position": deepcopy(reference), "round_no": number,
                "identity_basis_id": (run.identity_basis or {}).get("basis_id"),
                "identity_first_qualified_at": self._first_qualified_at(run)}
        if number < ref_round:
            return {**base, "kind": "earlier_round_identity"}
        if number > ref_round or run.clock is None or reference.get("tick") is None:
            return None
        clock, end = run.clock, run.end_video_sec
        anchors = sorted(float(item) for item in (getattr(clock, "_anchor_offsets", {}) or {})
                         if run.start_video_sec - 1e-5 <= float(item) < float(end) - 1e-5)
        if len(anchors) < 2:
            return None
        tolerance = int(self.config.residual_tolerance_sec * clock.tick_rate)
        tick = clock.to_tick(anchors[-1])
        if int(tick) >= int(reference["tick"]) - tolerance:
            return None
        return {**base, "kind": "same_round_position_backward", "anchor_secs": anchors,
                "position_tick": int(tick)}

    def _continuity_identity_deferred(self, run) -> bool:
        """冻局尾段的身份形态：段内已确认同局身份，只是首次过复核晚于段尾。

        冻局最后几秒读不出合格依据，身份要等冻局结束后的 Round／比分才过复核；
        回封口把边界倒回到段尾时，``_qualified_identity`` 的「复核不晚于段尾」
        一条把这类段判成不合格。spec §3.2 第 3 条的连续性交付不看这条：身份本身
        已确认（confirmed、无冲突、无待核）即可，缺口由紧随的同局合格主线补上。
        """
        if run.demo_round_no is None or run.round_status != "confirmed" or run.identity_conflict:
            return False
        pending = run.score_jump_pending
        if pending is not None and int(pending["round_no"]) == int(run.demo_round_no):
            return False
        return (run.identity_basis or {}).get("review") == "pass"

    def _timer_fit_on_clock(self, obs, clock) -> str | None:
        """一条计时读数放到这口钟上说不说得通：fits／contrary／None（不判）。

        先按钟给这一秒定位，再看读数；不按读数的值去猜它属于哪个阶段。
        - 位置在冻局结束之前（局间、暂停、冻局）：屏幕上的倒计时必须在冻局结束前
          走完，读数大于「距冻局结束的秒数」即相悖，等于它即相容，小于它不判
          （暂停倒计时先于冻局走完）。
        - 位置在局内、下包之前：读数须等于局内应有的计时。
        - 下包之后、局结束之后，以及离这几条界线不到一个容差的位置：不判。
        """
        if not _timer_usable(obs):
            return None
        meta, rate = clock.round_meta, float(clock.tick_rate)
        slack = float(self.config.residual_tolerance_sec)
        value = float(obs.timer_obs["timer_sec"])
        tick = float(clock.to_tick(observation_time(obs)))
        ahead = (float(freeze_end_tick(meta)) - tick) / rate
        if ahead >= -slack:
            shown = math.ceil(max(ahead, 0.0))
            if abs(value - shown) <= slack:
                return "fits"
            if value <= shown + slack:
                return None
            return "contrary" if ahead > slack else None
        if any(classify_tick_phase(meta, tick + shift * slack * rate) != "in_round"
               for shift in (-1.0, 0.0, 1.0)):
            return None
        fits = abs(timer_implied_tick(meta, rate, value) - tick) / rate <= slack
        return "fits" if fits else "contrary"

    def _timer_fits_on_clock(self, run, clock) -> tuple[int, int]:
        """本 run 的计时读数放到这口钟上：相容条数、相悖条数。"""
        verdicts = [self._timer_fit_on_clock(obs, clock) for obs in run.observations]
        return verdicts.count("fits"), verdicts.count("contrary")

    def _continuity_with_following(self, run, following) -> bool:
        """改判后的那一段能否沿连续性交主线：接边、同身份、后段是合格主线，
        段内计时读数在后段的钟上至少一条相容、没有相悖。"""
        if following is None or following.classified is not None or following.clock is None:
            return False
        if abs(float(following.start_video_sec) - float(run.end_video_sec)) > 0.05:
            return False
        if (following.demo_round_no is None or run.demo_round_no is None
                or int(following.demo_round_no) != int(run.demo_round_no)):
            return False
        if not self._qualified_identity(following) or following.suspicion is not None:
            return False
        pending = run.score_jump_pending
        if run.suspicion is not None or run.identity_conflict or pending is not None:
            return False
        # 交主线只看无相悖（Q2 裁决删 fits>0 门槛）；相容计数仍记 delivery_basis 留痕。
        # 旧写法按读数的值推局内位置，推到下包后／局后的读数直接跳过，回放里的
        # 局内计时（值恰好落在这一局下包之后）因此不算相反证据。
        fits, contrary = self._timer_fits_on_clock(run, following.clock)
        return contrary == 0

    def _audit_replay_runs(self) -> None:
        """回放审计：判回放必须指得到一份合格的后向依据；全场回放态不是默认值。

        三种依据：本 run 自己的合格身份＋位置倒退；时间上紧接一条有后向依据的回放
        且自己没有合格身份；等待段并入其后已证实的回放。都没有的回放改判——带着
        不在返回参照之前的合格身份、与随后的同身份合格主线接边且无相反证据的沿
        连续性交主线，其余落不确定。没有位置资格只能得出不确定，不能得出回放。
        """
        runs = [run for run in self._runs
                if run.end_video_sec is not None and run.end_video_sec > run.start_video_sec + 1e-5]
        proofs: dict[int, dict] = {}
        for run in runs:
            pending = run.score_jump_pending
            if (run.classified == "replay" and run.demo_round_no is not None
                    and pending is not None and int(pending["round_no"]) == int(run.demo_round_no)):
                # 未结的跳局待核压着的 run 不是回放，也不给后面的 run 当后向依据。
                run.classified, run.reason = "uncertain", "score_jump_pending_blocks_replay"
        for run in runs:
            if run.classified == "replay":
                proof = self._own_backward_proof(run)
                if proof is not None:
                    proofs[id(run)] = proof
        previous_end, previous_proof = None, None
        entry = self._entry_context.replay_last_evidence
        if isinstance(entry, dict) and entry.get("end_sec") is not None:
            previous_end, previous_proof = float(entry["end_sec"]), deepcopy(entry.get("proof"))
        slack = float(self.config.interval_sec) + 0.05
        for index, run in enumerate(runs):
            adjacent = (previous_proof is not None and previous_end is not None
                        and abs(float(run.start_video_sec) - previous_end) <= (slack if index == 0 else 0.05))
            if run.classified != "replay":
                previous_end, previous_proof = None, None
                continue
            # 身份已确认（含延后确认）的 run 不靠紧接关系继承回放，其去向由交付规则定。
            if id(run) not in proofs and adjacent and run.reason != "waiting_settled_into_replay" \
                    and not self._qualified_identity(run) \
                    and not self._continuity_identity_deferred(run):
                proofs[id(run)] = {"kind": "adjacent_to_proven_replay",
                                   "return_position": deepcopy(previous_proof.get("return_position")),
                                   "inherited_from": {key: deepcopy(previous_proof.get(key))
                                                      for key in ("kind", "round_no", "identity_basis_id")},
                                   "round_no": run.demo_round_no}
            previous_proof = proofs.get(id(run))
            previous_end = float(run.end_video_sec) if previous_proof is not None else None
        for index in range(len(runs) - 1, -1, -1):
            run = runs[index]
            following = runs[index + 1] if index + 1 < len(runs) else None
            if run.classified != "replay" or id(run) in proofs:
                continue
            if (run.reason == "waiting_settled_into_replay" and following is not None
                    and id(following) in proofs
                    and abs(float(following.start_video_sec) - float(run.end_video_sec)) <= 0.05):
                proofs[id(run)] = {"kind": "settled_into_following_replay",
                                   "return_position": deepcopy(proofs[id(following)].get("return_position")),
                                   "inherited_from": {key: deepcopy(proofs[id(following)].get(key))
                                                      for key in ("kind", "round_no", "identity_basis_id")},
                                   "round_no": run.demo_round_no}
                continue
            was_reason = run.reason
            qualified = self._qualified_identity(run)
            # 冻局尾段（spec §3.2 第 3 条）：身份在段内已 confirmed、无冲突无待核，
            # 只是首次过复核的时刻落在段尾之后（冻局期间读不出合格依据），比 spec
            # 的连续性交付口径严。紧随的同局合格主线已证同一身份时，这类段同样
            # 允许沿连续性交主线；位置资格的缺口由后段身份补上，留痕不改判依据。
            deliverable = qualified or self._continuity_identity_deferred(run)
            if deliverable and self._continuity_with_following(run, following):
                run.classified, run.reason = None, "continuity_with_following_mainline"
                run.clock = deepcopy(following.clock)
                run.clock.alignment = "inferred"
                run.delivery_basis = {
                    "kind": "continuity_with_following_mainline",
                    "identity_basis_id": (run.identity_basis or {}).get("basis_id"),
                    "identity_first_qualified_at": self._first_qualified_at(run),
                    "identity_qualified_in_run": bool(qualified),
                    "timer_fits_on_following_clock": self._timer_fits_on_clock(run, following.clock)[0],
                    "following_range": [following.start_video_sec, following.end_video_sec],
                    "clock_from": following.clock.as_mapping(),
                    "was": {"classified": "replay", "reason": was_reason,
                            "return_position": deepcopy(run.replay_reference)}}
            else:
                run.classified = "uncertain"
                run.reason = ("waiting_playback_confirmation" if was_reason == "waiting_settled_into_replay"
                              else "replay_without_backward_evidence")
                run.delivery_basis = {
                    "kind": "replay_without_backward_evidence",
                    "identity_qualified": bool(qualified),
                    "identity_first_qualified_at": self._first_qualified_at(run),
                    "was": {"classified": "replay", "reason": was_reason,
                            "return_position": deepcopy(run.replay_reference)}}
            self._notes.append({"video_sec": run.start_video_sec, "transition": "replay_reclassified",
                                "range": [run.start_video_sec, run.end_video_sec],
                                "round_no": run.demo_round_no, "to": run.classified or "mainline",
                                "delivery_basis": deepcopy(run.delivery_basis),
                                "live_clock_anchor_validation": (
                                    deepcopy(run.live_clock_conflict)
                                    if getattr(run, "live_clock_conflict", None) else None)})
        for run in runs:
            run.replay_proof = proofs.get(id(run)) if run.classified == "replay" else None
        last = runs[-1] if runs else None
        if last is not None and last.classified == "replay" and last.replay_proof is not None:
            self.context.replay_last_evidence = {"end_sec": float(last.end_video_sec),
                                                 "proof": deepcopy(last.replay_proof)}
        elif runs or self.context.playback_state != "replay":
            self.context.replay_last_evidence = None

    def _seed_inferred_conflicts_following(self, run, runs, index) -> bool:
        """3.3(b)：种子猜出来的 inferred run，映射与紧随的同局 confirmed 钟矛盾。

        身份只来自种子猜测（round_evidence 不是 Round 直读／双侧比分），本段按
        inferred 导出主线时，若其后（间隔 ≤10 秒且不倒退）有一个同局、已确认、
        双锚的 confirmed 钟把同一段时间映射到明显不同的 tick（固定速率下两钟
        偏差超过残差容差），说明种子钟的局内位置立不住：不按主线导出，落不确定。
        向后扫描时跳过 inferred 同局段与 unresolved 边界空白段；遇到 classified
        非空（回放类等已定性段）或 confirmed 段即停——只有停在 confirmed＋同局
        ＋anchored＋双锚时才做矛盾判断，其余停点不判。判断只对照已确认的后段钟，
        不引入任何待核或回放逻辑。
        """
        if run.round_status != "inferred" or run.classified is not None:
            return False
        if run.round_evidence in {"round_text", "score", "score_pair"}:
            return False
        clock = run.clock
        if clock is None:
            return False
        following = None
        for candidate in runs[index + 1:]:
            if candidate.end_video_sec is None:
                continue
            if (candidate.classified is None and candidate.round_status == "inferred"
                    and candidate.demo_round_no is not None and run.demo_round_no is not None
                    and int(candidate.demo_round_no) == int(run.demo_round_no)):
                # 同局 inferred 段是同一轮种子定位的延续：跳过，继续往后找停点。
                continue
            if candidate.classified is None and candidate.round_status == "unresolved" \
                    or candidate.reason == "unresolved_boundary_range":
                # unresolved 边界空白段：不算停点，继续往后找。边界占位段出生即带
                # classified="uncertain"，按 reason 对齐，其他已定性段仍照旧停点不判。
                continue
            following = candidate
            break
        if following is None:
            return False
        if following.classified is not None:
            # 停在已定性段（回放类等）：简报口径是不判——对照钟只许未定性的
            # confirmed 主线钟，confirmed 回放段的钟不作对照。
            return False
        if (following.round_status != "confirmed" or following.demo_round_no is None
                or run.demo_round_no is None
                or int(following.demo_round_no) != int(run.demo_round_no)):
            return False
        next_clock = following.clock
        if next_clock is None or next_clock.alignment != "anchored" or next_clock.anchor_count < 2:
            return False
        if not (-0.05 <= float(following.start_video_sec) - float(run.end_video_sec) <= 10.0):
            return False
        rate = float(clock.tick_rate)
        implied = next_clock.to_tick(clock.anchor_video_sec)
        return abs(float(clock.anchor_tick) - float(implied)) / rate > self.config.residual_tolerance_sec

    def _build_intervals(self):
        self._settle_waiting_before_replay()
        self._audit_replay_runs()
        intervals = []
        # RG 修复波 F3：独立出判收集器（同一原始快照）——M3 切点与 M1/M2 结论
        # 全部收拢后由合成层一次执法；禁止结果回送三门再判。
        gate_cuts: list = []
        gate_verdicts: list = []
        runs = [run for run in self._runs
                if run.end_video_sec is not None and run.end_video_sec > run.start_video_sec + 1e-5]
        for index, run in enumerate(runs):
            end = run.end_video_sec
            if end <= run.start_video_sec + 1e-5:
                continue
            clock = run.clock
            run.observations = list({round(observation_time(obs), 5): obs for obs in run.observations}.values())
            # ⑦ 第三刀：导出沿用收束后的播放判断。"有 clock 就默认 mainline"会把
            # 尚未定性的段当成实况交付（旧实现正是这里无条件补 mainline）。这里
            # 要求同时满足：钟存在、无身份冲突、无未决疑点、边界没有留下待定位缺口
            # ——才在没有显式分类时按实况导出。身份为 inferred 但映射成立、无待定
            # 判定的段（single_anchor_inferred 等）仍照常按实况交付。
            undecided = (clock is None or run.identity_conflict or run.suspicion is not None
                         or run.round_status == "unresolved"
                         or run.reason == LIVE_CLOCK_CONFLICT_REASON)
            # 3.3(b)：种子猜出的 inferred run，映射与紧随的同局 confirmed 钟矛盾时
            # 不按主线导出，落不确定（判卷 §3.3(b)、§7）。
            seed_conflict = self._seed_inferred_conflicts_following(run, runs, index)
            if seed_conflict:
                undecided = True
            # RG 修复波 F3：三门对同一原始段集＋原始证据快照**独立出判**——
            # M3 只产出切点候选、M1/M2 产出结论＋证据覆盖范围；执法由本遍
            # 收束出口的合成层统一执行（gate_synthesis.synthesize_segment）。
            # 此处不再逐门就地改 undecided/切分，避免门间读取彼此执法后的结构。
            m2_feasibility = self._m2_feasibility_check(run, end=end)
            m1_consistency = self._m1_consistency_check(run, end=end)
            m3_boundary = self._m3_boundary_check(run, end=end)
            # M3 非切分资格结论的消费侧（RG 第三轮 G2 / sol-rg2 Q2）：结论由
            # M3 按冻结 schema 产出（m3_qualification），此处只消费——negated
            # 且有可核作用范围时交合成层把该范围隔离为 uncertain（不改判回放、
            # 不伪造内部切点、不动段界）；unresolved 只留痕不隔离。
            m3_qualification = m3_qualification_of(
                m3_boundary, start_sec=run.start_video_sec, end_sec=end)
            # 资格缺口记账（sol-rg2 Q2）：身份变化候选落在段界、资格结论又不足
            # 以证明该片资格无效时，如实记缺口；不隔离、不改判回放、不级联。
            m3_gap = (m3_qualification_gap(m3_check=m3_boundary, record=m3_qualification,
                                          start_sec=run.start_video_sec, end_sec=end)
                      if self.config.m3_enforcement else None)
            # sol-r9c（正向连续性证据）：覆盖优先，缺证时投影（≤25s）须有正向连续性证据；
            # 首轮缺证只挂待复核，主线 confirmed 定案前由 runner 统一复判。
            live_clock_validation = self._validate_run_live_clock_anchors(run, end=end)
            if live_clock_validation["conflicts"]:
                undecided = True
                seed_conflict = True
                self._revoke_run_live_clock(run, live_clock_validation)
            # F3 独立出判收集（sol-rg2 Q1）：门结论只带证据明细，判决作用区间
            # 由合成层的 negation_scope_of 换算——不把冲突读数跨度当判决范围。
            from sbmachine.perception.auto_line.gate_synthesis import (
                GateCut, GateVerdict, negation_scope_of, verdicts_evidence_range)
            cuts_in_run = [float(m3_boundary["cut_sec"])
                            if m3_boundary.get("cut_sec") is not None else None]
            if self.config.m3_enforcement and m3_boundary.get("cut_sec") is not None:
                gate_cuts.append(GateCut(
                    source_segment_no=self.source_segment_no,
                    cut_sec=float(m3_boundary["cut_sec"]),
                    trigger=str(m3_boundary.get("trigger") or "m3_cut"),
                    payload=deepcopy(m3_boundary)))
            if self.config.m1_enforcement and m1_consistency.get("excluded"):
                m1_verdict = GateVerdict(
                    gate="m1", source_segment_no=self.source_segment_no,
                    start_sec=run.start_video_sec, end_sec=end, triggered=True,
                    covered_range=verdicts_evidence_range(None, m1_consistency.get("checks") or []),
                    payload=deepcopy(m1_consistency))
                m1_verdict.negation_scope = negation_scope_of(
                    m1_verdict, cuts=[cut for cut in cuts_in_run if cut is not None])["scope"]
                gate_verdicts.append(m1_verdict)
            if (self.config.m3_enforcement and m3_qualification is not None
                    and m3_qualification.get("isolates")):
                gate_verdicts.append(GateVerdict(
                    gate="m3_qualification", source_segment_no=self.source_segment_no,
                    start_sec=run.start_video_sec, end_sec=end, triggered=True,
                    covered_range=tuple(m3_qualification["scope_sec"]),
                    payload=deepcopy(m3_qualification),
                    negation_scope=tuple(m3_qualification["scope_sec"])))
            if self.config.m2_enforcement and m2_feasibility.get("excluded"):
                conflicts = [(float(item.get("video_sec")), float(item.get("timer_sec", 0.0)))
                             for item in (m2_feasibility.get("conflicts") or [])]
                m2_range = ((min(s for s, _ in conflicts), max(s for s, _ in conflicts))
                            if conflicts else (run.start_video_sec, end))
                m2_verdict = GateVerdict(
                    gate="m2", source_segment_no=self.source_segment_no,
                    start_sec=run.start_video_sec, end_sec=end, triggered=True,
                    covered_range=m2_range, payload=deepcopy(m2_feasibility))
                m2_verdict.negation_scope = negation_scope_of(
                    m2_verdict, cuts=[cut for cut in cuts_in_run if cut is not None])["scope"]
                gate_verdicts.append(m2_verdict)
            playback = run.classified or ("uncertain" if undecided else "mainline")
            alignment = clock.alignment if playback == "mainline" and clock else "unresolved"
            for obs in run.observations:
                obs.tick = clock.to_tick(observation_time(obs)) if playback == "mainline" and clock else None
            qualification = self._interval_qualification(run, end=end)
            evidence = {
                "round_identity_history": deepcopy(run.round_identity_history),
                "overtime_bases": deepcopy(self.context.overtime_bases),
                "competition_rules": deepcopy(self._competition_rules),
                "round_evidence": run.round_evidence,
                "round_evidence_channel": run.round_evidence_channel,
                "anchors": clock.anchor_count if clock else 0,
                "residual_median_sec": clock.residual_median_sec if clock else None,
                "score_interpretations": run.score_interpretations, "score_conflicts": run.score_conflicts,
                "score_jump_pending": deepcopy(run.score_jump_pending),
                "score_states": deepcopy(run.score_states),
                "score_jump_conflicts": deepcopy(run.score_jump_conflicts),
                "round_text_notes": [note for note in run.round_text_notes if run.start_video_sec <= note["video_sec"] < end],
                "pending_suspicion": run.identity_conflict or (playback == "uncertain" and "boundary" in run.reason),
                "timer_accepted": sum(obs.timer_obs.get("alignment_status") == "accepted" for obs in run.observations),
                # 对账导出：本 run 内比分精确命中的独立帧时刻（秒 → 帧时刻集合）。
                # 步骤 0 里「哪一帧把疑点目标定成某局」缺的就是这份材料。
                "score_target_frames": {
                    int(number): sorted(float(sec) for sec in frames)
                    for number, frames in (run.score_target_frames or {}).items()
                },
                # 对账导出：收束时 self._runs 的逐 run 快照与进入本段时的回放返回
                # 位置、本 run 的 first_to_pending / clock.anchor_count。
                # 只读现有状态，不参与任何判定。
                "run_snapshot": {
                    "classified": run.classified, "reason": run.reason,
                    "start_video_sec": run.start_video_sec, "end_video_sec": run.end_video_sec,
                    "first_to_pending": bool(run.first_to_pending),
                    "clock_anchor_count": clock.anchor_count if clock else 0,
                    "identity_conflict": bool(run.identity_conflict),
                    "demo_round_no": run.demo_round_no, "round_status": run.round_status,
                },
                "runs_snapshot": [
                    {"classified": item.classified, "reason": item.reason,
                     "start_video_sec": item.start_video_sec, "end_video_sec": item.end_video_sec,
                     "demo_round_no": item.demo_round_no, "round_status": item.round_status}
                    for item in self._runs
                ],
                "replay_return_position": (deepcopy(self.context.replay_return_position.__dict__)
                                           if self.context.replay_return_position is not None else None),
                "playback_state_at_seal": self.context.playback_state,
                # 刀一：身份依据、位置证明、资格与重解留痕只进既有 evidence，
                # 不改四份正式产物主字段与 mapping 形状。
                "identity_basis": deepcopy(run.identity_basis),
                "clock_proof": qualification.get("clock_proof"),
                "qualification": qualification,
                "causal_progress_events": self._causal_progress_events(run, end=end),
                # M2 可行域检查留痕（影子/执法共用）：floor 推导前提、逐读数判定、
                # 冲突与不可用原因都进 evidence，供对账与标定消费。
                "m2_feasibility": m2_feasibility,
                # M1 一致性门留痕（影子/执法共用）：逐读数区间核对、R3 统计、
                # 锚独立证据与系统性判定，供对账与标定消费。
                "m1_consistency": m1_consistency,
                # M3 局界/变点检查留痕（影子/执法共用）：边界带、变点、身份变化、
                # 切点与触发原因进 evidence，供对账与标定消费。
                "m3_boundary": m3_boundary,
                # M3 非切分资格结论的规范落点（RG 第三轮；冻结 schema：
                # verdict/scope_sec/target/basis/reason）。无结论时为 null；
                # 作用范围恒为该候选片自身范围。m3_boundary 里保留同一结论的
                # 门内明细（自读读数判定）以便对账，两者同源、不各写一份。
                "m3_qualification": deepcopy(m3_boundary.get("m3_qualification")),
                # 消费侧复核（G2）：对上面同一份结论按冻结 schema 规整后的
                # 判定视图（usable/schema_ok/isolates）与缺口记账；不改写上面
                # 的产出侧原文，两者同源、可逐项对照。
                "m3_qualification_review": m3_qualification,
                "m3_qualification_gap": m3_gap,
                "live_clock_anchor_validation": live_clock_validation,
                "live_clock_review": deepcopy(run.live_clock_review),
                "playback_proof": self._playback_proof(run, end=end),
                "delivery_basis": deepcopy(run.delivery_basis),
                "review_generation": int(run.review_generation),
                "input_revision": int(run.input_revision),
                # 补充 Round 来源的实际读数与触发留痕（来源路径、几何、模型指纹、预算）。
                "cluster_round_frames": {
                    int(number): [
                        {"video_sec": float(sec), **(item or {})}
                        for sec, item in sorted(frames.items())
                    ]
                    for number, frames in (run.cluster_round_frames or {}).items()
                },
                "cluster_round_traces": [
                    {"video_sec": round(observation_time(obs), 5),
                     **deepcopy(obs.cluster_round_trace)}
                    for obs in run.observations if obs.cluster_round_trace
                ],
            }
            reason = run.reason or ("seed_inferred_conflicts_following_confirmed" if seed_conflict else
                                    "single_anchor_inferred" if alignment == "inferred" else
                                    "timer_and_round_context" if alignment == "anchored" else "no_consistent_timer_anchors")
            intervals.append(SealedInterval(
                self._interval_id_counter[0], self.source_segment_no, run.start_video_sec, end,
                run.demo_round_no, playback, alignment, clock.as_mapping() if playback == "mainline" and clock else None,
                reason, round_status=run.round_status, clock=clock,
                observations=sorted(run.observations, key=observation_time), evidence=evidence))
            self._interval_id_counter[0] += 1
        # F3 一次合成：只在有门结论/切点时介入。按原段细分最小子片、按证据
        # 范围映射结论、逐子片定资格；合成结果不回送三门（禁止反馈执法）。
        if gate_cuts or gate_verdicts:
            intervals = self._synthesize_gate_actions(intervals, gate_verdicts, gate_cuts)
        if not intervals:
            intervals.append(SealedInterval(self._interval_id_counter[0], self.source_segment_no, self.start_sec, self.end_sec,
                                            None, "uncertain", "unresolved", None, "no_usable_observations"))
            self._interval_id_counter[0] += 1
        return intervals

    def _synthesize_gate_actions(self, intervals, gate_verdicts, gate_cuts):
        """F3 执行阶段：收集切点/作用区间端点→细分子片→映射判决→逐子片定资格。

        执法开启（enforcement）时才改写 playback/round_status；影子模式只把
        合成方案写进 evidence（独立标记 f3_synthesis），零执法副作用。M3 切点
        本身不降级子片；M1/M2 结论按**候选作用区间**出判（sol-rg2 Q1：子片
        完整落入已证明否定范围才承接判决，只相交不扩大撤销），同一子片多门
        成立时执法一次、原因保留各门。
        """
        from sbmachine.perception.auto_line.gate_synthesis import (
            GateCut, GateVerdict, synthesize_segment, shadow_resynthesis_check)
        synthesized: list = []
        seg_key = self.source_segment_no
        seg_start = self.start_sec
        seg_end = self.end_sec
        # 原段资格快照：合成前 intervals 里本遍产出的原始段（不含本轮执法改动）。
        base_intervals = sorted(intervals, key=lambda item: item.start_sec)
        # 已被**门判决**否定的作用区间（仅供资格来源审计判定「来源是否已失效」；
        # 仅凭边界缺口落 uncertain 的段不算失效来源，不得当作撤销理由）。
        revoked_ranges = [tuple(float(x) for x in v.negation_scope)
                          for v in gate_verdicts if v.negation_scope]
        for base in base_intervals:
            verdicts_here = [v for v in gate_verdicts
                             if float(v.start_sec) < base.end_sec - 1e-5
                             and float(v.end_sec) > base.start_sec + 1e-5]
            cuts_here = [c for c in gate_cuts
                         if base.start_sec + 1e-5 < float(c.cut_sec) < base.end_sec - 1e-5]
            # 资格来源审计（G3/sol-rg2 Q3，通用规则）：confirmed 交付所需的来源/
            # 身份/钟型/锚支持是否仍成立；只由已失效来源继承时按通用依赖失效阻断。
            base_evidence = base.evidence or {}
            basis = base_evidence.get("identity_basis") or {}
            audit = qualification_provenance_audit(
                start_sec=base.start_sec, end_sec=base.end_sec,
                anchor_secs=(base_evidence.get("clock_proof") or {}).get("anchor_secs") or [],
                identity_frames=[float(ref["frame_sec"]) for ref in (basis.get("read_refs") or [])
                                 if isinstance(ref, dict) and ref.get("frame_sec") is not None],
                independent_support_count=int(((base_evidence.get("m1_consistency") or {})
                                               .get("anchor_support") or {})
                                              .get("independent_support_count") or 0),
                revoked_ranges=revoked_ranges,
                piece_checks=((base_evidence.get("m1_consistency") or {}).get("checks") or []),
                identity_change_cuts=((base_evidence.get("m3_boundary") or {})
                                      .get("identity_change") or {}).get("candidates") or [])
            if audit.get("blocks_delivery") and base.playback == "mainline" \
                    and (self.config.m1_enforcement or self.config.m2_enforcement
                         or self.config.m3_enforcement):
                verdicts_here = verdicts_here + [GateVerdict(
                    gate="qualification_dependency", source_segment_no=base.source_segment_no,
                    start_sec=base.start_sec, end_sec=base.end_sec, triggered=True,
                    covered_range=(base.start_sec, base.end_sec),
                    payload=deepcopy(audit), negation_scope=(base.start_sec, base.end_sec))]
            if not verdicts_here and not cuts_here:
                base.evidence["qualification_provenance_audit"] = audit
                synthesized.append(base)
                continue
            # 子片自身证据留痕：每帧合格 timer 读数的门判定。M1 的 compatible 是
            # 对候选钟的区间级肯定读数；M2 的 compatible 只是「未跌破下界」，按
            # sol-rg2 Q1 单列 floor_compatible，不作片内有效保留证据。
            observations_by_sec: dict = {}
            for verdict in verdicts_here:
                for item in (verdict.payload or {}).get("checks", []):
                    sec = item.get("video_sec")
                    name = item.get("verdict")
                    if sec is None or name == "not_applicable":
                        continue
                    key = round(float(sec), 5)
                    label = "floor_compatible" if (verdict.gate == "m2" and name == "compatible") else name
                    if observations_by_sec.get(key) in {"negative_conflict", "positive_conflict"}:
                        continue
                    if observations_by_sec.get(key) == "floor_compatible" and label == "compatible":
                        continue
                    observations_by_sec[key] = label
            # 身份证据帧位置（片内有效证据）
            identity_secs: list = []
            for verdict in verdicts_here:
                for ref in ((verdict.payload or {}).get("anchor_support", {}).get("anchor_holdout") or []):
                    sec = ref.get("anchor_video_sec")
                    if sec is not None:
                        identity_secs.append(float(sec))
            pieces = synthesize_segment(
                source_segment_no=seg_key, start_sec=base.start_sec, end_sec=base.end_sec,
                verdicts=verdicts_here, cuts=cuts_here,
                observations_by_sec=observations_by_sec,
                inherited_playback=base.playback, inherited_round_no=base.demo_round_no,
                inherited_clock=base.clock, identity_evidence_secs=identity_secs)
            # F2：链断 vs 证据失效区分留痕——本原段被切分这一事实本身不改变
            # 下游段资格；下游段若资格确实依赖被撤销的上游锚点，由其自身证据
            # 重判（门执法在下一遍原始快照出判中自然覆盖），此处只记链路事实。
            downstream_link = {
                "kind": "f2_chain_note",
                "split_in_this_segment": bool(cuts_here),
                "note": "chain_broken_by_split_is_not_downgrade_evidence; "
                        "downstream pieces keep their own evidence, re-judged only "
                        "if their support actually depended on revoked anchors",
            }
            for piece in pieces:
                revoked = piece.verdict == "uncertain" and base.playback == "mainline" \
                    and (self.config.m1_enforcement or self.config.m2_enforcement
                         or self.config.m3_enforcement)
                if revoked:
                    playback, reason = "uncertain", piece.reason
                    round_status = "unresolved"
                    clock = None  # 子片撤销不继承原段钟线
                    mapping = None
                else:
                    playback, reason = base.playback, base.reason
                    round_status = base.round_status
                    clock = base.clock
                    mapping = base.mapping
                out = SealedInterval(
                    self._interval_id_counter[0], base.source_segment_no,
                    piece.start_sec, piece.end_sec, base.demo_round_no if playback == base.playback else None,
                    playback, base.alignment if playback == base.playback else "unresolved",
                    mapping if playback == "mainline" else None,
                    reason, round_status=round_status if playback == "uncertain" else base.round_status,
                    clock=clock, observations=[obs for obs in base.observations
                                               if piece.start_sec - 1e-5 <= observation_time(obs) < piece.end_sec + 1e-5],
                    evidence={**deepcopy(base.evidence), **deepcopy(piece.evidence),
                              "qualification_provenance_audit": audit,
                              "f2_chain_note": downstream_link})
                synthesized.append(out)
                self._interval_id_counter[0] += 1
        # 只读影子检查（零执法副作用）：几何守恒为验收信号，证据密度为诊断
        shadow = shadow_resynthesis_check(
            [piece for piece in synthesized if (piece.evidence or {}).get("f3_synthesis")],
            source_segments=[{"source_segment_no": seg_key,
                              "start_sec": seg_start, "end_sec": seg_end}],
            cuts_by_segment={seg_key: [float(c.cut_sec) for c in gate_cuts
                                       if seg_start + 1e-5 < float(c.cut_sec) < seg_end - 1e-5]})
        for piece in synthesized:
            if (piece.evidence or {}).get("f3_synthesis") is not None:
                piece.evidence["f3_shadow_check"] = shadow
        return sorted(synthesized, key=lambda item: item.start_sec)

    def continuity_diagnostics(self):
        """留痕本片实际用于外推证据核实的逐秒解码时间轴。"""
        return _p2_timeline(self.observations(), start=self.start_sec, end=self.end_sec,
                            segment_finish_secs=self._segment_finish_secs)

