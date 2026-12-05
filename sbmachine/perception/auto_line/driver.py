"""run_phase2 的自动半：时长种子、邻钟回填、M3 切分判定、跳局回核、复核与出口。
本文件属自动线（实验性、不稳定），手工线不经过这里。

搬自 `sbmachine/perception/runner.py` 的 block 5（Claude spec 1.1）。包外只允许
`perception/runner.py` 里那一处惰性分发导入本包；删掉本包与那处分发分支，手工线
的 `p2_handoff.json` 逐字节不变。搬入的函数体一律原样，只改导入行与调用方；三段
编排（时长种子、邻钟回填与复核 2/3 遍＋实钟复判、自动线出口写出）由 `run_phase2`
的同名内联块原样提为函数，语句顺序不变，见各函数 docstring。Q5：
`should_sample_score_ocr` 随本文件搬；`should_sample_alignment_ocr` 留
`runner.py`（偏离 5）。`_recompute_segment`、`_raw_parse_availability` 留共享侧
`runner.py`（偏离 3），重算入口经参数由分发侧传入，本文件不反向 import runner。
"""
from __future__ import annotations

import json

from sbmachine.contracts.match import save_match
from sbmachine.perception.auto_line.aligner import (
    AutoAligner,
    _finalize_demands,
    cluster_rereads,
)
from sbmachine.perception.auto_line.duration_seed import align_segments
from sbmachine.perception.segment_alignment import observation_time


def make_score_channel(*, config, stats, start_sec):
    """比分协作者工厂（INT-C / fix001 INT-1）：自动线每段造一个 ScoreChannel。

    手工线不调用本函数——分发侧在清单分支传 `score_channel=None`，观察器因此
    不读比分、不构造 cluster 读取器。工厂留在本文件、类留在 score_channel.py，
    使 `runner.py` 不需要 import 该模块（spec 1.1 第 1 条：包外只经这一处惰性
    分发点触达本包）。
    """
    from sbmachine.perception.auto_line.score_channel import ScoreChannel

    return ScoreChannel(config=config, stats=stats, start_sec=start_sec)


def should_sample_score_ocr(
    time_sec: float,
    start_sec: float,
    *,
    consensus_frames: int,
    reset_frames_remaining: int = 0,
) -> bool:
    """旧比分采样规划（保留既有消费者；新调度见 observations.SegmentObserver）。"""
    elapsed = int(round(float(time_sec) - float(start_sec)))
    return 0 <= elapsed < max(0, int(consensus_frames)) or int(reset_frames_remaining) > 0


def seed_alignment_results(match, demo, align_config) -> list:
    """时长种子：按 P1 粗片时长与 DEM 回合时长全局对齐，给出初始建议。

    搬自 `run_phase2` 的 `if selection is None:` 分支体，语句与顺序逐句不变；
    清单分支的 `alignment_results = []` 留在分发侧。
    """
    segment_payloads = [
        {
            "start_sec": float(record.start_sec),
            "end_sec": float(record.end_sec),
            "duration_sec": float(record.end_sec) - float(record.start_sec),
        }
        for record in match.rounds
    ]
    alignment_results = align_segments(
        segment_payloads,
        demo.rounds,
        demo.tick_rate,
        video_gap_penalty=float(align_config.get("video_gap_penalty", 15.0)),
        demo_gap_penalty=float(align_config.get("demo_gap_penalty", 15.0)),
        duration_tolerance_sec=float(align_config.get("duration_tolerance_sec", 8.0)),
        onset_tolerance_sec=float(align_config.get("onset_tolerance_sec", 0.5)),
        veto_threshold=float(align_config.get("veto_threshold", 0.25)),
    )
    bound_count = sum(result.demo_round_hint is not None for result in alignment_results)
    # 进度类信息走 stdout：PowerShell 里 `2>&1 | Tee-Object` 会把 stderr 首行包成
    # NativeCommandError 并让整个管道以 1 退出，正常跑完也会被误判成失败。
    print(f"[phase2] duration seeds: {bound_count}/{len(alignment_results)} segments suggested", flush=True)
    return alignment_results


def _m3_split_pieces_between(intervals: list, lo_index: int, hi_index: int) -> bool:
    """RG 修复波 F2：两段之间是否只隔着 M3 切分子片（同原段拆出的待取证片）。

    仅因切分造成的连续性中断不构成降级依据——链断 ≠ 证据失效。
    """
    for item in intervals[lo_index + 1:hi_index]:
        if (item.evidence or {}).get("f3_synthesis") is None                 and (item.evidence or {}).get("m3_split") is None:
            return False
    return True


def _backfill_from_neighbor_clocks(intervals: list, residual_tolerance_sec: float) -> set[int]:
    """仅在两侧同局、接边且偏移相容的连续范围继承时钟。

    RG 修复波 F2：中间只隔 M3 切分子片（同一原段拆分）时仍视为连续范围——
    切分只改变被切原段，不切断下游段凭自身证据的连续继承。
    """
    from copy import deepcopy
    from sbmachine.perception.clock import timer_implied_tick

    affected = set()
    for index, interval in enumerate(intervals):
        if interval.playback != "uncertain" or interval.clock is not None:
            continue
        if (interval.evidence.get("pending_suspicion") or interval.evidence.get("score_jump_pending")
                or "boundary" in interval.reason):
            continue
        if index == 0 or index + 1 >= len(intervals):
            continue
        left, right = intervals[index - 1], intervals[index + 1]
        if any(item.playback != "mainline" or item.clock is None or item.evidence.get("score_jump_pending")
               for item in (left, right)):
            continue
        gap_left = abs(left.end_sec - interval.start_sec)
        gap_right = abs(interval.end_sec - right.start_sec)
        adjacent = gap_left <= 0.05 and gap_right <= 0.05
        if not adjacent:
            # 只隔 M3 切分子片的情形：向两侧扩展找真正的 mainline 边界对。
            lo_index, hi_index = index - 1, index + 1
            while lo_index > 0 and intervals[lo_index].playback != "mainline":
                lo_index -= 1
            while hi_index + 1 < len(intervals) and intervals[hi_index].playback != "mainline":
                hi_index += 1
            if intervals[lo_index].playback == "mainline" and intervals[hi_index].playback == "mainline"                     and _m3_split_pieces_between(intervals, lo_index, hi_index):
                left, right = intervals[lo_index], intervals[hi_index]
            else:
                continue
        if left.demo_round_no != right.demo_round_no or interval.demo_round_no not in (None, left.demo_round_no):
            continue
        clock = left.clock
        tolerance = float(residual_tolerance_sec)
        if abs(clock.offset_tick - right.clock.offset_tick) / clock.tick_rate > tolerance:
            continue
        parsed = [(observation_time(obs), float(obs.timer_obs["timer_sec"]))
                  for obs in interval.observations if obs.timer_parsed]
        if any(abs(timer_implied_tick(clock.round_meta, clock.tick_rate, value) - clock.to_tick(sec))
               / clock.tick_rate > tolerance for sec, value in parsed):
            continue
        interval.clock = deepcopy(clock)
        interval.clock.alignment = interval.alignment = "inferred"
        interval.demo_round_no = clock.demo_round_no
        interval.playback = "mainline"
        interval.mapping = interval.clock.as_mapping()
        if interval.round_status != "confirmed":
            interval.round_status = "inferred"
        interval.reason = "clock_backfilled_in_continuous_range"
        interval.evidence["round_evidence"] = interval.evidence.get("round_evidence") or "neighbor_continuity"
        for obs in interval.observations:
            obs.tick = clock.to_tick(observation_time(obs))
        affected.add(interval.source_segment_no)
    return affected


def _score_state_records(intervals):
    """按视频顺序回收本遍实际比分状态原事实（不读 playback/round_text 标签）。

    每条记录只带该状态首次出现时的共识快照与可用时刻；缺真实获胜票来源的
    状态标 ``source_available=False``，不拿 pair_votes 数字倒造原票。
    """
    records = []
    for interval in sorted(intervals, key=lambda item: item.start_sec):
        evidence = interval.evidence or {}
        basis = evidence.get("identity_basis") or {}
        round_basis = basis if basis.get("kind") == "round_text" else None
        states = evidence.get("score_states") or []
        if not states:
            records.append(None)
            continue
        for item in states:
            consensus = item.get("consensus_evidence") or {}
            read_refs = [ref for ref in consensus.get("read_refs") or [] if isinstance(ref, dict)]
            paths = {_read_path(ref) for ref in read_refs if ref.get("read_id")}
            records.append({
                "pair": list(item.get("pair") or []),
                "phase": item.get("phase") or "unknown",
                "video_sec": float(item.get("video_sec") or interval.start_sec),
                "consensus_id": consensus.get("consensus_id"),
                "vote_read_ids": list(consensus.get("vote_read_ids") or []),
                "read_refs": read_refs,
                "read_paths": paths,
                "evidence_at": float(consensus.get("evidence_at") or item.get("video_sec") or interval.start_sec),
                "source_available": bool(consensus.get("consensus_id")) and bool(read_refs),
                "round_basis_before": bool(round_basis) and float(
                    round_basis.get("available_at") or 0.0) <= float(item.get("video_sec") or 0.0) + 1e-5,
                "interval": interval,
            })
    return records


def _read_path(ref) -> tuple:
    """读数的实际读取路径：同一 ROI 来源算同一条，方法名与帧间裁剪抖动不算新路径。"""
    raw = (ref or {}).get("raw_ref") or {}
    region = raw.get("region") if isinstance(raw.get("region"), dict) else {}
    return (str((ref or {}).get("channel") or ""),
            str(region.get("roi_source") or region.get("source") or ""),
            str(region.get("label") or ""))


def _score_jump_support_from_intervals(intervals, demo, *, input_revisions=None):
    """从原比分事实回核跳局；每条支持绑定原命题、来源与可得时刻。

    只按实际共识状态变化与 DEM 局前/局后唯一顺序关系判定，不再用最终 playback
    或 round_text 标签筛材料。支持必须换到另一条有效读取路径（读数的实际裁剪／
    识别路径不同）才算独立；同路径只改数值一律未决，防止误读随真实比分前进
    形成连贯进展假象。
    """
    from sbmachine.perception.clock import RoundTables

    tables = RoundTables.build(demo.rounds)
    ordered = sorted({int(number) for number in tables.rounds_ordered
                      if int((demo.round_by_no(int(number)) or {}).get("end_tick") or 0) > 0})
    positions = {number: index for index, number in enumerate(ordered)}
    records = _score_state_records(intervals)

    def explanations(state):
        pair = tuple(state["pair"])
        result = set()
        for number in ordered:
            for phase, table in (("before", tables.before_pair), ("after", tables.after_pair)):
                if phase == "after" and state["phase"] == "in_round":
                    continue
                value = table.get(number)
                if value is None:
                    continue
                if tuple(value) == pair:
                    result.add((number, phase, False))
                if tuple(reversed(value)) == pair:
                    result.add((number, phase, True))
        return result

    conflicts = [conflict for interval in intervals
                 for conflict in interval.evidence.get("score_jump_conflicts") or []]
    pending_intervals = [(interval, interval.evidence.get("score_jump_pending")) for interval in intervals]
    support = []
    for first, later in zip(records, records[1:]):
        if first is None or later is None:
            continue
        if first["pair"] == later["pair"] or later["video_sec"] <= first["video_sec"]:
            continue
        if first["round_basis_before"] or later["round_basis_before"]:
            # 该段已有实际 Round 直读依据：比分状态不是这条跳局的独立身份来源。
            continue
        if not first["source_available"] or not later["source_available"]:
            continue
        # 另一条有效读取路径才谈得上独立；同一路径只变数值一律未决。
        independent = bool(later["read_paths"]) and bool(first["read_paths"]) and (
            later["read_paths"] != first["read_paths"])
        paths = set()
        for start in explanations(first):
            for end in explanations(later):
                start_no, start_phase, start_reversed = start
                end_no, end_phase, end_reversed = end
                distance = positions[end_no] - positions[start_no]
                expected = distance + int(end_phase == "after") - int(start_phase == "after")
                if distance < 0 or expected <= 0 or start_reversed != end_reversed:
                    continue
                valid = True
                for index in range(positions[start_no], positions[end_no] + 1):
                    current = ordered[index]
                    before, after = tables.before_pair.get(current), tables.after_pair.get(current)
                    completes_round = index < positions[end_no] or end_phase == "after"
                    if (completes_round and (before is None or after is None
                            or sorted((after[0] - before[0], after[1] - before[1])) != [0, 1])):
                        valid = False
                        break
                    if index < positions[end_no] and after != tables.before_pair.get(ordered[index + 1]):
                        valid = False
                        break
                if valid:
                    paths.add((start_no, start_phase))
        if len(paths) != 1:
            continue
        start_no = next(iter(paths))[0]
        for interval, pending in pending_intervals:
            if not pending or pending["round_no"] != start_no:
                continue
            if pending["observed_pair"] != first["pair"]:
                continue
            if not first["video_sec"] - 1e-5 <= pending["video_sec"] < later["video_sec"]:
                continue
            if any(item["round_no"] == pending["round_no"]
                   and item["observed_pair"] == pending["observed_pair"]
                   and abs(item["video_sec"] - pending["video_sec"]) <= 1e-5
                   for item in conflicts):
                continue
            support.append({
                **pending,
                "start_sec": min(interval.start_sec, pending["video_sec"]),
                "end_sec": max(interval.end_sec, pending["video_sec"] + 1e-4),
                "later_pair": later["pair"], "later_video_sec": later["video_sec"],
                "subject_basis_id": pending.get("basis_id") or pending.get("origin_basis_id"),
                "subject_pair": list(pending["observed_pair"]),
                "subject_round": int(pending["round_no"]),
                "subject_scope": list(pending.get("subject_scope")
                                      or [pending["video_sec"], None]),
                "relation": "support" if independent else "unresolved",
                "support_read_ids": list(later["vote_read_ids"]),
                "evidence_at": later["evidence_at"],
                "available_at": max(later["evidence_at"], float(later["video_sec"])),
                "continuity_proof": {
                    "unique_dem_path": [[int(start_no), next(iter(paths))[1]]],
                    "first_pair": list(first["pair"]), "later_pair": list(later["pair"]),
                    "first_video_sec": first["video_sec"], "later_video_sec": later["video_sec"],
                    "first_consensus_id": first["consensus_id"],
                    "later_consensus_id": later["consensus_id"],
                },
                "input_revisions": dict(input_revisions or {}),
                "support_decision": {
                    "relation": "support" if independent else "unresolved",
                    "reason": ("independent_read_path" if independent
                               else "same_read_path_not_independent"),
                    "first_read_paths": sorted(json.dumps(path, sort_keys=True, default=str)
                                               for path in first["read_paths"]),
                    "later_read_paths": sorted(json.dumps(path, sort_keys=True, default=str)
                                               for path in later["read_paths"]),
                    "available_at": max(later["evidence_at"], float(later["video_sec"])),
                },
            })
    return support


def run_auto_passes(*, segment_states, demo, config, interval_id_counter,
                    segment_finish_secs, context, recompute_segment):
    """邻钟回填、复核第 2/3 遍、段号重排与实钟复判的自动编排。

    搬自 `run_phase2` 紧接第 1 遍重算之后的内联块，语句与顺序逐句不变：只去掉
    清单分支的三元与 `if selection is None:` 外壳（本函数只在自动线被调用），
    并把重算入口 `_recompute_segment` 换成由分发侧传入的 `recompute_segment`。
    返回收束后的区间表、实钟复判摘要与末态上下文（供汇总读取进度）。
    """
    all_intervals = [item for state in segment_states for item in state["intervals"]]
    affected = _backfill_from_neighbor_clocks(
        all_intervals, config.residual_tolerance_sec)
    if affected:
        first = next(index for index, state in enumerate(segment_states) if state["source_segment_no"] in affected)
        context = segment_states[first]["entry_context"].snapshot()
        for state in segment_states[first:]:
            if state["source_segment_no"] in affected:
                # S4：回填只继承连续映射。受影响片走同一次收束入口重新收束
                # （补读额度由 finalize 预算约束），不再手工拼接旧 replay/进度
                # 字段造成出口与区间不一致。
                recompute_segment(state, entry_context=context, demo=demo, config=config,
                                   interval_id_counter=interval_id_counter, allow_rereads=True,
                                   review_generation=2, segment_finish_secs=segment_finish_secs,
                                   aligner_cls=state["aligner_cls"],
                                   aligner_kwargs=state["aligner_kwargs"],
                                   demand_plan=state["demand_plan"],
                                   cluster_rereads=state["cluster_rereads"])
            else:
                # S5：入口确实变化（身份/阶段/回放态）且片内仍有额度时允许
                # 补关键读数；入口未变的片维持纯重放，不重复计票。
                old_entry = state["entry_context"]
                entry_changed = (
                    old_entry.playback_state != context.playback_state
                    or old_entry.match_state != context.match_state
                    or old_entry.confirmed_progress.round_no != context.confirmed_progress.round_no
                    or old_entry.round_display_mode != context.round_display_mode)
                recompute_segment(state, entry_context=context, demo=demo, config=config,
                                   interval_id_counter=interval_id_counter, allow_rereads=entry_changed,
                                   review_generation=2, segment_finish_secs=segment_finish_secs,
                                   aligner_cls=state["aligner_cls"],
                                   aligner_kwargs=state["aligner_kwargs"],
                                   demand_plan=state["demand_plan"],
                                   cluster_rereads=state["cluster_rereads"])
            context = state["exit_context"].snapshot()
        all_intervals = [item for state in segment_states for item in state["intervals"]]
    # 后证只触发一轮重放；不再读取画面，修订后的进度依次传给后续粗片。
    input_revisions = {state["source_segment_no"]: int(state.get("input_revision", 0))
                       for state in segment_states}
    score_jump_support = _score_jump_support_from_intervals(
        all_intervals, demo, input_revisions=input_revisions)
    if score_jump_support:
        first = next(index for index, state in enumerate(segment_states)
                     if any(state["start_sec"] <= item["video_sec"] < state["end_sec"]
                            for item in score_jump_support))
        context = segment_states[first]["entry_context"].snapshot()
        for state in segment_states[first:]:
            recompute_segment(state, entry_context=context, demo=demo, config=config,
                               interval_id_counter=interval_id_counter, allow_rereads=False,
                               score_jump_support=score_jump_support, review_generation=3,
                               segment_finish_secs=segment_finish_secs,
                               aligner_cls=state["aligner_cls"],
                               aligner_kwargs=state["aligner_kwargs"],
                               demand_plan=state["demand_plan"],
                               cluster_rereads=state["cluster_rereads"])
            context = state["exit_context"].snapshot()
        all_intervals = [item for state in segment_states for item in state["intervals"]]
    all_intervals.sort(key=lambda item: item.start_sec)
    for segment_id, item in enumerate(all_intervals, start=1):
        item.segment_id = segment_id
    # sol-r9c（正向连续性证据）：独立钟线收集完成后、主线 confirmed 定案前统一复判首轮待复核项。
    # 复判沿用同一套覆盖/≤25s 投影/连续性与相位规则，不改段界、不碰出口接线。
    live_clock_rechecks = []
    for state in segment_states:
        aligner = state.get("aligner")
        if aligner is None:
            continue
        summary = aligner.recheck_live_clock_reviews(all_intervals=all_intervals)
        if summary["checked"]:
            live_clock_rechecks.append(summary)
    return all_intervals, live_clock_rechecks, context


def write_auto_exit_outputs(*, write_json, output_path, semantic_output_path, p2_list_output_path,
                            out_match, semantic_rounds, p2_rounds_list):
    """自动线出口写出：`save_match` 与两件 JSON（语句与顺序同搬前）。

    搬自 `run_phase2` 的 `if selection is None or p2_handoff_output_path is None:`
    分支体。共用 JSON 写入口 `_write_json` 留共享侧 `runner.py`，由分发侧以
    `write_json` 回调传入，避免本文件反向 import runner。
    """
    save_match(output_path, out_match)
    if semantic_output_path is not None:
        write_json(semantic_output_path, semantic_rounds)
    write_json(p2_list_output_path, p2_rounds_list)
