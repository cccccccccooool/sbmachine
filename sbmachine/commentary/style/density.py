"""B/C 共用节拍、统一秒口径计量与开口加工；不裁决整局交付。

节拍按到达聚簇，不设忙/静类型；容量与负载都按秒，估时统一走
planned_duration_sec 与 semantic.speech_rate；引用额度只计计费与关键事件，
state 支撑免计。
"""
from __future__ import annotations

import math

from sbmachine.commentary.editing.speech_measure import planned_duration_sec
from sbmachine.commentary.facts.event_budget import _COSTS
from sbmachine.commentary.style.prompt import (
    is_visual_desc_fact,
)
from sbmachine.runtime.voice_task import get_voice_task

# 关键事件（与 round_facts._DIRECT_KEY_KINDS 同口径的受限事实集合）。
KEY_EVENT_KINDS = frozenset({
    "kill", "bomb_plant", "bomb_defuse_start", "bomb_defused", "bomb_exploded", "round_result",
})

_ENGAGEMENT_KIND = "engagement"


def legal_speed_cap(config: dict | None) -> float:
    """P4A 同一口径的合法语速上限；缺失或非法按现有 legal_coverage 兜底值。"""
    raw = (get_voice_task(config or {}).get("max_speed_factor") or 1.5)
    try:
        cap = float(raw)
    except (TypeError, ValueError):
        cap = 1.5
    return cap if math.isfinite(cap) and cap >= 1.0 else 1.5


def _approved_speed_factors(max_speed_factor: float | None) -> list[float]:
    """按 legal 同一入口读取本次配置的批准档；不生成替代档。"""
    if max_speed_factor is None:
        return [1.0]
    from sbmachine.media.synthesize import _record_approved_speeds
    cap = float(max_speed_factor)
    record = {"tts_policy": {"max_speed_factor": cap}}
    return [factor for factor in _record_approved_speeds(record)
            if math.isfinite(factor) and factor <= cap + 1e-9]


def _min_legal_duration(candidate: dict, duration: float, *, max_speed_factor: float | None) -> float:
    """按候选显式资格与本次批准档折算最短可落位时长；缺失/非法仍按 1.0x。"""
    eligibility = candidate.get("speed_eligibility")
    if eligibility not in ("normal", "short_reaction") or max_speed_factor is None:
        return float(duration)
    from sbmachine.media.synthesize import _unit_speed_policy
    speeds = _approved_speed_factors(max_speed_factor)
    allowed = _unit_speed_policy(candidate, speeds).get("approved_speed_factors") or [1.0]
    fastest = max(float(factor) for factor in allowed)
    return float(duration) / fastest if math.isfinite(fastest) and fastest > 1.0 else float(duration)


def _billable_fact(fact: dict) -> bool:
    """将交火差量纳入消费侧到达与引用约束，不改变 P3A 预算。"""
    kind = str(fact.get("kind") or "")
    return kind == _ENGAGEMENT_KIND or kind in _COSTS

# 局首到达：
# - 明确 arrival_marker=round_start_arrival 是局首；只带 context_phase=match_context
#   的发布集按已明确的标记兜底。
# - 局首经济事实按 context_phase=round_start_economy 识别，
#   与计费事实一样按各自 established_at_sec 进入节拍，不另立门槛。
ROUND_START_ARRIVAL_MARKER = "round_start_arrival"
MATCH_CONTEXT_PHASE = "match_context"
ECONOMY_CONTEXT_PHASE = "round_start_economy"
STATE_SNAPSHOT_ARRIVAL_MARKER = "state_snapshot"
ROUND_FINAL_SCORE_PHASE = "round_final_score"
ROUND_FINAL_SCORE_ARRIVAL_MARKER = "round_final_score"
# 模式新成立时才算一次到达（累计击杀/上局对照另按各自口径）。
MATCH_THREAD_ARRIVAL_MARKER = "match_thread_arrival"


def arrival_fact(fact: dict) -> bool:
    """明确的到达标记；不按正文、kind 或选手名猜测。"""
    if _billable_fact(fact):
        return True
    payload = fact.get("payload") or {}
    marker = str(payload.get("arrival_marker") or "")
    if marker == ROUND_START_ARRIVAL_MARKER:
        return True
    if marker in {STATE_SNAPSHOT_ARRIVAL_MARKER, ROUND_FINAL_SCORE_ARRIVAL_MARKER,
                  MATCH_THREAD_ARRIVAL_MARKER, "spatial_arrival"}:
        return True
    phase = str(payload.get("context_phase") or "")
    if phase == MATCH_CONTEXT_PHASE:
        # 只带 context_phase 的发布集按已明确的 match_context 标记兜底。
        return True
    return phase == ECONOMY_CONTEXT_PHASE


def restricted_fact(fact: dict) -> bool:
    """计费动作、交火差量与关键事件计入引用额度；state 等支撑事实免计。"""
    kind = str(fact.get("kind"))
    return _billable_fact(fact) or kind in KEY_EVENT_KINDS



def _time(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if number == number and abs(number) != float("inf") else None


def visual_desc_beat(timeline, at_sec, *, start_sec=None, end_sec=None):
    """独立画面唯一所属拍：普通半开区间，恰在全局末端的归最后一拍。"""
    at = _time(at_sec)
    if at is None or not timeline:
        return None
    if start_sec is None:
        start_sec = float(timeline[0]["start_sec"])
    if end_sec is None:
        end_sec = float(timeline[-1]["end_sec"])
    if at < float(start_sec) - 1e-6:
        return None
    for beat in timeline:
        if float(beat["start_sec"]) <= at < float(beat["end_sec"]):
            return beat
    last = timeline[-1]
    if abs(at - float(end_sec)) <= 1e-6:
        return last
    return None


def visual_desc_window(fact: dict, timeline, lookback_delay_sec, *, range_end=None):
    """分别保留开口下界、包含式最晚开口、拍尾与原合法窗口的句末边界。"""
    at = _time(fact.get("established_at_sec"))
    if at is None:
        return None
    beat = visual_desc_beat(timeline, at, end_sec=range_end)
    if beat is None:
        return None
    delay = _time(lookback_delay_sec)
    if delay is None:
        return None
    beat_start = float(beat["start_sec"])
    beat_end = float(beat["end_sec"])
    if beat_end <= beat_start + 1e-6:
        return None
    latest_opening = min(at + delay, beat_end)
    sentence_end = beat_end
    if range_end is not None:
        sentence_end = min(sentence_end, float(range_end))
    valid = _time(fact.get("valid_until_sec"))
    if valid is not None:
        sentence_end = min(sentence_end, valid)
    if sentence_end <= at:
        return None
    return {
        "established": at, "lower": at, "latest_opening": latest_opening,
        "beat_start": beat_start, "beat_end": beat_end,
        "sentence_end": sentence_end, "beat": beat,
    }


def estimate_sec(text: str, emotion: str, *, speech_policy: dict) -> float:
    """唯一估时口径：与密度工具、C 时间提示同一函数同一配置。"""
    seconds, _source = planned_duration_sec(
        str(text or ""), str(emotion or "平述"), speech_policy.get("profile"),
        float(speech_policy["units_per_sec"]), 1.0,
        feature_unit_weights=speech_policy.get("feature_unit_weights") or None,
    )
    return float(seconds)


def build_timeline(facts, video_range, *, density, speech_policy, fact_numbering=None):
    """到达聚簇切片：首拍从局首起，新拍须同时满足间隔与最短拍长。"""
    start, end = float(video_range["start_sec"]), float(video_range["end_sec"])
    gap = float(density["beat_gap_sec"])
    min_beat = float(density["min_beat_sec"])
    arrivals_by_moment: dict[float, list[str]] = {}
    for fact in facts:
        if not arrival_fact(fact):
            continue
        at = float(fact["established_at_sec"])
        if start <= at <= end:
            arrivals_by_moment.setdefault(at, []).append(fact["fact_id"])
    clusters: list[dict] = []
    for at in sorted(arrivals_by_moment):
        if clusters:
            current = clusters[-1]
            if at - current["arrivals"][-1] >= gap and at - current["start_sec"] >= min_beat:
                clusters.append({"start_sec": at, "arrivals": [at], "fact_ids": list(arrivals_by_moment[at])})
                continue
            current["arrivals"].append(at)
            current["fact_ids"].extend(arrivals_by_moment[at])
        else:
            clusters.append({"start_sec": start, "arrivals": [at], "fact_ids": list(arrivals_by_moment[at])})
    if not clusters:
        clusters.append({"start_sec": start, "arrivals": [], "fact_ids": []})
    timeline = []
    for index, cluster in enumerate(clusters):
        left = cluster["start_sec"]
        right = clusters[index + 1]["start_sec"] if index + 1 < len(clusters) else end
        right = max(right, left)
        seconds = right - left
        capacity = seconds * float(density["fill_ratio"])
        last_arrival = cluster["arrivals"][-1] if cluster["arrivals"] else None
        background = [fact["fact_id"] for fact in facts
                      if not arrival_fact(fact)
                      and float(fact["established_at_sec"]) < right
                      and fact.get("valid_until_sec") is not None
                      and float(fact["valid_until_sec"]) > left]
        beat = {
            "beat_id": f"b{index + 1:03d}", "start_sec": left, "end_sec": right,
            "seconds": seconds, "capacity_sec": round(capacity, 3),
            "arrivals": [
                {"at_sec": at, "fact_ids": [f for f in arrivals_by_moment.get(at, [])]}
                for at in cluster["arrivals"]
            ],
            "arrival_count": len(cluster["arrivals"]),
            "established_fact_ids": list(cluster["fact_ids"]),
            "background_fact_ids": background,
            "room_after_last_arrival_sec": round(right - last_arrival, 3) if last_arrival is not None else round(seconds, 3),
            "crowded": bool(cluster["arrivals"]) and capacity / len(cluster["arrivals"]) < float(density["short_line_sec"]),
            "round_ends": index + 1 == len(clusters),
        }
        if fact_numbering is not None:
            beat["arrivals"] = [
                {"at_sec": row["at_sec"],
                 "refs": [fact_numbering[f] for f in row["fact_ids"] if f in fact_numbering]}
                for row in beat["arrivals"]
            ]
            beat["established_refs"] = [fact_numbering[f] for f in cluster["fact_ids"] if f in fact_numbering]
            beat["background_refs"] = [fact_numbering[f] for f in background if f in fact_numbering]
        timeline.append(beat)
    for fact in facts:
        if not is_visual_desc_fact(fact):
            continue
        at = float(fact["established_at_sec"])
        beat = visual_desc_beat(timeline, at, start_sec=start, end_sec=end)
        if beat is None:
            continue
        fid = str(fact["fact_id"])
        if fid not in beat["background_fact_ids"]:
            beat["background_fact_ids"].append(fid)
        if fact_numbering is not None and fid in fact_numbering:
            number = fact_numbering[fid]
            if number not in beat["background_refs"]:
                beat["background_refs"].append(number)
    return timeline


def beat_at(timeline, at_sec):
    for beat in timeline:
        if beat["start_sec"] <= at_sec < beat["end_sec"]:
            return beat
    if timeline and at_sec >= timeline[-1]["end_sec"]:
        return timeline[-1]
    return None


def measure_beat_load(candidates, timeline, *, speech_policy):
    rows = [{**beat, "speech_sec": 0.0, "candidate_ids": []} for beat in timeline]
    by_id = {row["beat_id"]: row for row in rows}
    for candidate in candidates:
        opening = candidate.get("opening_sec")
        if opening is None:
            opening = candidate.get("release_sec", timeline[0]["start_sec"] if timeline else 0.0)
        beat = beat_at(timeline, float(opening)) if timeline else None
        if beat is None:
            continue
        row = by_id[beat["beat_id"]]
        sec = candidate.get("estimated_speech_sec")
        if sec is None:
            sec = estimate_sec(candidate.get("text"), candidate.get("emotion"), speech_policy=speech_policy)
        row["speech_sec"] = round(row["speech_sec"] + float(sec), 3)
        row["candidate_ids"].append(candidate.get("candidate_id", candidate.get("variant_id")))
    for row in rows:
        row["load_ratio"] = round(row["speech_sec"] / row["seconds"], 6) if row["seconds"] else 0.0
        row["over_capacity"] = row["speech_sec"] > row["capacity_sec"]
    return rows


def followup_beats(load, *, density):
    """点名超容拍，或有材料却一句未写的拍；装不下一句的拍不点名。

    独立成帧的短拍（例如仅 0.017 秒、只有 state 的尾片）无论怎么写都塞不进
    一句话，点名它只会换来空答；这类拍按容量门槛排除，避免把追问变成空转。
    """
    cap = float(density["pool_cap_ratio"])
    floor = float(density["short_line_sec"])
    targets = []
    for row in load:
        if row["capacity_sec"] < floor:
            continue
        if row["speech_sec"] > row["capacity_sec"] * cap:
            reason = "over_capacity"
        elif not row["candidate_ids"] and (row["established_fact_ids"] or row["background_fact_ids"]):
            reason = "empty_with_material"
        else:
            continue
        targets.append({
            "beat_id": row["beat_id"], "speech_sec": row["speech_sec"],
            "capacity_sec": row["capacity_sec"], "arrival_count": row["arrival_count"],
            "reason": reason,
        })
    return targets


def omission_summary(ledger, facts_by_id):
    """省略账汇总：按原因计数，并单列被省略句里的关键事件（含下包）。"""
    by_reason: dict[str, int] = {}
    key_events: list[dict] = []
    for entry in ledger:
        by_reason[entry["reason"]] = by_reason.get(entry["reason"], 0) + 1
        for fid in entry.get("key_event_fact_ids") or []:
            key_events.append({
                "candidate_id": entry["candidate_id"],
                "fact_id": fid,
                "kind": str(facts_by_id.get(fid, {}).get("kind")),
                "reason": entry["reason"],
                "delivery_mode": entry["delivery_mode"],
                "covered_by": entry.get("covered_by") or [],
            })
    return {"by_reason": by_reason, "key_event_omissions": key_events}


def _ceil_ms(value: float) -> float:
    """向上取整到毫秒（3 位小数），消除 IEEE-754 尾差且不早于原始成立时刻。"""
    return math.ceil(round(float(value) * 1_000_000) / 1_000) / 1000.0


def process_pool(candidates, facts_by_id, timeline, *, density, playback_end_sec,
                 visual_context=None, speech_policy=None, max_speed_factor=None):
    """按开口顺序落实回望窗口、画面近时、事实有效期与引用额度；无法安放的条目逐条入账。

    显式 speed_eligibility 只折算有效期/播放终点两处预判；串行、视觉和其他窗口仍用原速估时。
    """
    start = timeline[0]["start_sec"]
    budget = float(density["lookback_max_delay_sec"])
    context = visual_context or {}
    default_context = context.get("default") if "default" in context else context
    by_candidate = context.get("by_candidate") or {}

    def context_for(candidate: dict) -> dict:
        return by_candidate.get(str(candidate.get("candidate_id")), default_context)

    prepared = []
    for order, candidate in enumerate(candidates):
        item = dict(candidate)
        refs = [fid for fid in dict.fromkeys(item.get("fact_ids") or []) if fid in facts_by_id]
        lower_bounds = [start, *[float(facts_by_id[fid]["established_at_sec"]) for fid in refs]]
        not_before = _time(item.get("not_before_sec"))
        if not_before is not None:
            lower_bounds.append(not_before)
        release = max(lower_bounds)
        billable = [fid for fid in refs if _billable_fact(facts_by_id[fid])]
        mode = "lookback" if item.get("delivery_mode") == "lookback" and billable else "live"
        prepared.append({
            "candidate": item, "refs": refs, "release": release, "mode": mode,
            "restricted": [fid for fid in refs if restricted_fact(facts_by_id[fid])], "order": order,
            "context": context_for(item),
        })
    prepared.sort(key=lambda row: (row["release"], row["order"]))
    kept: list[dict] = []
    ledger: list[dict] = []
    covered: dict[str, set[str]] = {"live": set(), "lookback": set()}
    covering_line: dict[tuple[str, str], str] = {}
    covered_visual: set[str] = set()
    covering_visual_line: dict[str, str] = {}
    serial_cursor = _ceil_ms(start)
    playback_end = float(playback_end_sec)
    for row in prepared:
        item, refs, mode = row["candidate"], row["refs"], row["mode"]
        visual_by_fact = (row["context"].get("by_fact") or {})
        release = row["release"]
        latest = _time(item.get("latest_start_sec"))
        window_end = _time(item.get("opening_window_end_sec"))
        source_id = None
        reason = None
        duration = (estimate_sec(item.get("text"), item.get("emotion"), speech_policy=speech_policy)
                    if speech_policy else 0.0)
        min_legal_duration = _min_legal_duration(item, duration, max_speed_factor=max_speed_factor)
        if mode == "lookback":
            last_arrival = max(float(facts_by_id[fid]["established_at_sec"])
                               for fid in refs if _billable_fact(facts_by_id[fid]))
            beat = beat_at(timeline, last_arrival)
            if beat is None:
                reason = "lookback_without_beat"
            else:
                right = beat["end_sec"]
                if beat["round_ends"]:
                    right = max(right, playback_end)
                computed_latest = round(min(right, last_arrival + budget), 3)
                computed_end = round(right, 3)
                release = max(release, beat["start_sec"], last_arrival)
                latest = min(latest, computed_latest) if latest is not None else computed_latest
                window_end = min(window_end, computed_end) if window_end is not None else computed_end
                source_id = beat["beat_id"]
                if release >= right or release > computed_latest + 1e-6:
                    reason = "lookback_without_available_room"
        release_ms = _ceil_ms(release)
        # 非视觉事实的有效期与播放终点守门：避免注定被 legal 排除的过期句虚占预算并推后游标。
        valid_deadlines = [
            float(facts_by_id[fid]["valid_until_sec"])
            for fid in refs
            if not is_visual_desc_fact(facts_by_id.get(fid))
            and facts_by_id[fid].get("valid_until_sec") is not None
        ]
        if valid_deadlines:
            min_valid = min(valid_deadlines)
            if release_ms >= min_valid - 1e-6 or (speech_policy and release_ms + min_legal_duration > min_valid + 1e-6):
                reason = reason or "outside_fact_validity_window"
        if release_ms >= playback_end - 1e-6 or (speech_policy and release_ms + min_legal_duration > playback_end + 1e-6):
            reason = reason or "outside_playback_range"
        serial_opening = _ceil_ms(max(release_ms, serial_cursor))
        visual_entries: list[dict] = []
        # 本候选的画面身份全集：合法窗口与越界窗口共用同一集合，
        # 供 new_v / cap 判定 / 成功登记 / covered_by 追溯一致使用。
        visual_ids: set[str] = set()
        for fid in refs:
            if not is_visual_desc_fact(facts_by_id.get(fid)):
                continue
            entries = visual_by_fact.get(fid) or []
            keys = [str(entry.get("key") or fid) for entry in entries] or [str(fid)]
            visual_ids.update(keys)
            bound = visual_desc_window(facts_by_id[fid], timeline, budget)
            if bound is None:
                reason = reason or "outside_visual_window"
                continue
            for key in keys:
                visual_entries.append({"key": key, **bound})
        if visual_entries:
            if len({entry["beat"]["beat_id"] for entry in visual_entries}) > 1:
                reason = reason or "outside_visual_window"
            visual_lower = max(entry["lower"] for entry in visual_entries)
            visual_latest = min(min(entry["latest_opening"], entry["beat_end"]) for entry in visual_entries)
            visual_end = min(entry["sentence_end"] for entry in visual_entries)
            if (serial_opening < visual_lower - 1e-6
                    or serial_opening > visual_latest + 1e-6
                    or serial_opening >= visual_end - 1e-6
                    or serial_opening + duration > visual_end + 1e-6):
                reason = reason or "outside_visual_window"
            latest = min(latest, visual_latest) if latest is not None else visual_latest
            window_end = min(window_end, visual_end) if window_end is not None else visual_end
        if latest is not None and serial_opening > latest + 1e-6:
            reason = reason or "outside_visual_window"
        if window_end is not None and serial_opening + duration > window_end + 1e-6:
            reason = reason or "outside_visual_window"
        blocked = [fid for fid in row["restricted"] if fid in covered[mode]]
        new_r = [fid for fid in row["restricted"] if fid not in covered[mode]]
        new_v = visual_ids - covered_visual
        if reason is None:
            if new_r or new_v:
                pass
            elif visual_ids:
                reason = "visual_fact_delivery_cap"
            elif blocked and len(blocked) == len(row["restricted"]):
                reason = "restricted_fact_delivery_cap"
        if reason is not None:
            covered_by = {covering_line.get((mode, fid), "") for fid in blocked}
            covered_by |= {covering_visual_line.get(key, "") for key in visual_ids & covered_visual}
            ledger.append({
                # B 包门禁要求每条 omissions 带 fact_id/reason（preflight 合同）。
                "fact_id": (row["restricted"] or refs or [None])[0],
                "candidate_id": item.get("candidate_id"), "text": item.get("text"),
                "fact_ids": refs, "restricted_fact_ids": row["restricted"],
                # 关键事件单列为可核对清单：2a 曾因共用 state 误删带下包的句子。
                "key_event_fact_ids": [fid for fid in row["restricted"]
                                       if str(facts_by_id[fid].get("kind")) in KEY_EVENT_KINDS],
                "delivery_mode": mode, "reason": reason,
                "covered_by": sorted(covered_by - {""}),
            })
            continue
        # 保持真实成立下界（3 位小数对齐），不以串行估算游标覆写 release_sec，避免浮点尾差触发 before_release 或锁死后续落位。
        item.update({
            "delivery_mode": mode, "opening_sec": release_ms, "release_sec": release_ms,
            "latest_start_sec": round(latest, 3) if latest is not None else None,
            "opening_window_end_sec": round(window_end, 3) if window_end is not None else None,
            "beat_id": (beat_at(timeline, release_ms) or timeline[-1])["beat_id"],
        })
        if source_id:
            item["source_beat_id"] = source_id
        for fid in row["restricted"]:
            covered[mode].add(fid)
            covering_line.setdefault((mode, fid), str(item.get("candidate_id")))
        # 仅成功交付路径登记画面身份（保留首个交付候选供 covered_by 追溯）。
        for key in visual_ids:
            covered_visual.add(key)
            covering_visual_line.setdefault(key, str(item.get("candidate_id")))
        serial_cursor = round(serial_opening + duration, 3)
        kept.append(item)
    return kept, ledger
