"""P3A 战术区间求值：人数/炸弹状态、完整存活名册上的区域计数、过去事件计数。

只消费调用方已有的同回合、同一对齐映射材料，不读 DEM、不写文件。
空间条件需连续完整快照；未知、过期或失效立即截断，不能当作人数为零。
事件只按稳定身份去重，在已发生的窗口内计数；缺字段保留可能计数，
不把未知算作未发生。区域支撑只进 A 诊断/evidence_ref，依赖只放真实事实。
连续同态合并，但参与者变化不回填到较早区间；更晚证据不改变起点身份。
"""
from __future__ import annotations

import bisect
import hashlib
import json
import math
from collections import Counter
from dataclasses import dataclass
from typing import Any

from sbmachine.commentary.facts.tactic_book import (
    CompiledTactic,
    CompiledTacticBook,
    WIRED_CONDITION_KINDS,
    WIRED_EVENT_FILTERS,
    WIRED_UTILITY_TYPES,
    require_wired_tactic,
)
from sbmachine.commentary.facts.utility_projection import normalize_utility_kind

TACTIC_LEDGER_DOC = "docs/report/m6-rule-triggered-tactics-implementation-register-20260911.md"
TACTIC_PLAN_DOC = "D:/code/ai-6657/docs/done/p3reload/phase2/report/p2-visual-process-focus-checklist-20261009.md"
TACTIC_EVALUATOR_VERSION = "p3a_tactic_m3_v1"
_TACTIC_EVIDENCE_SCOPE = (
    "所列条件当时成立；label 与 hint 是可选解说线索，"
    "不表示程序已经证实完整战术或选手意图。"
    "B/C 可结合常识继续解释，比赛具体结果以对应事实为准。"
)
_SNAPSHOT_MAX_AGE_SEC = 1.0
_ZONE_MIN_SAMPLES = 2
_ZONE_MIN_SPAN_SEC = 0.5
_TIME_TOLERANCE_SEC = 0.001
_ALIVE_PHASES = ("initial", "after_kill")
_BOMB_ONGOING_PHASES = ("planted", "defusing")
_BOMB_TERMINAL_PHASES = ("defused", "exploded")
_EVENT_FACT_KINDS = {
    "utility_throw": "utility_throw",
    "kill": "kill",
    "bomb_planted": "bomb_plant",
    "defuse_started": "bomb_defuse_start",
}
_UTILITY_LABELS = {
    "smoke": "烟雾弹", "molotov": "燃烧弹", "flash": "闪光弹",
    "he": "高爆弹", "decoy": "诱饵弹",
}


def _evaluation_basis() -> dict:
    return {
        "version": TACTIC_EVALUATOR_VERSION,
        "time_quantum_sec": 0.001,
        "snapshot_clock_tolerance_sec": _TIME_TOLERANCE_SEC,
        "event_clock_tolerance_sec": _TIME_TOLERANCE_SEC,
        "snapshot_max_age_sec": _SNAPSHOT_MAX_AGE_SEC,
        "zone_max_gap_sec": _SNAPSHOT_MAX_AGE_SEC,
        "zone_min_samples": _ZONE_MIN_SAMPLES,
        "zone_min_span_sec": _ZONE_MIN_SPAN_SEC,
        "roster": "unique names + known side/hp; both live totals equal the active official alive state",
        "zone": "exact callout or registered 3D bbox; every live player on the queried side has finite xyz",
        "snapshot_expiry": "earliest of next sample (including invalid), max age, alive-state end, video end; no extrapolation across gaps",
        "zone_confirmation": "same zone members and alive state across distinct samples; release at confirming sample",
        "event_window": "(now-window_sec, now]; arrival inclusive, expiry exclusive; positive millisecond steps",
        "event_without_window": "cumulative since video_range.start_sec, never round history inferred from a clip",
        "event_coverage": "event_facts is complete within video_range; missing lookbehind remains unknown until window fills",
        "event_unknowns": "certain/possible count bounds; unknown fields never count as known absence",
        "event_side": "native actor-side field or fresh complete past snapshot at the event tick; never rule.side",
        "event_dedup": "stable utility ID when present, otherwise native stable fact_id; conflicting copies are unknown",
        "merge": "continuous truth with unchanged per-condition participants/actors; start evidence stays fixed",
        "event_fact_kinds": dict(_EVENT_FACT_KINDS),
        "event_filters": {event: sorted(filters) for event, filters in WIRED_EVENT_FILTERS.items()},
        "utility_types": sorted(WIRED_UTILITY_TYPES),
        "not_wired": ["flash blinding", "utility_effect count", "actor_zone", "destination_bbox", "scene", "time_window_sec"],
    }


def tactic_rule_fingerprint(tactic: CompiledTactic) -> str:
    """规则内容与实际求值口径一起参与身份，旧求值器不能冒充同一来源。"""
    raw = json.dumps(
        {
            "id": tactic.rule_id, "label": tactic.label, "hint": tactic.hint,
            "side": tactic.side, "scene": list(tactic.scene or []),
            "time_window_sec": list(tactic.time_window_sec or []),
            "when": [dict(condition) for condition in tactic.when],
            "priority": tactic.priority, "evaluation": _evaluation_basis(),
        },
        ensure_ascii=False, sort_keys=True,
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def build_tactic_basis(book: CompiledTacticBook) -> dict:
    """由既有 build_rule_basis 收入 source.rule_basis 及 params_sha256。"""
    return {
        "rule_kind": "manual_tactic_rule",
        "evidence": "manual tactic book + official alive/bomb/event facts + complete causal DEM snapshots",
        "scope": _TACTIC_EVIDENCE_SCOPE,
        "ledger_doc": TACTIC_LEDGER_DOC,
        "implementation_doc": TACTIC_PLAN_DOC,
        "map_name": book.map_name,
        "enabled_rule_ids": [tactic.rule_id for tactic in book.tactics],
        "rule_fingerprints": {tactic.rule_id: tactic_rule_fingerprint(tactic) for tactic in book.tactics},
        "wired_condition_kinds": sorted(WIRED_CONDITION_KINDS),
        "evaluation": _evaluation_basis(),
    }


def tactic_relation_id(
    demo_sha: str,
    demo_round_no: int,
    rule_id: str,
    rule_fingerprint: str,
    member_fact_ids: list[str],
    start_sec: float,
    *,
    support_keys: tuple[str, ...] = (),
) -> str:
    """起点证据含采样身份/参与者；不把区间末端或未来事件放进早段 ID。"""
    raw = (
        f"{demo_sha[:16]}|{demo_round_no}|tactic|{rule_id}|{rule_fingerprint}"
        f"|{'|'.join(sorted(member_fact_ids))}|{round(float(start_sec), 3)}"
        f"|{json.dumps(sorted(support_keys), ensure_ascii=False)}"
    )
    return "rr_" + hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


@dataclass
class _Span:
    start: float
    end: float
    fact_ids: tuple[str, ...] = ()
    players: tuple[str, ...] = ()
    actors: tuple[str, ...] = ()
    actors_complete: bool = True
    evidence: tuple[str, ...] = ()


@dataclass
class _Snapshot:
    tick: int
    at: float
    until: float
    players: dict[str, dict]
    state_id: str
    evidence: str
    reason: str = ""


@dataclass
class _Event:
    kind: str
    key: str
    at: float | None
    last_at: float | None
    tick: int | None
    fact_ids: tuple[str, ...]
    actor: str
    players: tuple[str, ...]
    side: str
    utility_kind: str
    reason: str = ""
    side_reason: str = ""
    side_fact_ids: tuple[str, ...] = ()
    side_evidence: tuple[str, ...] = ()


def _number(value: object) -> float | None:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _integer(value: object) -> int | None:
    number = _number(value)
    return int(number) if number is not None and number.is_integer() else None


def _text(value: object) -> str:
    return value.strip() if isinstance(value, str) else ""


def _side(value: object) -> str:
    side = _text(value).upper()
    return side if side in {"T", "CT"} else ""


def _mapped_time(tick: int, align) -> float | None:
    try:
        at = _number(align.to_video_time(tick))
    except (AttributeError, TypeError, ValueError, OverflowError):
        return None
    return round(at, 3) if at is not None else None


def _count_matches(count: int, bounds: list) -> bool:
    lower, upper = bounds
    return count >= lower and (upper is None or count <= upper)


def _append_trace(
    timeline: list[dict], start: float, end: float, detail: dict, tick: int | None = None,
) -> None:
    """诊断也合并同态，只保留支撑 tick 范围，不另存逐帧坐标。"""
    if end <= start:
        return
    previous = timeline[-1] if timeline else None
    if previous and previous["end_sec"] == start and {
        key: value for key, value in previous.items()
        if key not in {"start_sec", "end_sec", "first_tick", "last_tick"}
    } == detail:
        previous["end_sec"] = end
        if tick is not None:
            previous["last_tick"] = tick
        return
    item = {"start_sec": start, "end_sec": end, **detail}
    if tick is not None:
        item.update(first_tick=tick, last_tick=tick)
    timeline.append(item)


def _timeline_result(spans: list[_Span], timeline: list[dict]) -> str:
    if spans:
        return "satisfied"
    return "indeterminate" if any(item["result"] == "indeterminate" for item in timeline) else "not_satisfied"


def _alive_condition_intervals(condition: dict, states: list[dict]) -> list[tuple[float, float, str]] | None:
    """alive_count 条件 → 值匹配的时间区间 [(start, end, fact_id), ...]。

    返回 None = 不可判定：本回合没有任何可证明的人数状态（无严格过去
    基准），不是"人数为零"，也不是明确不满足（计划 §6-7）。
    """
    side = condition["side"]
    lo, hi = condition["count"]
    key = "ct_alive" if side == "CT" else "t_alive"
    chain = [
        fact
        for fact in states
        if fact.get("kind") == "state" and (fact.get("payload") or {}).get("phase") in _ALIVE_PHASES
    ]
    if not chain:
        return None
    intervals: list[tuple[float, float, str]] = []
    for fact in chain:
        payload = fact.get("payload") or {}
        value = payload.get(key)
        if not isinstance(value, int) or isinstance(value, bool):
            # 状态事实由 round_facts 生成，人数字段类型损坏=内部合同损坏，如实失败。
            raise ValueError(
                f"state fact {fact.get('fact_id')!r} payload.{key} must be int, "
                f"got {type(value).__name__!r}"
            )
        if value >= lo and (hi is None or value <= hi):
            intervals.append(
                (float(fact["established_at_sec"]), float(fact["valid_until_sec"]), str(fact["fact_id"]))
            )
    return intervals


def _bomb_condition_intervals(
    condition: dict,
    bomb_states: list[dict],
    video_range: dict[str, float],
) -> list[tuple[float, float, str | None]]:
    """bomb_planted 条件 → 区间。value=true 为「已安放且未终结」。

    无炸弹状态事实 = 从未安放或安放在片段之后（round_meta 无 tick 的明确
    语义），对 value=true 是**明确不满足**，不是不可判定；value=false 取
    片段内补集，补集段无对应事实可依赖时 fact_id=None（"未安放"由
    round_meta 的缺失表达，没有可引用的事实 ID，不伪造）。
    """
    start_sec = float(video_range["start_sec"])
    end_sec = float(video_range["end_sec"])
    ongoing = sorted(
        (
            float(fact["established_at_sec"]),
            float(fact["valid_until_sec"]),
            str(fact["fact_id"]),
        )
        for fact in bomb_states
        if (fact.get("payload") or {}).get("bomb_phase") in _BOMB_ONGOING_PHASES
    )
    if condition["value"]:
        return ongoing
    # value=false：片段内 ongoing 的补集；左端与某终结状态（defused/exploded）
    # 对齐的补集段以该终结事实为支撑（"炸弹已拆除/爆炸"是可引用事实）。
    terminal_starts = {
        float(fact["established_at_sec"]): str(fact["fact_id"])
        for fact in bomb_states
        if (fact.get("payload") or {}).get("bomb_phase") in _BOMB_TERMINAL_PHASES
    }
    complement: list[tuple[float, float, str | None]] = []
    cursor = start_sec
    for seg_start, seg_end, _fact_id in ongoing:
        if seg_start > cursor:
            complement.append((cursor, seg_start, terminal_starts.get(cursor)))
        cursor = max(cursor, seg_end)
    if cursor < end_sec:
        complement.append((cursor, end_sec, terminal_starts.get(cursor)))
    return complement


def _active_alive_state(states: list[dict], at: float) -> dict | None:
    candidates: dict[tuple, dict] = {}
    for fact in states:
        if not isinstance(fact, dict) or fact.get("kind") != "state":
            continue
        payload = fact.get("payload") or {}
        if not isinstance(payload, dict) or payload.get("phase") not in _ALIVE_PHASES:
            continue
        start, end = _number(fact.get("established_at_sec")), _number(fact.get("valid_until_sec"))
        if start is None or end is None or not start <= at < end:
            continue
        fid = _text(fact.get("fact_id"))
        ct, t = payload.get("ct_alive"), payload.get("t_alive")
        if not fid or any(not isinstance(n, int) or isinstance(n, bool) or n < 0 for n in (ct, t)):
            return None
        candidates[(fid, start, end, ct, t)] = fact
    # 重叠且互相冲突的状态不是完整名册基准，不按输入顺序选赢家。
    return next(iter(candidates.values())) if len(candidates) == 1 else None


def _snapshot_players(raw: object, tick: int, demo_round_no: int) -> tuple[dict[str, dict], str]:
    if not isinstance(raw, list):
        return {}, "missing_player_roster"
    players: dict[str, dict] = {}
    for row in raw:
        if not isinstance(row, dict):
            return {}, "invalid_player_row"
        if "tick" in row and _integer(row["tick"]) != tick:
            return {}, "mixed_player_sample_ticks"
        if "round_no" in row and _integer(row["round_no"]) != demo_round_no:
            return {}, "mixed_player_rounds"
        name, side, hp = _text(row.get("name")), _side(row.get("side")), _number(row.get("hp"))
        if not name or not side or hp is None or hp < 0:
            return {}, "unknown_player_identity_side_or_hp"
        if name in players:
            return {}, "duplicate_player_name"
        xyz = tuple(_number(row.get(axis)) for axis in ("x", "y", "z"))
        callout = _text(row.get("callout"))
        if callout.casefold() in {"unknown", "none", "null", "n/a", "未知"}:
            callout = ""
        players[name] = {
            "side": side, "hp": hp, "callout": callout,
            "position": xyz if all(value is not None for value in xyz) else None,
        }
    return players, ""


def _prepare_snapshots(
    raw_snapshots: list[dict] | None, states: list[dict], demo_round_no: int,
    video_range: dict[str, float], align,
) -> tuple[list[_Snapshot], dict]:
    rejected: Counter = Counter()
    if raw_snapshots is None or not isinstance(raw_snapshots, list):
        return [], {"provided": raw_snapshots is not None, "sample_count": 0,
                    "reason": "missing_or_invalid_position_snapshots"}
    by_tick: dict[int, _Snapshot] = {}
    invalid_sample_times: list[float] = []
    end_sec = float(video_range["end_sec"])
    for raw in raw_snapshots:
        if not isinstance(raw, dict):
            rejected["invalid_snapshot"] += 1
            continue
        round_no = _integer(raw.get("round_no"))
        if round_no is not None and round_no != demo_round_no:
            rejected["different_round"] += 1
            continue
        tick = _integer(raw.get("tick", raw.get("event_tick")))
        at = _mapped_time(tick, align) if tick is not None and tick >= 0 else None
        reported = _number(raw.get("at_sec", raw.get("established_at_sec")))
        if at is None:
            rejected["missing_sample_tick_or_mapping"] += 1
            if reported is not None:
                # 无真实 tick 的时间只能用于打断旧证据，不能成为肯定证据。
                invalid_sample_times.append(round(reported, 3))
            continue
        reason = "unknown_snapshot_round" if "round_no" in raw and round_no is None else ""
        if reported is None or abs(reported - at) > _TIME_TOLERANCE_SEC:
            reason = reason or "sample_clock_mismatch"
        if "at_sec" in raw and "established_at_sec" in raw:
            alias_time = _number(raw["established_at_sec"])
            if alias_time is None or abs(alias_time - at) > _TIME_TOLERANCE_SEC:
                reason = reason or "conflicting_sample_clocks"
        if "tick" in raw and "event_tick" in raw and _integer(raw["event_tick"]) != tick:
            reason = "conflicting_sample_ticks"
        players, roster_error = _snapshot_players(raw.get("players"), tick, demo_round_no)
        reason = reason or roster_error
        state = _active_alive_state(states, at)
        if state is None:
            reason = reason or "no_active_alive_state"
        elif not reason:
            counts = {side: sum(p["side"] == side and p["hp"] > 0 for p in players.values())
                      for side in ("T", "CT")}
            if counts != {"T": state["payload"]["t_alive"], "CT": state["payload"]["ct_alive"]}:
                reason = "incomplete_live_roster"
        state_id = str(state["fact_id"]) if state else ""
        until = min(round(at + _SNAPSHOT_MAX_AGE_SEC, 3), end_sec)
        if state is not None:
            until = min(until, float(state["valid_until_sec"]))
        digest = hashlib.sha256(json.dumps(
            {"tick": tick, "players": players, "state_id": state_id, "reason": reason},
            ensure_ascii=False, sort_keys=True,
        ).encode("utf-8")).hexdigest()[:12]
        snapshot = _Snapshot(tick, at, until, players, state_id,
                             f"dem_positions:{demo_round_no}:{tick}@{digest}", reason)
        previous = by_tick.get(tick)
        if previous is not None:
            if previous.evidence != snapshot.evidence:
                previous.reason = "conflicting_duplicate_snapshot"
                rejected[previous.reason] += 1
            else:
                rejected["duplicate_snapshot"] += 1
            continue
        by_tick[tick] = snapshot
        if reason:
            rejected[reason] += 1
    snapshots = sorted(by_tick.values(), key=lambda item: item.tick)
    for current, following in zip(snapshots, snapshots[1:]):
        # 新快照即使不完整也终止旧真值；不能跳过坏样本继续沿用旧站位。
        current.until = min(current.until, following.at)
    invalid_sample_times.sort()
    for snapshot in snapshots:
        index = bisect.bisect_left(invalid_sample_times, snapshot.at)
        if index < len(invalid_sample_times):
            snapshot.until = min(snapshot.until, invalid_sample_times[index])
    return snapshots, {"provided": True, "sample_count": len(snapshots),
                       "input_count": len(raw_snapshots), "diagnostic_counts": dict(rejected)}


def _snapshot_at(
    tick: int, at: float, snapshots: list[_Snapshot], snapshot_ticks: list[int],
) -> _Snapshot | None:
    index = bisect.bisect_right(snapshot_ticks, tick) - 1
    if index < 0:
        return None
    snapshot = snapshots[index]
    return snapshot if not snapshot.reason and snapshot.at <= at < snapshot.until else None


def _zone_members(snapshot: _Snapshot, condition: dict) -> tuple[tuple[str, ...] | None, str]:
    if snapshot.reason:
        return None, snapshot.reason
    live = {name: row for name, row in snapshot.players.items()
            if row["side"] == condition["side"] and row["hp"] > 0}
    if any(row["position"] is None for row in live.values()):
        return None, "missing_finite_xyz"
    zone = condition["zone"]
    if "callouts_any" in zone:
        if any(not row["callout"] for row in live.values()):
            return None, "unknown_callout"
        members = [name for name, row in live.items() if row["callout"] in zone["callouts_any"]]
    else:
        bbox = zone["bbox"]
        members = [name for name, row in live.items() if all(
            bbox[axis][0] <= value <= bbox[axis][1]
            for axis, value in zip(("x", "y", "z"), row["position"])
        )]
    return tuple(sorted(members)), ""


def _zone_condition_spans(
    condition: dict, snapshots: list[_Snapshot], video_range: dict[str, float],
) -> tuple[list[_Span], dict]:
    lo, hi = float(video_range["start_sec"]), float(video_range["end_sec"])
    spans: list[_Span] = []
    timeline: list[dict] = []
    previous: _Snapshot | None = None
    previous_members: tuple[str, ...] | None = None
    run_start: _Snapshot | None = None
    sample_count = 0
    for snapshot in snapshots:
        if snapshot.at >= hi:
            break
        members, reason = _zone_members(snapshot, condition)
        count = len(members) if members is not None else None
        satisfied = count is not None and _count_matches(count, condition["count"])
        if not satisfied:
            run_start, sample_count = None, 0
        else:
            continuous = (
                run_start is not None and previous is not None
                and previous.until == snapshot.at and previous_members == members
                and previous.state_id == snapshot.state_id
            )
            if not continuous:
                run_start, sample_count = snapshot, 0
            sample_count += 1
        result = "not_satisfied" if members is not None else "indeterminate"
        if satisfied and run_start is not None:
            if sample_count < _ZONE_MIN_SAMPLES or snapshot.at - run_start.at < _ZONE_MIN_SPAN_SEC - 1e-9:
                result, reason = "indeterminate", "awaiting_continuous_confirmation"
            else:
                result = "satisfied"
        left, right = max(lo, snapshot.at), min(hi, snapshot.until)
        if result == "satisfied" and right > left and run_start is not None:
            spans.append(_Span(
                left, right, (snapshot.state_id,), members or (),
                evidence=tuple(sorted({run_start.evidence, snapshot.evidence})),
            ))
        _append_trace(timeline, left, right, {
            "result": result, "reason": reason, "count": count,
            "related_players": list(members or ()), "alive_fact_id": snapshot.state_id,
        }, snapshot.tick)
        previous, previous_members = snapshot, members
    # 缺口/最后一帧过期后的区间显式记未知，不用空列表表示人数为零。
    complete_timeline: list[dict] = []
    cursor = lo
    for item in timeline:
        if item["start_sec"] > cursor:
            _append_trace(complete_timeline, cursor, item["start_sec"], {
                "result": "indeterminate", "reason": "no_fresh_snapshot",
            })
        complete_timeline.append(item)
        cursor = max(cursor, item["end_sec"])
    if cursor < hi:
        _append_trace(complete_timeline, cursor, hi, {
            "result": "indeterminate", "reason": "no_fresh_snapshot",
        })
    return spans, {
        "kind": "zone_count", "side": condition["side"], "count": list(condition["count"]),
        "result": _timeline_result(spans, complete_timeline), "timeline": complete_timeline,
        "evidence_fact_ids": sorted({fid for span in spans for fid in span.fact_ids}),
    }


def _event_side(
    kind: str, payload: dict, actor: str, tick: int | None, at: float | None,
    snapshots: list[_Snapshot], snapshot_ticks: list[int],
) -> tuple[str, str, tuple[str, ...], tuple[str, ...]]:
    fields = ("thrower_side", "actor_side") if kind == "utility_throw" else ("attacker_side", "actor_side")
    sides = {_side(payload.get(field)) for field in fields} - {""}
    if len(sides) > 1:
        return "", "conflicting_actor_sides", (), ()
    if sides:
        return next(iter(sides)), "", (), ()
    if actor and tick is not None and at is not None:
        snapshot = _snapshot_at(tick, at, snapshots, snapshot_ticks)
        if snapshot is not None and actor in snapshot.players:
            return snapshot.players[actor]["side"], "", (snapshot.state_id,), (snapshot.evidence,)
    return "", "no_native_side_or_fresh_complete_roster", (), ()


def _prepare_events(
    raw_facts: list[dict] | None, snapshots: list[_Snapshot], demo_round_no: int,
    video_range: dict[str, float], align,
) -> tuple[list[_Event], dict]:
    """只投影已登记的原生事实；投掷动作不读取效果、落点或事后受闪结果。"""
    if not isinstance(raw_facts, list):
        return [], {"provided": raw_facts is not None, "complete_in_video_range": False,
                    "reason": "missing_or_invalid_event_facts"}
    lo, hi = float(video_range["start_sec"]), float(video_range["end_sec"])
    snapshot_ticks = [snapshot.tick for snapshot in snapshots]
    by_key: dict[tuple[str, str], list[_Event]] = {}
    anonymous: list[_Event] = []
    notes: Counter = Counter()
    native_kinds = set(_EVENT_FACT_KINDS.values())
    for raw in raw_facts:
        if not isinstance(raw, dict):
            anonymous.append(_Event("", "", None, None, None, (), "", (), "", "", "invalid_event_row"))
            notes["invalid_event_row"] += 1
            continue
        kind = _text(raw.get("kind"))
        if kind and kind not in native_kinds:
            continue
        round_no = _integer(raw.get("round_no"))
        if round_no is not None and round_no != demo_round_no:
            notes["different_round"] += 1
            continue
        payload = raw.get("payload")
        payload = payload if isinstance(payload, dict) else {}
        fid = _text(raw.get("fact_id"))
        reason = "" if fid else "missing_stable_fact_id"
        if not kind:
            reason = reason or "unknown_event_kind"
        if "round_no" in raw and round_no is None:
            reason = reason or "unknown_event_round"
        tick = _integer(raw.get("event_tick"))
        mapped = _mapped_time(tick, align) if tick is not None and tick >= 0 else None
        reported = _number(raw.get("established_at_sec"))
        at = mapped if mapped is not None else (round(reported, 3) if reported is not None else None)
        if mapped is None or reported is None or abs(mapped - reported) > _TIME_TOLERANCE_SEC:
            reason = reason or "missing_event_tick_or_clock_mismatch"
        # 完整性合同仅覆盖本视频区间；片段外事件不伪装成本账本的支撑事实。
        if at is not None and not lo <= at < hi:
            notes["outside_video_range"] += 1
            continue
        key = fid
        if kind == "utility_throw":
            suffix = fid[len("utility_throw:"):] if fid.startswith("utility_throw:") else ""
            stable_ids = {_text(raw.get("stable_event_id")), _text(payload.get("stable_event_id")), suffix} - {""}
            if len(stable_ids) > 1:
                reason = reason or "conflicting_stable_event_id"
            elif stable_ids:
                key = f"utility_throw:{next(iter(stable_ids))}"
            elif fid == "utility_throw:":
                reason = reason or "missing_stable_event_id"
        actor = _text(payload.get("thrower" if kind == "utility_throw" else "attacker")) if kind in {"utility_throw", "kill"} else ""
        players = {actor} if actor else set()
        if kind == "kill" and _text(payload.get("victim")):
            players.add(_text(payload["victim"]))
        side, side_reason, side_ids, side_evidence = "", "", (), ()
        if kind in {"utility_throw", "kill"}:
            side, side_reason, side_ids, side_evidence = _event_side(
                kind, payload, actor, tick, mapped, snapshots, snapshot_ticks,
            )
        utility_kind = normalize_utility_kind(payload.get("utility_kind")) if kind == "utility_throw" else ""
        if utility_kind not in WIRED_UTILITY_TYPES:
            utility_kind = ""
        event = _Event(kind, key, at, at, tick, (fid,) if fid else (), actor,
                       tuple(sorted(players)), side, utility_kind, reason, side_reason,
                       side_ids, side_evidence)
        if key:
            by_key.setdefault((kind, key), []).append(event)
        else:
            # 匿名行只能增加可能数，不用数组序号伪造可命中的事件身份。
            anonymous.append(event)
        if reason:
            notes[reason] += 1
    events = list(anonymous)
    for (kind, key), copies in sorted(by_key.items()):
        notes["deduplicated_copies"] += len(copies) - 1
        signatures = {
            (item.at, item.tick, item.actor, item.players, item.side, item.utility_kind,
             item.reason, item.side_reason)
            for item in copies
        }
        fact_ids = tuple(sorted({fid for item in copies for fid in item.fact_ids}))
        if len(signatures) == 1:
            event = copies[0]
            # 同一事件的多个真实引用不增加计数，只取一个稳定引用作为前提。
            event.fact_ids = fact_ids[:1]
        else:
            times = [item.at for item in copies if item.at is not None]
            all_timed = len(times) == len(copies)
            event = _Event(kind, key, min(times) if all_timed else None,
                           max(times) if all_timed else None, None, fact_ids[:1],
                           "", (), "", "", "conflicting_event_copies")
            notes["conflicting_event_copies"] += 1
        events.append(event)
    events.sort(key=lambda item: (item.at is None, item.at or 0.0, item.kind, item.key))
    return events, {
        "provided": True, "complete_in_video_range": True, "input_count": len(raw_facts),
        "event_count": len(events), "diagnostic_counts": dict(notes),
        "coverage_start_sec": lo, "coverage_end_sec": hi,
    }


def _event_match(event: _Event, condition: dict) -> tuple[bool | None, tuple[str, ...]]:
    """False 是确定不匹配；None 是仍可能匹配，不可丢作零次。"""
    if event.kind and event.kind != _EVENT_FACT_KINDS[condition["event"]]:
        return False, ()
    reasons = [event.reason] if event.reason else []
    if not event.kind:
        reasons.append("unknown_event_kind")
    if "actor_side" in condition:
        if event.side and event.side != condition["actor_side"]:
            return False, ()
        if not event.side:
            reasons.append(event.side_reason or "unknown_actor_side")
    if "types_any" in condition:
        types = {normalize_utility_kind(value) for value in condition["types_any"]}
        if event.utility_kind and event.utility_kind not in types:
            return False, ()
        if not event.utility_kind:
            reasons.append("unknown_utility_type")
    return (None, tuple(sorted(set(reasons)))) if reasons else (True, ())


def _bounded_count_result(certain: int, possible: int | None, bounds: list) -> str:
    lower, upper = bounds
    if (upper is not None and certain > upper) or (possible is not None and possible < lower):
        return "not_satisfied"
    if certain >= lower and (upper is None or (possible is not None and possible <= upper)):
        return "satisfied"
    return "indeterminate"


def _event_condition_spans(
    condition: dict, events: list[_Event], complete_input: bool, video_range: dict[str, float],
) -> tuple[list[_Span], dict]:
    lo, hi = float(video_range["start_sec"]), float(video_range["end_sec"])
    detail = {"kind": "event_count", "event": condition["event"], "count": list(condition["count"])}
    if "window_sec" in condition:
        detail["window_sec"] = condition["window_sec"]
    if not complete_input:
        return [], {**detail, "result": "indeterminate", "timeline": [{
            "start_sec": lo, "end_sec": hi, "result": "indeterminate",
            "reason": "missing_complete_event_facts",
        }], "evidence_fact_ids": []}
    window = float(condition["window_sec"]) if "window_sec" in condition else None
    history_ready = round(min(hi, lo + window), 3) if window is not None else lo
    points = {lo, hi}
    if lo < history_ready < hi:
        points.add(history_ready)
    candidates: list[tuple[float, float, _Event, bool | None, tuple[str, ...]]] = []
    for event in events:
        matches, reasons = _event_match(event, condition)
        if matches is False:
            continue
        start = max(lo, event.at) if event.at is not None else lo
        end = hi
        if window is not None and event.last_at is not None:
            end = round(min(hi, event.last_at + window), 3)
        if end <= start:
            continue
        if event.at is None:
            matches, reasons = None, tuple(sorted(set(reasons) | {"unknown_event_time"}))
        candidates.append((start, end, event, matches, reasons))
        points.update((start, end))
    spans: list[_Span] = []
    timeline: list[dict] = []
    ordered = sorted(points)
    for left, right in zip(ordered, ordered[1:]):
        active = [item for item in candidates if item[0] <= left < item[1]]
        certain = [item[2] for item in active if item[3] is True]
        unknown = [item for item in active if item[3] is None]
        history_missing = left < history_ready
        count_min = len(certain)
        count_max = None if history_missing else count_min + len(unknown)
        result = _bounded_count_result(count_min, count_max, condition["count"])
        reasons: Counter = Counter(reason for item in unknown for reason in item[4])
        if history_missing:
            reasons["missing_window_lookbehind"] += 1
        players = tuple(sorted({name for event in certain for name in event.players}))
        actors = tuple(sorted({event.actor for event in certain if event.actor}))
        if result == "satisfied":
            fact_ids = {fid for event in certain for fid in event.fact_ids}
            evidence: set[str] = set()
            if "actor_side" in condition:
                fact_ids.update(fid for event in certain for fid in event.side_fact_ids)
                evidence.update(ref for event in certain for ref in event.side_evidence)
            spans.append(_Span(
                left, right, tuple(sorted(fact_ids)), players, actors,
                not unknown and not history_missing and all(event.actor for event in certain),
                tuple(sorted(evidence)),
            ))
        _append_trace(timeline, left, right, {
            "result": result, "count_min": count_min, "count_max": count_max,
            "unknown_reasons": dict(reasons), "related_players": list(players),
        })
    return spans, {
        **detail, "result": _timeline_result(spans, timeline), "timeline": timeline,
        "evidence_fact_ids": sorted({fid for span in spans for fid in span.fact_ids}),
        "evidence_refs": sorted({ref for span in spans for ref in span.evidence}),
    }


def _state_condition_spans(
    condition: dict, states: list[dict], bomb_states: list[dict], video_range: dict[str, float],
) -> tuple[list[_Span], dict]:
    """人数/炸弹真假仍由既有求值函数决定，只适配到共同区间表示。"""
    kind = condition["kind"]
    if kind == "alive_count":
        intervals = _alive_condition_intervals(condition, states)
        detail = {"kind": kind, "side": condition["side"], "count": list(condition["count"])}
    else:
        intervals = _bomb_condition_intervals(condition, bomb_states, video_range)
        detail = {"kind": kind, "value": condition["value"]}
    if intervals is None:
        return [], {**detail, "result": "indeterminate",
                    "note": "no provable alive-state evidence in this round", "evidence_fact_ids": []}
    lo, hi = float(video_range["start_sec"]), float(video_range["end_sec"])
    spans = [_Span(max(lo, start), min(hi, end), (fid,) if fid else ())
             for start, end, fid in intervals if min(hi, end) > max(lo, start)]
    return spans, {**detail, "result": "satisfied" if spans else "not_satisfied",
                   "evidence_fact_ids": sorted({fid for span in spans for fid in span.fact_ids})}


def _unique_actor(supports: tuple[_Span, ...]) -> str | None:
    actors = sorted({name for span in supports for name in span.actors})
    return actors[0] if len(actors) == 1 and all(span.actors_complete for span in supports) else None


def _participant_signature(supports: tuple[_Span, ...]) -> tuple:
    return tuple((span.players, span.actors) for span in supports), _unique_actor(supports)


def _maximal_segments(
    groups: list[list[_Span]], video_range: dict[str, float],
) -> list[tuple[float, float, tuple[_Span, ...]]]:
    """逐条件求交；连续同参与者才合并，保存起点前提，不追加未来证据。"""
    lo, hi = float(video_range["start_sec"]), float(video_range["end_sec"])
    points = {lo, hi}
    for group in groups:
        for span in group:
            if span.end > lo and span.start < hi:
                points.update((max(lo, span.start), min(hi, span.end)))
    ordered = sorted(points)
    segments: list[tuple[float, float, tuple[_Span, ...]]] = []
    for left, right in zip(ordered, ordered[1:]):
        if right <= left:
            continue
        active = [next((span for span in group if span.start <= left < span.end), None)
                  for group in groups]
        if any(span is None for span in active):
            continue
        supports = tuple(active)
        if (segments and segments[-1][1] == left
                and _participant_signature(segments[-1][2]) == _participant_signature(supports)):
            # 只延长终点；后续样本/事件不能改变早段依赖、参与者或身份。
            segments[-1] = (segments[-1][0], right, segments[-1][2])
        else:
            segments.append((left, right, supports))
    return segments


def _count_text(bounds: list) -> str:
    lower, upper = bounds
    return f"{lower:g}" if lower == upper else (f"≥{lower:g}" if upper is None else f"{lower:g}–{upper:g}")


def _condition_summary(when: tuple[dict[str, Any], ...]) -> str:
    """只保留短摘要，不向 B 回灌规则 JSON、地理框或样本。"""
    parts: list[str] = []
    event_labels = {"kill": "击杀", "bomb_planted": "安包", "defuse_started": "开始拆包"}
    for condition in when:
        kind = condition["kind"]
        if kind == "bomb_planted":
            parts.append("炸弹已安放且未终结" if condition["value"] else "炸弹未在进行")
            continue
        count = _count_text(condition["count"])
        if kind == "alive_count":
            parts.append(f"{condition['side']}存活{count}人")
        elif kind == "zone_count":
            parts.append(f"{condition['side']}登记区域{count}人")
        else:
            event = condition["event"]
            label = event_labels.get(event, "道具投掷")
            if event == "utility_throw" and "types_any" in condition:
                labels = sorted({_UTILITY_LABELS[normalize_utility_kind(value)] for value in condition["types_any"]})
                label = "/".join(labels) + "投掷"
            period = f"过去{condition['window_sec']:g}秒" if "window_sec" in condition else "片段内截至当前"
            parts.append(f"{condition.get('actor_side', '')}{period}{label}{count}次")
    return "；".join(parts)


def evaluate_tactic_segments(
    *,
    book: CompiledTacticBook,
    states: list[dict],
    bomb_states: list[dict],
    video_range: dict[str, float],
    demo_round_no: int,
    demo_sha: str,
    align,
    position_snapshots: list[dict] | None = None,
    event_facts: list[dict] | None = None,
) -> tuple[list[dict], dict]:
    """返回 (rule_relation 列表, A 内部诊断)；旧调用缺省仍可求值人数/炸弹规则。

    position_snapshots: [{tick, at_sec, players: [{name, side, hp, callout, x, y, z}]}]。
    tick 必须是同一 DEM 回合的真实采样 tick，at_sec 是 align.to_video_time(tick)
    的 round3；也接受 event_tick/established_at_sec 别名，但不是 P2 请求身份。
    调用方按 ProcessInputs.samples 的真实 tick 分组，将 position tuple 展开 xyz；
    不得把跨 tick 的个人样本拼成一帧或补齐未知玩家。额外姿态/武器字段不消费。
    名册在两队存活总数均匹配有效人数状态时才完整；区域查询另需该方所有
    活人的有限 xyz，callout 条件另需他们的 callout 都已知。
    快照到下一采样、1 秒年龄、人数状态终点、片段终点中最早者失效。
    区域同参与者且同人数状态连续至少 2 帧、跨度至少 0.5 秒，从确认帧成立。

    event_facts: A 预算前的完整原生事实列表，含 fact_id/kind/event_tick/
    established_at_sec/payload；utility_throw 用 thrower/utility_kind，kill 用
    attacker/victim/attacker_side。缺 side 可用事件 tick 当时的完整新鲜快照。
    不接受用 rule.side 填阵营，不读取 utility_effect 来改写投掷时的判断。
    None 表示来源缺失，[] 表示区间内完整空集；覆盖范围为 video_range。
    有限窗口是 (now-window, now]；片段初缺少的 lookbehind 保留为可能事件，
    不把裁掉的历史当零次。无 window 时仅累计片段内截至当前的事件。
    本批不需要 utility_events；actor_zone/destination_bbox/受闪事件尚未接通。
    """
    for tactic in book.tactics:
        require_wired_tactic(tactic)
    time_range = {key: round(float(video_range[key]), 3) for key in ("start_sec", "end_sec")}
    snapshots, snapshot_diag = _prepare_snapshots(
        position_snapshots, states, demo_round_no, time_range, align,
    )
    events, event_diag = _prepare_events(event_facts, snapshots, demo_round_no, time_range, align)
    relations: list[dict] = []
    diagnostics: dict[str, Any] = {
        "rules": {}, "evaluator_version": TACTIC_EVALUATOR_VERSION,
        "position_snapshots": snapshot_diag, "event_facts": event_diag,
    }
    any_matched, any_indeterminate = False, False
    for tactic in book.tactics:
        rule_diag: dict[str, Any] = {"outcome": "no_match", "conditions": [], "segments": []}
        groups: list[list[_Span]] = []
        has_unknown = False
        for condition in tactic.when:
            kind = condition["kind"]
            if kind in {"alive_count", "bomb_planted"}:
                spans, detail = _state_condition_spans(condition, states, bomb_states, time_range)
            elif kind == "zone_count":
                spans, detail = _zone_condition_spans(condition, snapshots, time_range)
            else:
                spans, detail = _event_condition_spans(
                    condition, events, event_diag["complete_in_video_range"], time_range,
                )
            groups.append(spans)
            rule_diag["conditions"].append(detail)
            has_unknown = has_unknown or detail["result"] == "indeterminate" or any(
                item["result"] == "indeterminate" for item in detail.get("timeline", [])
            )
        fingerprint = tactic_rule_fingerprint(tactic)
        for seg_start, seg_end, supports in _maximal_segments(groups, time_range):
            dep_ids = sorted({fid for span in supports for fid in span.fact_ids})
            players = sorted({name for span in supports for name in span.players})
            actor = _unique_actor(supports)
            evidence = sorted({ref for span in supports for ref in span.evidence})
            support_keys = tuple(evidence + [json.dumps(_participant_signature(supports), ensure_ascii=False)])
            support_fingerprint = hashlib.sha256(json.dumps(
                {"fact_ids": dep_ids, "support_keys": support_keys}, ensure_ascii=False, sort_keys=True,
            ).encode("utf-8")).hexdigest()[:12]
            established, valid_until = round(seg_start, 3), round(seg_end, 3)
            if valid_until <= established:
                continue
            start_tick = int(align.to_tick(established))
            payload = {
                "rule_id": f"tactic/{tactic.rule_id}", "label": tactic.label, "hint": tactic.hint,
                "side": tactic.side, "priority": tactic.priority, "related_players": players,
                "condition_summary": _condition_summary(tactic.when), "scope": _TACTIC_EVIDENCE_SCOPE,
                "rule_fingerprint": fingerprint,
            }
            if actor is not None:
                payload["actor"] = actor
            evidence_ref = (
                f"tactic:{book.map_name}:{tactic.rule_id}@{fingerprint[:12]}"
                f":{demo_round_no}:{start_tick}:support@{support_fingerprint}"
            )
            relations.append({
                "fact_id": tactic_relation_id(
                    demo_sha, demo_round_no, tactic.rule_id, fingerprint, dep_ids, seg_start,
                    support_keys=support_keys,
                ),
                "kind": "rule_relation", "event_tick": start_tick,
                "established_at_sec": established, "observed_at_sec": None,
                "valid_until_sec": valid_until, "payload": payload,
                "depends_on": dep_ids, "evidence_ref": evidence_ref,
            })
            rule_diag["segments"].append({
                "established_at_sec": established, "valid_until_sec": valid_until,
                "depends_on": dep_ids, "related_players": players,
                "evidence_ref": evidence_ref, "position_evidence_refs": evidence,
            })
        rule_diag["has_indeterminate_intervals"] = has_unknown
        if rule_diag["segments"]:
            rule_diag["outcome"] = "matched"
            any_matched = True
        elif has_unknown:
            rule_diag["outcome"] = "indeterminate"
        any_indeterminate = any_indeterminate or has_unknown
        diagnostics["rules"][tactic.rule_id] = rule_diag
    diagnostics["status"] = "matched" if any_matched else ("indeterminate" if any_indeterminate else "no_match")
    relations.sort(key=lambda relation: (relation["established_at_sec"], relation["fact_id"]))
    return relations, diagnostics
