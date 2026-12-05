"""P3A 全员 DEM 行动事实：只在 A 内保留采样特征，出口为紧凑 rule_relation。

不判断遮挡、精确枪线或快速 peek。状态的成立点是首个证据齐备的
DEM tick；后续采样只延长有效期，不给早动作追加后来才知道的击杀/次数。
P2 where.players 来自 state_at 的双向最近邻，when.tick 不是其采样 tick。
复用这些背景时先恢复真实采样身份；缺字段保持未知，不拿 P2 的 0/false
默认值补造坐标或姿态。原始特征仅在 ProcessInputs 中流转，不写入事实包。
"""
from __future__ import annotations

import bisect
import hashlib
import json
import math
from collections import Counter
from dataclasses import dataclass, replace
from itertools import groupby
from typing import Any

from sbmachine.commentary.facts.process_context import build_process_experience
from sbmachine.commentary.facts.rule_compare import _normalize_weapon

PROCESS_VERSION = "p3a_dem_process_action_context_v1"
PROCESS_PLAN = "D:/code/ai-6657/docs/done/p3reload/phase2/report/p2-visual-process-focus-checklist-20261009.md"
PROCESS_PARAMS = {
    "query_interval_sec": 0.5,  # 当前 Go parser 为约 0.5s；查询更密不等于证据更密。
    "max_sample_gap_sec": 1.0,
    "hold_min_sec": 1.5,
    "hold_min_samples": 4,
    "hold_radius_units": 20.0,
    "hold_max_speed_units_sec": 32.0,
    "hold_yaw_delta_deg": 12.0,
    "hold_pitch_delta_deg": 10.0,
    "hold_max_abs_pitch_deg": 60.0,
    "move_min_step_units": 8.0,
    "move_min_speed_units_sec": 32.0,
    "move_min_displacement_units": 32.0,
    "move_turn_deg": 60.0,
    "max_move_speed_units_sec": 450.0,
    "return_max_sec": 4.0,
    "return_departure_units": 48.0,
    "return_radius_units": 20.0,
    "event_merge_gap_sec": 0.75,
    "exchange_window_sec": 3.0,  # 双向命中窗口与同一对手 episode 的相邻事件间隔共用。
}
# fired.json 也含挥刀/投掷；未知武器不冒充枪械，伤害记录仍可独立消费。
_FIREARMS = frozenset(_normalize_weapon(name) for name in (
    "AK-47", "M4A1", "M4A1-S", "M4A4", "FAMAS", "Galil AR", "Galil",
    "AUG", "SG 553", "SG553", "AWP", "SSG 08", "SSG08", "SCAR-20", "G3SG1",
    "Glock-18", "Glock", "USP-S", "USP Silencer", "P2000", "HKP2000", "P250",
    "Desert Eagle", "Deagle", "Dual Berettas", "Elite", "Five-SeveN", "FiveSeven",
    "Tec-9", "Tec9", "CZ75 Auto", "CZ75A", "R8 Revolver", "Revolver",
    "MP9", "MAC-10", "MP7", "MP5-SD", "UMP-45", "PP-Bizon", "Bizon",
    "Nova", "XM1014", "MAG-7", "Sawed-Off", "M249", "Negev",
))
_RULE_TEXT = {
    "hold": ("持枪架守", "小幅位移且持枪朝向持续稳定；不指认门缝、目标或可见枪线。"),
    "move": ("移动", "连续坐标采样确认移动；不据此判断快速 peek、暴露程度或战术意图。"),
    "return": ("移出后收回", "短距离移出后回到先前位置附近；只确认移动，不判定快速 peek。"),
    "return_after_hit": ("受击后收回", "移出后受到枪械命中，随后回到先前位置附近；只讲先后，不推断脱战、遮挡或撤退意图。"),
    "exchange": ("双方互有命中", "双方短时间内互有枪械命中；不推断可见枪线、精确枪数、总伤害或持续对枪。"),
    "fire": ("开火", "枪械开火记录已成立；射击目标未确定，不等于双方对枪。"),
    "damage": ("受到伤害", "伤害记录确认生命或护甲受损；不把道具、环境伤害说成枪战。"),
}
_LABEL_VARIANTS = {
    "hold": {"scoped": "开镜架守", "ducking": "蹲姿架守"},
    "damage": {"firearm": "受击"},
}
_DAMAGE_FIELDS = ["tick", "round_no", "victim", "victim_steam", "attacker", "attacker_steam",
                  "weapon", "health_dmg", "armor_dmg"]
_SIDE_FIELDS = ["tick", "round_no", "steamid", "name", "side", "hp"]
_SAMPLE_FIELDS = ["tick", "round_no", "steamid", "name", "side", "hp", "x", "y", "z"]
_HOLD_FIELDS = _SAMPLE_FIELDS + [
    "active_weapon", "ammo", "yaw", "pitch", "is_walking", "is_airborne",
    "is_ducking", "is_scoped",
]


@dataclass(frozen=True)
class _Sample:
    tick: int
    actor_key: str
    actor: str
    side: str
    hp: float | None
    position: tuple[float, float, float] | None
    weapon: str
    ammo: int | None
    yaw: float | None
    pitch: float | None
    walking: bool | None
    airborne: bool | None
    ducking: bool | None
    scoped: bool | None
    callout: str
    p2_weapon_query_tick: int | None


@dataclass(frozen=True)
class _EnemyDamage:
    event: dict
    victim_sample: _Sample
    attacker_sample: _Sample


@dataclass
class ProcessInputs:
    """仅限 A 内存的数据；不得整体挂入 source、payload 或 depends_on。"""

    basis: dict[str, Any]
    samples: dict[str, list[_Sample]]
    events: list[dict]
    death_ticks: dict[str, int]
    interrupt_ticks: dict[str, list[int]]
    diagnostics: dict[str, Any]


def _number(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return result if math.isfinite(result) else None


def _integer(value: Any) -> int | None:
    number = _number(value)
    return int(number) if number is not None and number.is_integer() else None


def _text(value: Any) -> str:
    return str(value).strip() if isinstance(value, (str, int)) and not isinstance(value, bool) else ""


def _flag(value: Any) -> bool | None:
    return value if isinstance(value, bool) else None


def _angle(value: Any) -> float | None:
    number = _number(value)
    return (number + 180.0) % 360.0 - 180.0 if number is not None else None


def _actor_key(name: str, steamid: Any, roster_ids: dict[str, set[str]]) -> str:
    if not name:
        return ""
    sid = _text(steamid)
    if sid and sid != "0":
        return f"steam:{sid}"
    known = roster_ids.get(name.casefold(), set())
    if len(known) == 1:
        return f"steam:{next(iter(known))}"
    # 同名又无 Steam ID 时不可消歧，宁缺该选手动作，不让两个选手共用身份。
    return "" if len(known) > 1 else f"name:{name.casefold()}"


def build_process_basis(demo) -> dict:
    """实际规则、阈值和 DEM 时间基准共同参与身份；不依赖本回合是否命中。"""
    files = (getattr(demo, "manifest", None) or {}).get("files") or {}
    basis = {
        "version": PROCESS_VERSION,
        "plan_doc": PROCESS_PLAN,
        "rule_kind": "dem_process_relation",
        "timebase": "thresholds=DEM tick delta/tick_rate; speech=locked mapping",
        "tick_source": "ticks.parquet" if "ticks.parquet" in files else "ticks.jsonl",
        "p2_source": "p2_handoff.segments[].pov_observations / rebuilt DEM frames",
        "params": {**PROCESS_PARAMS, "demo_tick_rate": float(demo.tick_rate)},
        "firearms": sorted(_FIREARMS),
        "rules": {f"process/{key}": {"label": label, "hint": hint,
                                    "label_variants": dict(_LABEL_VARIANTS.get(key, {}))}
                  for key, (label, hint) in _RULE_TEXT.items()},
        "scope": "sampled movement and explicit events; no occlusion, exact aim target or fast peek",
    }
    basis["experience"] = build_process_experience()
    context_rule = basis["experience"]["rule"]
    basis["rules"][context_rule["rule_id"]] = {
        "label": context_rule["label"], "evidence": "two established same-actor DEM actions",
        "experience_sha256": basis["experience"]["sha256"],
    }
    basis["params_sha256"] = hashlib.sha256(
        json.dumps(basis, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()[:16]
    return basis


def collect_process_inputs(*, demo, demo_round_no: int, align, video_range: dict,
                           backgrounds: list[dict]) -> ProcessInputs:
    """用现有公开 DEM 查询补齐全员时间线；只读既有工件，不写轨迹副本。"""
    basis = build_process_basis(demo)
    diagnostics: dict[str, Any] = {
        "status": "no_match", "sample_count": 0, "player_count": 0,
        "player_sample_count": 0, "duplicate_player_samples": 0, "event_count": 0,
        "p2_frames_resolved": 0, "p2_sample_tick_adjusted": 0,
        "limits": ["sampled_movement_only_no_fast_peek", "no_occlusion_or_aim_target"],
    }
    result = ProcessInputs(basis, {}, [], {}, {}, diagnostics)
    if align is None or not align.is_locked:
        diagnostics.update(status="unavailable", reason="alignment_missing")
        return result
    rate = float(demo.tick_rate)
    meta = demo.round_by_no(demo_round_no)
    freeze_tick, end_tick = _integer(meta.get("freeze_end_tick")), _integer(meta.get("end_tick"))
    if rate <= 0 or freeze_tick is None or end_tick is None or end_tick <= freeze_tick:
        diagnostics.update(status="unavailable", reason="missing_live_round_bounds_or_tick_rate")
        return result
    lo, hi = int(align.to_tick(video_range["start_sec"])), int(align.to_tick(video_range["end_sec"]))
    if align.to_video_time(lo) < video_range["start_sec"] - 1e-6:
        lo += 1
    if align.to_video_time(hi) > video_range["end_sec"] + 1e-6:
        hi -= 1
    lo, hi = max(lo, freeze_tick), min(hi, end_tick)
    diagnostics["live_tick_range"] = [lo, hi]
    if lo > hi:
        diagnostics.update(status="unavailable", reason="outside_live_round")
        return result

    roster_ids: dict[str, set[str]] = {}
    for player in getattr(demo, "roster", None) or []:
        name, sid = _text(player.get("name")), _text(player.get("steamid"))
        if name and sid and sid != "0":
            roster_ids.setdefault(name.casefold(), set()).add(sid)
    for kill in demo.kills_in_round(demo_round_no):
        tick = _integer(kill.get("tick"))
        key = _actor_key(_text(kill.get("victim")), kill.get("victim_steamid"), roster_ids)
        if tick is not None and key and not kill.get("is_corpse_shoot"):
            result.death_ticks[key] = min(tick, result.death_ticks.get(key, tick))

    by_tick: dict[int, list[dict]] = {}
    p2_players: dict[tuple[int, str], dict] = {}
    requests = set(range(lo, hi + 1, max(1, int(round(rate * PROCESS_PARAMS["query_interval_sec"])))))
    requests.add(hi)
    for bg in backgrounds:
        when = bg.get("when") or {}
        tick = _integer(when.get("tick"))
        if _integer(when.get("round_no")) not in (None, demo_round_no) or tick is None or not lo <= tick <= hi:
            continue
        requests.add(tick)
        # P2 使用 state_at；恢复其真实样本 tick 后才借用同源元信息。
        # 即使它在 when.tick 的未来，也只能在真实 tick 成立，不倒填到请求点。
        rows = demo.state_at(tick, demo_round_no)
        sample_ticks = {_integer(row.get("tick")) for row in rows}
        if len(sample_ticks) != 1 or None in sample_ticks:
            continue
        actual_tick = next(iter(sample_ticks))
        if not lo <= actual_tick <= hi:
            continue
        by_tick[actual_tick] = rows
        diagnostics["p2_frames_resolved"] += 1
        diagnostics["p2_sample_tick_adjusted"] += int(actual_tick != tick)
        name_counts = Counter(_text(row.get("name")).casefold() for row in rows)
        for player in (bg.get("where") or {}).get("players") or []:
            if not isinstance(player, dict):
                continue
            name = _text(player.get("name")).casefold()
            if name and name_counts[name] == 1:
                p2_players[(actual_tick, name)] = {**player, "query_tick": tick}
    for tick in sorted(requests):
        if tick in by_tick:
            continue
        rows, actual_tick = demo.state_upto(
            tick, demo_round_no, max_distance_ticks=max(1, int(round(rate * PROCESS_PARAMS["max_sample_gap_sec"]))),
        )
        if actual_tick is not None and lo <= actual_tick <= hi and rows:
            by_tick.setdefault(actual_tick, rows)

    capabilities = getattr(demo, "capabilities", {}) or {}
    missing: Counter = Counter()
    for tick, rows in sorted(by_tick.items()):
        for row in rows:
            name = _text(row.get("name"))
            key = _actor_key(name, row.get("steamid"), roster_ids)
            if not key:
                missing["player_identity"] += 1
                continue
            p2 = p2_players.get((tick, name.casefold()), {})
            weapon, p2_weapon_tick = _text(row.get("active_weapon")), None
            if row.get("active_weapon") is None and _text(p2.get("weapon")):
                weapon, p2_weapon_tick = _text(p2["weapon"]), p2["query_tick"]
            # 空字符串是 DEM 明确没有持枪，不被旧 P2 背景中的非空值覆盖。
            # 数字/布尔字段以 DEM 为准：旧 P2 会把缺坐标写成 0、缺姿态写成 false。
            xyz = tuple(_number(row.get(axis)) for axis in ("x", "y", "z"))
            position = xyz if all(value is not None for value in xyz) else None
            oriented = capabilities.get("orientation") is not False
            posture = capabilities.get("movement_state") is not False
            sample = _Sample(
                tick=tick, actor_key=key, actor=name,
                side=_text(row.get("side")), hp=_number(row.get("hp")), position=position,
                weapon=weapon,
                ammo=_integer(row.get("ammo")),
                yaw=_angle(row.get("yaw")) if oriented else None,
                pitch=_angle(row.get("pitch")) if oriented else None,
                walking=_flag(row.get("is_walking")) if posture else None,
                airborne=_flag(row.get("is_airborne")) if posture else None,
                ducking=_flag(row.get("is_ducking")) if posture else None,
                scoped=_flag(row.get("is_scoped")) if posture else None,
                callout=_text(row.get("callout")) or _text(p2.get("callout")),
                p2_weapon_query_tick=p2_weapon_tick,
            )
            series = result.samples.setdefault(key, [])
            if series and series[-1].tick == tick:
                diagnostics["duplicate_player_samples"] += 1
                if series[-1] != sample or key.startswith("name:"):
                    # 冲突样本既不能拼接轨迹，也不能为双向命中提供确定的敌我阵营。
                    series[-1] = replace(series[-1], position=None, side="")
                    missing["ambiguous_player_sample"] += 1
                continue
            series.append(sample)
            for field in ("hp", "position", "ammo", "yaw", "pitch", "walking", "airborne", "ducking", "scoped"):
                if getattr(sample, field) is None:
                    missing[field] += 1
            if not sample.weapon:
                missing["active_weapon"] += 1
    diagnostics.update(sample_count=len(by_tick), player_count=len(result.samples),
                       player_sample_count=sum(len(series) for series in result.samples.values()),
                       missing_features=dict(missing))
    diagnostics["source_capabilities"] = dict(capabilities)

    source_files = (getattr(demo, "manifest", None) or {}).get("files") or {}
    # 两个事件查询均为 (lo, hi]，减一个 tick 保留片段起点的真实事件。
    # 事件原生字段（MVP-S1）：callout 供 payload 定位；坐标/朝向只进证据，不进 B 请求体。
    for method_name, rule, actor_field, steam_field, source, native in (
        ("weapon_fires_between", "fire", "shooter", "shooter_steam", "fired.json", ("callout",)),
        ("damages_between", "damage", "victim", "victim_steam", "damages.json",
         ("victim_callout", "attacker_callout", "victim_x", "victim_y", "victim_z", "victim_yaw",
          "attacker_x", "attacker_y", "attacker_z", "attacker_yaw", "attacker_pitch")),
    ):
        query = getattr(demo, method_name, None)
        if not callable(query) or source not in source_files:
            diagnostics.setdefault("missing_event_sources", []).append(source)
        if not callable(query):
            continue
        seen = set()
        for row in query(lo - 1, hi):
            tick = _integer(row.get("tick"))
            actor, weapon = _text(row.get(actor_field)), _text(row.get("weapon"))
            key = _actor_key(actor, row.get(steam_field), roster_ids)
            if (tick is None or not lo <= tick <= hi or not key
                    or _integer(row.get("round_no")) not in (None, demo_round_no)
                    or tick > result.death_ticks.get(key, hi)):
                continue
            if rule == "damage" and max(_number(row.get("health_dmg")) or 0.0,
                                         _number(row.get("armor_dmg")) or 0.0) <= 0:
                continue
            # 挥刀、投掷也会打断持枪等待，但不能因此发布一条“开火”。
            result.interrupt_ticks.setdefault(key, []).append(tick)
            if rule == "fire" and _normalize_weapon(weapon) not in _FIREARMS:
                continue
            other = _text(row.get("attacker")) if rule == "damage" else ""
            other_key = _actor_key(other, row.get("attacker_steam"), roster_ids) if other else ""
            identity = (tick, key, other_key, _normalize_weapon(weapon))
            if identity in seen:
                continue
            seen.add(identity)
            event = {"tick": tick, "actor": actor, "actor_key": key,
                     "rule": rule, "weapon": weapon, "other": other,
                     "other_key": other_key, "source": source}
            # 事件原生字段（MVP-S1）：callout 供 payload 定位，坐标/朝向只进证据。
            # 旧件缺键时不写任何键，走原来的采样回填路径。
            for field in native:
                value = row.get(field)
                if value is None or value == "":
                    continue
                event[field] = _text(value) if field.endswith("callout") else _number(value)
                if event[field] is None:
                    del event[field]
            result.events.append(event)
    result.events.sort(key=lambda event: (event["tick"], event["rule"], event["actor_key"], event["other_key"]))
    diagnostics["event_count"] = len(result.events)
    return result


def _distance(a: _Sample, b: _Sample) -> float:
    return math.dist(a.position, b.position)


def _sample_runs(series: list[_Sample], death_tick: int | None, rate: float) -> list[list[_Sample]]:
    runs: list[list[_Sample]] = []
    run: list[_Sample] = []
    for sample in series:
        usable = (sample.position is not None and sample.hp is not None and sample.hp > 0
                  and (death_tick is None or sample.tick < death_tick)
                  and sample.side in ("", "CT", "T"))
        if run:
            delta = (sample.tick - run[-1].tick) / rate
            disconnected = (not usable or delta <= 0 or delta > PROCESS_PARAMS["max_sample_gap_sec"]
                            or sample.side != run[-1].side or sample.actor != run[-1].actor)
            if not disconnected:
                disconnected = _distance(run[-1], sample) / delta > PROCESS_PARAMS["max_move_speed_units_sec"]
            if disconnected:
                runs.append(run)
                run = []
        if usable:
            run.append(sample)
    if run:
        runs.append(run)
    return runs


def _can_hold(sample: _Sample) -> bool:
    return (sample.yaw is not None and sample.pitch is not None
            and abs(sample.pitch) <= PROCESS_PARAMS["hold_max_abs_pitch_deg"]
            and _normalize_weapon(sample.weapon) in _FIREARMS and sample.ammo != 0
            and sample.airborne is False and sample.walking is not True)


def _hold_spans(run: list[_Sample], action_ticks: list[int], rate: float) -> list[tuple[list[_Sample], int]]:
    spans: list[tuple[list[_Sample], int]] = []
    streak: list[_Sample] = []
    established_tick: int | None = None
    for sample in run:
        capable = _can_hold(sample)
        at = bisect.bisect_left(action_ticks, sample.tick)
        event_at_sample = at < len(action_ticks) and action_ticks[at] == sample.tick
        compatible = capable and not event_at_sample
        if streak and compatible:
            first, prev = streak[0], streak[-1]
            at = bisect.bisect_right(action_ticks, prev.tick)
            interrupted = at < len(action_ticks) and action_ticks[at] <= sample.tick
            compatible = (
                not interrupted
                and _distance(first, sample) <= PROCESS_PARAMS["hold_radius_units"]
                and _distance(prev, sample) * rate / (sample.tick - prev.tick) <= PROCESS_PARAMS["hold_max_speed_units_sec"]
                and abs(_angle(sample.yaw - first.yaw)) <= PROCESS_PARAMS["hold_yaw_delta_deg"]
                and abs(_angle(sample.pitch - first.pitch)) <= PROCESS_PARAMS["hold_pitch_delta_deg"]
                and (_normalize_weapon(sample.weapon), sample.scoped, sample.ducking)
                == (_normalize_weapon(first.weapon), first.scoped, first.ducking)
            )
        if not compatible:
            if established_tick is not None:
                spans.append((streak, established_tick))
            streak, established_tick = [], None
        if capable and not event_at_sample:
            streak.append(sample)
            if (established_tick is None and len(streak) >= PROCESS_PARAMS["hold_min_samples"]
                    and (sample.tick - streak[0].tick) / rate >= PROCESS_PARAMS["hold_min_sec"]):
                established_tick = sample.tick
    if established_tick is not None:
        spans.append((streak, established_tick))
    return spans


def _moving_edge(a: _Sample, b: _Sample, rate: float) -> bool:
    distance = _distance(a, b)
    return (distance >= PROCESS_PARAMS["move_min_step_units"]
            and distance * rate / (b.tick - a.tick) >= PROCESS_PARAMS["move_min_speed_units_sec"])


def _same_direction(a: _Sample, b: _Sample, c: _Sample, d: _Sample) -> bool:
    first = tuple(y - x for x, y in zip(a.position, b.position))
    current = tuple(y - x for x, y in zip(c.position, d.position))
    cosine = sum(x * y for x, y in zip(first, current)) / (_distance(a, b) * _distance(c, d))
    return cosine >= math.cos(math.radians(PROCESS_PARAMS["move_turn_deg"]))


def _move_spans(run: list[_Sample], rate: float) -> list[tuple[list[_Sample], int]]:
    spans: list[tuple[list[_Sample], int]] = []
    streak: list[_Sample] = []
    established_tick: int | None = None
    for prev, sample in zip(run, run[1:]):
        moving = _moving_edge(prev, sample, rate)
        if streak and (not moving or not _same_direction(streak[0], streak[1], prev, sample)):
            if established_tick is not None:
                spans.append((streak, established_tick))
            streak, established_tick = [], None
        if moving:
            if not streak:
                streak = [prev]
            streak.append(sample)
            if established_tick is None and _distance(streak[0], sample) >= PROCESS_PARAMS["move_min_displacement_units"]:
                established_tick = sample.tick
    if established_tick is not None:
        spans.append((streak, established_tick))
    return spans


def _return_spans(run: list[_Sample], rate: float) -> list[list[_Sample]]:
    spans: list[list[_Sample]] = []
    start = 0
    while start + 2 < len(run):
        if not _moving_edge(run[start], run[start + 1], rate):
            start += 1
            continue
        departed = False
        returned = False
        for end in range(start + 1, len(run)):
            if (run[end].tick - run[start].tick) / rate > PROCESS_PARAMS["return_max_sec"]:
                break
            distance = _distance(run[start], run[end])
            departed = departed or distance >= PROCESS_PARAMS["return_departure_units"]
            if departed and distance <= PROCESS_PARAMS["return_radius_units"]:
                spans.append(run[start:end + 1])
                start = end  # 一次收回只登记一次；不为每个相邻原点重复描述。
                returned = True
                break
        if not returned:
            start += 1
    return spans


def _firearm_damages(inputs: ProcessInputs) -> list[dict]:
    """damage 已由采集器验证正伤害；联合关系另需双方身份、有效边界和死亡时序。"""
    live_range = inputs.diagnostics.get("live_tick_range")
    if not isinstance(live_range, (list, tuple)) or len(live_range) != 2:
        return []
    lo, hi = (_integer(value) for value in live_range)
    if lo is None or hi is None or lo > hi:
        return []
    damages: list[dict] = []
    for event in inputs.events:
        if (event["rule"] != "damage" or event["source"] != "damages.json"
                or _normalize_weapon(event["weapon"]) not in _FIREARMS):
            continue
        victim, attacker = event["actor_key"], event["other_key"]
        if (not victim or not attacker or victim == attacker or not event["actor"] or not event["other"]
                or event["actor"].casefold() == event["other"].casefold()):
            continue
        tick = event["tick"]
        if not lo <= tick <= hi:
            continue
        # 同 tick 伤害可能就是致死命中；只排除已知死亡 tick 之后的事件。
        if any(inputs.death_ticks.get(key) is not None and tick > inputs.death_ticks[key]
               for key in (victim, attacker)):
            continue
        damages.append(event)
    return sorted(damages, key=lambda event: (
        event["tick"], event["other_key"], event["actor_key"], _normalize_weapon(event["weapon"]),
    ))


def _side_sample_before(series: list[_Sample], actor_key: str, actor: str,
                        tick: int, max_age_ticks: float) -> _Sample | None:
    index = bisect.bisect_left(series, tick, key=lambda sample: sample.tick) - 1
    if index < 0:
        return None
    sample = series[index]
    if (tick - sample.tick > max_age_ticks or sample.actor_key != actor_key
            or sample.actor.casefold() != actor.casefold() or sample.side not in ("CT", "T")
            or (sample.hp is not None and sample.hp <= 0)):
        return None
    # 最新样本未知或有冲突时不能越过它，回捞更早的已知阵营。
    first = bisect.bisect_left(series, sample.tick, key=lambda item: item.tick)
    if any(other != sample for other in series[first:index + 1]):
        return None
    return sample


def _exchange_pairs(inputs: ProcessInputs, damages: list[dict], rate: float
                    ) -> list[tuple[_EnemyDamage, _EnemyDamage]]:
    """按有效敌方伤害的相邻间隔分 episode；只返回首次可确定促成者的双向证据。"""
    params = inputs.basis.get("params", {})
    window = _number(params.get("exchange_window_sec"))
    max_age = _number(params.get("max_sample_gap_sec"))
    if ("process/exchange" not in inputs.basis.get("rules", {}) or window is None or window <= 0
            or max_age is None or max_age <= 0):
        return []
    samples = {key: sorted(series, key=lambda sample: sample.tick)
               for key, series in inputs.samples.items()}
    by_pair: dict[tuple[str, str], list[_EnemyDamage]] = {}
    for event in damages:
        victim = _side_sample_before(samples.get(event["actor_key"], []), event["actor_key"],
                                     event["actor"], event["tick"], max_age * rate)
        attacker = _side_sample_before(samples.get(event["other_key"], []), event["other_key"],
                                       event["other"], event["tick"], max_age * rate)
        if victim is None or attacker is None or victim.side == attacker.side:
            continue
        pair = tuple(sorted((event["actor_key"], event["other_key"])))
        by_pair.setdefault(pair, []).append(_EnemyDamage(event, victim, attacker))

    exchanges: list[tuple[_EnemyDamage, _EnemyDamage]] = []
    for pair, events in sorted(by_pair.items()):
        latest: dict[str, _EnemyDamage] = {}
        last_tick: int | None = None
        sides: tuple[str, str] | None = None
        resolved = False
        for tick, tick_events in groupby(events, key=lambda hit: hit.event["tick"]):
            batch = list(tick_events)
            first = batch[0]
            current_sides = tuple(first.attacker_sample.side if key == first.event["other_key"]
                                  else first.victim_sample.side for key in pair)
            if last_tick is None or (tick - last_tick) / rate > window:
                latest, resolved = {}, False
            elif current_sides != sides:
                # 同一回合阵营冲突不是新 episode；不跨冲突配对，也不在原段补发。
                latest, resolved = {}, True
            last_tick, sides = tick, current_sides
            if not resolved:
                candidates: list[tuple[_EnemyDamage, _EnemyDamage]] = []
                for hit in batch:
                    reverse = latest.get(hit.event["actor_key"])
                    if reverse is not None and (tick - reverse.event["tick"]) / rate <= window:
                        candidates.append((reverse, hit))
                triggers = {hit.event["other_key"] for _, hit in candidates}
                if len(triggers) == 1:
                    exchanges.append(candidates[0])
                    resolved = True
                elif len({hit.event["other_key"] for hit in batch}) == 2:
                    # 同 tick 首次双向无子 tick 顺序；不能随遍历选 actor，也不能等后来改称首次。
                    resolved = True
            for hit in batch:
                latest[hit.event["other_key"]] = hit
    return exchanges


def _return_hit(span: list[_Sample], damages: list[dict]) -> tuple[int, dict] | None:
    first, last = span[0], span[-1]
    departure_tick = next(sample.tick for sample in span[1:]
                          if _distance(first, sample) >= PROCESS_PARAMS["return_departure_units"])
    for event in damages:
        if event["tick"] >= last.tick:
            break
        if (departure_tick < event["tick"]
                and event["actor"].casefold() == first.actor.casefold()):
            return departure_tick, event
    return None


def _damage_ref(event: dict) -> dict:
    return {
        "source": event["source"], "tick": event["tick"], "fields": _DAMAGE_FIELDS,
        "victim": event["actor"], "victim_key": event["actor_key"],
        "attacker": event["other"], "attacker_key": event["other_key"], "weapon": event["weapon"],
    }


def _process_fact(*, rule: str, actor: str, actor_key: str, start_tick: int,
                  established_tick: int, end_tick: int, source: str, fields: list[str],
                  basis: dict, demo_sha: str, demo_round_no: int, align,
                  historical: bool = False, extra: dict | None = None,
                  context_key: str = "", p2_weapon_ref: dict | None = None,
                  spatial_supply=None, event_callout: str = "",
                  event_native: dict | None = None) -> dict:
    rule_id = f"process/{rule}"
    label, hint = _RULE_TEXT[rule]
    identity = [demo_sha, demo_round_no, basis["version"], basis["params_sha256"],
                rule_id, actor_key, context_key, start_tick, established_tick, end_tick]
    digest = hashlib.sha256(json.dumps(identity, ensure_ascii=False).encode("utf-8")).hexdigest()[:24]
    spatial_ref = {}
    if spatial_supply is not None:
        spatial_extra, spatial_ref = spatial_supply.process_location(
            demo_round_no, actor, start_tick, established_tick, rule, event_callout=event_callout,
            event_native=event_native,
        )
        extra = {**(extra or {}), **spatial_extra}
    return {
        "fact_id": f"rr_{digest}", "kind": "rule_relation", "event_tick": established_tick,
        "established_at_sec": round(float(align.to_video_time(established_tick)), 3),
        "observed_at_sec": None,
        "valid_until_sec": None if historical else round(float(align.to_video_time(end_tick)), 3),
        "payload": {"rule_id": rule_id, "actor": actor, "label": label,
                    "action_start_sec": round(float(align.to_video_time(start_tick)), 3), **(extra or {})},
        "depends_on": [],
        "evidence_ref": {
            "kind": "dem_process", "demo_round_no": demo_round_no, "actor_key": actor_key,
            "rule_version": basis["version"], "params_sha256": basis["params_sha256"],
            "source": source, "fields": fields,
            "support_start_tick": start_tick, "support_end_tick": established_tick,
            # 后续范围只用于合并与有效期，不能拿它证明早时刻已有连射/多次受击。
            "extent_end_tick": end_tick, "context_key": context_key,
            **({"p2_weapon": p2_weapon_ref} if p2_weapon_ref is not None else {}),
            **({"spatial": spatial_ref} if spatial_ref else {}),
            # MVP-S1：事件原生坐标/朝向只作证据（B 请求体不收原始坐标数组）。
            **({"event_native": event_native} if event_native else {}),
        },
    }


def build_process_facts(*, inputs: ProcessInputs, demo_sha: str, demo_round_no: int,
                        align, spatial_supply=None) -> tuple[list[dict], dict]:
    """全员规则生产；不承担 B 预算、POV 身份推断或宏观战术判定。"""
    diagnostics = dict(inputs.diagnostics)
    if diagnostics["status"] == "unavailable":
        return [], diagnostics
    facts: list[dict] = []
    rate = inputs.basis["params"]["demo_tick_rate"]
    common = {"basis": inputs.basis, "demo_sha": demo_sha, "demo_round_no": demo_round_no, "align": align,
              "spatial_supply": spatial_supply}
    groups: dict[tuple[str, str, str, str], list[dict]] = {}
    for event in inputs.events:
        group_key = (event["rule"], event["actor_key"], event["other_key"], _normalize_weapon(event["weapon"]))
        groups.setdefault(group_key, []).append(event)
    for events in groups.values():
        clusters: list[list[dict]] = []
        for event in events:
            if not clusters or (event["tick"] - clusters[-1][-1]["tick"]) / rate > PROCESS_PARAMS["event_merge_gap_sec"]:
                clusters.append([])
            clusters[-1].append(event)
        for cluster in clusters:
            first, last = cluster[0], cluster[-1]
            extra = {"weapon": first["weapon"]} if first["weapon"] else {}
            if first["other"]:
                extra["attacker"] = first["other"]
            if first["rule"] == "damage" and _normalize_weapon(first["weapon"]) in _FIREARMS:
                extra["label"] = _LABEL_VARIANTS["damage"]["firearm"]
            # 事件行自带点位优先：开火取 fired.callout，伤害取受击者 victim_callout。
            event_callout = _text(first.get("callout") or first.get("victim_callout"))
            if event_callout:
                extra["callout"] = event_callout
            # 事件原生坐标/朝向只作证据：B 请求体投影不收原始坐标数组。
            # 旧件没有这些键时 event_native 为空，不写证据键（旧件逐字节不变）。
            native_values = {key: value for key, value in first.items()
                             if key not in {"tick", "actor", "actor_key", "rule", "weapon",
                                             "other", "other_key", "source", "callout"}}
            event_native = ({**native_values, "event_tick": int(first["tick"]), "source": first["source"]}
                            if native_values else None)
            fields = (["tick", "round_no", "shooter", "shooter_steam", "weapon"] if first["rule"] == "fire"
                      else _DAMAGE_FIELDS)
            # 已发生事件可作历史材料；不在首发/首次受击时声明整段的次数或总伤害。
            facts.append(_process_fact(
                rule=first["rule"], actor=first["actor"], actor_key=first["actor_key"],
                start_tick=first["tick"], established_tick=first["tick"], end_tick=last["tick"],
                source=first["source"], fields=fields, historical=True, extra=extra,
                context_key=f"{first['other_key']}|{_normalize_weapon(first['weapon'])}",
                event_callout=event_callout, event_native=event_native, **common,
            ))
    damages = _firearm_damages(inputs)
    damages_by_victim: dict[str, list[dict]] = {}
    for event in damages:
        damages_by_victim.setdefault(event["actor_key"], []).append(event)
    for previous, current in _exchange_pairs(inputs, damages, rate):
        first, last = previous.event, current.event
        fact = _process_fact(
            rule="exchange", actor=last["other"], actor_key=last["other_key"],
            start_tick=first["tick"], established_tick=last["tick"], end_tick=last["tick"],
            source=last["source"], fields=_DAMAGE_FIELDS, historical=True,
            extra={"side": current.attacker_sample.side, "related_players": [last["other"], last["actor"]]},
            context_key=json.dumps([first["other_key"], first["actor_key"], _normalize_weapon(first["weapon"]),
                                    _normalize_weapon(last["weapon"])], ensure_ascii=False), **common,
        )
        fact["evidence_ref"]["damage_events"] = [_damage_ref(first), _damage_ref(last)]
        side_samples = {(sample.actor_key, sample.tick): sample for hit in (previous, current)
                        for sample in (hit.victim_sample, hit.attacker_sample)}
        fact["evidence_ref"]["side_samples"] = [
            {"source": inputs.basis["tick_source"], "tick": sample.tick, "actor_key": sample.actor_key,
             "actor": sample.actor, "fields": _SIDE_FIELDS}
            for _, sample in sorted(side_samples.items())
        ]
        facts.append(fact)
    for key, series in sorted(inputs.samples.items()):
        action_ticks = sorted(set(inputs.interrupt_ticks.get(key, [])))
        for run in _sample_runs(series, inputs.death_ticks.get(key), rate):
            for rule, spans in (("hold", _hold_spans(run, action_ticks, rate)), ("move", _move_spans(run, rate))):
                for span, established in spans:
                    first, last = span[0], span[-1]
                    extra = {"side": first.side} if first.side else {}
                    p2_ref = None
                    if rule == "hold":
                        extra["weapon"] = first.weapon
                        if first.scoped is True:
                            extra["label"] = _LABEL_VARIANTS["hold"]["scoped"]
                        elif first.ducking is True:
                            extra["label"] = _LABEL_VARIANTS["hold"]["ducking"]
                        borrowed = [sample for sample in span if sample.p2_weapon_query_tick is not None]
                        if borrowed:
                            support = [sample.p2_weapon_query_tick for sample in borrowed if sample.tick <= established]
                            extent = [sample.p2_weapon_query_tick for sample in borrowed]
                            p2_ref = {"source": inputs.basis["p2_source"], "field": "where.players.weapon",
                                      "support_query_tick_range": [min(support), max(support)] if support else [],
                                      "extent_query_tick_range": [min(extent), max(extent)]}
                    facts.append(_process_fact(
                        rule=rule, actor=first.actor, actor_key=key, start_tick=first.tick,
                        established_tick=established, end_tick=last.tick,
                        source=inputs.basis["tick_source"], fields=_HOLD_FIELDS if rule == "hold" else _SAMPLE_FIELDS,
                        # move 是已完成位移（与 return/fire/damage 同为历史动作，不设过期截止）；hold 为持续架守状态仍按结束 tick 截断。
                        historical=(rule == "move"),
                        extra=extra, p2_weapon_ref=p2_ref,
                        context_key=f"{_normalize_weapon(first.weapon)}|{first.scoped}|{first.ducking}" if rule == "hold" else "",
                        **common,
                    ))
            for span in _return_spans(run, rate):
                first, last = span[0], span[-1]
                support = (_return_hit(span, damages_by_victim.get(key, []))
                           if "process/return_after_hit" in inputs.basis.get("rules", {}) else None)
                extra = {"side": first.side} if first.side else {}
                context_key = ""
                if support is not None:
                    departure_tick, hit = support
                    extra.update(attacker=hit["other"], weapon=hit["weapon"],
                                 related_players=[first.actor, hit["other"]])
                    context_key = json.dumps([hit["tick"], hit["other_key"], _normalize_weapon(hit["weapon"])],
                                             ensure_ascii=False)
                fact = _process_fact(
                    rule="return_after_hit" if support is not None else "return",
                    actor=first.actor, actor_key=key, start_tick=first.tick,
                    established_tick=last.tick, end_tick=last.tick,
                    source=inputs.basis["tick_source"], fields=_SAMPLE_FIELDS, historical=True,
                    extra=extra, context_key=context_key, **common,
                )
                if support is not None:
                    fact["evidence_ref"]["departure_tick"] = departure_tick
                    fact["evidence_ref"]["damage_events"] = [_damage_ref(hit)]
                facts.append(fact)
    facts.sort(key=lambda fact: (fact["established_at_sec"], fact["event_tick"], fact["fact_id"]))
    diagnostics["status"] = "emitted" if facts else "no_match"
    diagnostics["rule_counts"] = dict(Counter(fact["payload"]["rule_id"] for fact in facts))
    return facts, diagnostics
