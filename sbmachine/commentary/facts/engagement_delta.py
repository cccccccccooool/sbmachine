"""P3A 一波交火差量（p3a_engagement_delta）。

全部在内存里完成：从选材前的原始 fire / damage / kill / 约半秒状态样本
构造「一波交火」，比对核心选手前后状态，再以独立 `kind="engagement"`
事实行进入本回合 `round_fact_stream.facts`。
不读 diagnostics、不挂宿主、不设数量/间隔额度、不落内部交火 ID，缺料只省略该项。
"""
from __future__ import annotations

import bisect
import hashlib
import logging
import math
from dataclasses import dataclass, field
from typing import Any

from sbmachine.commentary.facts.process_facts import _FIREARMS
from sbmachine.commentary.facts.bomb_state import (
    _changes as _bomb_state_changes,
    bomb_carrier_at,
)
from sbmachine.commentary.facts.rule_compare import _normalize_weapon
from sbmachine.commentary.facts.round_facts import stable_fact_id
from sbmachine.commentary.facts.spatial_context import load_map_template

ENGAGEMENT_KIND = "engagement"
LABEL_WITH_CHANGE = "交火后的站位变化"
LABEL_PLAIN = "一波交火"

# 首版选材参数（写手不受这些参数约束）
MERGE_WINDOW_SEC = 6.0
EXCHANGE_WINDOW_SEC = 3.0
FIRE_MERGE_SEC = 0.75
BEFORE_WINDOW_SEC = 1.0
AFTER_WINDOW_SEC = 2.0
SAMPLE_GAP_SEC = 1.0
FLOOR_BAND_UNITS = 48.0
DIRECTION_SECTOR_DEG = 45.0
CROSSFIRE_MIN_DEG = 45.0
JOIN_PRIOR_WINDOW_SEC = 1.0
BOMB_MOVE_MIN_UNITS = 300.0
_REAL_CHANGE_TYPES = {"move", "hold", "join", "bomb"}
_AXIS8 = ("+X", "+X+Y", "+Y", "-X+Y", "-X", "-X-Y", "-Y", "+X-Y")
_VALID_SIDES = frozenset({"T", "CT"})


@dataclass
class _Wave:
    """内存中的一波交火；不序列化、不落盘。"""

    pair: tuple[str, str]
    names: dict[str, str]
    first_action_tick: int
    last_action_tick: int
    fires: list[dict] = field(default_factory=list)
    damages: list[dict] = field(default_factory=list)
    kill: dict | None = None
    used_sample_ticks: set[int] = field(default_factory=set)
    pending_ticks: dict[int, set[int]] = field(default_factory=dict)
    display: tuple[str, str] = ("", "")
    before: dict[str, dict] = field(default_factory=dict)
    after: dict[str, list[dict]] = field(default_factory=dict)
    # 仅内存：后态可信段排他上界（首个断档/非法 HP/死亡边界），按 steam 记录
    after_valid_until: dict[str, int] = field(default_factory=dict)
    # 仅内存：后态取样基点取伤害 episode 核心结束，边界止于下一 episode 首 tick
    change_base_tick: int | None = None
    change_limit_tick: int | None = None

    @property
    def anchor_tick(self) -> int:
        return max([self.last_action_tick] + [r["tick"] for r in self.after.get(k, ())
                                              for k in self.pair]) if self.after else self.last_action_tick


def _steam(row: dict, prefix: str) -> str:
    return str(row.get(f"{prefix}_steam") or row.get(f"{prefix}_steamid") or "")


def _name(row: dict, prefix: str) -> str:
    return str(row.get(prefix) or "")


def _tick(row: dict) -> int:
    return int(row.get("tick") or 0)


def _hp_value(row: dict) -> int | None:
    """样本 HP 的实际值；缺省即无值，转换失败也返回 None，不补任何默认值。"""
    raw = row.get("hp")
    if raw is None:
        return None
    try:
        return int(raw)
    except (TypeError, ValueError):
        return None


def _is_gun_damage(row: dict) -> bool:
    if _normalize_weapon(row.get("weapon")) not in _FIREARMS:
        return False
    if not (_steam(row, "attacker") and _steam(row, "victim")):
        return False
    if _steam(row, "attacker") == _steam(row, "victim"):
        return False
    try:
        return float(row.get("health_dmg") or 0) > 0
    except (TypeError, ValueError):
        return False


def _index_by_round(rows: list[dict]) -> dict[int, list[dict]]:
    result: dict[int, list[dict]] = {}
    for row in rows or ():
        try:
            round_no = int(row.get("round_no") or 0)
        except (TypeError, ValueError):
            continue
        result.setdefault(round_no, []).append(row)
    for items in result.values():
        items.sort(key=_tick)
    return result


def _death_ticks(kills: list[dict]) -> dict[str, set[int]]:
    """伤亡时刻只取原生击杀；身份优先 steamid，退回姓名。"""
    deaths: dict[str, set[int]] = {}
    for row in kills or ():
        tick = _tick(row)
        for key in (_steam(row, "victim"), _name(row, "victim")):
            if key:
                deaths.setdefault(key, set()).add(tick)
    return deaths


def _alive_at(steam: str, name: str, tick: int, deaths: dict[str, set[int]]) -> bool:
    """已确认死亡之后不再生成该人的位置/补入观测。"""
    return not any(tick >= death for key in (steam, name) if key
                   for death in deaths.get(key, ()))


def _local_callouts(wave: _Wave) -> set[str]:
    """本波核心局部的实际具名点，仅来自事件与有效端点样本。"""
    places: set[str] = set()
    for steam in wave.pair:
        row = wave.before.get(steam)
        if row is not None and row.get("callout"):
            places.add(str(row["callout"]))
    for rows in wave.after.values():
        for row in rows:
            if row.get("callout"):
                places.add(str(row["callout"]))
    for row in list(wave.fires) + list(wave.damages):
        for key in ("callout", "attacker_callout", "victim_callout"):
            value = row.get(key)
            if value:
                places.add(str(value))
    return places


def _has_real_change(delta: dict) -> bool:
    """position 只是单端上下文，不算站位变化/独立资格。"""
    return any(str(item.get("type") or "") in _REAL_CHANGE_TYPES
               for item in delta.get("changes", ()))


def _bearing_deg(x1: float, y1: float, x2: float, y2: float) -> float:
    return math.degrees(math.atan2(float(y2) - float(y1), float(x2) - float(x1)))


def _angle_gap(a: float, b: float) -> float:
    return abs((float(a) - float(b) + 180.0) % 360.0 - 180.0)


def _axis8_of(yaw: float) -> str:
    return _AXIS8[int(round((float(yaw) % 360.0) / 45.0)) % 8]


def _facing(row: dict, target: dict, *, yaw_key: str = "yaw") -> tuple[bool, float]:
    """开火视角与目标所在位置粗对齐（约 45° 扇区），只用于方向线索。"""
    if row.get(yaw_key) is None or target.get("x") is None or target.get("y") is None:
        return False, 0.0
    if row.get("x") is None or row.get("y") is None:
        return False, 0.0
    gap = _angle_gap(float(row[yaw_key]),
                     _bearing_deg(float(row["x"]), float(row["y"]),
                                  float(target["x"]), float(target["y"])))
    return gap <= DIRECTION_SECTOR_DEG, gap


def _same_floor(a: dict, b: dict) -> bool:
    if a.get("z") is None or b.get("z") is None:
        return False
    return abs(float(a["z"]) - float(b["z"])) <= FLOOR_BAND_UNITS


def _pair_has_exchange(rows: list[dict], rate: float) -> bool:
    for index, hit in enumerate(rows):
        for reply in rows[index + 1:]:
            if (_steam(reply, "attacker") == _steam(hit, "victim")
                    and _steam(reply, "victim") == _steam(hit, "attacker")
                    and _tick(reply) - _tick(hit) <= EXCHANGE_WINDOW_SEC * rate):
                return True
    return False

def _z_by_steam(row: dict) -> dict[str, float]:
    """记录内每个稳定 steam 身份的 z；攻守槽位互换不影响对应。"""
    found: dict[str, float] = {}
    for prefix in ("attacker", "victim"):
        steam = _steam(row, prefix)
        if not steam or steam in found:
            continue
        raw = row.get(f"{prefix}_z")
        if raw is None:
            continue
        try:
            found[steam] = float(raw)
        except (TypeError, ValueError):
            continue
    return found


def _same_damage_floor(previous: dict, row: dict) -> bool:
    """相邻原生枪伤的同人位置仍在同一层带内；缺同一身份 z 时不据此分段。"""
    left = _z_by_steam(previous)
    right = _z_by_steam(row)
    for steam, z_left in left.items():
        z_right = right.get(steam)
        if z_right is None:
            continue
        if abs(z_left - z_right) > FLOOR_BAND_UNITS:
            return False
    return True


def _samples_continuous(sample_ticks: list[int], lo: int, hi: int, rate: float) -> bool:
    """缺口两端之间仍有连续可信采样；缺样本时不据此强行分段。"""
    if not sample_ticks:
        return True
    tolerance = SAMPLE_GAP_SEC * rate * 1.5
    inside = [tick for tick in sample_ticks if lo <= tick <= hi]
    if not inside:
        return False
    if inside[0] - lo > tolerance or hi - inside[-1] > tolerance:
        return False
    return all(inside[i] - inside[i - 1] <= tolerance for i in range(1, len(inside)))
def _wave_from_damages(*, pair: tuple[str, str], rows: list[dict], fires: list[dict],
                       kills: list[dict], samples: list[dict], rate: float) -> list[_Wave]:
    """同一对人的直接枪伤按 6 秒、换层与断采样边界分段；双方互中或双方开火相向才算同一波。"""
    waves: list[_Wave] = []
    sample_ticks = [int(row["tick"]) for row in samples]
    episodes: list[list[dict]] = []
    # 每段排他上界：先于任何 kill 认领独立确立，只用伤害/采样本身的分段依据。
    limits: list[int | None] = []
    for row in rows:
        boundary = not episodes
        limit: int | None = None
        if not boundary:
            previous = episodes[-1][-1]
            gap = _tick(row) - _tick(previous)
            sample_split = (gap > SAMPLE_GAP_SEC * rate * 1.5
                            and not _samples_continuous(sample_ticks,
                                                        _tick(previous), _tick(row), rate))
            floor_split = not _same_damage_floor(previous, row)
            if (gap > MERGE_WINDOW_SEC * rate
                    or floor_split or sample_split):
                boundary = True
                # 时间 gap：六秒窗边缘与下一段首 tick 的较早者（排他）。
                limit = min(_tick(previous) + int(MERGE_WINDOW_SEC * rate), _tick(row))
                if floor_split or sample_split:
                    # 换层/断采样：保守地以本段最后伤害 tick 之后为界（排他），
                    # 仍允许同 tick 的 kill，但不跨到下一段。
                    limit = min(limit, _tick(previous) + 1)
        if boundary:
            if episodes:
                # 前一段的排他上界在分段时确定，只作用于前一段。
                limits[-1] = limit
            episodes.append([])
            limits.append(None)
        episodes[-1].append(row)

    deaths = _death_ticks(kills)
    for episode_index, episode in enumerate(episodes):
        first, last = _tick(episode[0]), _tick(episode[-1])
        next_first = (_tick(episodes[episode_index + 1][0])
                      if episode_index + 1 < len(episodes) else None)
        episode_limit = limits[episode_index]
        fire_bounds = [bound for bound in (next_first, episode_limit) if bound is not None]
        fire_limit = min(fire_bounds) if fire_bounds else None
        related_fires = [
            fire for fire in fires
            if _steam(fire, "shooter") in pair
            and first - int(rate) <= _tick(fire) <= last + int(EXCHANGE_WINDOW_SEC * rate)
            and (fire_limit is None or _tick(fire) < fire_limit)
            and _alive_at(_steam(fire, "shooter"), _name(fire, "shooter"), _tick(fire), deaths)
        ]
        if not _pair_has_exchange(episode, rate):
            by_shooter: dict[str, list[dict]] = {}
            for fire in related_fires:
                by_shooter.setdefault(_steam(fire, "shooter"), []).append(fire)
            if not all(by_shooter.get(steam) for steam in pair):
                continue
            if not any(_facing(a, b)[0] and _facing(b, a)[0]
                       for a in by_shooter[pair[0]] for b in by_shooter[pair[1]]):
                continue
        names: dict[str, str] = {}
        for row in episode:
            names.setdefault(_steam(row, "attacker"), _name(row, "attacker"))
            names.setdefault(_steam(row, "victim"), _name(row, "victim"))
        for fire in related_fires:
            names.setdefault(_steam(fire, "shooter"), _name(fire, "shooter"))
        wave = _Wave(
            pair=pair, names=names,
            display=(_steam(episode[0], "attacker"), _steam(episode[0], "victim")),
            first_action_tick=min([first] + [_tick(f) for f in related_fires]),
            last_action_tick=max([last] + [_tick(f) for f in related_fires]),
            fires=related_fires, damages=list(episode),
        )
        for kill in kills:
            if (_steam(kill, "attacker") in pair and _steam(kill, "victim") in pair
                    and _tick(kill) >= first
                    and (episode_limit is None or _tick(kill) < episode_limit)
                    and abs(_tick(kill) - last) <= MERGE_WINDOW_SEC * rate):
                wave.kill = kill
                wave.last_action_tick = max(wave.last_action_tick, _tick(kill))
                break
        core_end = max(last, _tick(wave.kill) if wave.kill is not None else last)
        wave.change_base_tick = core_end
        wave.change_limit_tick = episode_limit
        waves.append(wave)
    return waves


def _wave_from_fires_only(*, fires: list[dict], rate: float,
                          covered_windows: dict[tuple[str, str], list[tuple[int, int]]]) -> list[_Wave]:
    """开火串成对成波：0.75 秒连发先合串，再在 3 秒窗内按相向几何聚合。"""
    merge_ticks = int(FIRE_MERGE_SEC * rate)
    bursts: list[dict] = []
    last_by_key: dict[tuple[str, str], dict] = {}
    for row in sorted(fires, key=_tick):
        shooter = _steam(row, "shooter")
        if not shooter:
            continue
        tick = _tick(row)
        weapon = _normalize_weapon(row.get("weapon"))
        key = (shooter, weapon)
        current = last_by_key.get(key)
        geo = (row if all(row.get(key) is not None for key in ("x", "y", "z", "yaw"))
               else None)
        if current is not None and tick - current["end"] <= merge_ticks:
            current["end"] = tick
            current["rows"].append(row)
            if current["geo"] is None and geo is not None:
                current["geo"] = geo
            continue
        burst = {"shooter": shooter, "weapon": weapon, "start": tick, "end": tick,
                 "rows": [row], "geo": geo}
        bursts.append(burst)
        last_by_key[key] = burst

    completed: list[_Wave] = []
    current_by_pair: dict[tuple[str, str], _Wave] = {}
    window_ticks = EXCHANGE_WINDOW_SEC * rate
    for index, left in enumerate(bursts):
        for right in bursts[index + 1:]:
            if right["start"] - left["end"] > window_ticks:
                break
            a, b = left["shooter"], right["shooter"]
            if a == b:
                continue
            pair = tuple(sorted((a, b)))
            candidate_start = min(left["start"], right["start"])
            candidate_end = max(left["end"], right["end"])
            if any(candidate_start <= hi and lo <= candidate_end
                   for lo, hi in covered_windows.get(pair, ())):
                continue
            geo_a, geo_b = left["geo"], right["geo"]
            if geo_a is None or geo_b is None:
                continue
            if not (_facing(geo_a, geo_b)[0] and _facing(geo_b, geo_a)[0]):
                continue
            if not _same_floor(geo_a, geo_b) or any(
                    geo_a.get(key) is None or geo_b.get(key) is None for key in ("x", "y")):
                continue
            if math.hypot(float(geo_a["x"]) - float(geo_b["x"]),
                          float(geo_a["y"]) - float(geo_b["y"])) > 1500.0:
                continue
            fires_in_wave = list(left["rows"]) + list(right["rows"])
            existing = current_by_pair.get(pair)
            if (existing is not None
                    and max(0, candidate_start - existing.last_action_tick,
                            existing.first_action_tick - candidate_end) <= window_ticks):
                seen = {id(row) for row in existing.fires}
                added = [row for row in fires_in_wave if id(row) not in seen]
                if added:
                    existing.fires.extend(added)
                    existing.first_action_tick = min(existing.first_action_tick,
                                                     candidate_start)
                    existing.last_action_tick = max(existing.last_action_tick,
                                                    candidate_end)
            else:
                if existing is not None:
                    completed.append(existing)
                seen: set[int] = set()
                unique_rows: list[dict] = []
                for row in fires_in_wave:
                    if id(row) in seen:
                        continue
                    seen.add(id(row))
                    unique_rows.append(row)
                existing = _Wave(
                    pair=pair, display=(a, b),
                    names={a: _name(left["rows"][0], "shooter"),
                           b: _name(right["rows"][0], "shooter")},
                    first_action_tick=candidate_start,
                    last_action_tick=candidate_end,
                    fires=unique_rows,
                )
                current_by_pair[pair] = existing
    return completed + list(current_by_pair.values())


def _build_waves(*, fires: list[dict], damages: list[dict], kills: list[dict],
                 samples: list[dict], rate: float) -> list[_Wave]:
    fires = [row for row in fires if _normalize_weapon(row.get("weapon")) in _FIREARMS]
    damages = [row for row in damages if _is_gun_damage(row)]
    kills = [row for row in kills if _normalize_weapon(row.get("weapon")) in _FIREARMS]

    by_pair: dict[tuple[str, str], list[dict]] = {}
    for row in damages:
        pair = tuple(sorted((_steam(row, "attacker"), _steam(row, "victim"))))
        by_pair.setdefault(pair, []).append(row)

    waves: list[_Wave] = []
    for pair, rows in by_pair.items():
        waves.extend(_wave_from_damages(pair=pair, rows=rows, fires=fires, kills=kills,
                                         samples=samples, rate=rate))
    covered_windows: dict[tuple[str, str], list[tuple[int, int]]] = {}
    for wave in waves:
        covered_windows.setdefault(wave.pair, []).append(
            (wave.first_action_tick, wave.last_action_tick))
    waves.extend(_wave_from_fires_only(fires=fires, rate=rate,
                                       covered_windows=covered_windows))
    waves.sort(key=lambda wave: (wave.first_action_tick, wave.pair))
    return waves


def _attach_states(wave: _Wave, samples: list[dict], rate: float) -> None:
    """首个动作前最近样本 + 核心结束后 2 秒内样本；单次最多往回借 1 秒。"""
    if not samples:
        return
    ticks = [int(row["tick"]) for row in samples]
    pos = bisect.bisect_left(ticks, wave.first_action_tick)
    if pos > 0:
        tick = ticks[pos - 1]
        if wave.first_action_tick - tick <= BEFORE_WINDOW_SEC * rate:
            for row in samples:
                if int(row["tick"]) == tick:
                    steam = str(row.get("steamid") or "")
                    if steam not in wave.pair:
                        continue
                    raw_hp = row.get("hp")
                    if raw_hp is not None:
                        hp = _hp_value(row)
                        if hp is None:
                            logging.getLogger(__name__).warning(
                                "engagement invalid hp: steam=%s tick=%s value=%r",
                                steam, tick, raw_hp)
                            continue
                        if hp <= 0:
                            continue
                    wave.before[steam] = row
    base = (wave.change_base_tick if wave.change_base_tick is not None
            else wave.last_action_tick)
    hi = base + int(AFTER_WINDOW_SEC * rate)
    ordered: dict[str, list[dict]] = {steam: [] for steam in wave.pair}
    for row in samples:
        steam = str(row.get("steamid") or "")
        if steam in ordered:
            ordered[steam].append(row)
    for rows in ordered.values():
        rows.sort(key=_tick)
    tolerance = SAMPLE_GAP_SEC * rate * 1.5
    logger = logging.getLogger(__name__)
    for steam in wave.pair:
        rows = ordered.get(steam) or []
        before = wave.before.get(steam)
        if before is not None:
            start, start_inclusive = _tick(before), False
        else:
            start, start_inclusive = base, True
        limit = hi + 1
        if wave.change_limit_tick is not None:
            limit = min(limit, wave.change_limit_tick)
        previous_tick: int | None = None
        for row in rows:
            tick = _tick(row)
            if tick < start or (tick == start and not start_inclusive):
                previous_tick = tick
                continue
            if previous_tick is not None and tick - previous_tick > tolerance:
                # 个人采样断档：收紧有效上界至当前 tick，不跨档继续收集
                limit = tick
                break
            previous_tick = tick
            if tick >= limit:
                break
            raw_hp = row.get("hp")
            if raw_hp is not None:
                hp = _hp_value(row)
                if hp is None:
                    logger.warning("engagement invalid hp: steam=%s tick=%s value=%r",
                                   steam, tick, raw_hp)
                    limit = tick
                    break
                if hp <= 0:
                    limit = tick
                    break
            if tick >= base:
                wave.after.setdefault(steam, []).append(row)
        wave.after_valid_until[steam] = limit
    for rows in wave.after.values():
        rows.sort(key=_tick)


def _confirmed_pair(rows: list[dict], rate: float,
                    *, limit_tick: int | None = None) -> tuple[dict, dict] | None:
    """个人有效段内连续两个有效同点同层采样才确认留位/换位；遇边界即停。"""
    tolerance = SAMPLE_GAP_SEC * rate * 1.5
    for index in range(len(rows) - 1):
        left, right = rows[index], rows[index + 1]
        left_tick, right_tick = _tick(left), _tick(right)
        if limit_tick is not None and (left_tick >= limit_tick or right_tick >= limit_tick):
            break
        gap = right_tick - left_tick
        if gap <= 0 or gap > tolerance:
            break
        if (left.get("callout") and left.get("callout") == right.get("callout")
                and _same_floor(left, right)):
            return left, right
    return None




def _opening(wave: _Wave) -> dict | None:
    candidates = [("first_gun_hit", row, _steam(row, "attacker"), _name(row, "attacker"))
                  for row in wave.damages]
    candidates += [("first_observed_fire", row, _steam(row, "shooter"), _name(row, "shooter"))
                   for row in wave.fires]
    if not candidates:
        return None
    first_tick = min(_tick(row) for _, row, _, _ in candidates)
    same_tick = [item for item in candidates if _tick(item[1]) == first_tick]
    if any(item[0] == "first_gun_hit" for item in same_tick):
        same_tick = [item for item in same_tick if item[0] == "first_gun_hit"]
    kind, row, steam, name = sorted(same_tick, key=lambda item: (item[2], item[3]))[0]
    if not name or not steam:
        return None
    opening = {"type": kind, "by": name, "tick": _tick(row)}
    weapon = _normalize_weapon(row.get("weapon"))
    if weapon:
        opening["weapon"] = weapon
    return opening


def _hits(wave: _Wave) -> list[dict]:
    totals: dict[tuple[str, str, str], dict] = {}
    for row in wave.damages:
        key = (_steam(row, "attacker"), _steam(row, "victim"),
               _normalize_weapon(row.get("weapon")))
        item = totals.setdefault(key, {
            "by": _name(row, "attacker"), "on": _name(row, "victim"),
            "weapon": str(row.get("weapon") or ""), "hp_damage": 0,
            "damage_ticks": {},
        })
        try:
            damage = int(row.get("health_dmg") or 0)
        except (TypeError, ValueError):
            continue
        item["hp_damage"] += damage
        tick = _tick(row)
        item["damage_ticks"][tick] = item["damage_ticks"].get(tick, 0) + damage
    hits = []
    for item in totals.values():
        if item["hp_damage"] <= 0 or not item["by"] or not item["on"]:
            continue
        item["damage_ticks"] = [
            {"tick": tick, "hp_damage": damage}
            for tick, damage in sorted(item["damage_ticks"].items())
        ]
        hits.append(item)
    hits.sort(key=lambda item: (-item["hp_damage"], item["by"], item["on"], item["weapon"]))
    return hits


def _changes(wave: _Wave, rate: float, *, join: tuple[dict, str, dict] | None,
            bomb: dict | None,
            positions: list[tuple[int, str, dict]]) -> list[dict]:
    """波内真实变化与端点全收；position 只作单端观测，不给独立资格。"""
    changes: list[dict] = []
    changed: set[str] = set()
    for steam in wave.display:
        before = wave.before.get(steam)
        limit = wave.after_valid_until.get(steam)
        if wave.change_limit_tick is not None:
            limit = (wave.change_limit_tick if limit is None
                     else min(limit, wave.change_limit_tick))
        confirmed = _confirmed_pair(wave.after.get(steam) or [], rate, limit_tick=limit)
        if not before or not confirmed:
            continue
        name = wave.names.get(steam) or str(before.get("name") or "")
        if not name:
            continue
        _, last = confirmed
        hp = _hp_value(last)
        if hp is None or hp <= 0:
            continue
        wave.used_sample_ticks.add(_tick(last))
        item: dict[str, Any] = {"player": name}
        if before.get("callout") and last.get("callout") and before["callout"] != last["callout"]:
            item.update({"type": "move", "from": before["callout"], "to": last["callout"]})
        elif last.get("callout"):
            item.update({"type": "hold", "at": last["callout"]})
        else:
            continue
        item["hp_after"] = hp
        changes.append(item)
        changed.add(steam)
    if join is not None:
        item, steam, row = join
        changes.append(item)
        changed.add(steam)
        wave.names.setdefault(steam, str(row.get("name") or ""))
        wave.pending_ticks[id(item)] = {_tick(row)}
    if bomb is not None:
        changes.append(bomb["item"])
        wave.pending_ticks[id(bomb["item"])] = set(bomb["ticks"])
    for tick, steam, item in positions:
        if steam in changed:
            continue
        changes.append(item)
        changed.add(steam)
        wave.pending_ticks[id(item)] = {tick}
    return changes


def _positions(wave: _Wave, deaths: dict[str, set[int]], rate: float) -> list[tuple[int, str, dict]]:
    """只报实际存活端点的单端观测，不拼过程、不带血量。"""
    items: list[tuple[int, str, dict]] = []
    for steam in wave.display:
        before = wave.before.get(steam)
        name = wave.names.get(steam) or str((before or {}).get("name") or "")
        if not name:
            continue
        if before is not None and before.get("callout") \
                and _alive_at(steam, name, _tick(before), deaths):
            items.append((_tick(before), steam, {
                "type": "position", "player": name,
                "at": str(before["callout"]), "phase": "before"}))
        for row in wave.after.get(steam) or []:
            if not row.get("callout"):
                continue
            hp = _hp_value(row)
            if hp is None or hp <= 0 or not _alive_at(steam, name, _tick(row), deaths):
                continue
            items.append((_tick(row), steam, {
                "type": "position", "player": name,
                "at": str(row["callout"]), "phase": "after"}))
            break
    items.sort(key=lambda entry: (entry[0], entry[1],
                                  0 if entry[2]["phase"] == "before" else 1))
    return items


def _join_associated(*, candidate_steam: str, opponents: list[str], wave: _Wave,
                     arrival: dict, directions: list[dict], fires: list[dict],
                     damages: list[dict], deaths: dict[str, set[int]],
                     rate: float) -> bool:
    """到场必须对本波对手有直接关联，或与已成立的粗方向一致。"""
    lo = wave.first_action_tick - int(rate)
    hi = wave.last_action_tick + int(AFTER_WINDOW_SEC * rate)
    for row in damages:
        if (lo <= _tick(row) <= hi and _steam(row, "attacker") == candidate_steam
                and _steam(row, "victim") in opponents):
            return True
    for fire in fires:
        if not (lo <= _tick(fire) <= hi) or _steam(fire, "shooter") != candidate_steam:
            continue
        for opponent in opponents:
            target = wave.before.get(opponent)
            if target is not None and not _alive_at(opponent,
                    str(target.get("name") or ""), _tick(target), deaths):
                target = None
            if target is None:
                target = next((row for row in wave.after.get(opponent) or []
                               if _alive_at(opponent, str(row.get("name") or ""),
                                            _tick(row), deaths)), None)
            if target is not None and _same_floor(fire, target) and _facing(fire, target)[0]:
                return True
    return any(str(item.get("toward") or "") == str(arrival.get("callout") or "")
               for item in directions)


def _join(*, wave: _Wave, samples: list[dict], fires: list[dict], damages: list[dict],
          directions: list[dict], deaths: dict[str, set[int]],
          rate: float) -> tuple[dict, str, dict] | None:
    """第三人从局部外连续实测到场并关联本波对手，才报 join。"""
    local = _local_callouts(wave)
    if not samples or not local:
        return None
    core_side: dict[str, str] = {}
    for steam in wave.pair:
        rows = ([wave.before[steam]] if steam in wave.before else []) \
            + list(wave.after.get(steam) or [])
        for row in rows:
            side = str(row.get("side") or "")
            if side:
                core_side.setdefault(steam, side)
                break
    if not core_side:
        return None
    candidates: dict[str, list[dict]] = {}
    for row in samples:
        steam = str(row.get("steamid") or "")
        if steam and steam not in wave.pair:
            candidates.setdefault(steam, []).append(row)
    lo = wave.first_action_tick - int(BEFORE_WINDOW_SEC * rate)
    hi = wave.last_action_tick + int(AFTER_WINDOW_SEC * rate)
    for steam, rows in sorted(candidates.items()):
        rows.sort(key=_tick)
        name = str(rows[0].get("name") or "")
        if not name or any(str(row.get("name") or "") not in ("", name) for row in rows):
            continue
        side = next((str(row.get("side") or "") for row in rows if row.get("side")), "")
        if not side or side not in core_side.values():
            continue
        opponents = [item for item, value in core_side.items() if value != side]
        if not opponents:
            continue
        for index in range(len(rows) - 1):
            left, right = rows[index], rows[index + 1]
            gap = _tick(right) - _tick(left)
            place = str(left.get("callout") or "")
            if not (0 < gap <= SAMPLE_GAP_SEC * rate * 1.5):
                continue
            if not place or place != str(right.get("callout") or ""):
                continue
            if place not in local or not _same_floor(left, right):
                continue
            if not (lo <= _tick(left) <= hi):
                continue
            if not (_alive_at(steam, name, _tick(left), deaths)
                    and _alive_at(steam, name, _tick(right), deaths)):
                continue
            prior = False
            for previous in reversed(rows[:index]):
                if _tick(left) - _tick(previous) > JOIN_PRIOR_WINDOW_SEC * rate:
                    break
                previous_place = str(previous.get("callout") or "")
                if (previous_place and previous_place not in local
                        and previous_place != place
                        and _same_floor(previous, left)
                        and _alive_at(steam, name, _tick(previous), deaths)):
                    prior = True
                    break
            if not prior:
                continue
            if not _join_associated(candidate_steam=steam, opponents=opponents, wave=wave,
                                    arrival=right, directions=directions, fires=fires,
                                    damages=damages, deaths=deaths, rate=rate):
                continue
            item: dict[str, Any] = {"type": "join", "player": name, "to": place}
            if right.get("hp") is not None:
                item["hp_after"] = right["hp"]
            return item, steam, right
    return None


def _bomb_relevant(*, row: dict, carriers: set[str], local: set[str],
                   wave: _Wave) -> bool:
    """只报本波持包人或本局部同层的包实变。"""
    if carriers & set(wave.names.values()):
        return True
    place = str(row.get("callout") or "")
    if place not in local:
        return False
    for steam in wave.pair:
        rows = ([wave.before[steam]] if steam in wave.before else []) \
            + list(wave.after.get(steam) or [])
        if any(str(sample.get("callout") or "") == place and _same_floor(row, sample)
               for sample in rows):
            return True
    return False


def _bomb_change(*, wave: _Wave, demo: Any, demo_round_no: int, changes: list[dict],
                 extra_participants: dict[str, str], rate: float) -> dict | None:
    """易手优先、位置其次；本波最多一项，不与已发布事实互查。"""
    if not changes:
        return None
    local = _local_callouts(wave)
    carriers = set(wave.names.values()) | {name for name in extra_participants.values() if name}
    lo = wave.first_action_tick - int(BEFORE_WINDOW_SEC * rate)
    hi = wave.last_action_tick + int(AFTER_WINDOW_SEC * rate)
    for index, point in enumerate(changes):
        tick = int(point["tick"])
        if not (lo <= tick <= hi) or point["situation"] != "pickup_after_drop":
            continue
        if index == 0 or not point["player"]:
            continue
        previous = changes[index - 1]
        from_carrier, to_carrier = str(previous["player"]), str(point["player"])
        if not from_carrier or from_carrier == to_carrier:
            continue
        if bomb_carrier_at(demo, demo_round_no, tick) != to_carrier:
            continue
        if not _bomb_relevant(row=point.get("row") or {}, carriers={from_carrier, to_carrier},
                              local=local, wave=wave):
            continue
        return {"item": {"type": "bomb", "from_carrier": from_carrier,
                             "to_carrier": to_carrier}, "ticks": [tick]}
    for previous, point in zip(changes, changes[1:]):
        first, last = int(previous["tick"]), int(point["tick"])
        if not (lo <= first <= hi and lo <= last <= hi):
            continue
        if not previous.get("carrier") or previous["carrier"] != point.get("player"):
            continue
        if point["situation"] not in {"death_drop", "dropped"}:
            continue
        old_row, new_row = previous.get("row") or {}, point.get("row") or {}
        old_place = str(old_row.get("callout") or "")
        new_place = str(new_row.get("callout") or "")
        if not old_place or old_place == new_place or not _same_floor(old_row, new_row):
            continue
        if bomb_carrier_at(demo, demo_round_no, last - 1) != previous["carrier"]:
            continue
        try:
            distance = math.hypot(float(old_row["x"]) - float(new_row["x"]),
                                  float(old_row["y"]) - float(new_row["y"]))
        except (KeyError, TypeError, ValueError):
            continue
        if distance < BOMB_MOVE_MIN_UNITS:
            continue
        if not _bomb_relevant(row=new_row, carriers={str(previous["carrier"])},
                              local=local, wave=wave):
            continue
        return {"item": {"type": "bomb", "from": old_place, "to": new_place},
                             "ticks": [first, last]}
    return None


def _directions(wave: _Wave, map_template: dict) -> list[dict]:
    """yaw 只在内部粗比：具名区优先，对不上才给 axis8；波内全收。"""
    directions: list[dict] = []
    for steam in wave.display:
        fires = [row for row in wave.fires if _steam(row, "shooter") == steam]
        if not fires:
            continue
        fire = min(fires, key=_tick)
        by = _name(fire, "shooter") or wave.names.get(steam, "")
        if not by or fire.get("yaw") is None:
            continue
        from_place = str(fire.get("callout") or "")
        target_rows = []
        for other in wave.pair:
            if other == steam:
                continue
            for row in (wave.before.get(other),):
                if row is not None:
                    target_rows.append(row)
            target_rows.extend(wave.after.get(other) or [])
        matches: list[tuple[str, str, float, int]] = []
        for target in target_rows:
            callout = str(target.get("callout") or "")
            if not callout or not _same_floor(fire, target):
                continue
            ok, gap = _facing(fire, target)
            if ok:
                area = str((map_template.get(callout) or {}).get("area") or "")
                matches.append((callout, area, gap, _tick(target)))
        toward = ""
        if matches:
            best_gap = min(item[2] for item in matches)
            sector = [item for item in matches if item[2] - best_gap <= DIRECTION_SECTOR_DEG]
            callouts = {item[0] for item in sector}
            areas = {item[1] for item in sector if item[1]}
            if len(callouts) == 1:
                toward = next(iter(callouts))
            elif len(areas) == 1:
                toward = next(iter(areas))
            if toward:
                by_callout: dict[str, int] = {}
                for item in sector:
                    by_callout[item[0]] = min(by_callout.get(item[0], item[3]), item[3])
                for tick in by_callout.values():
                    wave.used_sample_ticks.add(tick)
        item: dict[str, Any] = {"by": by}
        if from_place:
            item["from"] = from_place
        if toward:
            item["toward"] = toward
        else:
            item["axis8"] = _axis8_of(float(fire["yaw"]))
        directions.append(item)
    return directions


def _toward_center(wave: _Wave, area: str, map_template: dict) -> dict | None:
    """用本波目标区域的实际采样求中心；没有坐标就不拿地图原点代替。"""
    nodes = map_template.get("callouts") or {}
    names = {str(name) for name, node in nodes.items()
             if isinstance(node, dict) and str(node.get("area") or "") == area}
    names.add(area)
    rows: list[dict] = []
    for steam in wave.pair:
        before = wave.before.get(steam)
        if before is not None:
            rows.append(before)
        rows.extend(wave.after.get(steam) or [])
    points: list[dict] = []
    for row in rows:
        callout = str(row.get("callout") or "")
        node = nodes.get(callout) or {}
        if callout not in names and str(node.get("area") or "") != area:
            continue
        if row.get("x") is not None and row.get("y") is not None:
            points.append(row)
    if not points:
        return None
    center = {"x": sum(float(row["x"]) for row in points) / len(points),
              "y": sum(float(row["y"]) for row in points) / len(points)}
    zs = [float(row["z"]) for row in points if row.get("z") is not None]
    center["z"] = sum(zs) / len(zs) if zs else None
    return center


def _normalize_side(value: Any) -> str:
    """只认规范化的 T/CT；空值、观察者、未知值一律当作无侧别。"""
    side = str(value or "").strip().upper()
    return side if side in _VALID_SIDES else ""


def _trusted_sides(wave: _Wave, samples: list[dict]) -> dict[str, str]:
    """同回合可信采样的侧别；只认规范化的 T/CT，冲突或缺失时不判侧。"""
    votes: dict[str, set[str]] = {}
    for row in samples:
        steam = str(row.get("steamid") or "")
        side = _normalize_side(row.get("side"))
        if steam and side:
            votes.setdefault(steam, set()).add(side)
    for steam in wave.pair:
        rows = ([wave.before[steam]] if steam in wave.before else []) \
            + list(wave.after.get(steam) or [])
        for row in rows:
            side = _normalize_side(row.get("side"))
            if steam and side:
                votes.setdefault(steam, set()).add(side)
    return {steam: next(iter(sides)) for steam, sides in votes.items() if len(sides) == 1}


def _tactics(wave: _Wave, demo: Any, directions: list[dict], map_template: dict,
             rate: float, *, samples: list[dict]) -> list[dict]:
    tactics: list[dict] = []
    sides = _trusted_sides(wave, samples)
    shooters = {_steam(fire, "shooter") for fire in wave.fires}
    if len(shooters) >= 2 and wave.damages:
        tactics.append({"type": "duel", "basis": "approx"})
    # 同侧多人约 1 秒内朝向同一已成立目标区：按射手到目标区中心的来向夹角分类
    by_target: dict[tuple[str, str], list[dict]] = {}
    for direction in directions:
        area = str(direction.get("toward") or "")
        if not area:
            continue
        by = str(direction.get("by") or "")
        for fire in wave.fires:
            steam = _steam(fire, "shooter")
            name = _name(fire, "shooter") or wave.names.get(steam, "")
            if name and name == by:
                side = _normalize_side(sides.get(steam))
                if not side:
                    continue
                by_target.setdefault((side, area), []).append(fire)
    for (_, area), fires in by_target.items():
        by_shooter: dict[str, list[dict]] = {}
        for fire in fires:
            steam = _steam(fire, "shooter")
            if steam:
                by_shooter.setdefault(steam, []).append(fire)
        if len(by_shooter) < 2:
            continue
        if max(_tick(fire) for fire in fires) - min(_tick(fire) for fire in fires) \
                > max(int(1.0 * rate), 1):
            continue
        center = _toward_center(wave, area, map_template)
        if center is None:
            continue
        # 每个射手只取一条有效记录，角度不得由同一人的多条开火补足
        angles: list[float] = []
        for steam in by_shooter:
            picked = next((fire for fire in by_shooter[steam]
                           if fire.get("x") is not None and fire.get("y") is not None
                           and _same_floor(fire, center)), None)
            if picked is None:
                continue
            angles.append(_bearing_deg(float(picked["x"]), float(picked["y"]),
                                       float(center["x"]), float(center["y"])))
        if len(angles) < 2:
            continue
        widest = max((_angle_gap(a, b) for a in angles for b in angles), default=0.0)
        if widest >= CROSSFIRE_MIN_DEG:
            tactics.append({"type": "crossfire", "basis": "approx", "area": area})
        else:
            tactics.append({"type": "focus_fire", "basis": "approx", "area": area})
        break
    # 烟里扫：逐枪检查当时所有生效烟；不按地图原点推方位
    if wave.fires and demo is not None:
        for fire in wave.fires[:4]:
            try:
                active = demo.smokes_active_at(_tick(fire))
            except Exception:
                active = []
            for smoke in active or []:
                if (smoke.get("pos_x") is not None and fire.get("x") is not None
                        and smoke.get("pos_y") is not None
                        and math.hypot(float(smoke["pos_x"]) - float(fire["x"]),
                                       float(smoke["pos_y"]) - float(fire["y"])) <= 800.0
                        and _facing(fire, {"x": smoke.get("pos_x"),
                                           "y": smoke.get("pos_y"),
                                           "z": smoke.get("pos_z"),
                                           "yaw": fire.get("yaw")})[0]):
                    tactics.append({"type": "fire_into_smoke", "basis": "approx"})
                    break
            if any(item.get("type") == "fire_into_smoke" for item in tactics):
                break
    if wave.kill is not None:
        if wave.kill.get("through_smoke") is True:
            tactics.append({"type": "smoke_kill", "basis": "native"})
        if wave.kill.get("is_wallbang") is True:
            tactics.append({"type": "wallbang_kill", "basis": "native"})
    dedup: list[dict] = []
    for item in tactics:
        if item not in dedup:
            dedup.append(item)
    return dedup


def _rate_hint(wave: _Wave) -> float:
    """回合内采样约半秒；用波内跨度估 tick 率的兜底（正常由调用方传 rate）。"""
    return 64.0


def _stable_delta_id(*, demo_sha256: str, demo_round_no: int, wave: _Wave,
                     anchor_tick: int) -> str:
    participants = "|".join(sorted(steam for steam in wave.pair if steam))
    support_ticks = sorted({_tick(row) for row in wave.damages}
                           | {_tick(row) for row in wave.fires}
                           | set(wave.used_sample_ticks))
    wave_key = f"{wave.first_action_tick}|{anchor_tick}|{participants}"
    raw = f"{ENGAGEMENT_KIND}|{wave_key}|{'|'.join(str(tick) for tick in support_ticks)}"
    return stable_fact_id(demo_sha256, demo_round_no, ENGAGEMENT_KIND, anchor_tick,
                          hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16])


def publish_engagement_deltas(*, payload: list[dict], demo: Any, demo_sha256: str,
                              align_by_round: dict[int, Any],
                              round_meta: dict[int, dict],
                              full_payload: list[dict] | None = None) -> dict:
    """叙事锁定后，把非空差量以独立 engagement 事实写进本回合事实流。"""
    stats = {"waves": 0, "emitted": 0, "skipped_empty": 0, "skipped_out_of_bounds": 0}
    rate = float(getattr(demo, "tick_rate", 64.0) or 64.0)
    full_by_round = ({int(entry.get("round_no") or 0): entry for entry in full_payload}
                     if full_payload is not None else {})

    fired_by_round = _index_by_round(list(getattr(demo, "fired", ()) or ()))
    damage_by_round = _index_by_round(list(getattr(demo, "damages", ()) or ()))
    kill_by_round = _index_by_round(list(getattr(demo, "kills", ()) or ()))
    samples_by_round = _index_by_round(list(demo.player_samples()))
    map_template = load_map_template(getattr(demo, "map_name", "") or "")

    for entry in payload:
        round_no = int(entry.get("round_no") or 0)
        stream = entry.get("round_fact_stream") or {}
        align = align_by_round.get(round_no)
        meta = round_meta.get(round_no) or {}
        if align is None or str((stream.get("alignment") or {}).get("status") or "") != "usable":
            continue
        demo_round_no = int(meta.get("demo_round_no") or 0)
        if not demo_round_no:
            continue
        samples = samples_by_round.get(demo_round_no, [])
        round_fires = fired_by_round.get(demo_round_no, [])
        round_damages = damage_by_round.get(demo_round_no, [])
        round_kills = kill_by_round.get(demo_round_no, [])
        deaths = _death_ticks(round_kills)
        bomb_changes = _bomb_state_changes(demo, demo_round_no)
        waves = _build_waves(
            fires=round_fires, damages=round_damages, kills=round_kills,
            samples=samples, rate=rate,
        )
        if not waves:
            continue
        video_range = meta.get("video_range") or {}
        round_end_tick = None
        try:
            round_meta_raw = demo.round_by_no(demo_round_no)
            round_end_tick = int(round_meta_raw["end_tick"])
        except (KeyError, TypeError, ValueError):
            pass

        emitted: list[dict] = []
        for wave in waves:
            stats["waves"] += 1
            _attach_states(wave, samples, rate)
            delta = _build_delta(wave=wave, demo=demo, demo_round_no=demo_round_no,
                                 rate=rate, map_template=map_template, samples=samples,
                                 deaths=deaths, round_fires=round_fires,
                                 round_damages=round_damages, bomb_changes=bomb_changes)
            if not delta:
                stats["skipped_empty"] += 1
                continue
            used_ticks = [int(row["tick"]) for row in wave.damages]
            used_ticks += [int(row["tick"]) for row in wave.fires]
            used_ticks += sorted(wave.used_sample_ticks)
            for ticks in wave.pending_ticks.values():
                used_ticks.extend(int(tick) for tick in ticks)
            if wave.kill is not None:
                used_ticks.append(_tick(wave.kill))
            anchor_tick = max(used_ticks) if used_ticks else wave.last_action_tick
            if round_end_tick is not None and anchor_tick > round_end_tick:
                stats["skipped_out_of_bounds"] += 1
                continue
            established = float(align.to_video_time(anchor_tick))
            if video_range:
                start_sec = float(video_range.get("start_sec", established))
                end_sec = float(video_range.get("end_sec", established))
                if established < start_sec - 1e-6 or established >= end_sec:
                    stats["skipped_out_of_bounds"] += 1
                    continue
            payload_content = {"actor": _actor_of(delta, wave),
                               "label": LABEL_WITH_CHANGE if _has_real_change(delta) else LABEL_PLAIN,
                               "related_players": [wave.names.get(steam, "") for steam in wave.display
                                                   if wave.names.get(steam, "")]}
            payload_content.update(delta)
            emitted.append({
                "fact_id": _stable_delta_id(demo_sha256=demo_sha256,
                                             demo_round_no=demo_round_no, wave=wave,
                                             anchor_tick=anchor_tick),
                "kind": ENGAGEMENT_KIND,
                "event_tick": anchor_tick,
                "observed_at_sec": None,
                "established_at_sec": established,
                "valid_until_sec": None,
                "payload": payload_content,
                "depends_on": [],
                "evidence_ref": {
                    "source": "engagement_delta",
                    "demo_round_no": demo_round_no,
                    "anchor_tick": anchor_tick,
                    "support_ticks": sorted(set(used_ticks)),
                },
            })

        if emitted:
            facts = list(stream.get("facts") or []) + emitted
            facts.sort(key=lambda f: (float(f.get("established_at_sec") or 0.0),
                                      int(f.get("event_tick") or 0),
                                      str(f.get("fact_id") or "")))
            stream["facts"] = facts
            entry["round_fact_stream"] = stream
            stats["emitted"] += len(emitted)
            full_entry = full_by_round.get(round_no)
            if full_entry is not None:
                full_stream = full_entry.get("round_fact_stream") or {}
                full_facts = list(full_stream.get("facts") or [])
                known_ids = {str(fact.get("fact_id") or "") for fact in full_facts}
                full_facts.extend(fact for fact in emitted
                                  if str(fact.get("fact_id") or "") not in known_ids)
                full_facts.sort(key=lambda f: (float(f.get("established_at_sec") or 0.0),
                                               int(f.get("event_tick") or 0),
                                               str(f.get("fact_id") or "")))
                full_stream["facts"] = full_facts
                full_entry["round_fact_stream"] = full_stream
    return stats


def _actor_of(delta: dict, wave: _Wave) -> str:
    opening = delta.get("opening") or {}
    if opening.get("by"):
        return str(opening["by"])
    if delta.get("hits"):
        return str(delta["hits"][0]["by"])
    for steam in wave.pair:
        if wave.names.get(steam):
            return str(wave.names[steam])
    return ""


def _build_delta(*, wave: _Wave, demo: Any, demo_round_no: int, rate: float,
                 map_template: dict, samples: list[dict], deaths: dict[str, set[int]],
                 round_fires: list[dict], round_damages: list[dict],
                 bomb_changes: list[dict]) -> dict:
    delta: dict[str, Any] = {}
    opening = _opening(wave)
    if opening:
        delta["opening"] = opening
    directions = _directions(wave, map_template)
    if directions:
        delta["directions"] = directions
    hits = _hits(wave)
    if hits:
        delta["hits"] = hits
    join = _join(wave=wave, samples=samples, fires=round_fires, damages=round_damages,
                 directions=directions, deaths=deaths, rate=rate)
    extra_participants = {join[1]: str(join[2].get("name") or "")} if join else {}
    bomb = _bomb_change(wave=wave, demo=demo, demo_round_no=demo_round_no,
                        changes=bomb_changes, extra_participants=extra_participants, rate=rate)
    positions = _positions(wave, deaths, rate)
    changes = _changes(wave, rate, join=join, bomb=bomb, positions=positions)
    if changes:
        delta["changes"] = changes
    tactics = _tactics(wave, demo, directions, map_template, rate, samples=samples)
    if tactics:
        delta["tactics"] = tactics
    return delta
