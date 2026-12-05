"""从既有解析件加工空间供给；采样索引只留内存，结果按证据齐备时间发布。"""
from __future__ import annotations

import bisect
import json
import math
from collections import Counter, defaultdict
from typing import Any

from sbmachine.commentary.facts.supply_enrichment import (
    callout_dictionary_sha256, enrich_location_payload, load_callout_areas, load_callout_labels,
    zone_code,
)
from sbmachine.commentary.facts.utility_projection import normalize_utility_kind

SPATIAL_PHASES = frozenset({"utility_wave", "group_move"})
SPATIAL_PARAMS = {
    "cell_units": 32, "search_radii_units": [96, 160],
    "floor_above_point_units": 24, "floor_band_units": 48,
    "min_samples": 3, "min_vote": 0.7, "max_sample_age_sec": 1.0,
    "flash_min_sec": 1.0, "flash_pair_ticks": 2,
    "wave_min_grenades": 3, "wave_gap_sec": 6.0,
    "rotation_min_players": 2, "rotation_window_sec": 6.0, "rotation_stay_sec": 2.0,
    "range_near_units": 300, "range_far_units": 1000, "height_units": 64,
    "facing_toward_deg": 30, "facing_away_deg": 90, "trade_back_sec": 3.0,
}


def is_spatial_group(fact: dict) -> bool:
    return fact.get("kind") == "state" and (fact.get("payload") or {}).get("context_phase") in SPATIAL_PHASES


def spatial_member_ids(fact: dict) -> set[str]:
    evidence = fact.get("evidence_ref")
    if not is_spatial_group(fact) or not isinstance(evidence, dict):
        return set()
    return set(evidence.get("member_fact_ids") or [])


def spatial_group_relation(fact: dict) -> dict:
    """摘要相对单条成员额外携带的群体关系信息；空字典表示只复述成员。"""
    if not is_spatial_group(fact):
        return {}
    payload = fact.get("payload") or {}
    phase = payload.get("context_phase")
    relation: dict[str, Any] = {}
    if phase == "utility_wave":
        if payload.get("area"):
            relation["shared_area"] = payload["area"]
        if isinstance(payload.get("count"), int) and payload["count"] > 1:
            relation["participant_count"] = payload["count"]
        if payload.get("span_sec") is not None:
            relation["time_span_sec"] = payload["span_sec"]
        if payload.get("count_by_kind"):
            relation["utility_mix"] = dict(payload["count_by_kind"])
    elif phase == "group_move":
        if payload.get("to_area"):
            relation["shared_destination"] = payload["to_area"]
        if isinstance(payload.get("players"), list) and len(payload["players"]) > 1:
            relation["participant_count"] = len(payload["players"])
        if payload.get("zone_counts"):
            relation["spatial_distribution"] = dict(payload["zone_counts"])
        if payload.get("spatial_scope"):
            relation["scope"] = payload["spatial_scope"]
    return relation

def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) else None


def _point(row: dict, prefix: str = "") -> tuple[float, float, float] | None:
    values = tuple(_number(row.get(f"{prefix}{axis}")) for axis in ("x", "y", "z"))
    return values if all(value is not None for value in values) else None


def _in_range(tick: int, align, video_range: dict) -> bool:
    at = round(float(align.to_video_time(tick)), 3)
    return float(video_range["start_sec"]) <= at <= float(video_range["end_sec"])


def _evidence(fact: dict, spatial: dict) -> None:
    original = fact.get("evidence_ref")
    if isinstance(original, dict):
        original.setdefault("spatial", {}).update(spatial)
    else:
        fact["evidence_ref"] = {"source": original, "spatial": spatial}


class SpatialSupply:
    """坐标推导与引擎 place 分开标源；不把本场多数票当地图真值。"""

    def __init__(self, demo, demo_sha: str = ""):
        self.demo_sha = demo_sha
        self.demo = demo
        self.rate = float(demo.tick_rate)
        self.areas = load_callout_areas(demo.map_name)
        self.labels = load_callout_labels(demo.map_name)
        self.samples: dict[tuple[int, str], list[dict]] = defaultdict(list)
        self.cells: dict[tuple[int, int], list[dict]] = defaultdict(list)
        rows = demo.player_samples()
        for row in rows:
            name = str(row.get("name") or "").casefold()
            if name:
                self.samples[(int(row["round_no"]), name)].append(row)
            if (_number(row.get("hp")) or 0) <= 0 or not row.get("callout") or _point(row) is None:
                continue
            self.cells[self._cell(row["x"], row["y"])].append(row)
        for series in self.samples.values():
            series.sort(key=lambda row: int(row["tick"]))
        self.basis = {
            "rule_kind": "parsed_spatial_supply", "params": SPATIAL_PARAMS,
            "dictionary_content_sha256": callout_dictionary_sha256(demo.map_name),
            "timebase": "event_tick=DEM; established_at_sec/valid_until_sec=handoff mapped video seconds",
            "sources": "event coordinates; event engine place (may lag); past sample engine place (may lag); spatial index inference",
        }
        self.lookups: Counter = Counter()
        self.unresolved: list[dict] = []
        self.associations: Counter = Counter()
        self.uncertain: list[dict] = []
        self.groups: Counter = Counter()

    @staticmethod
    def _cell(x: float, y: float) -> tuple[int, int]:
        size = SPATIAL_PARAMS["cell_units"]
        return math.floor(x / size), math.floor(y / size)

    def sample_at(self, round_no: int, player: str, tick: int) -> dict | None:
        series = self.samples.get((round_no, player.casefold()), [])
        index = bisect.bisect_right(series, tick, key=lambda row: int(row["tick"])) - 1
        if index < 0:
            return None
        row = series[index]
        if tick - int(row["tick"]) > self.rate * SPATIAL_PARAMS["max_sample_age_sec"]:
            return None
        first = bisect.bisect_left(series, int(row["tick"]), key=lambda item: int(item["tick"]))
        return row if all(item == row for item in series[first:index + 1]) else None

    def _vote(self, rows: list[dict], *, area: bool = False) -> tuple[str, float]:
        votes = Counter(self.areas.get(str(row.get("callout")), "") if area else str(row.get("callout") or "") for row in rows)
        if len(rows) < SPATIAL_PARAMS["min_samples"]:
            return "", 0.0
        value, count = votes.most_common(1)[0]
        ratio = count / len(rows)
        return (value if value and ratio >= SPATIAL_PARAMS["min_vote"] else ""), ratio

    def locate(self, point: tuple | None, *, family: str, ref: str) -> tuple[dict, dict]:
        location: dict = {}
        proof: dict = {"source": "spatial_index_inference", "point": point}
        if point is not None:
            x, y, z = point
            if _number(x) is not None and _number(y) is not None:
                for radius in SPATIAL_PARAMS["search_radii_units"]:
                    left, bottom = self._cell(x - radius, y - radius)
                    right, top = self._cell(x + radius, y + radius)
                    nearby = [row for cx in range(left, right + 1) for cy in range(bottom, top + 1)
                              for row in self.cells.get((cx, cy), [])
                              if math.hypot(row["x"] - x, row["y"] - y) <= radius]
                    if z is None:
                        # 旧火焰质心没有 z：只有单一高度带才推点位，多层只容许共同分区。
                        floors: list[list[dict]] = []
                        for row in sorted(nearby, key=lambda item: item["z"]):
                            if not floors or row["z"] - floors[-1][0]["z"] > SPATIAL_PARAMS["floor_band_units"]:
                                floors.append([])
                            floors[-1].append(row)
                        if len(floors) > 1:
                            areas = [self._vote(floor, area=True)[0] for floor in floors]
                            if areas and areas[0] and len(set(areas)) == 1:
                                location = {"area": areas[0]}
                                proof.update(radius_units=radius, floor="unknown_multiple_levels")
                                break
                            continue
                        floor_rows = nearby
                    else:
                        lower = [row for row in nearby if row["z"] <= z + SPATIAL_PARAMS["floor_above_point_units"]]
                        floor_z = max((row["z"] for row in lower), default=None)
                        floor_rows = [row for row in lower if row["z"] >= floor_z - SPATIAL_PARAMS["floor_band_units"]] if floor_z is not None else []
                    callout, vote = self._vote(floor_rows)
                    area, area_vote = self._vote(floor_rows, area=True)
                    if callout:
                        location["callout"] = callout
                    if area:
                        location["area"] = area
                    if location:
                        proof.update(radius_units=radius, samples=len(floor_rows), callout_vote=round(vote, 3), area_vote=round(area_vote, 3))
                        if z is not None and floor_rows:
                            floor_z = max(row["z"] for row in floor_rows)
                            proof["floor_z"] = floor_z
                            if z - floor_z > SPATIAL_PARAMS["floor_band_units"]:
                                location["above_ground"] = True
                        break
        status = "callout" if location.get("callout") else "area" if location.get("area") else "unresolved"
        self.lookups[f"{family}:{status}"] += 1
        if status != "callout":
            self.unresolved.append({"family": family, "ref": ref, "status": status, **proof})
        return location, proof

    def player_location(self, round_no: int, player: str, tick: int, *, point=None,
                        event_place: str = "", family: str = "player") -> tuple[dict, dict]:
        if event_place:
            return {"callout": event_place}, {"source": "event_engine_place_may_lag", "tick": tick}
        sample = self.sample_at(round_no, player, tick)
        if sample and sample.get("callout"):
            self.lookups[f"{family}:past_sample"] += 1
            return {"callout": sample["callout"]}, {
                "source": "past_sample_engine_place_may_lag", "tick": int(sample["tick"]),
                "age_sec": round((tick - int(sample["tick"])) / self.rate, 3),
            }
        return self.locate(point, family=family, ref=f"{round_no}:{tick}:{player}")

    def attach_location(self, fact: dict, key: str, location: dict, proof: dict) -> None:
        payload = fact["payload"]
        if location.get("callout"):
            payload[key] = location["callout"]
        if location.get("area"):
            payload["area" if key == "callout" else f"{key}_area"] = location["area"]
        if location:
            payload[f"{key}_source"] = proof["source"]
        if location.get("above_ground"):
            payload["above_ground"] = True
        enrich_location_payload(payload, self.labels, self.areas)
        _evidence(fact, {key: proof})

    def enrich_kill(self, fact: dict, kill: dict, round_no: int) -> None:
        payload, tick = fact["payload"], fact["event_tick"]
        for key in ("assister", "assisted_flash", "assister_steamid"):
            if key in kill:
                payload[key] = kill[key]
        attacker, victim = _point(kill, "killer_"), _point(kill, "victim_")
        # 事件原生 callout 优先于引擎 place（后者可能滞后）。
        for key, player, point, place in (
            ("attacker_callout", payload["attacker"], attacker,
             kill.get("killer_callout") or kill.get("killer_place")),
            ("victim_callout", payload["victim"], victim,
             kill.get("victim_callout") or kill.get("victim_place")),
        ):
            location, proof = self.player_location(round_no, player, tick, point=point, event_place=place or "", family=f"kill_{key}")
            proof["event_coordinates"] = point
            self.attach_location(fact, key, location, proof)
        if attacker is not None and victim is not None:
            distance = math.dist(attacker, victim)
            payload.update(range_m=round(distance * 0.01905, 1),
                           range_class="near" if distance < SPATIAL_PARAMS["range_near_units"] else "far" if distance > SPATIAL_PARAMS["range_far_units"] else "medium")
            delta_z = attacker[2] - victim[2]
            if abs(delta_z) > SPATIAL_PARAMS["height_units"]:
                payload["height"] = "attacker_higher" if delta_z > 0 else "victim_higher"
                payload["height_m"] = round(abs(delta_z) * 0.01905, 1)
            yaw = _number(kill.get("victim_yaw"))
            if yaw is not None and math.hypot(attacker[0] - victim[0], attacker[1] - victim[1]) > 0:
                bearing = math.degrees(math.atan2(attacker[1] - victim[1], attacker[0] - victim[0]))
                angle = abs((bearing - yaw + 180) % 360 - 180)
                payload["victim_facing"] = "toward" if angle <= SPATIAL_PARAMS["facing_toward_deg"] else "away" if angle > SPATIAL_PARAMS["facing_away_deg"] else "side"
                payload["victim_facing_note"] = "仅事件坐标与 yaw 的几何朝向，不证明看见或意识"
        prior = [row for row in self.demo.damages if int(row.get("round_no") or 0) == round_no
                 and tick - SPATIAL_PARAMS["trade_back_sec"] * self.rate <= int(row.get("tick", -1)) < tick
                 and row.get("attacker") == payload["victim"] and row.get("victim") == payload["attacker"]
                 and (_number(row.get("health_dmg")) or 0) > 0]
        if prior:
            payload["trade_back_hp"] = sum(row["health_dmg"] for row in prior)
            payload["trade_back_note"] = "此前三秒受害者对攻击者造成的生命伤害经过，不推定因果"
            _evidence(fact, {"prior_damage_ticks": [row["tick"] for row in prior]})

    def process_location(self, round_no: int, player: str, start: int, tick: int, rule: str,
                         event_callout: str = "", event_native: dict | None = None) -> tuple[dict, dict]:
        extra: dict = {}
        proof: dict = {}
        native = event_native or {}
        if event_callout:
            # 事件行自带点位时优先于采样回填；坐标只做证据，不进 payload。
            self.attach_location({"payload": extra, "evidence_ref": proof}, "callout",
                                 {"callout": event_callout}, {"source": "event_native_callout", "tick": tick})
            return extra, {**proof.get("spatial", {}), **native}
        # 事件原生坐标（damages 的 attacker/victim 坐标）优先于采样点：命中点位可直接
        # 由事件坐标推断，不必等 0.5s 采样；没有坐标的行走原来的采样回填。
        # 事件原生坐标优先于采样点：伤害事件的 actor 是受击者，取其本人坐标；
        # 开火事件取射手坐标（fired.json 若带坐标则同名 attacker_ 前缀）。
        point = _point(native, "victim_") if rule == "damage" else _point(native, "attacker_")
        if point is None:
            point = _point(native, "attacker_") or _point(native, "victim_")
        sample = self.sample_at(round_no, player, tick)
        location, basis = self.player_location(round_no, player, tick,
                                               point=point or _point(sample or {}),
                                               family=f"process_{rule}")
        if point is not None:
            basis = {**basis, "event_native_point": list(point)}
        holder = {"payload": extra, "evidence_ref": proof}
        self.attach_location(holder, "callout", location, basis)
        if rule == "move":
            origin = self.sample_at(round_no, player, start)
            if origin and origin.get("callout") and origin["callout"] != location.get("callout") and location.get("callout"):
                self.attach_location(holder, "from_callout", {"callout": origin["callout"]},
                                     {"source": "past_sample_engine_place_may_lag", "tick": int(origin["tick"])})
        return extra, proof.get("spatial", {})

    def blind_spot_location(self, round_no: int, victim: str, tick: int, row: dict) -> tuple[dict, dict]:
        """受闪者点位（MVP-S1）：flashes.json 的 victim_callout 优先，缺则事件坐标/采样回填。

        事件原生点位先于一切推断：旧件没有该键时退回原来的采样回填路径，
        行为与 S0 一致（此前受闪者点位无任何消费者，故不改变既有事实）。
        """
        event_place = str(row.get("victim_callout") or "").strip()
        point = _point(row, "victim_")
        return self.player_location(round_no, victim, tick, point=point,
                                    event_place=event_place, family="flash_victim")

    def enrich_plant(self, fact: dict, round_meta: dict) -> None:
        # 旧件没有执行者/坐标，包点只能支持分区，不能借附近选手冒充下包者。
        site = str(round_meta.get("bomb_site") or "")
        area = self.areas.get(f"Bombsite{site}") if site in {"A", "B"} else None
        callout = str(round_meta.get("bomb_plant_callout") or "")
        if callout:
            # 事件原生下包点位优先；只补点位与分区，不覆盖已写入的 planter。
            location = {"callout": callout, **({"area": area} if area else {})}
            self.attach_location(fact, "callout", location, {"source": "event_native_bomb_plant"})
            return
        if area:
            self.attach_location(fact, "callout", {"area": area}, {"source": "recorded_bomb_site_area_only"})

    def _landing(self, event: dict, pop_point=None) -> tuple[dict, dict]:
        # 事件原生爆点（闪光的 pop、高爆的 explode）优先于投掷记录的目的地；
        # 烟雾/燃烧仍由 smokes/infernos 配对结果决定，不借道具爆炸点。
        explode_point = event.get("explode_xyz") if event.get("kind") == "he" else None
        point = pop_point or explode_point or event.get("landing_xyz")
        if event.get("kind") in {"smoke", "molotov"}:
            rows = self.demo.smokes if event["kind"] == "smoke" else self.demo.infernos
            matches = [row for row in rows if row.get("round_no") == event.get("round_no")
                       and row.get("thrower") == event.get("thrower") and row.get("start_tick") == event.get("effect_tick")]
            if len(matches) == 1:
                row = matches[0]
                if event["kind"] == "smoke":
                    point = _point(row, "pos_")
                else:
                    point = (row.get("centroid_x"), row.get("centroid_y"), None)
        location, proof = self.locate(tuple(point) if point else None, family=f"utility_{event['kind']}", ref=event["stable_event_id"])
        if pop_point:
            proof["position_source"] = "flash_pop"
        elif explode_point:
            proof["position_source"] = "grenade_explode"
        else:
            proof["position_source"] = event.get("effect_source") or "grenade_destination"
        return location, proof

    def _result_fact(self, event: dict, *, event_tick: int, available_tick: int,
                     payload: dict, evidence: dict, align, video_range: dict) -> dict | None:
        if not _in_range(available_tick, align, video_range):
            self.uncertain.append({"ref": event["stable_event_id"], "reason": "result_available_outside_video_range", "available_tick": available_tick})
            return None
        return {
            "fact_id": f"utility_effect:{event['stable_event_id']}", "kind": "utility_effect",
            "event_tick": event_tick, "established_at_sec": round(align.to_video_time(available_tick), 3),
            "observed_at_sec": None, "valid_until_sec": None,
            "payload": {"context_phase": "utility_result",
                        "thrower": event.get("thrower"), "utility_kind": event["kind"],
                        "utility_label": "闪光弹" if event["kind"] == "flash" else "高爆弹", **payload},
            "depends_on": [f"utility_throw:{event['stable_event_id']}"],
            "evidence_ref": {"source": "flashes.json" if event["kind"] == "flash" else "damages.json", **evidence},
        }

    def augment_utilities(self, facts: list[dict], round_no: int, align, video_range: dict) -> list[dict]:
        meta = self.demo.round_by_no(round_no)
        events = [dict(event) for event in self.demo.utility_throws_between(int(meta["start_tick"]) - 1, int(meta["end_tick"]))
                  if event.get("round_no") == round_no]
        by_id = {fact["fact_id"]: fact for fact in facts}
        paired: dict[str, list[dict]] = defaultdict(list)
        pop_points: dict[str, tuple] = {}
        for source, kind in ((self.demo.flashes, "flash"), (self.demo.damages, "he")):
            seen = set()
            for row in source:
                if row.get("round_no") != round_no or (kind == "he" and normalize_utility_kind(row.get("weapon")) != "he"):
                    continue
                if kind == "he" and (_number(row.get("health_dmg")) or 0) <= 0:
                    continue
                signature = json.dumps(row, sort_keys=True)
                if signature in seen:
                    continue
                seen.add(signature)
                tick = int(row["tick"])
                # 解析件给了爆点事件 id 时按 id 直接关联到具体手雷事件，不再靠时间窗口猜。
                # 任何缺键/异常只影响本行：id 关联不成即回落现行时间连接。
                stable_id = str(row.get("grenade_stable_event_id") or "").strip()
                if kind == "flash" and stable_id:
                    try:
                        linked = [event for event in events
                                  if event["kind"] == kind and str(event.get("stable_event_id") or "") == stable_id]
                    except (KeyError, TypeError, ValueError):
                        linked = []
                    if len(linked) == 1:
                        paired[stable_id].append(row)
                        self.associations["flash:matched_rows"] += 1
                        self.associations["flash:matched_by_event_id"] += 1
                        pop = _point(row, "pop_")
                        if pop is not None and stable_id not in pop_points:
                            pop_points[stable_id] = pop
                        continue
                candidates = [event for event in events if event["kind"] == kind and event.get("thrower") == row.get("attacker")
                              and event.get("throw_tick") is not None and event.get("effect_tick") is not None
                              and (abs(int(event["effect_tick"]) - tick) <= SPATIAL_PARAMS["flash_pair_ticks"] if kind == "flash"
                                   else int(event["throw_tick"]) <= tick <= int(event["effect_tick"]))]
                if len(candidates) == 1:
                    paired[candidates[0]["stable_event_id"]].append(row)
                    self.associations[f"{kind}:matched_rows"] += 1
                    self.associations[f"{kind}:matched_by_time"] += 1
                    pop = _point(row, "pop_")
                    if kind == "flash" and pop is not None and candidates[0]["stable_event_id"] not in pop_points:
                        pop_points[candidates[0]["stable_event_id"]] = pop
                else:
                    self.associations[f"{kind}:unresolved_rows"] += 1
                    self.uncertain.append({"kind": kind, "tick": tick, "attacker": row.get("attacker"),
                                           "reason": "association_not_unique", "candidates": [item["stable_event_id"] for item in candidates]})
        added: list[dict] = []
        landings: list[dict] = []
        for event in events:
            stable_id, kind = event["stable_event_id"], event["kind"]
            throw_tick = event.get("throw_tick")
            throw = by_id.get(f"utility_throw:{stable_id}")
            if throw and throw_tick is not None:
                point = event.get("throw_xyz")
                location, proof = self.player_location(round_no, str(event.get("thrower") or ""), int(throw_tick),
                                                      point=point, event_place=str(event.get("thrower_callout") or ""),
                                                      family="utility_throw")
                proof["event_coordinates"] = point
                self.attach_location(throw, "thrower_callout", location, proof)
            rows = paired.get(stable_id, [])
            landing_tick, available_tick = event.get("effect_tick"), event.get("effect_tick")
            result_payload: dict = {}
            result = None
            if kind == "flash":
                useful = [row for row in rows if (_number(row.get("duration_s")) or 0) >= SPATIAL_PARAMS["flash_min_sec"]]
                if useful and landing_tick is not None:
                    available_tick = max(int(row["tick"]) + math.ceil(row["duration_s"] * self.rate) for row in useful)
                    # MVP-S1：受闪者点位（flashes.json 的 victim_callout / victim_xyz）。
                    # 旧件没有该键时整条退回原 payload——采样回填不新增键，保证旧件逐字节不变。
                    blinded: list[dict] = []
                    for row in useful:
                        entry: dict = {"name": row["victim"], "seconds": row["duration_s"]}
                        if row.get("victim_callout") or row.get("victim_x") is not None:
                            location, proof = self.blind_spot_location(
                                round_no, str(row.get("victim") or ""), int(row["tick"]), row,
                            )
                            if location.get("callout"):
                                entry["callout"] = location["callout"]
                                if location.get("area"):
                                    entry["area"] = location["area"]
                            entry["callout_source"] = proof.get("source")
                        blinded.append(entry)
                    result_payload = {"enemies_blinded": [entry for entry, row in zip(blinded, useful) if row.get("is_teammate") is False],
                                      "teammates_blinded": [entry for entry, row in zip(blinded, useful) if row.get("is_teammate") is True]}
                    result = self._result_fact(event, event_tick=int(landing_tick), available_tick=available_tick,
                                               payload=result_payload, evidence={"pop_tick": landing_tick, "result_available_tick": available_tick, "rows": useful}, align=align, video_range=video_range)
            elif kind == "he":
                # 解析件给了爆开时刻时以它为准；没给就保持原路径（首条伤害作爆炸时刻）。
                # 不实现 det_tick−5s 回落：与 S0 已裁 R5 及现行代码相反，待主会话裁决。
                explode_tick = _number(event.get("explode_tick"))
                explode_tick = int(explode_tick) if explode_tick is not None else None
                if rows:
                    first_damage = min(int(row["tick"]) for row in rows)
                    last_damage = max(int(row["tick"]) for row in rows)
                    if explode_tick is None:
                        landing_tick, available_tick = first_damage, last_damage
                        he_evidence = {"first_damage_tick": landing_tick}
                    else:
                        landing_tick = explode_tick
                        available_tick = max(last_damage, explode_tick)
                        he_evidence = {"first_damage_tick": first_damage, "explode_tick": landing_tick}
                    victims: Counter = Counter()
                    for row in rows:
                        victims[row["victim"]] += row["health_dmg"]
                    result_payload = {"victims": [{"name": name, "health_lost": hp} for name, hp in sorted(victims.items())],
                                      "health_damage": sum(victims.values())}
                    result = self._result_fact(event, event_tick=landing_tick, available_tick=available_tick,
                                               payload=result_payload, evidence={**he_evidence, "result_available_tick": available_tick, "rows": rows}, align=align, video_range=video_range)
                elif explode_tick is not None:
                    # 有爆开时刻但无伤害行：只进波次统计，result 仍为空，不造受害者。
                    landing_tick, available_tick = explode_tick, explode_tick
                else:
                    landing_tick = None
                    self.uncertain.append({"kind": kind, "ref": stable_id, "reason": "explosion_time_unknown_without_unique_damage; excluded_from_wave"})
            elif kind in {"smoke", "molotov"} and not event.get("effect_source"):
                landing_tick = None
            if landing_tick is None or kind not in {"smoke", "molotov", "flash", "he"}:
                continue
            location, proof = self._landing(event, pop_points.get(stable_id))
            effect = result or by_id.get(f"utility_effect:{stable_id}")
            if effect:
                self.attach_location(effect, "callout", location, proof)
            if result:
                added.append(result)
            side_row = self.sample_at(round_no, str(event.get("thrower") or ""), int(throw_tick)) if throw_tick is not None else None
            side = str((side_row or {}).get("side") or "").upper()
            area = location.get("area") or self.areas.get(location.get("callout"))
            if side in {"CT", "T"} and area and _in_range(int(landing_tick), align, video_range):
                landings.append({"event": event, "tick": int(landing_tick), "available_tick": int(available_tick or landing_tick),
                                 "side": side, "area": area, "result": result_payload, "spatial": proof})
            elif _in_range(int(landing_tick), align, video_range):
                self.uncertain.append({"ref": stable_id, "reason": "wave_area_or_side_unresolved", "area": area, "side": side})
        added.extend(self._waves(landings, round_no, align, video_range))
        return added

    def _group_fact(self, phase: str, round_no: int, tick: int, identity: str, payload: dict,
                    evidence: dict, align, video_range: dict) -> dict | None:
        if not _in_range(tick, align, video_range):
            self.uncertain.append({"kind": phase, "reason": "group_available_outside_video_range", "tick": tick})
            return None
        from sbmachine.commentary.facts.round_facts import stable_fact_id

        self.groups[phase] += 1
        return {"fact_id": stable_fact_id(self.demo_sha, round_no, phase, tick, identity), "kind": "state", "event_tick": tick,
                "established_at_sec": round(align.to_video_time(tick), 3), "observed_at_sec": None, "valid_until_sec": None,
                "payload": {"context_phase": phase, "arrival_marker": "spatial_arrival", **payload},
                "depends_on": [], "evidence_ref": evidence}

    def _waves(self, landings: list[dict], round_no: int, align, video_range: dict) -> list[dict]:
        grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
        for landing in landings:
            grouped[(landing["side"], landing["area"])].append(landing)
        facts = []
        for (side, area), items in grouped.items():
            clusters: list[list[dict]] = []
            for item in sorted(items, key=lambda row: (row["tick"], row["event"]["stable_event_id"])):
                if not clusters or (item["tick"] - clusters[-1][-1]["tick"]) / self.rate > SPATIAL_PARAMS["wave_gap_sec"]:
                    clusters.append([])
                clusters[-1].append(item)
            for cluster in clusters:
                if len(cluster) < SPATIAL_PARAMS["wave_min_grenades"]:
                    continue
                tick = max(max(row["tick"], row["available_tick"]) for row in cluster)
                kinds = Counter(row["event"]["kind"] for row in cluster)
                payload = {"side": side, "area": area, "count": len(cluster), "count_by_kind": dict(kinds),
                           "throwers": sorted({row["event"]["thrower"] for row in cluster}),
                           "span_sec": round((cluster[-1]["tick"] - cluster[0]["tick"]) / self.rate, 3),
                           "landing_start_sec": round(align.to_video_time(cluster[0]["tick"]), 3),
                           "landing_end_sec": round(align.to_video_time(cluster[-1]["tick"]), 3),
                           "related_players": sorted({row["event"]["thrower"] for row in cluster}),
                           "spatial_scope": "采样空间索引推导的分区聚合，只描述道具落入同分区，不宣告战术意图"}
                blind = [victim for row in cluster for victim in row["result"].get("enemies_blinded", [])]
                if blind:
                    payload["enemy_blind_hits"] = len(blind)
                    payload["enemy_blind_seconds"] = round(sum(victim["seconds"] for victim in blind), 2)
                he = [row["result"]["health_damage"] for row in cluster if "health_damage" in row["result"]]
                if he:
                    payload["he_health_damage"] = sum(he)
                ids = [row["event"]["stable_event_id"] for row in cluster]
                evidence = {"source": "utility_landings", "member_fact_ids": [f"utility_effect:{sid}" for sid in ids], "landings": cluster,
                            "result_available_tick": tick}
                fact = self._group_fact("utility_wave", round_no, tick, "|".join(ids), payload, evidence, align, video_range)
                if fact:
                    facts.append(fact)
        return facts

    def rotations(self, round_no: int, process_facts: list[dict], align, video_range: dict) -> list[dict]:
        meta = self.demo.round_by_no(round_no)
        live_start, live_end = int(meta["freeze_end_tick"]), int(meta["end_tick"])
        lo, hi = max(live_start, align.to_tick(video_range["start_sec"])), min(live_end, align.to_tick(video_range["end_sec"]))
        crossings: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
        for (sample_round, _), series in self.samples.items():
            if sample_round != round_no:
                continue
            previous = None
            current: list[dict] = []
            origin = ""
            emitted = False
            for row in series:
                tick = int(row["tick"])
                if not lo <= tick <= hi:
                    continue
                area, side = self.areas.get(str(row.get("callout") or "")), str(row.get("side") or "").upper()
                if (_number(row.get("hp")) or 0) <= 0 or not area or side not in {"CT", "T"}:
                    previous, current, origin, emitted = None, [], "", False
                    continue
                continuous = previous is not None and 0 < tick - int(previous["tick"]) <= self.rate and previous.get("side") == row.get("side")
                if not continuous:
                    current, origin, emitted = [row], "", False
                elif area != self.areas.get(str(previous.get("callout") or "")):
                    current, origin, emitted = [row], self.areas.get(str(previous.get("callout") or ""), ""), False
                else:
                    current.append(row)
                if origin and not emitted and (tick - int(current[0]["tick"])) / self.rate >= SPATIAL_PARAMS["rotation_stay_sec"]:
                    crossings[(side, origin, area)].append({"player": row["name"], "entry_tick": int(current[0]["tick"]),
                                                          "confirmed_tick": tick, "sample_ticks": [int(item["tick"]) for item in current]})
                    emitted = True
                previous = row
        facts = []
        for (side, origin, destination), entries in crossings.items():
            clusters: list[list[dict]] = []
            for entry in sorted(entries, key=lambda row: (row["entry_tick"], row["player"])):
                if (not clusters or (entry["entry_tick"] - clusters[-1][0]["entry_tick"]) / self.rate > SPATIAL_PARAMS["rotation_window_sec"]
                        or entry["player"] in {row["player"] for row in clusters[-1]}):
                    clusters.append([])
                clusters[-1].append(entry)
            for cluster in clusters:
                if len(cluster) < SPATIAL_PARAMS["rotation_min_players"]:
                    continue
                tick = max(entry["confirmed_tick"] for entry in cluster)
                names = sorted(entry["player"] for entry in cluster)
                zone_counts: Counter = Counter()
                for (sample_round, player) in self.samples:
                    if sample_round != round_no:
                        continue
                    row = self.sample_at(round_no, player, tick)
                    if row and row.get("side") == side and (_number(row.get("hp")) or 0) > 0:
                        area = self.areas.get(str(row.get("callout") or ""))
                        if area:
                            zone_counts[area] += 1
                code = zone_code({area: {side: count} for area, count in sorted(zone_counts.items())}, side)
                members = [fact["fact_id"] for fact in process_facts if (fact.get("payload") or {}).get("rule_id") == "process/move"
                           and fact["payload"].get("actor") in names and min(entry["entry_tick"] for entry in cluster) <= fact["event_tick"] <= tick]
                payload = {"side": side, "from_area": origin, "to_area": destination, "players": names, "related_players": names,
                           "zone_code": code, "zone_counts": dict(zone_counts),
                           "spatial_scope": "最近采样引擎 place（可滞后）的分区共同移动；每人已停留至少两秒，不推定战术意图；站位码只计可确定分区的存活者"}
                evidence = {"source": "ticks", "crossings": cluster, "member_fact_ids": members, "result_available_tick": tick}
                fact = self._group_fact("group_move", round_no, tick, f"{side}|{origin}|{destination}|{'|'.join(names)}", payload, evidence, align, video_range)
                if fact:
                    facts.append(fact)
        return facts

    def diagnostics(self) -> dict:
        return {"basis": self.basis, "index": {"cells": len(self.cells), "alive_place_rows": sum(len(rows) for rows in self.cells.values()), "persisted": False},
                "capabilities": {name: {"reader_supported": True, "rows": len(getattr(self.demo, name))} for name in ("kills", "grenades", "smokes", "infernos", "flashes", "damages")},
                "lookups": dict(self.lookups), "associations": dict(self.associations), "groups_built": dict(self.groups),
                "unresolved": self.unresolved, "uncertain": self.uncertain,
                "places_without_chinese_name": sorted(name for name in self.areas if not self.labels.get(name))}
