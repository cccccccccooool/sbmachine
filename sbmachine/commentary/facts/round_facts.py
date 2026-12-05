"""P2 回合事实流（p2_round_facts_v2）——direct_round_v1 链的事实基座（M3）。

职责边界（见 docs/plan/commentary-m3-rule-projection-plan.md §2–§4）：
- 事件身份/原始 tick 只来自 DEM（DemoQuery），不经采样帧转述；
- established_at_sec 由 P2 已锁定的 RoundTimeAlign 映射计算，是估计值；
- 对齐未锁定或发生重锚定时整回合 blocked，不用尾部映射认证前半段；
- 同一 DEM 事件（tick+参与者）只产生一个基础事实，去重先于人数重放；
- 同 tick 的多人多杀聚合为一条「完整变化后」人数状态，不发布瞬时中间人数；
- 片段可从回合中途开始：初始人数对应片段起点（initial_tick），不强制开局 5v5；
- 首批单事件属性只取 DEM 明确提供的布尔字段；未提供=未知（缺省），false=确实没有；
  字段类型损坏如实抛错，不猜测、不静默降级；
- 跨时间派生关系 kind=rule_relation 独立成事实，可说时间不早于全部依据齐备；
- source.rule_basis 标识本次实际采用的规则账本与参数（M3-A 冻结）；
- rule_basis 分**共享规则基线**（账本身份与规则定义，全场必须一致）与
  **逐局参数段**（spatial/tactic/position/process，按本回合实际材料有无而
  合法缺省）；逐局完整指纹照旧保留，B 按共享规则基线校验。

v1 → v2 合同变化（计划 §3.4，执行首步冻结）：
- contract=p2_round_facts_v2；v1 流不再被新链消费；
- kill payload 携带首批已证成属性（未知字段缺省）；
- 新增 rule_relation 关系事实与 source.rule_basis。
"""
from __future__ import annotations

import hashlib
import json
from typing import Any

from sbmachine.commentary.facts.bomb_state import bomb_carrier_states
from sbmachine.commentary.facts.process_context import build_action_contexts
from sbmachine.commentary.facts.process_facts import ProcessInputs, build_process_facts
from sbmachine.commentary.facts.rule_compare import _SNIPER_WEAPONS, _normalize_weapon

CONTRACT = "p2_round_facts_v2"

# M3-A 冻结的首批规则账本身份；规则定义与参数见 m3-rule-ledger-20260910.md（计划归档）。
RULE_LEDGER_ID = "m3_first_batch_v1"
# 整改 R3：账本已归档到 docs/plan/done/；引用路径随实际位置修正。
RULE_LEDGER_DOC = "docs/plan/done/m3-rule-ledger-20260910.md"
# M5-A 冻结的局部接触与关注点选择账本；见 m5-spatial-focus-ledger-20260911.md。
# M5 计划 §7：不另立平行事实源，spatial_focus 作为 rule_relation 沿同一账本扩展。
SPATIAL_LEDGER_DOC = "docs/plan/done/m5-spatial-focus-ledger-20260911.md"

KEY_FACT_KINDS = frozenset({"kill", "bomb_plant", "bomb_defuse_start", "bomb_defused", "bomb_exploded", "round_result"})

# rule_relation 不进 KEY_FACT_KINDS：关系是选材/情绪线索（计划 §3.5），
# 不获得覆盖事实权力，B 是否采用由模型与遗漏账本决定。


def stable_fact_id(demo_sha256: str, demo_round_no: int, kind: str, tick: int, participants: str) -> str:
    """事件 ID：DEM 身份 + DEM 回合号 + 类型 + 原始 tick + 参与者；与窗口/候选句/显示别名/映射无关。"""
    raw = f"{demo_sha256[:16]}|{demo_round_no}|{kind}|{int(tick)}|{participants}"
    return "f_" + hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def stable_relation_id(demo_sha256: str, demo_round_no: int, rule_id: str, member_fact_ids: list[str]) -> str:
    """关系 ID：规则定义身份（账本 RULE_LEDGER_ID）+ 规则标识 + 全部基础事实引用。

    整改 A6：候选使用的规则定义身份必须进入关系身份，不能只凭 rule_id+成员拼出
    与规则参数无关的 ID，避免规则参数变化而关系 ID 不变。
    """
    raw = f"{demo_sha256[:16]}|{demo_round_no}|{RULE_LEDGER_ID}|{rule_id}|{'|'.join(sorted(member_fact_ids))}"
    return "rr_" + hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def _attr_bool(kill: dict, key: str) -> bool | None:
    """DEM 布尔属性的三态读取：缺失=None（未知）、bool=原值、类型损坏=如实失败。"""
    value = kill.get(key)
    if value is None:
        return None
    if not isinstance(value, bool):
        raise ValueError(
            f"demo kill field {key!r} must be bool, got {type(value).__name__!r}; input is corrupted"
        )
    return value


def _kill_attributes(kill: dict) -> dict[str, Any]:
    """首批单事件属性：只使用该事件当时已成立的 DEM 字段（M3-C）。

    - 提供且为 false → 写入 false（「确实没有」与「未知」必须可区分）；
    - 未提供 → 缺省（不统一改为 false）；
    - 类型损坏 → 抛 ValueError（工程输入损坏如实失败）。
    """
    payload: dict[str, Any] = {}
    for key in ("headshot", "through_smoke", "no_scope", "is_wallbang",
                "attacker_blind", "killer_airborne", "victim_airborne"):
        value = _attr_bool(kill, key)
        if value is not None:
            payload[key] = value
    # 空中盲狙：由同一事件内三个字段联合判定（单事件属性，不需要后续证据）。
    if payload.get("killer_airborne") is True and payload.get("no_scope") is True:
        weapon = _normalize_weapon(kill.get("weapon"))
        if weapon in _SNIPER_WEAPONS:
            payload["air_noscope"] = True
    # 单向信息击杀：spotted 两字段均明确提供时才可判定。
    killer_spotted = _attr_bool(kill, "killer_spotted_victim")
    victim_spotted = _attr_bool(kill, "victim_spotted_killer")
    if killer_spotted is not None and victim_spotted is not None and killer_spotted and not victim_spotted:
        payload["unaware_kill"] = True
    return payload


def _in_range(established: float | None, video_range: dict[str, float]) -> bool:
    return established is not None and (
        video_range["start_sec"] - 1e-6 <= established < video_range["end_sec"] + 1e-6
    )


def _alignment_block(align, video_range: dict[str, float], reason: str | None = None) -> dict[str, Any]:
    if align is None:
        return {"status": "blocked", "reason": reason or "alignment_missing", "slope_tick_per_sec": None,
                "offset_tick": None, "valid_start_sec": video_range["start_sec"],
                "valid_end_sec": video_range["end_sec"], "residual_sec": None}
    # R6：不再按 REANCHORING 历史二次否决——单一决策下正式映射是否成立是唯一判据，
    # timer 离群只是诊断（evidence_conflicts 由发布门禁按具体证据拦截）。
    if not align.is_locked:
        status, reason = "blocked", reason or f"alignment_not_locked:{align.state}"
    else:
        status, reason = "usable", None
    locked = align.is_locked
    return {
        "status": status,
        "reason": reason,
        "slope_tick_per_sec": round(float(align.slope_tick_per_sec), 6) if locked else None,
        "offset_tick": round(float(align.offset_tick), 3) if locked else None,
        "valid_start_sec": video_range["start_sec"],
        "valid_end_sec": video_range["end_sec"],
        "residual_sec": None,
    }


def _player_side(demo, demo_round_no: int, tick: int, player: str) -> str:
    """事件参与者侧别：取同回合事件tick附近的ticks行；缺观测不反推对方阵营。"""
    rows = demo.state_at(tick, demo_round_no, max_distance_ticks=max(1, int(demo.tick_rate)))
    target = str(player or "").strip().lower()
    if not target:
        return ""
    for row in rows:
        name = str(row.get("name") or "").strip().lower()
        if name == target:
            return str(row.get("side") or "").lower()
    return ""


def _dedup_raw_kills(demo, demo_round_no: int) -> list[dict]:
    """全回合原始击杀的去重视图（与 _kill_facts 同一去重规则：tick+attacker+victim）。

    人数重放必须用未按 video_range 裁剪的完整事件序列——片段前的死亡要从基准
    快照与片段起点之间扣除（二次整改 R1），不能只拿裁剪后的击杀事实重建状态。
    """
    seen: set[tuple[int, str, str]] = set()
    out: list[dict] = []
    for kill in demo.kills_in_round(demo_round_no):
        if kill.get("is_corpse_shoot"):
            continue
        tick = int(kill.get("tick", -1))
        key = (tick, str(kill.get("attacker") or ""), str(kill.get("victim") or ""))
        if key in seen:
            continue
        seen.add(key)
        out.append(kill)
    out.sort(key=lambda k: int(k.get("tick", -1)))
    return out


def _initial_alive(demo, demo_round_no: int, start_tick: int | None = None) -> dict[str, int] | None:
    round_meta = demo.round_by_no(demo_round_no)
    if start_tick is None:
        start_tick = int(round_meta.get("freeze_end_tick", round_meta.get("start_tick", 0)) or 0) + 1
    rows = demo.state_at(start_tick, demo_round_no, max_distance_ticks=max(1, int(demo.tick_rate)))
    if not rows:
        return None
    alive: dict[str, int] = {"ct": 0, "t": 0}
    for row in rows:
        try:
            hp = int(row.get("hp") or 0)
        except (TypeError, ValueError):
            continue
        side = str(row.get("side") or "").lower()
        if side in alive and hp > 0:
            alive[side] += 1
    return alive


def _dedup_tick_rows(rows: list[dict]) -> list[dict]:
    """同 tick 采样按选手身份去重（保留末行），避免多帧/暖场重复行把 5v5 算成 15v15。"""
    deduped: dict[str, dict] = {}
    fallback: list[dict] = []
    for row in rows:
        key = str(row.get("steamid") or "").strip() or str(row.get("name") or "").strip().casefold()
        if key:
            deduped[key] = row
        else:
            fallback.append(row)
    return list(deduped.values()) + fallback


def _past_baseline(demo, demo_round_no: int, target_tick: int) -> tuple[dict[str, int] | None, int | None]:
    """严格过去基准快照：rows 的 hp 已含 snapshot_tick 当 tick 的死亡结果。"""
    rows, snapshot_tick = demo.state_before(
        target_tick, demo_round_no, max_distance_ticks=max(1, int(demo.tick_rate)),
    )
    if not rows or snapshot_tick is None:
        return None, None
    alive: dict[str, int] = {"ct": 0, "t": 0}
    for row in _dedup_tick_rows(rows):
        try:
            hp = int(row.get("hp") or 0)
        except (TypeError, ValueError):
            continue
        side = str(row.get("side") or "").lower()
        if side in alive and hp > 0:
            alive[side] += 1
    return alive, snapshot_tick

def _kill_facts(demo, demo_round_no: int, demo_sha: str, align, video_range: dict[str, float]) -> tuple[list[dict], list[dict]]:
    """击杀事实：同一 DEM 事件（tick+攻击者+受击者）只保留一条（M3-B 去重先于状态重放）。

    鞭尸（is_corpse_shoot）不计新击杀；同 tick 不同参与者是不同事件，各自独立成立。
    """
    facts: list[dict] = []
    dropped: list[dict] = []
    seen_events: set[tuple[int, str, str]] = set()
    for kill in demo.kills_in_round(demo_round_no):
        if kill.get("is_corpse_shoot"):
            continue
        tick = int(kill.get("tick", -1))
        attacker = str(kill.get("attacker") or "")
        victim = str(kill.get("victim") or "")
        event_key = (tick, attacker, victim)
        if event_key in seen_events:
            continue  # 重复快照/重复记录：同一 DEM 事件只产生一个基础事实
        seen_events.add(event_key)
        established = round(float(align.to_video_time(tick)), 3)
        fid = stable_fact_id(demo_sha, demo_round_no, "kill", tick, f"{attacker}>{victim}")
        if not _in_range(established, video_range):
            dropped.append({"fact_id": fid, "kind": "kill", "tick": tick, "reason": "outside_video_range"})
            continue
        payload: dict[str, Any] = {"attacker": attacker, "victim": victim, "weapon": kill.get("weapon"),
                                   "attacker_side": _player_side(demo, demo_round_no, tick, attacker),
                                   "victim_side": _player_side(demo, demo_round_no, tick, victim)}
        payload.update(_kill_attributes(kill))
        facts.append({
            "fact_id": fid,
            "kind": "kill",
            "event_tick": tick,
            "established_at_sec": established,
            "observed_at_sec": None,
            "valid_until_sec": None,
            "payload": payload,
            "depends_on": [],
            "evidence_ref": f"kills_in_round:{demo_round_no}:{tick}",
        })
    facts.sort(key=lambda f: (f["event_tick"], f["fact_id"]))
    return facts, dropped


def _kill_sequence_relations(kill_facts: list[dict], demo_sha: str, demo_round_no: int, max_gap_sec: float) -> list[dict]:
    """首批跨时间关系：同一主体在判定间隔内的连续击杀（kill_sequence）。

    - 间隔取 M0 冻结的交火段判定参数（cs_game_rules.scene.kill_chain_gap_sec）；
    - 关系只在最后一杀成立时齐备（established=最后依据时间）；
    - scope 措辞限于「短时间连续击杀」（整改 R3）：kill_sequence 仅按时间阈值定义，
      不声称已证明空间上同属一次交火，不得引申补枪/扫转/配合；
    - 过期时间不设限：已完成的击杀序列是历史事实，不会因后续事件消失。
    """
    by_actor: dict[str, list[dict]] = {}
    for fact in kill_facts:
        actor = str((fact.get("payload") or {}).get("attacker") or "")
        if actor:
            by_actor.setdefault(actor, []).append(fact)
    relations: list[dict] = []
    for actor, actor_kills in by_actor.items():
        cluster: list[dict] = []
        clusters: list[list[dict]] = []
        for fact in actor_kills:
            if cluster and float(fact["established_at_sec"]) - float(cluster[-1]["established_at_sec"]) > max_gap_sec:
                clusters.append(cluster)
                cluster = []
            cluster.append(fact)
        if cluster:
            clusters.append(cluster)
        for members in clusters:
            if len(members) < 2:
                continue
            member_ids = [m["fact_id"] for m in members]
            last = members[-1]
            relations.append({
                "fact_id": stable_relation_id(demo_sha, demo_round_no, "kill_sequence", member_ids),
                "kind": "rule_relation",
                "event_tick": int(last["event_tick"]),
                "established_at_sec": last["established_at_sec"],
                "observed_at_sec": None,
                "valid_until_sec": None,
                "payload": {"rule_id": "kill_sequence", "actor": actor, "count": len(members)},
                "depends_on": member_ids,
                "evidence_ref": f"derived:{demo_round_no}:kill_sequence:{'+'.join(member_ids)}",
            })
    relations.sort(key=lambda r: (r["established_at_sec"], r["fact_id"]))
    return relations


def _trade_kill_relations(
    kill_facts: list[dict],
    demo_sha: str,
    demo_round_no: int,
    max_gap_sec: float,
    tick_rate: float,
) -> list[dict]:
    """同回合 X 击杀 Y 后，Y 的队友 Z 在短时间内击杀 X。

    间隔只按实际 DEM tick_rate 换算，不沿用 kill_sequence 的视频时钟。
    一次补枪只挂最近且唯一的队友阵亡；同 tick 无先后、最近 tick 有歧义
    或事件阵营未知时不产关系。输入已由基础击杀层去重并裁到片段范围内。
    """
    enemy_kills: list[dict] = []
    for fact in kill_facts:
        payload = fact["payload"]
        attacker, victim = payload.get("attacker"), payload.get("victim")
        if not attacker or not victim or attacker == victim:
            continue
        attacker_side, victim_side = payload.get("attacker_side"), payload.get("victim_side")
        if attacker_side not in {"ct", "t"} or victim_side not in {"ct", "t"}:
            continue
        if attacker_side == victim_side:
            continue
        enemy_kills.append(fact)

    relations: list[dict] = []
    for second in enemy_kills:
        second_payload = second["payload"]
        actor, victim = second_payload["attacker"], second_payload["victim"]
        second_tick = int(second["event_tick"])
        candidates: list[dict] = []
        for first in enemy_kills:
            first_payload = first["payload"]
            if first_payload["attacker"] != victim or first_payload["victim"] == actor:
                continue
            if first_payload["victim_side"] != second_payload["attacker_side"]:
                continue
            gap_sec = (second_tick - int(first["event_tick"])) / tick_rate
            if 0.0 < gap_sec <= max_gap_sec:
                candidates.append(first)
        if not candidates:
            continue
        nearest_tick = max(int(first["event_tick"]) for first in candidates)
        nearest = [first for first in candidates if int(first["event_tick"]) == nearest_tick]
        if len(nearest) != 1:
            continue  # 不按 fact_id 给同 tick 的多位阵亡队友编造先后。
        first = nearest[0]
        member_ids = [first["fact_id"], second["fact_id"]]
        relations.append({
            "fact_id": stable_relation_id(demo_sha, demo_round_no, "trade_kill", member_ids),
            "kind": "rule_relation",
            "event_tick": second_tick,
            "established_at_sec": second["established_at_sec"],
            "observed_at_sec": None,
            "valid_until_sec": None,
            "payload": {
                "rule_id": "trade_kill",
                "actor": actor,
                "victim": victim,
                "traded_player": first["payload"]["victim"],
                "gap_sec": (second_tick - int(first["event_tick"])) / tick_rate,
            },
            "depends_on": member_ids,
            "evidence_ref": f"derived:{demo_round_no}:trade_kill:{'+'.join(member_ids)}",
        })
    relations.sort(key=lambda relation: (relation["established_at_sec"], relation["fact_id"]))
    return relations


def _c4_and_result_facts(round_meta: dict, demo_round_no: int, demo_sha: str, align,
                         video_range: dict[str, float]) -> tuple[list[dict], list[dict]]:
    facts: list[dict] = []
    dropped: list[dict] = []
    # MVP-S1：下包事实补执行者与原生点位（rounds.json 新字段；旧件无键时 extra 不变）。
    plant_extra: dict[str, Any] = {"site": round_meta.get("bomb_site")}
    for key, target in (("bomb_planter", "planter"),
                        ("bomb_planter_steamid", "planter_steamid"),
                        ("bomb_plant_callout", "callout")):
        value = round_meta.get(key)
        if isinstance(value, str) and value.strip():
            plant_extra[target] = value.strip()
    spec = (
        ("bomb_plant", "bomb_planted_tick", plant_extra),
        ("bomb_defuse_start", "bomb_begin_defuse_tick", {}),
        ("bomb_defused", "bomb_defused_tick", {}),
        ("bomb_exploded", "bomb_exploded_tick", {}),
    )
    for kind, key, extra in spec:
        raw_tick = round_meta.get(key)
        if raw_tick in (None, "", 0):
            continue
        tick = int(raw_tick)
        established = round(float(align.to_video_time(tick)), 3)
        fid = stable_fact_id(demo_sha, demo_round_no, kind, tick, "")
        if not _in_range(established, video_range):
            dropped.append({"fact_id": fid, "kind": kind, "tick": tick, "reason": "outside_video_range"})
            continue
        facts.append({
            "fact_id": fid, "kind": kind, "event_tick": tick,
            "established_at_sec": established, "observed_at_sec": None, "valid_until_sec": None,
            "payload": dict(extra), "depends_on": [], "evidence_ref": f"round_meta:{demo_round_no}:{key}",
        })
    winner = str(round_meta.get("winner") or "").upper()
    raw_end = round_meta.get("end_tick")
    if winner in {"CT", "T"} and raw_end:
        end_tick = int(raw_end)
        established = round(float(align.to_video_time(end_tick)), 3)
        fid = stable_fact_id(demo_sha, demo_round_no, "round_result", end_tick, winner)
        if _in_range(established, video_range):
            facts.append({
                "fact_id": fid, "kind": "round_result", "event_tick": end_tick,
                "established_at_sec": established, "observed_at_sec": None, "valid_until_sec": None,
                "payload": {"winner": winner, "reason": round_meta.get("reason")},
                "depends_on": [], "evidence_ref": f"round_meta:{demo_round_no}:end_tick",
            })
        else:
            dropped.append({"fact_id": fid, "kind": "round_result", "tick": end_tick, "reason": "outside_video_range"})
    facts.sort(key=lambda f: (f["event_tick"], f["fact_id"]))
    return facts, dropped


def _state_facts(kill_facts: list[dict], demo, demo_round_no: int, demo_sha: str,
                 video_range: dict[str, float], initial_tick: int | None = None) -> list[dict]:
    """人数状态：建立在严格过去基准快照 + 完整重放之上（二次整改 R1）。

    重放合同：基准快照的 hp 已包含 snapshot_tick 当 tick 的死亡结果；人数=
    基准快照重放 (snapshot_tick, current_tick] 内全部去重死亡。片段起点状态
    与片段内状态共用同一累计重放，不重复扣人、不读未来快照。

    - 基准快照严格早于片段起点（state_before），记录实际 snapshot_tick；
    - 片段前死亡只进状态依据，不伪装成片段内即时事件（不在 depends_on 悬空）；
    - 同 tick 多杀聚合为一条「完整变化后」状态，depends_on 引用全部该 tick
      片段内击杀的 fact_id；
    - 起点 tick 恰有击杀：只发布一条 after_kill 状态（完整变化后的唯一版本），
      不再发布互相冲突的 initial 人数；
    - 受击方无法归因（含片段前死亡影响起点且无法归因）→ 不发布人数状态，
      基础击杀事实保留；不用 max(0,·) 钳制掩盖重复扣人；
    - 拿不到严格过去基准 → 不发布任何人数状态（不回退 5v5、不用未来快照）。
    """
    round_meta = demo.round_by_no(demo_round_no)
    start_tick_used = int(initial_tick) if initial_tick is not None else int(
        round_meta.get("freeze_end_tick", round_meta.get("start_tick", 0)) or 0
    ) + 1
    baseline, snapshot_tick = _past_baseline(demo, demo_round_no, start_tick_used)
    if baseline is None or snapshot_tick is None:
        return []  # 无过去证据：人数状态不可提供，基础事件仍可保留

    # 完整重放序列：全部去重死亡（未按 video_range 裁剪），按 tick 分组
    by_tick: dict[int, list[dict]] = {}
    for kill in _dedup_raw_kills(demo, demo_round_no):
        by_tick.setdefault(int(kill.get("tick", -1)), []).append(kill)

    alive = dict(baseline)
    killed_facts_by_tick: dict[int, list[dict]] = {}
    for kill in kill_facts:
        killed_facts_by_tick.setdefault(int(kill["event_tick"]), []).append(kill)

    def _apply_deaths(tick: int) -> bool:
        """扣除 (snapshot_tick, tick] 内尚未扣的死亡；归因失败返回 False。"""
        for raw in by_tick.get(tick, []):
            side = _player_side(demo, demo_round_no, tick, str(raw.get("victim") or ""))
            if side not in alive:
                return False
            alive[side] -= 1
        return True

    states: list[dict] = []
    # 重放 (snapshot_tick, start_tick_used) 的片段前死亡（起点 tick 击杀在下方单独处理）
    pre_clip_unresolved = False
    for tick in sorted(t for t in by_tick if snapshot_tick < t < start_tick_used):
        if not _apply_deaths(tick):
            pre_clip_unresolved = True
            break
    if pre_clip_unresolved:
        return []  # 起点人数无法证明：不发布人数状态
    states.append({
        "fact_id": stable_fact_id(demo_sha, demo_round_no, "state", start_tick_used,
                                  f"initial@{start_tick_used}"),
        "kind": "state", "event_tick": start_tick_used,
        "established_at_sec": video_range["start_sec"], "observed_at_sec": None,
        # valid_until 指向下一人数变化；起点同 tick 击杀并入该状态时在下方更新
        "valid_until_sec": next(
            (k["established_at_sec"] for t in sorted(killed_facts_by_tick)
             for k in killed_facts_by_tick[t] if t > start_tick_used),
            video_range["end_sec"],
        ),
        "payload": {"ct_alive": alive["ct"], "t_alive": alive["t"], "phase": "initial"},
        "depends_on": [], "evidence_ref": f"derived:{demo_round_no}:initial@{start_tick_used}",
    })
    # 片段内击杀逐 tick 处理；起点同 tick 击杀并入起点状态（完整变化后唯一版本）
    for tick in sorted(killed_facts_by_tick):
        tick_kills = sorted(killed_facts_by_tick[tick], key=lambda f: f["fact_id"])
        resolvable = True
        for kill in tick_kills:
            victim_side = str((kill.get("payload") or {}).get("victim_side") or "").lower()
            if victim_side not in alive:
                resolvable = False
                break
            alive[victim_side] -= 1
        if not resolvable:
            break  # 受击方未知：后续人数不可核实，状态链在此终止
        # 直接把击杀后的实时存活人数内联到 kill payload，下游无需再维护冗余的逐杀人数 state 行。
        for kill in tick_kills:
            kill_payload = kill.get("payload")
            if isinstance(kill_payload, dict):
                kill_payload["ct_alive"] = max(0, int(alive["ct"]))
                kill_payload["t_alive"] = max(0, int(alive["t"]))
        if tick <= start_tick_used:
            # 起点同 tick 击杀：起点状态已是「完整变化后」，更新它而不是再加一条；
            # valid_until 指向下一人数变化（片段内更晚击杀或片段末）
            later = [k["established_at_sec"]
                     for t in sorted(killed_facts_by_tick) if t > start_tick_used
                     for k in killed_facts_by_tick[t]]
            states[0]["payload"] = {"ct_alive": alive["ct"], "t_alive": alive["t"],
                                    "phase": "after_kill"}
            states[0]["valid_until_sec"] = later[0] if later else video_range["end_sec"]
            states[0]["depends_on"] = [kill["fact_id"] for kill in tick_kills]
            states[0]["evidence_ref"] = (
                f"derived:{demo_round_no}:after:{'+'.join(sorted(k['fact_id'] for k in tick_kills))}"
            )
            continue
        next_change = (
            killed_facts_by_tick[sorted(killed_facts_by_tick)[sorted(killed_facts_by_tick).index(tick) + 1]][0]["established_at_sec"]
            if sorted(killed_facts_by_tick).index(tick) + 1 < len(killed_facts_by_tick)
            else video_range["end_sec"]
        )
        dep_ids = [kill["fact_id"] for kill in tick_kills]
        fid = stable_fact_id(demo_sha, demo_round_no, "state", tick, f"after:{'+'.join(sorted(dep_ids))}")
        states.append({
            "fact_id": fid, "kind": "state", "event_tick": tick,
            "established_at_sec": tick_kills[0]["established_at_sec"], "observed_at_sec": None,
            "valid_until_sec": next_change,
            "payload": {"ct_alive": alive["ct"], "t_alive": alive["t"], "phase": "after_kill"},
            "depends_on": dep_ids, "evidence_ref": f"derived:{demo_round_no}:after:{'+'.join(sorted(dep_ids))}",
        })
    # 起点后、首个片段内击杀前，可能仍有非击杀 tick 的死亡已在上面的重放中扣除？
    # 不会：片段内死亡只可能来自 kills（去重后），非击杀 tick 无死亡事件。
    # 但起点 < tick < 首个片段内击杀 tick 之间若 raw kills 有片段内死亡却因
    # video_range 裁剪不在 kill_facts 里（established 落在范围外），也必须扣除：
    for tick in sorted(t for t in by_tick if start_tick_used < t):
        if tick in killed_facts_by_tick:
            continue
        # 片段内但被裁剪掉的击杀（established 不在 video_range）：仍影响真实人数
        for raw in by_tick[tick]:
            side = _player_side(demo, demo_round_no, tick, str(raw.get("victim") or ""))
            if side not in alive:
                # 起点人数只取首个状态（2026-09-14 铁律清理：原 in ("initial","after_kill")
                # 恒真——phase 只有这两种值，看似防御实为废话）
                return states[:1] if states else []
            alive[side] -= 1
    return states


def _bomb_state_facts(round_meta: dict, demo_round_no: int, demo_sha: str, align,
                      video_range: dict[str, float]) -> list[dict]:
    """炸弹阶段状态（整改 A3）：以 DEM 提供的炸弹 tick 为变化点，覆盖片段范围的持续状态。

    - stage ∈ {planted, defusing, defused, exploded}；只有落在片段内或片段前已成立
      且尚未终结的阶段才发布（写在事实材料中作为平静/回防阶段的背景）。
    - 同一 kind="state" 用 payload.bomb_phase 区分；**不**假定每条 state 都有
      ct_alive/t_alive（B/C 消费者必须按 phase 读取）。
    - 若炸弹从未安放（无 planted tick），不发布任何炸弹状态。
    - valid_until_sec 指向下一炸弹阶段变化或片段末尾；片段起点恰好落在炸弹阶段
      变化 tick 时，初始状态反映该时刻已进入的新阶段（不双计）。
    """
    planted_raw = round_meta.get("bomb_planted_tick")
    if planted_raw in (None, "", 0):
        return []
    planted_tick = int(planted_raw)
    defuse_start_raw = round_meta.get("bomb_begin_defuse_tick")
    defused_raw = round_meta.get("bomb_defused_tick")
    exploded_raw = round_meta.get("bomb_exploded_tick")

    def stage_time(raw) -> float | None:
        if raw in (None, "", 0):
            return None
        return round(float(align.to_video_time(int(raw))), 3)

    planted_sec = stage_time(planted_raw)
    if planted_sec is None:
        return []
    start_sec = float(video_range["start_sec"])
    end_sec = float(video_range["end_sec"])
    if planted_sec >= end_sec:
        return []  # 安放发生在片段之后：不发布
    phases: list[dict] = [{"stage": "planted", "event_sec": planted_sec, "at_tick": planted_tick}]
    for stage, raw in (("defusing", defuse_start_raw), ("defused", defused_raw), ("exploded", exploded_raw)):
        sec = stage_time(raw)
        if sec is not None:
            phases.append({"stage": stage, "event_sec": sec, "at_tick": int(raw)})
    phases.sort(key=lambda p: p["event_sec"])
    # 片段起点（含恰好等于变化 tick）时刻已成立的最后一个阶段
    previous: dict | None = None
    for phase in phases:
        if phase["event_sec"] <= start_sec + 1e-6:
            previous = phase
    if previous is not None and previous["stage"] in {"defused", "exploded"}:
        return []  # 片段起点时炸弹已终结：无需炸弹状态
    active_phase = previous["stage"] if previous else "planted"
    established = start_sec if previous is not None else planted_sec
    dep_tick = previous["at_tick"] if previous else planted_tick
    states: list[dict] = []
    states.append({
        "fact_id": stable_fact_id(demo_sha, demo_round_no, "state", dep_tick, "bomb"),
        "kind": "state", "event_tick": dep_tick,
        "established_at_sec": established, "observed_at_sec": None,
        "valid_until_sec": None,  # 阶段变化或片段末时封
        "payload": {"bomb_phase": active_phase, "site": round_meta.get("bomb_site"),
                    "phase_note": "片段起点时已成立，持续背景"},
        "depends_on": [], "evidence_ref": f"round_meta:{demo_round_no}:bomb_phase:{active_phase}",
    })
    # 片段内的后续炸弹阶段变化（跳过起点的重复阶段）
    for phase in phases:
        if phase["event_sec"] <= established + 1e-9 or phase["event_sec"] >= end_sec:
            continue
        states.append({
            "fact_id": stable_fact_id(demo_sha, demo_round_no, "state", phase["at_tick"], "bomb"),
            "kind": "state", "event_tick": phase["at_tick"],
            "established_at_sec": phase["event_sec"], "observed_at_sec": None,
            "valid_until_sec": None,
            "payload": {"bomb_phase": phase["stage"], "site": round_meta.get("bomb_site"),
                        "phase_note": "片段内炸弹阶段变化"},
            "depends_on": [], "evidence_ref": f"round_meta:{demo_round_no}:bomb_phase:{phase['stage']}",
        })
    bomb_states = sorted(states, key=lambda s: s["established_at_sec"])
    for index, item in enumerate(bomb_states):
        item["valid_until_sec"] = (
            bomb_states[index + 1]["established_at_sec"] if index + 1 < len(bomb_states) else end_sec
        )
    return bomb_states


# 密度修缮 R1：投掷物类型的中文口播标签（表达参考，不参与身份/时间）。
_UTILITY_LABELS = {"smoke": "烟雾弹", "molotov": "燃烧弹", "flash": "闪光弹",
                   "he": "高爆弹", "decoy": "诱饵弹"}


def _utility_label(kind: str) -> str:
    return _UTILITY_LABELS.get(kind, kind or "投掷物")


def _utility_facts(demo, demo_round_no: int, align, video_range: dict[str, float]) -> tuple[list[dict], list[dict]]:
    """密度修缮 R1：道具事实进流（投掷动作与持续效果两类语义分开接入）。

    数据源是投影层稳定投影（demo.utility_throws_between）：effect_tick 已按
    smokes/infernos 落点距离+时间序配对校正，**不是 det_tick**（det_tick 写于
    投掷物销毁回调，直用会错后约 22s）。
    - utility_throw：投掷时刻释放，事件类（开口容忍走事件 4s，无有效期）；
    - utility_effect：生效时刻释放（仅 smoke/molotov 有配对生效记录）；
      valid_until=解析区间终点原样保留（C1：不冻结 15s/18s/22s 任何常数；
      记录缺 end_tick 时如实不设失效，不猜值）；
    - 事实身份复用投影层稳定 ID：utility_throw:{stable_event_id} /
      utility_effect:{stable_event_id}；生效事实 depends_on 溯源到同 ID 投掷事实
      （投掷事实被片段范围裁掉时不回填，溯源链如实指向账本外观）。
    超出视频片段范围的事件按既有口径进 dropped_events，不静默丢弃。
    """
    facts: list[dict] = []
    dropped: list[dict] = []
    if not hasattr(demo, "utility_throws_between"):
        return facts, dropped
    round_meta = demo.round_by_no(demo_round_no)
    round_start = int(round_meta.get("start_tick", 0) or 0)
    round_end = int(round_meta.get("end_tick", 0) or 0)
    if round_end <= round_start:
        return facts, dropped
    for event in demo.utility_throws_between(round_start, round_end):
        stable_id = str(event.get("stable_event_id") or "").strip()
        if not stable_id:
            continue
        kind = str(event.get("kind") or "unknown")
        thrower = str(event.get("thrower") or "")
        label = _utility_label(kind)
        throw_tick = event.get("throw_tick")
        # MVP-S2：弹跳次数只做单事件属性（解析器 GrenadeProjectileBounce 累计）；
        # 旧件无该键 → 不写字段，事实其余部分逐字节不变。
        bounce_count = event.get("bounce_count")
        if isinstance(bounce_count, bool) or not isinstance(bounce_count, int):
            bounce_count = None
        if throw_tick is not None:
            established = round(float(align.to_video_time(int(throw_tick))), 3)
            fid = f"utility_throw:{stable_id}"
            if not _in_range(established, video_range):
                dropped.append({"fact_id": fid, "kind": "utility_throw",
                                "tick": int(throw_tick), "reason": "outside_video_range"})
            else:
                throw_payload: dict[str, Any] = {"thrower": thrower, "utility_kind": kind,
                                                   "utility_label": label}
                if bounce_count is not None:
                    throw_payload["bounce_count"] = int(bounce_count)
                facts.append({
                    "fact_id": fid, "kind": "utility_throw", "event_tick": int(throw_tick),
                    "established_at_sec": established, "observed_at_sec": None,
                    "valid_until_sec": None,
                    "payload": throw_payload,
                    "depends_on": [], "evidence_ref": f"grenades:{stable_id}",
                })
        effect_tick = event.get("effect_tick")
        if effect_tick is None or kind not in {"smoke", "molotov"}:
            continue
        established = round(float(align.to_video_time(int(effect_tick))), 3)
        fid = f"utility_effect:{stable_id}"
        effect_end = event.get("effect_end_tick")
        valid_until = round(float(align.to_video_time(int(effect_end))), 3) if effect_end is not None else None
        if not _in_range(established, video_range):
            dropped.append({"fact_id": fid, "kind": "utility_effect",
                            "tick": int(effect_tick), "reason": "outside_video_range"})
            continue
        facts.append({
            "fact_id": fid, "kind": "utility_effect", "event_tick": int(effect_tick),
            "established_at_sec": established, "observed_at_sec": None,
            "valid_until_sec": valid_until,
            "payload": {"thrower": thrower, "utility_kind": kind, "utility_label": label},
            "depends_on": [f"utility_throw:{stable_id}"],
            "evidence_ref": f"{event.get('effect_source') or 'effect_record'}:{stable_id}",
        })
    facts.sort(key=lambda f: (f["established_at_sec"], f["fact_id"]))
    return facts, dropped


# 密度修缮 R2 冻结阈值（计划账本 #3）：同人同 callout 连续快照跨度 ≥3s 成段；
# 相邻快照间隔 >2s 断段，不跨缺口合并。
POSITION_MIN_STAY_SEC = 3.0
POSITION_MAX_GAP_SEC = 2.0


def _position_segment_facts(
    position_snapshots: list[dict] | None,
    demo_round_no: int,
    demo_sha256: str,
    video_range: dict[str, float],
) -> list[dict]:
    """密度修缮 R2：位置段事实（kind=rule_relation，rule_id=position_segment）。

    数据源是**全体选手快照**（P2 语义帧 where.players，DEM 快照自带 callout），
    不拼接 spatial_focus 关注对象（每次只盯一人，残缺）。四类表达边界：
    - 单点位置区间（segment=stay）：同人同 callout 连续快照跨度 ≥3s 合成一条，
      established=段起点，valid_until=段终点（有效期=段时长）；
    - 连续移动证据（segment=move）：未被 stay 覆盖的相邻快照（间隔 ≤2s、callout
      均非空且逐跳变化）连成极大链，established=链最后一次快照（到达观测成立，
      事件类，无有效期——与击杀同为已完成的历史观测）；
    - 可接触关系不在此派生（复用既有 spatial_focus 敌友计数，不与位置名捆绑）；
    - 路线/战术解释第一轮不生成（不把地图连通当已走过的路线）。
    不跨采样缺口合并（相邻快照间隔 >2s 即断段）；单快照（1s 抖动）不成段。
    """
    snaps: list[tuple[float, int, list[dict]]] = []
    for state in position_snapshots or []:
        try:
            t = float(state.get("established_at_sec"))
        except (TypeError, ValueError):
            continue
        players: list[dict] = []
        for raw in state.get("players") or []:
            if not isinstance(raw, dict):
                continue
            name = str(raw.get("name") or "").strip()
            if not name:
                continue
            if raw.get("hp") == 0:
                continue  # 死亡选手不再有「所在位置」
            players.append({
                "name": name,
                "side": str(raw.get("side") or ""),
                "callout": str(raw.get("callout") or "").strip(),
            })
        if players:
            snaps.append((t, int(state.get("event_tick") or 0), players))
    snaps.sort(key=lambda s: s[0])
    timelines: dict[str, list[tuple[float, int, str, str]]] = {}
    sides: dict[str, str] = {}
    for t, tick, players in snaps:
        for player in players:
            timelines.setdefault(player["name"], []).append((t, tick, player["callout"], player["side"]))
            if player["side"]:
                sides.setdefault(player["name"], player["side"])

    facts: list[dict] = []

    def _relation_fact(*, segment: str, payload: dict, established: float, valid_until: float | None,
                       event_tick: int, member: str) -> dict:
        return {
            "fact_id": stable_relation_id(demo_sha256, demo_round_no, "position_segment", [member]),
            "kind": "rule_relation",
            "event_tick": int(event_tick),
            "established_at_sec": round(established, 3),
            "observed_at_sec": None,
            "valid_until_sec": round(valid_until, 3) if valid_until is not None else None,
            "payload": {"rule_id": "position_segment", "segment": segment, **payload},
            "depends_on": [],
            "evidence_ref": f"derived:{demo_round_no}:position_segment:{segment}:{member}",
        }

    for name, series in timelines.items():
        series.sort(key=lambda item: item[0])
        side = sides.get(name, "")
        # 断段：相邻快照间隔 >2s 不合并
        runs: list[list[tuple[float, int, str, str]]] = []
        run = [series[0]]
        for prev, cur in zip(series, series[1:]):
            if cur[0] - prev[0] > POSITION_MAX_GAP_SEC + 1e-6:
                runs.append(run)
                run = [cur]
            else:
                run.append(cur)
        runs.append(run)
        for run in runs:
            stay_flags = [False] * len(run)
            # 先派生单点区间（stay）：极大同 callout 子段，跨度 ≥3s
            i = 0
            while i < len(run):
                callout = run[i][2]
                j = i
                if callout:
                    while j + 1 < len(run) and run[j + 1][2] == callout:
                        j += 1
                    if run[j][0] - run[i][0] >= POSITION_MIN_STAY_SEC - 1e-6:
                        start, start_tick, end = run[i][0], run[i][1], run[j][0]
                        facts.append(_relation_fact(
                            segment="stay",
                            payload={"player": name, "side": side, "callout": callout},
                            established=start, valid_until=end, event_tick=start_tick,
                            member=f"{name}|stay|{callout}|{round(start, 3)}|{round(end, 3)}",
                        ))
                        for k in range(i, j + 1):
                            stay_flags[k] = True
                        i = j + 1
                        continue
                i += 1
            # 再派生移动证据（move）：未被 stay 覆盖的相邻快照，callout 非空且逐跳变化
            chain: list[int] = []

            def _flush_move() -> None:
                nonlocal chain
                if len(chain) < 2:
                    chain = []
                    return
                first, last = run[chain[0]], run[chain[-1]]
                if first[2] != last[2]:
                    facts.append(_relation_fact(
                        segment="move",
                        payload={"player": name, "side": side,
                                 "from_callout": first[2], "to_callout": last[2]},
                        established=last[0], valid_until=None, event_tick=last[1],
                        member=f"{name}|move|{first[2]}|{last[2]}|{round(last[0], 3)}",
                    ))
                chain = []

            for idx, item in enumerate(run):
                if stay_flags[idx] or not item[2]:
                    _flush_move()
                    continue
                if chain and item[2] == run[chain[-1]][2]:
                    _flush_move()  # 同 callout 短停顿（未成段）不并入移动链
                chain.append(idx)
            _flush_move()
    facts.sort(key=lambda f: (f["established_at_sec"], f["fact_id"]))
    return facts


# rule_basis 的两类内容边界：共享规则基线与逐局参数段。
# 逐局参数段 = 由本回合实际材料有无决定是否出现的规则段：spatial 段未配置、
# tactic 规则书该地图无命中项、position 段缺快照、以及整回合 blocked（无对齐
# 时 process_inputs 亦不采集）时合法缺省，各局可不同；其完整参数与指纹仍逐局
# 保留（可追溯「这一局实际用了什么」），不冒充共享基线。
# 注意：**缺席**与**参数不同**都要放行——blocked 回合连 process 段都不写，
# 若把「出现过的段」算进共享指纹，合法缺省会被误判成共享冲突。
ROUND_SCOPED_RULE_KEYS = ("spatial_focus", "tactic", "position_segment", "process", "spatial_layer")


def shared_rule_basis(rule_basis: dict) -> dict:
    """从逐局 rule_basis 提取**共享规则基线**：账本身份 + 去掉逐局参数段的规则定义。

    共享部分全场必须一致（B 入口按此校验）；逐局参数段不参与该指纹，
    否则首局的逐局缺省会被当成全场共享基线。

    `rules` 内只剩不随回合材料增减的规则定义（单事件属性、kill_sequence、
    trade_kill 及其参数）——这些才是「同一套规则」的证据。
    """
    basis = rule_basis if isinstance(rule_basis, dict) else {}
    rules = basis.get("rules") if isinstance(basis.get("rules"), dict) else {}
    return {
        "ledger_id": basis.get("ledger_id"),
        "ledger_doc": basis.get("ledger_doc"),
        "rules": {key: value for key, value in rules.items() if key not in ROUND_SCOPED_RULE_KEYS},
    }


def round_scoped_rule_keys(rule_basis: dict) -> list[str]:
    """本回合实际写出的逐局参数段清单（缺席=该规则本回合不产出事实，属合法缺省）。"""
    rules = (rule_basis or {}).get("rules") if isinstance(rule_basis, dict) else {}
    rules = rules if isinstance(rules, dict) else {}
    return sorted(key for key in ROUND_SCOPED_RULE_KEYS if key in rules)


def build_rule_basis(
    kill_chain_gap_sec: float,
    spatial_focus_params: dict | None = None,
    tactic_basis: dict | None = None,
    position_segment_params: dict | None = None,
    *,
    demo_tick_rate: float,
    process_basis: dict | None = None,
    spatial_layer_basis: dict | None = None,
) -> dict:
    """M3-A 冻结的首批规则账本（本次实际采用的规则定义与参数）。

    M5-A：spatial_focus 参数来自 cs_game_rules.json spatial 段（由调用方读取
    传入），随 params_sha256 进入规则来源；未传入=该次写出不含空间事实。
    M6-A：tactic_basis 来自冻结规则书（tactic_facts.build_tactic_basis），
    登记实际启用项与逐规则内容指纹；未传入=该次写出不含战术关系。
    密度修缮 R2：position_segment 参数由调用方按冻结阈值传入；未传入=该次
    写出不含位置段事实。
    短时补枪登记实际 DEM tick_rate 与严格正间隔；不改变连杀原有视频时间口径。

    返回值区分两类内容——
    - 共享规则基线：ledger_id/ledger_doc + 全部非逐局规则定义（单事件属性、
      kill_sequence/trade_kill 及其参数）；全场各回合必须一致，B 入口按
      shared_rule_basis 校验；
    - 逐局参数段：ROUND_SCOPED_RULE_KEYS（spatial_focus/tactic/position_segment/
      process），本回合无对应材料时合法缺省、有材料时带实际参数，各局允许不同；
      round_rule_keys 声明本局实际写出的段名，params_sha256 仍是逐局完整指纹，
      只作逐局追溯，**不得**当作全场共享基线。
    """
    rules = {
        "headshot": {"rule_kind": "event_attribute", "evidence": "kills.headshot==true"},
        "through_smoke": {"rule_kind": "event_attribute", "evidence": "kills.through_smoke==true"},
        "no_scope": {"rule_kind": "event_attribute", "evidence": "kills.no_scope==true"},
        "wallbang": {"rule_kind": "event_attribute", "evidence": "kills.is_wallbang==true"},
        "blind_kill": {"rule_kind": "event_attribute", "evidence": "kills.attacker_blind==true"},
        "jump_kill": {"rule_kind": "event_attribute", "evidence": "kills.killer_airborne==true"},
        "victim_airborne": {"rule_kind": "event_attribute", "evidence": "kills.victim_airborne==true"},
        "air_noscope": {"rule_kind": "event_attribute", "evidence": "killer_airborne and no_scope and weapon in snipers"},
        "unaware_kill": {"rule_kind": "event_attribute", "evidence": "killer_spotted_victim==true and victim_spotted_killer==false"},
        "kill_sequence": {
            "rule_kind": "cross_time_relation",
            "evidence": "same actor consecutive kills within firefite gap",
            "params": {"max_gap_sec": float(kill_chain_gap_sec)},
        },
        "trade_kill": {
            "rule_kind": "cross_time_relation",
            "evidence": (
                "X kills Y, then Y's teammate Z kills X in the same DEM round; "
                "three distinct players with known opposing event sides"
            ),
            "selection": "nearest unique K1 per K2; tied nearest tick produces no relation",
            "timebase": "demo_tick_delta / demo_tick_rate",
            "parameter_source": "cs_game_rules.scene.kill_chain_gap_sec",
            "params": {
                "min_gap_sec_exclusive": 0.0,
                "max_gap_sec": float(kill_chain_gap_sec),
                "demo_tick_rate": float(demo_tick_rate),
            },
        },
    }
    if spatial_focus_params is not None:
        rules["spatial_focus"] = {
            "rule_kind": "spatial_focus_relation",
            "evidence": "reviewed map template + DEM player snapshot contacts + established actions",
            "ledger_doc": SPATIAL_LEDGER_DOC,
            "params": dict(spatial_focus_params),
        }
    if tactic_basis is not None:
        # M6：规则内容指纹随账本进入 params_sha256——匹配与账本对应同一份
        # 规则内容（计划 §7：仅有文件名或规则名不足以证明来源相同）。
        rules["tactic"] = dict(tactic_basis)
    if position_segment_params is not None:
        # 密度修缮 R2：位置段阈值（≥3s 成段 / >2s 断段）随参数进入规则来源。
        rules["position_segment"] = {
            "rule_kind": "position_segment_relation",
            "evidence": "all-player snapshots with callouts (P2 semantic frames)",
            "plan_doc": "docs/plan/commentary-density-remediation-execution-plan-20260913.md",
            "params": dict(position_segment_params),
        }
    if process_basis is not None:
        # P3A M1/M2：独立版本与实际阈值进入同一来源身份，不改变旧 v2 必需字段。
        rules["process"] = dict(process_basis)
    if spatial_layer_basis is not None:
        rules["spatial_layer"] = dict(spatial_layer_basis)
    params_sha = hashlib.sha256(
        json.dumps(rules, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()[:16]
    basis = {
        "ledger_id": RULE_LEDGER_ID,
        "ledger_doc": RULE_LEDGER_DOC,
        # params_sha256 保留逐局完整指纹（本回合实际用了什么，逐局可追溯）。
        "params_sha256": params_sha,
        "round_rule_keys": round_scoped_rule_keys({"rules": rules}),
        "rules": rules,
    }
    return basis


def _spatial_focus_facts(
    focus_states: list[dict] | None,
    demo_round_no: int,
    demo_sha: str,
    key_fact_ids_by_time: list[tuple[float, str]],
) -> list[dict]:
    """M5-D 写出：spatial_focus 关系事实（规则选择的解说关注对象，非 POV）。

    focus_states 由调用方（P2 写出接线）按快照顺序提供，每项含：
    established_at_sec/event_tick（**实际采样 tick** 及其映射时刻——R1：不用
    请求 tick 冒充采样时刻）、requested_tick（对齐映射推出的查询时刻，单独
    登记不参与身份）、focus（spatial_focus.select_focus_player 的返回）、
    reason（可复核理由）、support_fact_ids（选中对象实际参与的动作事实）、
    valid_until_sec（下一有效状态或片段末，调用方负责更新边界）。

    depends_on 只引用同一时刻已建立的关键事实（时间不倒挂）；没有支撑依据的
    状态不发布关注事实。不把 focus_player 写成 pov_player（账本 §一）。
    """
    relations: list[dict] = []
    for index, state in enumerate(focus_states or []):
        focus = state.get("focus") or {}
        player = str(focus.get("player") or "")
        if not player:
            continue
        established = float(state["established_at_sec"])
        snapshot_tick = int(state.get("event_tick") or 0)
        known_ids = {fid for _, fid in key_fact_ids_by_time}
        supports = {fid for fid in (state.get("support_fact_ids") or []) if fid in known_ids}
        dep_ids = sorted({fid for at, fid in key_fact_ids_by_time if at <= established + 1e-6} & supports)
        payload = {
            "rule_id": "spatial_focus",
            "focus_player": player,
            "side": str(focus.get("side") or ""),
            "callout": str(focus.get("callout") or ""),
            "callout_zh": str(focus.get("callout_zh") or ""),
            "enemy_count": int(focus.get("enemy_count") or 0),
            "teammate_count": int(focus.get("teammate_count") or 0),
            "pov_confirmed": bool(focus.get("pov_confirmed")),
            "selection_source": str(focus.get("source") or "focus_rule_selected"),
            "reason": str(state.get("reason") or ""),
            "display_enemies": list(state.get("display_enemies") or []),
            "display_teammates": list(state.get("display_teammates") or []),
        }
        relations.append({
            # 关系身份（J3，复合生命周期计划 §6）：采样 tick + **前提序列号**
            # + 依赖。premise_seq 是当前单回合生成内的**确定性段序号**
            #（enumerate(raw_states)，尾项修补计划 R2 如实口径）：已验证
            # 单次唯一、同输入复现、更晚事件不改早段 ID；不承诺修改前序
            # 采样或重新裁片后 ID 仍不变。不使用随机 UUID/运行时钟。
            "fact_id": stable_relation_id(
                demo_sha, demo_round_no, "spatial_focus",
                [f"{player}@{snapshot_tick}#seq{int(state.get('premise_seq') or 0)}"] + dep_ids,
            ),
            "kind": "rule_relation",
            "event_tick": snapshot_tick,
            "established_at_sec": established,
            "observed_at_sec": None,
            "valid_until_sec": state.get("valid_until_sec"),
            "payload": payload,
            "depends_on": dep_ids,
            # 证据引用表达实际采样身份（R1 §4）；请求时刻与前提序列号单独登记
            "evidence_ref": f"derived:{demo_round_no}:spatial_focus:{player}@{snapshot_tick}",
            "requested_tick": state.get("requested_tick"),
        })
    return relations


def _tactic_position_snapshots(inputs: ProcessInputs | None, align) -> list[dict] | None:
    """按 M1 真实 DEM tick 分帧；只在 A 内使用，不借旧位置段补齐。"""
    if inputs is None or inputs.diagnostics.get("status") == "unavailable":
        return None
    players_by_tick: dict[int, list[dict]] = {}
    for series in inputs.samples.values():
        for sample in series:
            x, y, z = sample.position if sample.position is not None else (None, None, None)
            # 不按名字去重或删除缺坐标行：未知/同名冲突留给求值器截断。
            players_by_tick.setdefault(sample.tick, []).append({
                "name": sample.actor, "side": sample.side, "hp": sample.hp,
                "callout": sample.callout, "x": x, "y": y, "z": z,
            })
    # 已完成采集但没有样本时返回 []，不同于缺来源的 None。
    return [
        {"tick": tick, "at_sec": round(align.to_video_time(tick), 3), "players": players}
        for tick, players in sorted(players_by_tick.items())
    ]


def build_round_fact_stream(
    *,
    round_no: int,
    demo_round_no: int,
    demo,
    align,
    video_range: dict[str, float],
    demo_sha256: str,
    initial_tick: int | None = None,
    kill_chain_gap_sec: float,  # 必填无默认（二次整改 R3：参数必须显式来自配置入口）
    spatial_focus_params: dict | None = None,
    spatial_focus_states: list[dict] | None = None,
    tactic_book=None,  # M6：冻结规则书（tactic_book.CompiledTacticBook）；None=未启用
    position_snapshots: list[dict] | None = None,  # 密度修缮 R2：全体选手快照
    position_segment_params: dict | None = None,  # 密度修缮 R2：位置段冻结阈值
    process_inputs: ProcessInputs | None = None,  # P3A M1/M2：仅 A 内存中的 DEM 特征
    spatial_supply=None,  # 既有解析件的内存空间加工；缺省保持旧事实流。
    alignment_reason: str | None = None,  # A 段/回合隔离：build 失败与无映射的 blocked 原因
) -> dict:
    """为一个视频回合构造 p2_round_facts_v2 记录（只读 DEM 与已锁定映射，不调模型）。

    initial_tick：片段起点对应的 DEM tick；None 时按回合 freeze_end+1（整回合片段）。
    kill_chain_gap_sec：交火段判定间隔，必填（无默认值——二次整改 R3：
    参数只能来自 cs_game_rules 配置入口并显式传递，不得静默落回 3.0）。
    spatial_focus_params/spatial_focus_states（M5-D）：提供时按 M5 账本写出
    spatial_focus 关系事实，并把参数登记进 rule_basis；缺省=本回合不含空间
    事实（无 POV 选材是正常业务情形，不改变事实流形状）。
    tactic_book（M6）：提供冻结规则书时在本写出边界内求值人工战术规则，
    命中段作为 kind=rule_relation（payload.rule_id=tactic/<id>）进入同一
    事实流并登记 rule_basis.tactic；缺省=未启用（tactic_diagnostics=disabled，
    不运行战术匹配）。
    process_inputs：已有 DEM/P2 特征；亦供战术求值按真实 tick 组装快照，缺省兼容旧调用。
    新增关系不升级关键事实、不携带原始轨迹；字段缺失只影响对应规则，诊断不构成整局门禁。
    """
    alignment = _alignment_block(align, video_range, alignment_reason)
    facts: list[dict] = []
    dropped: list[dict] = []
    focus_relations: list[dict] = []
    tactic_relations: list[dict] = []
    process_relations: list[dict] = []
    process_diagnostics = {"status": "disabled"} if process_inputs is None else dict(process_inputs.diagnostics)
    # M6：未启用=disabled；启用但对齐 blocked=blocked（账本仍登记，关系不发布）
    tactic_diagnostics: dict[str, Any] | None = {"status": "disabled"} if tactic_book is None else None
    tactic_basis = None
    if tactic_book is not None:
        from sbmachine.commentary.facts.tactic_facts import build_tactic_basis, evaluate_tactic_segments

        tactic_basis = build_tactic_basis(tactic_book)
    if alignment["status"] == "usable":
        round_meta = demo.round_by_no(demo_round_no)
        kill_facts, kill_dropped = _kill_facts(demo, demo_round_no, demo_sha256, align, video_range)
        if spatial_supply is not None:
            raw_kills = {(int(row["tick"]), row.get("attacker"), row.get("victim")): row for row in demo.kills_in_round(demo_round_no)}
            for fact in kill_facts:
                spatial_supply.enrich_kill(fact, raw_kills[(fact["event_tick"], fact["payload"]["attacker"], fact["payload"]["victim"])], demo_round_no)
        c4_result, c4_dropped = _c4_and_result_facts(
            round_meta, demo_round_no, demo_sha256, align, video_range,
        )
        dropped.extend(kill_dropped)
        dropped.extend(c4_dropped)
        states = _state_facts(kill_facts, demo, demo_round_no, demo_sha256, video_range, initial_tick)
        bomb_states = _bomb_state_facts(round_meta, demo_round_no, demo_sha256, align, video_range)
        # MVP-S1：携包状态（bomb_events.json 消费）。旧件无该文件 → 空列表，零影响。
        carrier_states = bomb_carrier_states(
            demo=demo, demo_round_no=demo_round_no, demo_sha256=demo_sha256,
            align=align, video_range=video_range,
        )
        # 密度修缮 R1：道具投掷/生效事实与既有事实共用同一时间基准与裁剪口径
        utility_facts, utility_dropped = _utility_facts(demo, demo_round_no, align, video_range)
        dropped.extend(utility_dropped)
        if spatial_supply is not None:
            utility_facts.extend(spatial_supply.augment_utilities(utility_facts, demo_round_no, align, video_range))
            for fact in c4_result:
                if fact["kind"] == "bomb_plant":
                    spatial_supply.enrich_plant(fact, round_meta)
        # 密度修缮 R2：位置段事实（全体选手快照派生，缺快照=不含位置事实）
        position_relations = (
            _position_segment_facts(position_snapshots, demo_round_no, demo_sha256, video_range)
            if position_snapshots else []
        )
        if process_inputs is not None:
            process_relations, process_diagnostics = build_process_facts(
                inputs=process_inputs, demo_sha=demo_sha256, demo_round_no=demo_round_no, align=align,
                spatial_supply=spatial_supply,
            )
            # MVP4：process/action_context 利用率极低且空心无去向，不再发布。
            process_diagnostics["action_context_count"] = 0
        relations = _kill_sequence_relations(kill_facts, demo_sha256, demo_round_no, kill_chain_gap_sec)
        relations.extend(_trade_kill_relations(
            kill_facts, demo_sha256, demo_round_no, kill_chain_gap_sec, demo.tick_rate,
        ))
        if spatial_focus_params is not None and spatial_focus_states:
            base_facts = kill_facts + c4_result
            focus_relations = _spatial_focus_facts(
                spatial_focus_states, demo_round_no, demo_sha256,
                [(float(f["established_at_sec"]), str(f["fact_id"])) for f in base_facts if f["kind"] in KEY_FACT_KINDS],
            )
        if tactic_book is not None:
            # M3：真实采样快照独立于旧位置段；事件是当前 video_range 预算前完整原生列表。
            # 命中关系沿 rule_relation 进入同一事实流，不向出口附带全员快照。
            tactic_relations, tactic_diagnostics = evaluate_tactic_segments(
                book=tactic_book,
                states=states,
                bomb_states=bomb_states,
                video_range=video_range,
                demo_round_no=demo_round_no,
                demo_sha=demo_sha256,
                align=align,
                position_snapshots=_tactic_position_snapshots(process_inputs, align),
                event_facts=kill_facts + c4_result + utility_facts,
            )
        spatial_groups = spatial_supply.rotations(demo_round_no, process_relations, align, video_range) if spatial_supply is not None else []
        # MVP4 瘦身：保留所有被依赖的 process/state；剔除原地踏步的无点位变化 process/move，
        # 以及已被 kill payload 内联覆盖的普通存活人数 state（仅保留非 5v5 起点与 1vN 残局节点）。
        all_candidates = (
            kill_facts + c4_result + states + bomb_states + carrier_states
            + relations + focus_relations + tactic_relations + utility_facts
            + position_relations + process_relations + spatial_groups
        )
        by_fid = {str(item.get("fact_id") or ""): item for item in all_candidates if item.get("fact_id")}
        depended_ids: set[str] = set()
        frontier: list[str] = []
        for item in all_candidates:
            for dep in item.get("depends_on") or ():
                dep_id = str(dep)
                if dep_id and dep_id not in depended_ids:
                    depended_ids.add(dep_id)
                    frontier.append(dep_id)
            ev = item.get("evidence_ref")
            if isinstance(ev, dict):
                for mid in ev.get("member_fact_ids") or ():
                    m_id = str(mid)
                    if m_id and m_id not in depended_ids:
                        depended_ids.add(m_id)
                        frontier.append(m_id)
        while frontier:
            cur = by_fid.get(frontier.pop())
            if not cur:
                continue
            for dep in cur.get("depends_on") or ():
                dep_id = str(dep)
                if dep_id and dep_id not in depended_ids:
                    depended_ids.add(dep_id)
                    frontier.append(dep_id)
        pruned_process: list[dict] = []
        for item in process_relations:
            pl = item.get("payload") or {}
            if str(pl.get("rule_id") or "") == "process/move" and str(item.get("fact_id") or "") not in depended_ids:
                src_loc = str(pl.get("from_callout") or "").strip()
                dst_loc = str(pl.get("callout") or "").strip()
                src_area = str(pl.get("from_callout_area") or "").strip()
                dst_area = str(pl.get("area") or "").strip()
                area_changed = bool(src_area and dst_area and src_area != dst_area)
                if not area_changed and (not dst_loc or (src_loc and src_loc == dst_loc)):
                    continue
            pruned_process.append(item)
        process_relations = pruned_process
        pruned_states: list[dict] = []
        for item in states:
            fid = str(item.get("fact_id") or "")
            pl = item.get("payload") or {}
            ct = pl.get("ct_alive")
            t = pl.get("t_alive")
            phase = str(pl.get("phase") or "")
            is_clutch = isinstance(ct, int) and isinstance(t, int) and min(ct, t) == 1 and max(ct, t) >= 1
            is_nonstandard_init = phase == "initial" and (ct != 5 or t != 5)
            if fid in depended_ids or is_clutch or is_nonstandard_init:
                pruned_states.append(item)
        states = pruned_states
        facts = sorted(kill_facts + c4_result + states + bomb_states + carrier_states + relations + focus_relations + tactic_relations + utility_facts + position_relations + process_relations + spatial_groups,
                       key=lambda f: (f["established_at_sec"], f["event_tick"], f["fact_id"]))
    elif tactic_book is not None:
        tactic_diagnostics = {"status": "blocked", "reason": f"alignment_{alignment['status']}"}
    return {
        "contract": CONTRACT,
        "round_id": f"r{round_no:03d}",
        "round_no": round_no,
        "source": {
            "demo_round_no": demo_round_no,
            "rule_basis": build_rule_basis(
                kill_chain_gap_sec, spatial_focus_params, tactic_basis, position_segment_params,
                demo_tick_rate=demo.tick_rate,
                process_basis=process_inputs.basis if process_inputs is not None else None,
                spatial_layer_basis=spatial_supply.basis if spatial_supply is not None else None,
            ),
        },
        "video_range": video_range,
        "alignment": alignment,
        "facts": facts,
        "dropped_events": dropped,
        "key_fact_count": sum(1 for f in facts if f["kind"] in KEY_FACT_KINDS),
        # M6 诊断：未启用/无命中/不可判定/命中段的核对材料；不进 B 请求投影。
        "tactic_diagnostics": tactic_diagnostics,
        "process_diagnostics": process_diagnostics,
    }
