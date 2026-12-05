"""把已成立的同人 DEM 动作压成短承接；视觉经验只定义候选，不作证据。"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from sbmachine.commentary.facts.rule_compare import _normalize_weapon

EXPERIENCE_ASSET = "database/tactics/p1_process_experience.json"
CONTEXT_RULE_ID = "process/action_context"


def build_process_experience() -> dict:
    # 正式规则资产随来源指纹进入规则身份；不把逐卡视觉稿带入模型请求。
    content = (Path(__file__).resolve().parents[3] / EXPERIENCE_ASSET).read_bytes()
    asset = json.loads(content)
    return {
        "asset": EXPERIENCE_ASSET,
        "sha256": hashlib.sha256(content).hexdigest(),
        "version": asset["schema_version"],
        "authority": asset["authority"],
        "rule": asset["rule"],
        "selection_policy": asset["selection_policy"],
    }


def context_member_ids(fact: dict) -> set[str]:
    if (fact.get("payload") or {}).get("rule_id") != CONTEXT_RULE_ID:
        return set()
    return set((fact.get("evidence_ref") or {}).get("member_fact_ids") or [])


def build_action_contexts(facts: list[dict], basis: dict) -> list[dict]:
    """每个底层动作最多参与一组两步承接；不消费未来 extent 或击杀结果。"""
    experience = basis.get("experience")
    if not experience:
        return []
    rule = experience["rule"]
    rate = basis["params"]["demo_tick_rate"]
    window_ticks = basis["params"][rule["continuity_param"]] * rate
    actors: dict[tuple[str, str], list[dict]] = {}
    for fact in facts:
        evidence = fact.get("evidence_ref") or {}
        if not isinstance(evidence, dict) or evidence.get("kind") != "dem_process":
            continue
        actor = (fact.get("payload") or {}).get("actor")
        actor_key = evidence.get("actor_key")
        if actor and actor_key:
            actors.setdefault((actor_key, actor), []).append(fact)

    contexts: list[dict] = []
    for (actor_key, actor), actions in sorted(actors.items()):
        actions.sort(key=lambda fact: (fact["event_tick"], fact["fact_id"]))
        used: set[str] = set()
        # 经验资产的顺序优先保留开火/受击承接，再考虑架守与重整；不是固定回合阶段。
        for pattern in rule["patterns"]:
            for current in actions:
                if current["fact_id"] in used or current["payload"]["rule_id"] != pattern["current"]:
                    continue
                start_tick = current["evidence_ref"]["support_start_tick"]
                previous = next((fact for fact in reversed(actions)
                                 if fact["fact_id"] not in used
                                 and fact["payload"]["rule_id"] == pattern["previous"]
                                 and fact["event_tick"] < current["event_tick"]
                                 and 0 <= start_tick - fact["event_tick"] <= window_ticks), None)
                if previous is None:
                    continue
                members = [previous, current]
                if pattern.get("firearm_damage") and any(
                    fact["payload"]["rule_id"] == "process/damage"
                    and _normalize_weapon(fact["payload"].get("weapon")) not in basis["firearms"]
                    for fact in members
                ):
                    continue
                member_ids = [fact["fact_id"] for fact in members]
                identity = [basis["params_sha256"], pattern["id"], member_ids]
                digest = hashlib.sha256(json.dumps(identity, ensure_ascii=False).encode("utf-8")).hexdigest()[:24]
                payload = {
                    "rule_id": CONTEXT_RULE_ID, "actor": actor, "label": rule["label"],
                    "hint": pattern["hint"], "action_start_sec": previous["payload"]["action_start_sec"],
                }
                # 只沿用当前动作真实参与者；不把开火目标未知写成选手主观不知道。
                for key in ("side", "attacker", "related_players"):
                    if key in current["payload"]:
                        payload[key] = current["payload"][key]
                contexts.append({
                    "fact_id": f"rr_{digest}", "kind": "rule_relation",
                    "event_tick": current["event_tick"],
                    "established_at_sec": current["established_at_sec"], "observed_at_sec": None,
                    # 承接是两步均已完成的历史事实，不把先前姿态延长到下一镜头。
                    "valid_until_sec": None, "payload": payload, "depends_on": [],
                    "evidence_ref": {
                        "kind": "dem_process_context", "actor_key": actor_key,
                        "demo_round_no": current["evidence_ref"]["demo_round_no"],
                        "rule_version": basis["version"], "params_sha256": basis["params_sha256"],
                        "experience_sha256": experience["sha256"], "pattern_id": pattern["id"],
                        "member_fact_ids": member_ids,
                        "member_rule_ids": [fact["payload"]["rule_id"] for fact in members],
                        "support_start_tick": previous["evidence_ref"]["support_start_tick"],
                        "support_end_tick": current["event_tick"],
                    },
                })
                used.update(member_ids)
    return sorted(contexts, key=lambda fact: (fact["event_tick"], fact["fact_id"]))
