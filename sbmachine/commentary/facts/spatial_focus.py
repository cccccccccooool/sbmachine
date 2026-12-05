"""无可靠 POV 时的解说关注对象选择：不猜镜头是谁。

真实 POV 与规则关注对象严格分离；评分只用当前快照与当前窗内已成立事件，
不用稍后事件反推当前关注。切换采用分数迟滞与 name 字典序稳定决胜。
本模块只做选择与理由记录，不读 DEM、不调模型、不写文件。
"""
from __future__ import annotations

import math


def _recent_action_actors(actions: list[dict], names: set[str]) -> set[str]:
    """当前窗内已成立动作的参与者（仅限本快照存活人物）。

    位置类动作（击杀的 attacker/victim、下拆包 actor）只证明当时参与，
    不证明视线或意图。动作可携带 stable_fact_id：有 ID 时供调用方把
    实际使用的依据传到关系 depends_on。
    """
    actors: set[str] = set()
    for action in actions or []:
        for key in ("attacker", "victim", "actor", "player"):
            name = str(action.get(key) or "")
            if name in names:
                actors.add(name)
    return actors


def score_candidates(
    contacts: dict[str, dict],
    players: list[dict],
    actions: list[dict],
    *,
    weights: dict,
) -> dict[str, float]:
    """按敌人接触、队友接触与本窗局部动作参与加权评分。

    权重来自 spatial.focus_score_weights，不在此硬编码。
    没有接触集合的候选（依据不足）不进入评分——不伪装成零接触候选。
    """
    weights = weights or {}
    w_enemy = float(weights.get("enemy_contacts", 1.0))
    w_teammate = float(weights.get("teammate_contacts", 0.5))
    w_action = float(weights.get("recent_local_action", 2.0))
    names = {str(p.get("name") or "") for p in players}
    actors = _recent_action_actors(actions, names)
    scores: dict[str, float] = {}
    for name, entry in contacts.items():
        score = entry["enemy_count"] * w_enemy + entry["teammate_count"] * w_teammate
        if name in actors:
            score += w_action
        scores[name] = score
    return scores


def _stable_top(scores: dict[str, float]) -> tuple[str | None, float]:
    """最高分者；并列取 name 字典序（可复核的稳定决胜，不掷骰子）。"""
    best_name, best_score = None, -math.inf
    for name in sorted(scores):
        if scores[name] > best_score:
            best_name, best_score = name, scores[name]
    return best_name, best_score


def select_focus_player(
    contacts: dict[str, dict],
    players: list[dict],
    actions: list[dict],
    *,
    pov_player: str | None,
    focus_weights: dict,
    switch_requires_score_lead: float,
    previous: dict | None = None,
) -> dict | None:
    """选择本快照的解说关注对象。

    返回 None=本快照没有可说明依据的关注对象（不虚构关系）。

    previous：上一快照的选择 {"player": str}（按值传入，由调用方依据
    死亡/位置依据失效自行置空——本函数只看分数迟滞）。

    迟滞比较使用上一对象在当前输入下的评分（连续性只在当前依据
    仍有效时生效）：当前 contacts 中已无该对象（死亡/位置依据失效/无集合）
    时直接放弃迟滞；不得用某一刻的历史高分长期压住当前候选。切换条件
    仍为超过 score_lead 倍数；并列以 name 字典序稳定决胜。
    """
    if not contacts:
        return None
    alive_names = {str(p.get("name") or "") for p in players}
    pov_name = str(pov_player or "")
    if pov_name and pov_name in alive_names and pov_name in contacts:
        entry = contacts[pov_name]
        return {
            "player": pov_name,
            "source": "pov",
            "score": None,
            "enemy_count": entry["enemy_count"],
            "teammate_count": entry["teammate_count"],
        }
    scores = score_candidates(contacts, players, actions, weights=focus_weights)
    if not scores:
        return None
    best_name, best_score = _stable_top(scores)
    lead = float(switch_requires_score_lead or 0.0)
    prev = previous if isinstance(previous, dict) else None
    prev_name = str(prev.get("player") or "") if prev else ""
    if (
        prev_name
        and prev_name in scores
        and prev_name != best_name
        and scores[best_name] <= scores[prev_name] * lead
        and scores[prev_name] > 0
    ):
        best_name, best_score = prev_name, scores[prev_name]
    entry = contacts[best_name]
    return {
        "player": best_name,
        "source": "focus_rule_selected",
        "score": round(best_score, 3),
        "enemy_count": entry["enemy_count"],
        "teammate_count": entry["teammate_count"],
    }
