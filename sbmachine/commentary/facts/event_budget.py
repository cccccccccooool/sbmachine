"""P3A 单回合出口预算：事实先完整计算，选材不改变事实或状态时间。
密度第 3 步（静段补发填谷）：现有选材完成后追加一遍——从计费事实到达间隔识别
静段（含局首、局尾空档），从全账补入静段内成立、前提已在原发布集中满足的事实，

每段最多 k 条；原发布事实逐字节保全，补发事实在 token 桶之外，桶继续管突发。
新策略把补发沿静段铺开：段内按首槽偏移与槽距设槽，各槽只取本槽窗口内的事实；
缺省仍走现行路径，不挪动原发布事实。
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from itertools import groupby
import json
import math
from typing import Any, Callable

from sbmachine.commentary.facts.process_context import CONTEXT_RULE_ID, context_member_ids
from sbmachine.commentary.facts.round_facts import KEY_FACT_KINDS
from sbmachine.commentary.facts.spatial_facts import is_spatial_group, spatial_group_relation, spatial_member_ids
from sbmachine.common import CS2_ROUND_DURATION_SEC
from sbmachine.commentary.style.view_context import build_view_context


# 静段补发的标记原因：补入事实的选材原因与诊断口径统一用这一个词。
QUIET_STRETCH_FILL_REASON = "quiet_stretch_fill"

_COSTS = {"kill": 1.0, "rule_relation": 1.0, "utility_throw": 2.0, "utility_effect": 2.0}
_ORDER = {"kill": 0, "rule_relation": 1, "utility_throw": 2, "utility_effect": 2}
_EVIDENCE_COST = 0.2
_EPS = 1e-9

# 补发参数：现行路径沿用 k；铺开策略由配置显式启用，槽位的两个时长值均有缺省。
# 实际生效值只从配置读，缺省仅保证旧配置行为不变。
_DEFAULT_MIN_STRETCH_SEC = 8.0
_DEFAULT_MAX_FACTS_PER_STRETCH = 12
_DEFAULT_SPREAD_ENABLED = False
_DEFAULT_FIRST_SLOT_OFFSET_SEC = 3.0
_DEFAULT_SLOT_INTERVAL_SEC = 6.0
_DEFAULT_SNAPSHOT_ENABLED = False
_DEFAULT_SNAPSHOT_EVAL_STRIDE = 1
# None=spread 段内不设上限。
_DEFAULT_SPREAD_MAX_FACTS_PER_STRETCH: int | None = None
@dataclass(frozen=True)
class QuietStretchFill:
    """静段补发参数：块缺失=关闭，k=0 也关闭；值只来自配置，不固定在算法里。"""

    min_stretch_sec: float = _DEFAULT_MIN_STRETCH_SEC
    max_facts_per_stretch: int = _DEFAULT_MAX_FACTS_PER_STRETCH
    spread_enabled: bool = _DEFAULT_SPREAD_ENABLED
    first_slot_offset_sec: float = _DEFAULT_FIRST_SLOT_OFFSET_SEC
    slot_interval_sec: float = _DEFAULT_SLOT_INTERVAL_SEC
    snapshot_enabled: bool = _DEFAULT_SNAPSHOT_ENABLED
    snapshot_eval_stride: int = _DEFAULT_SNAPSHOT_EVAL_STRIDE
    spread_max_facts_per_stretch: int | None = _DEFAULT_SPREAD_MAX_FACTS_PER_STRETCH
    def __post_init__(self) -> None:
        value = self.min_stretch_sec
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError("p3a_quiet_stretch_fill.min_stretch_sec must be finite and positive")
        count = self.max_facts_per_stretch
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError("p3a_quiet_stretch_fill.max_facts_per_stretch must be a non-negative integer")
        if not isinstance(self.spread_enabled, bool):
            raise ValueError("p3a_quiet_stretch_fill.spread_enabled must be a boolean")
        for name in ("first_slot_offset_sec", "slot_interval_sec"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"p3a_quiet_stretch_fill.{name} must be finite and positive")
        if not isinstance(self.snapshot_enabled, bool):
            raise ValueError("p3a_quiet_stretch_fill.snapshot_enabled must be a boolean")
        stride = self.snapshot_eval_stride
        if isinstance(stride, bool) or not isinstance(stride, int) or stride < 1:
            raise ValueError("p3a_quiet_stretch_fill.snapshot_eval_stride must be a positive integer")
        spread_cap = self.spread_max_facts_per_stretch
        if spread_cap is not None:
            if isinstance(spread_cap, bool) or not isinstance(spread_cap, int) or spread_cap < 0:
                raise ValueError("p3a_quiet_stretch_fill.spread_max_facts_per_stretch must be a non-negative integer or null")
    @classmethod
    def from_config(cls, config: dict) -> QuietStretchFill | None:
        semantic = config.get("semantic") or {}
        if "p3a_quiet_stretch_fill" not in semantic:
            return None  # 无此块=第 3 步关闭，原出口逐字节不变。
        block = semantic["p3a_quiet_stretch_fill"]
        if not isinstance(block, dict):
            raise ValueError("p3a_quiet_stretch_fill must be a mapping")
        unknown = sorted(set(block) - set(cls._KEYS))
        if unknown:
            raise ValueError(
                "p3a_quiet_stretch_fill accepts " + ", ".join(cls._KEYS) + f" only, "
                f"got {unknown}"
            )
        return cls(**block)

    # 允许的配置键；缺省值即首跑参数，生效值写进选材诊断。
    _KEYS = ("min_stretch_sec", "max_facts_per_stretch", "spread_enabled",
             "first_slot_offset_sec", "slot_interval_sec",
             "snapshot_enabled", "snapshot_eval_stride",
             "spread_max_facts_per_stretch")


@dataclass(frozen=True)
class EventBudget:
    capacity: float
    refill_interval_sec: float
    # 静段补发参数随本局的出口预算一起下发；None=第 3 步关闭。
    quiet_stretch_fill: QuietStretchFill | None = None

    def __post_init__(self) -> None:
        for name in ("capacity", "refill_interval_sec"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"p3a_event_budget.{name} must be finite and positive")
        if self.capacity < max(_COSTS.values()):
            raise ValueError("p3a_event_budget.capacity cannot fit one utility event")

    @classmethod
    def from_config(cls, config: dict) -> EventBudget | None:
        semantic = config.get("semantic") or {}
        if "p3a_event_budget" not in semantic:
            return None  # 旧配置无此块，原出口逐字保持。
        block = semantic["p3a_event_budget"]
        if not isinstance(block, dict) or set(block) != {"capacity", "refill_interval_sec"}:
            raise ValueError("p3a_event_budget requires capacity and refill_interval_sec only")
        # 静段补发块与预算块分开登记：缺块或 k=0 都表示第 3 步关闭。
        return cls(**block, quiet_stretch_fill=QuietStretchFill.from_config(config))


@dataclass(frozen=True)
class _Candidate:
    fact: dict
    at: float
    cost: float
    source: str
    priority: tuple[int, int, int]

    @property
    def id(self) -> str:
        return self.fact["fact_id"]


def budgeted_fact(fact: dict) -> bool:
    return fact.get("kind") in _COSTS or is_spatial_group(fact)


def _budget_kind(fact: dict) -> str:
    return "rule_relation" if is_spatial_group(fact) else fact["kind"]


def _move_preference(fact: dict) -> int:
    payload = fact.get("payload") or {}
    return -1 if payload.get("rule_id") == "process/move" and payload.get("from_callout") and payload.get("from_callout") != payload.get("callout") else 0


def _fill_move_preference(fact: dict) -> int:
    # 静段补发的 R4 分层键：move 与“其他原本合格候选”分开；同层顺序仍由原排序键决定。
    return int((fact.get("payload") or {}).get("rule_id") == "process/move")

def _internal_reason(fact: dict, include_positions: bool) -> str | None:
    rule = (fact.get("payload") or {}).get("rule_id")
    if fact.get("kind") != "rule_relation":
        return None
    if rule == "spatial_focus":
        return "internal_view_context"
    if rule == "position_segment" and not include_positions:
        return "position_segments_disabled"
    return None


def _event_cost(fact: dict, by_id: dict[str, dict]) -> float:
    """已付费事件的效果、连杀或补枪证据只收增量；依赖仍须已选中。"""
    dependencies = [by_id.get(fid, {}) for fid in fact.get("depends_on") or []]
    kind = fact["kind"]
    support_kind = "utility_throw" if kind == "utility_effect" else "kill"
    derived = kind == "utility_effect" or (
        kind == "rule_relation"
        and (fact.get("payload") or {}).get("rule_id") in {"kill_sequence", "trade_kill"}
    )
    if derived and dependencies and all(dep.get("kind") == support_kind for dep in dependencies):
        return _EVIDENCE_COST
    # action_context 只为同刻的新动作收费；不累加早成员费用，也不另收摘要费。
    return _COSTS[_budget_kind(fact)]


def _view_source(fact: dict, segments: list[dict]) -> str:
    # 只认结构化参与者，不从解说或规则描述猜选手。
    payload = fact.get("payload") or {}
    players = {payload.get(key) for key in (
        "attacker", "victim", "thrower", "actor", "player", "focus_player",
    ) if isinstance(payload.get(key), str) and payload[key]}
    related_players = payload.get("related_players")
    if isinstance(related_players, list):
        players.update(player for player in related_players if isinstance(player, str) and player)
    at = float(fact["established_at_sec"])
    expires = fact.get("valid_until_sec")
    rule_id = str(payload.get("rule_id") or "")
    if (fact.get("kind") == "rule_relation" and rule_id.startswith(("process/", "tactic/"))
            and isinstance(expires, (int, float)) and not isinstance(expires, bool)
            and math.isfinite(expires) and expires > at):
        # 持续状态可在成立后才切入 POV；只判关联，不移动成立点或扣费时间。
        source = "unknown"
        for segment in segments:
            if max(at, segment["start_sec"]) >= min(expires, segment["end_sec"]):
                continue
            if segment["player"] not in players:
                continue
            if segment["source"] == "pov":
                return "pov"
            if segment["source"] == "focus_rule_selected":
                source = "focus_rule_selected"
        return source
    # null 期限的历史动作与旧事实仍按成立点判断，不覆盖后续所有镜头。
    for segment in segments:
        if segment["start_sec"] <= at < segment["end_sec"]:
            return segment["source"] if segment["player"] in players else "unknown"
    return "unknown"


def _ordered(candidates: list[_Candidate]) -> list[_Candidate]:
    """同刻先满足真实依赖，再比较 POV/类别；不挪动事件成立时间。"""
    result: list[_Candidate] = []
    for _at, group in groupby(sorted(candidates, key=lambda c: c.at), key=lambda c: c.at):
        pending = {c.id: c for c in group}
        while pending:
            ready = [c for c in pending.values() if not (set(c.fact.get("depends_on") or []) & pending.keys())]
            if not ready:
                raise ValueError("event budget facts contain cyclic dependencies")
            chosen = min(ready, key=lambda c: (c.priority, c.id))
            result.append(chosen)
            del pending[chosen.id]
    return result


def _next_reservation(
    current: _Candidate,
    future: list[_Candidate],
    active: _Candidate | None,
    balance: float,
    kept: set[str],
    required: dict[str, set[str]],
    budget: EventBudget,
) -> _Candidate | None:
    # 已保护的原生 POV 不能被场外高光抢走，包括当前事件。
    if active is not None and active.source == "pov":
        return active
    choices = []
    for event in future:
        delta = event.at - current.at
        if delta > budget.refill_interval_sec:
            break  # 只前看一个补充周期，不提前锁整回合。
        if event.source not in {"pov", "focus_rule_selected"}:
            continue  # 没有附近的关注候选，不为普通事件预留。
        if event.priority >= current.priority or not required[event.id] <= kept:
            continue
        replenished = delta / budget.refill_interval_sec
        if min(budget.capacity, balance + replenished) + _EPS < event.cost:
            continue  # 没有足够预算兑现，不许空头预约。
        if event.cost - replenished <= _EPS:
            continue  # 自然补充已足够，不锁余额。
        choices.append(event)
    native = [event for event in choices if event.source == "pov"]
    if native:
        return min(native, key=lambda c: (c.at, c.priority, c.id))
    # 补选只是同类参考，仍可让位给击杀等更高类别；没有复杂价值评分。
    return min(choices, key=lambda c: (c.priority, c.at, c.id), default=None)


def _insertion_conflict(
    addition: _Candidate,
    ordered: list[_Candidate],
    kept: set[str],
    required: dict[str, set[str]],
    by_id: dict[str, dict],
    start: float,
    budget: EventBudget,
) -> tuple[str, str, list[str]] | None:
    """从初始余额重放完整时间轴；返回首个缺前提或付不起的保留事实。"""
    # 背景依赖不递归收费，但新增材料也不能借用尚未成立的背景。
    future_dependencies = sorted(
        fid for fid in (addition.fact.get("depends_on") or [])
        if fid in by_id and float(by_id[fid]["established_at_sec"]) > addition.at
    )
    if future_dependencies:
        return addition.id, "dependency_not_established", future_dependencies

    paid: set[str] = set()
    balance, previous_at = 1.0, start
    for event in ordered:
        balance = min(budget.capacity, balance + (event.at - previous_at) / budget.refill_interval_sec)
        previous_at = event.at
        if event.id not in kept and event.id != addition.id:
            continue
        missing = sorted(required[event.id] - paid)
        if missing:
            return event.id, "dependency_not_selected", missing
        if balance + _EPS < event.cost:
            return event.id, "insufficient_tokens", []
        balance = max(0.0, balance - event.cost)
        paid.add(event.id)
    return None


def _native_utility_swap(
    addition: _Candidate,
    ordered: list[_Candidate],
    kept: set[str],
    required: dict[str, set[str]],
    by_id: dict[str, dict],
    start: float,
    budget: EventBudget,
    policy: dict,
) -> str | None:
    """只让原生 POV 的紧凑接触动作比较附近的低信息投掷；其余已选项全部保护。"""
    native_rules = set(policy.get("compact_native_rules") or [])
    rule_id = (addition.fact.get("payload") or {}).get("rule_id")
    member_rules = (addition.fact.get("evidence_ref") or {}).get("member_rule_ids", []) if rule_id == CONTEXT_RULE_ID else []
    if addition.source != "pov" or not (rule_id in native_rules or native_rules.intersection(member_rules)):
        return None
    # 不称闪光无效：这里只比较证据的信息量，保留被任何已选事实引用的投掷。
    depended_on = {fid for selected in kept for fid in (by_id[selected].get("depends_on") or [])}
    replaceable = [event for event in ordered
                   if event.id in kept and event.fact["kind"] == "utility_throw"
                   and (event.fact.get("payload") or {}).get("utility_kind") in policy.get("replaceable_throw_kinds", [])
                   and event.id not in depended_on
                   and abs(event.at - addition.at) <= budget.refill_interval_sec]
    for event in sorted(replaceable, key=lambda item: (abs(item.at - addition.at), item.at, item.id)):
        if _insertion_conflict(addition, ordered, kept - {event.id}, required, by_id, start, budget) is None:
            return event.id
    return None


def _insert_supplements(
    ordered: list[_Candidate],
    supplement_ids: set[str],
    kept: set[str],
    required: dict[str, set[str]],
    by_id: dict[str, dict],
    decisions: list[dict[str, Any]],
    start: float,
    budget: EventBudget,
    policy: dict,
    new_ids: set[str] | None = None,
) -> float:
    """同桶重放；承接只替代同刻新动作，早动作独立选材与计费。"""
    decision_by_id = {item["fact_id"]: item for item in decisions if item["fact_id"] in required}
    for decision in decision_by_id.values():
        decision["baseline_selected"] = decision["selected"]
        decision["baseline_reason"] = decision["reason"]
        decision["reason"] = "baseline_preserved" if decision["selected"] else "not_selected_in_baseline"

    source_order = {"pov": 0, "focus_rule_selected": 1, "unknown": 2}
    supplements = [event for event in ordered if event.id in supplement_ids]
    # 同来源先兑现真实成立时机，仅同刻优先短承接；不能为晚摘要预先压掉早动作。
    # 两阶段：原补充材料先按改动前原顺序选完，新增事实再用余额进入；已有选择全程受保护。
    supplements.sort(key=lambda event: (
        0 if not new_ids or event.id not in new_ids else 1,
        source_order[event.source],
        event.at, event.fact["event_tick"],
        (event.fact.get("payload") or {}).get("rule_id") != CONTEXT_RULE_ID,
        (event.fact.get("payload") or {}).get("rule_id") == "process/move",
    ))
    represented_by: dict[str, str] = {}
    selected_signature: dict[str, tuple] = {}
    for event in supplements:
        spatial = is_spatial_group(event.fact)
        members = (spatial_member_ids(event.fact) if spatial else context_member_ids(event.fact)) & by_id.keys()
        current_members = (members if spatial else {fid for fid in members
                           if by_id[fid]["event_tick"] == event.fact["event_tick"]
                           and float(by_id[fid]["established_at_sec"]) == event.at})
        earlier_selected_members = (members - current_members) & kept
        blocking_fact_id, missing, displaced_id = None, [], None
        if event.id in represented_by:
            selected, reason = False, "represented_by_action_context"
            blocking_fact_id = represented_by[event.id]
        elif current_members & kept and not (spatial and spatial_group_relation(event.fact)):
            # 仅同刻新动作已选才跳过重复摘要；带群体关系的空间摘要可与部分成员共存。
            selected, reason = False, "current_action_already_selected"
            blocking_fact_id = min(current_members & kept)
        elif spatial and spatial_group_relation(event.fact):
            relation = spatial_group_relation(event.fact)
            signature = ((event.fact.get("payload") or {}).get("context_phase", ""),
                         json.dumps(relation, sort_keys=True, ensure_ascii=False), tuple(sorted(current_members)))
            equivalent = any((fid in kept and signature == selected_signature.get(fid)) for fid in current_members)
            if equivalent:
                selected, reason = False, "equivalent_group_summary_already_selected"
                blocking_fact_id = min(current_members & kept)
            else:
                conflict = _insertion_conflict(event, ordered, kept, required, by_id, start, budget)
                if conflict is not None:
                    displaced_id = _native_utility_swap(event, ordered, kept, required, by_id, start, budget, policy)
                    if displaced_id is not None:
                        kept.remove(displaced_id)
                        decision_by_id[displaced_id].update({"selected": False, "reason": "replaced_by_native_pov_action", "replaced_by_fact_id": event.id})
                        conflict = None
                selected = conflict is None
                if selected:
                    kept.add(event.id)
                    selected_signature[event.id] = signature
                    reason = "native_pov_over_low_information_throw" if displaced_id else "group_summary_coexists_with_members"
                else:
                    blocking_fact_id, reason, missing = conflict
                    if blocking_fact_id != event.id:
                        reason = "would_displace_selected_event"
        else:
            conflict = _insertion_conflict(event, ordered, kept, required, by_id, start, budget)
            if conflict is not None:
                displaced_id = _native_utility_swap(event, ordered, kept, required, by_id, start, budget, policy)
                if displaced_id is not None:
                    kept.remove(displaced_id)
                    decision_by_id[displaced_id].update({
                        "selected": False, "reason": "replaced_by_native_pov_action",
                        "replaced_by_fact_id": event.id,
                    })
                    conflict = None
            selected = conflict is None
            if selected:
                kept.add(event.id)
                represented_by.update({fid: event.id for fid in current_members})
                reason = "native_pov_over_low_information_throw" if displaced_id else "within_budget"
            else:
                blocking_fact_id, reason, missing = conflict
                if blocking_fact_id != event.id:
                    reason = "would_displace_selected_event"
        decision_by_id[event.id] = {
            "fact_id": event.id, "kind": event.fact["kind"], "at_sec": event.at,
            "source": event.source, "cost": event.cost, "selected": selected, "reason": reason,
            "baseline_selected": False, "baseline_reason": "excluded_supplement",
            "blocking_fact_id": blocking_fact_id, "missing_dependencies": missing,
            "represented_member_ids": sorted(current_members) if selected else [],
            "earlier_selected_member_ids": sorted(earlier_selected_members),
            "displaced_fact_id": displaced_id,
        }

    # 只按实际保留材料重放：早动作在原时刻付费，承接在当前时刻替代新原子的费用。
    decisions[:] = [item for item in decisions if item["fact_id"] not in required]
    paid: set[str] = set()
    balance, previous_at, spent = 1.0, start, 0.0
    for event in ordered:
        balance = min(budget.capacity, balance + (event.at - previous_at) / budget.refill_interval_sec)
        previous_at = event.at
        before = balance
        decision = decision_by_id[event.id]
        missing = required[event.id] - paid
        if decision["reason"] == "dependency_not_established":
            missing.update(decision["missing_dependencies"])
        if event.id in kept:
            balance = max(0.0, balance - event.cost)
            spent += event.cost
            paid.add(event.id)
        decision.update({
            "balance_before": before, "balance_after": balance,
            "reserved_for": None, "reserved_tokens": 0.0,
            "missing_dependencies": sorted(missing),
        })
        decisions.append(decision)
    return spent


def _premise_ids(fact: dict) -> set[str]:
    """补发事实的前提：真实依赖 + 承接摘要的成员动作（成员与摘要是同一件事）。"""
    premises = set(fact.get("depends_on") or [])
    premises |= context_member_ids(fact)
    return premises


def published_fact_ids(stream: dict) -> set[str]:
    return {fact["fact_id"] for fact in stream.get("facts") or []}


def quiet_stretches(facts: list[dict], video_range: dict, *, min_stretch_sec: float) -> list[dict]:
    """按已发布计费事实的到达间隔切静段；局首空档与局尾空档都算，左闭右开。

    区间口径与 B/C 的节拍切片同一：每段从上一个到达（或局首）起，到下一个到达
    （或局尾）止；只有长于 min_stretch_sec 的段才是静段。局尾成立的事实归末段，
    所以末段不会被误算成静段。
    """
    start = float(video_range["start_sec"])
    end = float(video_range["end_sec"])
    moments = sorted({
        float(fact["established_at_sec"]) for fact in facts
        if budgeted_fact(fact) and start <= float(fact["established_at_sec"]) <= end
    })
    edges = [start] + [at for at in moments if start < at <= end] + [end]
    stretches: list[dict] = []
    for left, right in zip(edges, edges[1:]):
        if right <= left:
            continue
        seconds = right - left
        if seconds <= float(min_stretch_sec) + _EPS:
            continue
        stretches.append({
            "start_sec": left, "end_sec": right, "seconds": round(seconds, 3),
            "at_round_start": abs(left - start) <= _EPS,
            "at_round_end": abs(right - end) <= _EPS,
        })
    return stretches


def _stretch_candidates(
    ledger: list[dict],
    published: set[str],
    stretch: dict,
    *,
    by_id: dict[str, dict],
    segments: list[dict],
    include_position_segments: bool,
) -> tuple[list[_Candidate], list[dict]]:
    """静段内成立、前提已在原发布集中满足的事实，按现有优先级排序（原生 POV 优先）。

    前提只认原发布集，不认本次补发：一条补发不能拿另一条补发当前提。
    返回候选与逐条落选原因，两者都不改动任何已发布事实。
    """
    accepted: list[_Candidate] = []
    rejected: list[dict] = []
    for fact in ledger:
        if not budgeted_fact(fact):
            continue
        at = float(fact["established_at_sec"])
        if not stretch["start_sec"] <= at < stretch["end_sec"]:
            continue
        if _internal_reason(fact, include_position_segments) is not None:
            continue  # 内部依据（空间关注/位置段）不进模型出口，也不补发。
        if fact["fact_id"] in published:
            continue
        members = context_member_ids(fact) | spatial_member_ids(fact)
        missing = sorted(_premise_ids(fact) - published)
        group_relation = spatial_group_relation(fact) if is_spatial_group(fact) else {}
        if members & published and not group_relation:
            # 承接摘要的成员已在原发布集：再送摘要等于重复讲同一件事，现有选材本就避免。
            rejected.append({"fact_id": fact["fact_id"], "kind": fact["kind"], "at_sec": at,
                             "reason": "member_already_published",
                             "published_members": sorted(members & published)})
            continue
        if missing:
            rejected.append({"fact_id": fact["fact_id"], "kind": fact["kind"], "at_sec": at,
                             "reason": "premise_not_published", "missing_premises": missing})
            continue
        source = _view_source(fact, segments)
        priority = (0 if source == "pov" else 1, _ORDER[_budget_kind(fact)], 0 if source == "focus_rule_selected" else 1)
        accepted.append(_Candidate(fact, at, _event_cost(fact, by_id), source, priority))
    # 静段补发 R4：move 与“其他原本合格候选”先分层；同层沿用原排序键（原生 POV → 类别 → 关注镜头，再按时刻/ID）。
    accepted.sort(key=lambda item: (_fill_move_preference(item.fact), item.priority,
                                    _move_preference(item.fact), item.at, item.id))
    seen_signatures: set[tuple] = set()
    filtered: list[_Candidate] = []
    for item in accepted:
        signature = None
        if is_spatial_group(item.fact):
            relation = spatial_group_relation(item.fact)
            signature = ((item.fact.get("payload") or {}).get("context_phase", ""),
                         json.dumps(relation, sort_keys=True, ensure_ascii=False))
        if signature is not None and signature in seen_signatures:
            rejected.append({"fact_id": item.id, "kind": item.fact["kind"], "at_sec": item.at,
                             "reason": "equivalent_group_summary_already_selected"})
            continue
        if signature is not None:
            seen_signatures.add(signature)
        filtered.append(item)
    rejected.sort(key=lambda item: (item["at_sec"], item["fact_id"]))
    return filtered, rejected


def _slot_windows(stretch: dict, settings: QuietStretchFill) -> list[dict]:
    """按首槽偏移与槽距切段内窗口；末槽须在段尾以前，窗口裁到 [start, end)。"""
    start = stretch["start_sec"]
    end = stretch["end_sec"]
    half = settings.slot_interval_sec / 2
    center = start + settings.first_slot_offset_sec
    windows: list[dict] = []
    while center < end - _EPS:
        index = len(windows) + 1
        left = max(start, center - half)
        right = min(end, center + half)
        if right > left + _EPS:
            windows.append({"slot_index": index, "center_sec": round(center, 3),
                            "start_sec": round(left, 3), "end_sec": round(right, 3)})
        else:
            windows.append({"slot_index": index, "center_sec": round(center, 3),
                            "start_sec": round(left, 3), "end_sec": round(right, 3),
                            "empty_reason": "outside_stretch"})
        center += settings.slot_interval_sec
    return windows


def _spread_stretch_fill(
    ledger: list[dict],
    published: set[str],
    stretch: dict,
    *,
    by_id: dict[str, dict],
    segments: list[dict],
    include_position_segments: bool,
    settings: QuietStretchFill,
) -> tuple[list[dict], list[dict], list[dict]]:
    """逐槽取一条候选；每条事实只归属一个槽，缺候选的槽留空。"""
    windows = _slot_windows(stretch, settings)
    chosen_by_slot: list[dict | None] = [None] * len(windows)
    candidates_by_slot: list[list[_Candidate]] = [[] for _ in windows]
    rejected_by_slot: list[list[dict]] = [[] for _ in windows]
    for fact in ledger:
        if not budgeted_fact(fact):
            continue
        at = float(fact["established_at_sec"])
        slot = next((row for row in windows
                     if row["start_sec"] <= at < row["end_sec"]), None)
        if slot is None:
            continue
        reason = None
        if _internal_reason(fact, include_position_segments) is not None:
            continue  # 内部依据（空间关注/位置段）不进模型出口，也不补发。
        if fact["fact_id"] in published:
            continue
        members = context_member_ids(fact) | spatial_member_ids(fact)
        missing = sorted(_premise_ids(fact) - published)
        group_relation = spatial_group_relation(fact) if is_spatial_group(fact) else {}
        if members & published and not group_relation:
            reason = "member_already_published"
        elif missing:
            reason = "premise_not_published"
        source = _view_source(fact, segments)
        candidate = _Candidate(fact, at, _event_cost(fact, by_id), source,
                               (0 if source == "pov" else 1, _ORDER[_budget_kind(fact)],
                                0 if source == "focus_rule_selected" else 1))
        index = slot["slot_index"] - 1
        if reason is not None:
            rejected_by_slot[index].append({
                "fact_id": fact["fact_id"], "kind": fact["kind"], "at_sec": at,
                "reason": reason,
                **({"published_members": sorted(members & published)}
                   if reason == "member_already_published" else {"missing_premises": missing}),
            })
            continue
        candidates_by_slot[index].append(candidate)

    slot_rows: list[dict] = []
    selected_signatures: dict[tuple, str] = {}
    for index, (window, candidates, rejected) in enumerate(
            zip(windows, candidates_by_slot, rejected_by_slot)):
        # 静段补发 R4：move 与“其他原本合格候选”先分层，再沿用各层原排序键（原生 POV → 类别 → 关注镜头，再按时刻/ID）；
        # move 仅在其他原本合格候选都落选时才填槽，不让 move 先占槽再以 over_one_per_slot 排掉其他候选。
        candidates.sort(key=lambda item: (_fill_move_preference(item.fact), item.priority,
                                          _move_preference(item.fact),
                                          abs(item.at - window["center_sec"]),
                                          item.at, item.id))
        chosen = None
        while candidates:
            candidate = candidates.pop(0)
            signature = None
            if is_spatial_group(candidate.fact):
                relation = spatial_group_relation(candidate.fact)
                signature = ((candidate.fact.get("payload") or {}).get("context_phase", ""),
                             json.dumps(relation, sort_keys=True, ensure_ascii=False))
            if signature is not None and signature in selected_signatures:
                rejected.append({"fact_id": candidate.id, "kind": candidate.fact["kind"],
                                 "at_sec": candidate.at, "source": candidate.source,
                                 "reason": "equivalent_group_summary_already_selected"})
                continue
            chosen = candidate
            if signature is not None:
                selected_signatures[signature] = candidate.id
            break
        chosen_by_slot[index] = chosen
        row = {
            "slot_index": window["slot_index"], "center_sec": window["center_sec"],
            "start_sec": window["start_sec"], "end_sec": window["end_sec"],
            "candidate_count": len(candidates),
            "filled_fact_ids": [chosen.id] if chosen else [],
            "filled": [{"fact_id": chosen.id, "kind": chosen.fact["kind"],
                        "at_sec": chosen.at, "source": chosen.source,
                        "reason": QUIET_STRETCH_FILL_REASON}] if chosen else [],
            "rejected": rejected + [
                {"fact_id": event.id, "kind": event.fact["kind"], "at_sec": event.at,
                 "source": event.source, "reason": "over_one_per_slot"}
                for event in candidates[1:]],
        }
        if "empty_reason" in window:
            row["empty_reason"] = window["empty_reason"]
        elif not chosen:
            row["empty_reason"] = "no_candidate"
        slot_rows.append(row)

    cap = settings.spread_max_facts_per_stretch
    if cap is not None:
        filled_positions = [index for index, chosen in enumerate(chosen_by_slot) if chosen is not None]
        if len(filled_positions) > cap:
            # 整段已填槽中均匀保留：按 cap 个等间隔位置取槽，不截前半段。
            keep_positions = {round(i * (len(filled_positions) - 1) / max(1, cap - 1)) if cap > 1 else 0
                              for i in range(cap)}
            keep_indices = {filled_positions[pos] for pos in keep_positions}
            for index, chosen in enumerate(chosen_by_slot):
                if chosen is not None and index not in keep_indices:
                    slot_rows[index]["filled_fact_ids"] = []
                    slot_rows[index]["filled"] = []
                    slot_rows[index]["empty_reason"] = "over_spread_max_facts_per_stretch"
                    slot_rows[index]["rejected"].append({
                        "fact_id": chosen.id, "kind": chosen.fact["kind"], "at_sec": chosen.at,
                        "source": chosen.source, "reason": "over_spread_max_facts_per_stretch",
                    })
                    chosen_by_slot[index] = None

    added = [row.fact for row in chosen_by_slot if row is not None]
    billed = [row.fact for row in chosen_by_slot if row is not None and is_spatial_group(row.fact)]
    return slot_rows, added, billed


def _merge_added(facts: list[dict], added: list[dict]) -> list[dict]:
    """把补发事实按成立时刻插回原序列；原事实只复制不改动，也不重排相对次序。

    补发事实本体取其全账原文（逐字节），quiet_stretch_fill 标记只写在选材诊断与
    决策账里，不往事实字典里塞新键——事实内容与全账始终可直接做集合比对。
    """
    ordered = sorted(added, key=lambda fact: (float(fact["established_at_sec"]), fact["fact_id"]))
    merged: list[dict] = []
    index = 0
    for fact in facts:
        at = float(fact["established_at_sec"])
        while index < len(ordered) and float(ordered[index]["established_at_sec"]) < at:
            merged.append(deepcopy(ordered[index]))
            index += 1
        merged.append(fact)
    merged.extend(deepcopy(fact) for fact in ordered[index:])
    return merged



STATE_SNAPSHOT_KIND = "state"
STATE_SNAPSHOT_RULE_ID = "state_snapshot"
STATE_SNAPSHOT_PHASE = "state_snapshot"
STATE_SNAPSHOT_ARRIVAL_MARKER = "state_snapshot"


@dataclass(frozen=True)
class _SnapshotBasis:
    """单一槽位可证实的状态基准；MVP4 瘦身拆信封，仅保留解说消费所需的存活站位、血量、包与道具余量。"""

    game_clock_remaining_sec: float | None = None
    bomb_state: str | None = None
    bomb_clock_remaining_sec: float | None = None
    bomb_site: str | None = None
    players: tuple[tuple[str, str, str, int], ...] = field(default_factory=tuple)
    has_bomb: str | None = None
    utility_left: dict[str, int] | None = None
    utility_by_kind: dict[str, dict[str, int]] | None = None
    utility_left_complete: bool | None = None
    sampled_tick: int | None = None

    def signature(self) -> tuple:
        """只有站位点位、血量、炸弹状态或持包者真正变化才发新快照，不再被 x/y/z 微位移抖动刷屏。"""
        return (self.bomb_state, self.bomb_site, self.players, self.has_bomb)

    def payload(self) -> dict[str, Any]:
        result: dict[str, Any] = {}
        if self.game_clock_remaining_sec is not None and self.bomb_state is None:
            result["game_clock_remaining_sec"] = round(self.game_clock_remaining_sec, 1)
        if self.bomb_state is not None:
            result["bomb_state"] = self.bomb_state
        if self.bomb_clock_remaining_sec is not None:
            result["bomb_clock_remaining_sec"] = round(self.bomb_clock_remaining_sec, 1)
        if self.bomb_site is not None:
            result["bomb_site"] = self.bomb_site
        if self.players:
            result["players"] = [
                {"name": name, "side": side, "callout": callout, "hp": hp}
                for name, side, callout, hp in self.players
            ]
        if self.has_bomb:
            result["has_bomb"] = self.has_bomb
        if self.utility_left is not None:
            result["utility_left"] = dict(self.utility_left)
        if self.utility_by_kind is not None:
            result["utility_by_kind"] = {k: dict(v) for k, v in self.utility_by_kind.items()}
        if self.utility_left_complete is not None:
            result["utility_left_complete"] = bool(self.utility_left_complete)
        return result


def _finite_number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        return None
    return float(value)


def _snapshot_basis_at(
    demo,
    *,
    align,
    demo_round_no: int,
    query_tick: int,
    round_meta: dict,
    round_kills: list[dict],
    match_kills: list[dict],
    snap_sec: float,
    window_sec: float,
) -> _SnapshotBasis:
    """从 DEM 读取截至 query_tick 可知的最近采样；只保留存活选手的点位与血量。"""
    max_distance = max(1, int(round(float(getattr(demo, "tick_rate", 64) or 64))))
    rows, sampled_tick = demo.state_upto(query_tick, demo_round_no, max_distance_ticks=max_distance)
    if not rows or sampled_tick is None:
        return _SnapshotBasis()

    # 按选手去重并只保留存活选手（hp > 0）
    dedup: dict[str, dict] = {}
    for row in rows:
        ident = str(row.get("steamid") or "").strip() or str(row.get("name") or "").strip().casefold()
        if ident:
            dedup[ident] = row
    unique_rows = list(dedup.values()) or list(rows)
    players: list[tuple[str, str, str, int]] = []
    all_alive_sides: dict[str, str] = {}
    for row in unique_rows:
        name = str(row.get("name") or "").strip()
        callout = str(row.get("callout") or "").strip()
        hp = _finite_number(row.get("hp"))
        side = str(row.get("side") or "").strip().upper()
        if not name or hp is None or side not in {"CT", "T"}:
            continue
        if int(round(hp)) <= 0:
            continue
        all_alive_sides[name] = side
        if callout:
            players.append((name, side, callout, int(round(hp))))
    players.sort()

    freeze_tick = int(round_meta.get("freeze_end_tick", round_meta.get("start_tick", 0)) or 0)
    game_remaining: float | None = None
    # 回合钟只在冻局结束之后的采样上成立：早于 freeze_tick 的采样会把冻结期
    # 时长反加成「剩余」，产出超过 CS2_ROUND_DURATION_SEC 的非法读数，故省略。
    if freeze_tick > 0 and sampled_tick >= freeze_tick:
        game_remaining = max(0.0, float(CS2_ROUND_DURATION_SEC) - (sampled_tick - freeze_tick) / float(demo.tick_rate))

    planted = _finite_number(round_meta.get("bomb_planted_tick"))
    exploded = _finite_number(round_meta.get("bomb_exploded_tick"))
    defused = _finite_number(round_meta.get("bomb_defused_tick"))
    bomb_state: str | None = None
    bomb_remaining: float | None = None
    bomb_site = str(round_meta.get("bomb_site") or "").strip() or None
    if planted is not None and planted <= sampled_tick:
        bomb_state = "planted"
        if exploded is not None and exploded <= sampled_tick:
            bomb_state = "exploded"
        elif defused is not None and defused <= sampled_tick:
            bomb_state = "defused"
    elif exploded is not None and exploded <= sampled_tick:
        bomb_state = "exploded"
    elif defused is not None and defused <= sampled_tick:
        bomb_state = "defused"
    else:
        bomb_site = None

    # MVP-S1：携包者只读 bomb_events 变化流；旧件无该文件 → None（payload 不写该键）。
    from sbmachine.commentary.facts.bomb_state import bomb_carrier_at
    has_bomb = bomb_carrier_at(demo, demo_round_no, sampled_tick)
    # 双方剩余道具数只读 inventory.json 变化流；旧件无该文件时返回 None，不拿手持数冒充背包余量。
    from sbmachine.commentary.facts.loadout import utility_left_by_side
    side_by_name = {
        str(row.get("name") or "").strip(): str(row.get("side") or "").strip().upper()
        for row in unique_rows
        if str(row.get("name") or "").strip() and str(row.get("side") or "").strip().upper() in {"CT", "T"}
    }
    side_by_name.update(all_alive_sides)
    utility = utility_left_by_side(
        demo=demo, round_no=demo_round_no, tick=sampled_tick, side_by_name=side_by_name,
    )
    return _SnapshotBasis(
        game_clock_remaining_sec=game_remaining,
        bomb_state=bomb_state,
        bomb_clock_remaining_sec=bomb_remaining,
        bomb_site=bomb_site,
        players=tuple(players),
        has_bomb=has_bomb,
        utility_left=None if utility is None else utility["left"],
        utility_by_kind=None if utility is None else utility.get("by_kind"),
        utility_left_complete=None if utility is None else utility.get("complete"),
        sampled_tick=sampled_tick,
    )


def state_snapshot_facts(
    *,
    demo,
    demo_round_no: int,
    demo_sha256: str,
    align,
    video_range: dict,
    settings: QuietStretchFill,
    stretched_slots: list[dict],
) -> tuple[list[dict], dict[str, Any]]:
    """已变更才发：只按槽位评估，纯时钟走动不触发。"""
    if not settings.snapshot_enabled:
        return [], {"status": "disabled"}
    slot_contexts: list[dict] = []
    for stretch in stretched_slots:
        for slot in stretch.get("slots") or []:
            slot_contexts.append({"stretch_index": stretch["stretch_index"],
                                  "stretch_start_sec": stretch["start_sec"],
                                  "stretch_end_sec": stretch["end_sec"],
                                  "slot": slot})
    if not slot_contexts:
        return [], {"status": "no_slots"}

    try:
        round_meta = demo.round_by_no(demo_round_no)
    except IndexError:
        return [], {"status": "skipped", "reason": "round_meta_unavailable"}
    round_kills = demo.kills_in_round(demo_round_no) or []
    match_kills = list(getattr(demo, "rounds", []) or [])

    evaluated: list[dict] = []
    emitted: list[dict] = []
    previous_signature: tuple | None = None
    for index, context in enumerate(slot_contexts):
        if index % settings.snapshot_eval_stride != 0:
            evaluated.append({"slot_index": context["slot"]["slot_index"],
                              "status": "skipped", "reason": "eval_stride"})
            continue
        slot = context["slot"]
        center = float(slot["center_sec"])
        query_tick = int(align.to_tick(center))
        basis = _snapshot_basis_at(
            demo, align=align, demo_round_no=demo_round_no, query_tick=query_tick,
            round_meta=round_meta, round_kills=round_kills, match_kills=match_kills,
            snap_sec=center, window_sec=float(video_range["end_sec"] - video_range["start_sec"])
        )
        signature = basis.signature()
        if not any(signature) or signature == previous_signature:
            evaluated.append({"slot_index": slot["slot_index"],
                              "center_sec": center, "status": "skipped",
                              "reason": "no_source_change" if any(signature) else "no_source"})
            continue
        previous_signature = signature
        sampled_tick = basis.sampled_tick or query_tick
        fid = stable_snapshot_fact_id(demo_sha256, demo_round_no, sampled_tick, slot["slot_index"])
        established_sec = float(align.to_video_time(sampled_tick))
        fact = {
            "fact_id": fid, "kind": STATE_SNAPSHOT_KIND, "event_tick": sampled_tick,
            "established_at_sec": round(established_sec, 3), "observed_at_sec": None,
            "valid_until_sec": round(float(video_range["end_sec"]), 3),
            "payload": {"context_phase": STATE_SNAPSHOT_PHASE,
                        "rule_id": STATE_SNAPSHOT_RULE_ID,
                        "arrival_marker": STATE_SNAPSHOT_ARRIVAL_MARKER,
                        **basis.payload()},
            "depends_on": [],
            "evidence_ref": f"ticks:{demo_round_no}:{sampled_tick}:state_snapshot",
        }
        emitted.append(fact)
        evaluated.append({"slot_index": slot["slot_index"], "center_sec": center,
                          "status": "published", "fact_id": fid,
                          "established_at_sec": round(established_sec, 3)})
    diagnostic = {"status": "published", "enabled": True,
                  "snapshot_eval_stride": settings.snapshot_eval_stride,
                  "slot_count": len(slot_contexts), "published": len(emitted),
                  "evaluated": evaluated}
    return emitted, diagnostic


def stable_snapshot_fact_id(demo_sha256: str, demo_round_no: int, tick: int, slot_index: int) -> str:
    import hashlib
    raw = f"{demo_sha256[:16]}|{demo_round_no}|state_snapshot|{int(tick)}|{int(slot_index)}"
    return "f_" + hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def _iter_filled_rows(rows: list[dict]):
    """铺开盘的选中事实在槽里，现行盘的选中事实在段里；统一给下游诊断。"""
    for stretch_row in rows:
        if stretch_row.get("strategy") == "spread":
            for slot in stretch_row.get("slots", []):
                for row in slot.get("filled", []):
                    yield stretch_row, row
        else:
            for row in stretch_row.get("filled", []):
                yield stretch_row, row


def _charge_new_summary_in_bucket(
    addition: _Candidate | None,
    ordered: list[_Candidate],
    kept: set[str],
    required: dict[str, set[str]],
    by_id: dict[str, dict],
    start: float,
    budget: EventBudget,
    previous_spent: float,
) -> tuple[float, float, float, bool]:
    """新摘要按原容量时间轴前瞻核算；自身或任一后续保留事实付不起则不发布。"""
    if addition is None:
        return 1.0, 1.0, previous_spent, False
    # 按诊断原候选顺序把摘要与已选事实合入同一容量时间轴；先确认可付性，不改任何既有账。
    # 摘要若占用后续保留事实的必需余额就整条否决；核算全程不写回余额、不清零缺口。
    balance, previous_at, charged = 1.0, start, 0.0
    summary_balance_before = 1.0
    paid_ids = kept | {addition.id}
    for event in ordered:
        balance = min(budget.capacity, balance + (event.at - previous_at) / budget.refill_interval_sec)
        previous_at = event.at
        if event.id == addition.id:
            summary_balance_before = balance
        if event.id not in paid_ids:
            continue
        missing = sorted(required[event.id] - paid_ids)
        if missing:
            return summary_balance_before, summary_balance_before, previous_spent, False
        if balance + _EPS < event.cost:
            return summary_balance_before, summary_balance_before, previous_spent, False
        balance = max(0.0, balance - event.cost)
        if event.id == addition.id:
            charged = event.cost
    if charged <= 0:
        return summary_balance_before, summary_balance_before, previous_spent, False
    return summary_balance_before, max(0.0, summary_balance_before - charged), max(0.0, previous_spent + charged), True


def quiet_stretch_fill(
    output: dict,
    ledger: list[dict],
    *,
    settings: QuietStretchFill | None,
    segments: list[dict],
    include_position_segments: bool,
) -> tuple[dict, dict]:
    """现有选材完成后追加一遍静段补发：原发布事实逐字节不动，补发在 token 桶之外。"""
    published = published_fact_ids(output)
    facts = list(output.get("facts") or [])
    stretches = (quiet_stretches(facts, output["video_range"], min_stretch_sec=settings.min_stretch_sec)
                 if settings is not None else [])
    added_facts: list[dict] = []
    rows: list[dict] = []
    new_summary_billing: list[dict] = []
    if settings is not None and settings.max_facts_per_stretch > 0 and stretches:
        by_id = {fact["fact_id"]: fact for fact in ledger}
        for index, stretch in enumerate(stretches, start=1):
            if settings.spread_enabled:
                slot_rows, stretch_added, stretch_billed = _spread_stretch_fill(
                    ledger, published, stretch, by_id=by_id, segments=segments,
                    include_position_segments=include_position_segments, settings=settings,
                )
                for item in stretch_billed:
                    new_summary_billing.append({
                        "fact_id": item["fact_id"],
                        "context_phase": (item.get("payload") or {}).get("context_phase"),
                        "kind": item["kind"], "at_sec": float(item["established_at_sec"]),
                        "cost": _COSTS[_budget_kind(item)],
                    })
                rows.append({"stretch_index": index,
                             "start_sec": stretch["start_sec"], "end_sec": stretch["end_sec"],
                             "seconds": stretch["seconds"],
                             "at_round_start": stretch["at_round_start"],
                             "at_round_end": stretch["at_round_end"],
                             "strategy": "spread", "slots": slot_rows})
                added_facts.extend(stretch_added)
                continue
            candidates, rejected = _stretch_candidates(
                ledger, published, stretch, by_id=by_id, segments=segments,
                include_position_segments=include_position_segments,
            )
            chosen = candidates[:settings.max_facts_per_stretch]
            for event in chosen:
                added_facts.append(event.fact)
            # 超额候选不入本段：逐条记原因，供用户核对 k 是否该调。
            overflow = [
                {"fact_id": event.id, "kind": event.fact["kind"], "at_sec": event.at,
                 "source": event.source, "reason": "over_max_facts_per_stretch"}
                for event in candidates[settings.max_facts_per_stretch:]
            ]
            rows.append({
                "stretch_index": index,
                "start_sec": stretch["start_sec"], "end_sec": stretch["end_sec"],
                "seconds": stretch["seconds"],
                "at_round_start": stretch["at_round_start"], "at_round_end": stretch["at_round_end"],
                "candidate_count": len(candidates),
                "filled_fact_ids": [event.id for event in chosen],
                "filled": [
                    {"fact_id": event.id, "kind": event.fact["kind"], "at_sec": event.at,
                     "source": event.source, "reason": QUIET_STRETCH_FILL_REASON}
                    for event in chosen
                ],
                "rejected": rejected + overflow,
            })
        if added_facts:
            # 补发事实按成立时刻插回各自静段；原发布事实的相对次序与内容一律不动。
            merged = _merge_added(facts, added_facts)
            output = {**output, "facts": merged,
                      "key_fact_count": sum(fact["kind"] in KEY_FACT_KINDS for fact in merged)}
    diagnostic = {
        "enabled": settings is not None and settings.max_facts_per_stretch > 0,
        "strategy": "spread" if settings is not None and settings.spread_enabled else "legacy",
        "min_stretch_sec": None if settings is None else settings.min_stretch_sec,
        "max_facts_per_stretch": None if settings is None else settings.max_facts_per_stretch,
        "first_slot_offset_sec": None if settings is None else settings.first_slot_offset_sec,
        "slot_interval_sec": None if settings is None else settings.slot_interval_sec,
        "spread_max_facts_per_stretch": None if settings is None else settings.spread_max_facts_per_stretch,
        "billing_bucket": "untouched",
        "new_summary_billing": new_summary_billing,
        "published_fact_count_before": len(published),
        "published_fact_count_after": len(output.get("facts") or []),
        "stretch_count": len(stretches),
        "filled_count": len(added_facts),
        "stretches": rows,
        "added_facts": [
            {**row,
             "stretch_index": stretch_row["stretch_index"],
             "stretch_start_sec": stretch_row["start_sec"],
             "stretch_end_sec": stretch_row["end_sec"],
             "relative_pos_in_stretch": (
                 round((row["at_sec"] - stretch_row["start_sec"]) / stretch_row["seconds"], 6)
                 if stretch_row["seconds"] else None),
             "at_round_start": stretch_row["at_round_start"],
             "at_round_end": stretch_row["at_round_end"]}
            for stretch_row, row in _iter_filled_rows(rows)
        ],
    }
    return output, diagnostic


def select_round_events(
    stream: dict,
    budget: EventBudget | None,
    *,
    include_position_segments: bool = False,
) -> tuple[dict, dict]:
    """返回独立出口和底账诊断；不修改输入。无预算时保留单动作出口。"""
    if budget is None:
        output = deepcopy(stream)
        # 无预算时保留原单动作出口，不把新增摘要与成员同时送给 B。
        output["facts"] = [fact for fact in output.get("facts") or []
                           if (fact.get("payload") or {}).get("rule_id") != CONTEXT_RULE_ID]
        return output, {"enabled": False, "round_id": stream["round_id"]}

    facts = stream.get("facts") or []
    by_id = {fact["fact_id"]: fact for fact in facts}
    if len(by_id) != len(facts):
        raise ValueError("event budget requires unique fact IDs")
    start = float(stream["video_range"]["start_sec"])
    end = float(stream["video_range"]["end_sec"])
    if not math.isfinite(start) or not math.isfinite(end) or end < start:
        raise ValueError("event budget requires a finite video range")
    segments = build_view_context(stream)["segments"]
    candidates: list[_Candidate] = []
    kept: set[str] = set()
    decisions: list[dict[str, Any]] = []
    for fact in facts:
        internal_reason = _internal_reason(fact, include_position_segments)
        kind = fact["kind"]
        if internal_reason is not None or not budgeted_fact(fact):
            selected = internal_reason is None
            if selected:
                kept.add(fact["fact_id"])
            decisions.append({"fact_id": fact["fact_id"], "kind": kind,
                              "selected": selected, "reason": internal_reason or "unbudgeted_background_or_core"})
            continue
        at = float(fact["established_at_sec"])
        if not math.isfinite(at) or not start <= at <= end:
            raise ValueError("event budget candidate outside video range")
        source = _view_source(fact, segments)
        priority = (0 if source == "pov" else 1, _ORDER[_budget_kind(fact)], 0 if source == "focus_rule_selected" else 1)
        candidates.append(_Candidate(fact, at, _event_cost(fact, by_id), source, priority))

    ordered = _ordered(candidates)
    candidate_ids = {c.id for c in ordered}
    # 关系不能把落选事件偷偷带回；状态依赖不递归追溯，否则删一 kill
    # 会连锁抹掉人数/战术状态。内部空间依据只留完整底账，不回灌模型。
    required = {c.id: set(c.fact.get("depends_on") or []) & candidate_ids for c in ordered}
    # 两阶段：第一阶段只选原事实（含原补充材料）；新增结果、波次、共同移动留到余额阶段。
    # 新增结果用 payload.context_phase=utility_result 标识，不重命名既有 utility_effect 类别。
    def _new_result(c: _Candidate) -> bool:
        return (c.fact["kind"] == "utility_effect"
                and (c.fact.get("payload") or {}).get("context_phase") == "utility_result")
    new_fact_ids = {c.id for c in ordered if is_spatial_group(c.fact) or _new_result(c)}
    supplement_ids = {
        c.id for c in ordered
        if (c.fact["kind"] == "rule_relation"
            and str((c.fact.get("payload") or {}).get("rule_id") or "").startswith(("process/", "tactic/")))
    }
    # 依赖仍按完整候选集计算；被排除的补充材料不能变成基线的免费前提。
    baseline = _ordered([c for c in candidates if c.id not in supplement_ids | new_fact_ids]) if supplement_ids or new_fact_ids else ordered
    balance, previous_at = 1.0, start
    reservation: _Candidate | None = None
    spent = 0.0
    for index, event in enumerate(baseline):
        balance = min(budget.capacity, balance + (event.at - previous_at) / budget.refill_interval_sec)
        previous_at = event.at
        before = balance
        missing = sorted(required[event.id] - kept)
        redeem = reservation is not None and reservation.id == event.id
        if redeem:
            reservation = None
        if not missing and not redeem:
            reservation = _next_reservation(event, baseline[index + 1:], reservation, balance, kept, required, budget)
        reserve = max(0.0, reservation.cost - (reservation.at - event.at) / budget.refill_interval_sec) if reservation else 0.0
        if missing:
            selected, reason = False, "dependency_not_selected"
        elif balance + _EPS < event.cost:
            selected, reason = False, "insufficient_tokens"
        elif balance - event.cost + _EPS < reserve:
            selected, reason = False, "reserved_for_native_pov" if reservation.source == "pov" else "reserved_for_higher_priority"
        else:
            selected, reason = True, "reservation_redeemed" if redeem else "within_budget"
            kept.add(event.id)
            balance = max(0.0, balance - event.cost)
            spent += event.cost
        decisions.append({
            "fact_id": event.id, "kind": event.fact["kind"], "at_sec": event.at,
            "source": event.source, "cost": event.cost, "selected": selected, "reason": reason,
            "balance_before": before, "balance_after": balance,
            "reserved_for": reservation.id if reservation else None, "reserved_tokens": reserve,
            "missing_dependencies": missing,
        })

    if supplement_ids:
        process_basis = ((stream.get("source") or {}).get("rule_basis") or {}).get("rules", {}).get("process", {})
        policy = (process_basis.get("experience") or {}).get("selection_policy") or {}
        spent = _insert_supplements(ordered, supplement_ids | new_fact_ids, kept, required, by_id, decisions, start, budget, policy, new_ids=new_fact_ids)

    process_counts: dict[str, dict[str, int]] = {}
    for event in ordered:
        rule_id = str((event.fact.get("payload") or {}).get("rule_id") or "")
        if event.fact["kind"] == "rule_relation" and rule_id.startswith("process/"):
            counts = process_counts.setdefault(rule_id, {
                "candidate_count": 0, "selected_count": 0, "unselected_count": 0,
            })
            counts["candidate_count"] += 1
            counts["selected_count" if event.id in kept else "unselected_count"] += 1

    output = deepcopy(stream)
    output["facts"] = [fact for fact in output["facts"] if fact["fact_id"] in kept]
    # A 选材结果明示：原文有可计费候选却未入选，B 端据此区分 silent 原因。
    output.setdefault("diagnostics", {})["budget_exhausted"] = bool(candidates) and not kept
    projected_dependencies = []
    for fact in output["facts"]:
        original = list(fact.get("depends_on") or [])
        fact["depends_on"] = [fid for fid in original if fid in kept]
        if original != fact["depends_on"]:
            projected_dependencies.append({"fact_id": fact["fact_id"], "original": original, "published": fact["depends_on"]})
    output["key_fact_count"] = sum(fact["kind"] in KEY_FACT_KINDS for fact in output["facts"])
    diagnostic = {
        "enabled": True, "round_id": stream["round_id"],
        "parameters": {"capacity": budget.capacity, "refill_interval_sec": budget.refill_interval_sec,
                       "initial_tokens": 1, "costs": _COSTS, "derived_evidence_cost": _EVIDENCE_COST,
                       "lookahead_sec": budget.refill_interval_sec},
        "input_fact_count": len(facts), "output_fact_count": len(output["facts"]),
        "tokens_spent": spent, "decisions": decisions, "projected_dependencies": projected_dependencies,
        "process_counts_by_rule": process_counts,
    }
    if supplement_ids or new_fact_ids:
        diagnostic["selection_policy"] = {
            "name": "two_stage_original_then_new_facts",
            "baseline_candidate_count": len(baseline),
            "baseline_selected_count": sum(event.id in kept for event in baseline),
            "supplement_candidate_count": len(supplement_ids),
            "supplement_selected_count": len(kept & supplement_ids),
            "new_fact_candidate_count": len(new_fact_ids),
            "new_fact_selected_count": len(kept & new_fact_ids),
        }

    # 密度第 3 步：现有选材（含上面的补充材料重放与依赖投影）完成后，再追加一遍静段补发。
    # 原发布事实逐字节不动；新增波次/共同移动摘要若由静段入选，则只对这些新增摘要
    # 在同一容量时间轴上追加真实扣费，不改既有静段事实的免费旁路。
    if budget.quiet_stretch_fill is not None:
        output, fill_diagnostic = quiet_stretch_fill(
            output, facts,
            settings=budget.quiet_stretch_fill, segments=segments,
            include_position_segments=include_position_segments,
        )
        diagnostic["quiet_stretch_fill"] = fill_diagnostic
        by_fact = {item.get("fact_id"): item for item in decisions}
        summary_billing_rows: list[dict] = []
        new_summary_events = {c.id: c for c in ordered if c.id in new_fact_ids and is_spatial_group(c.fact)}
        for item in fill_diagnostic.get("new_summary_billing", []):
            fid = item["fact_id"]
            event = new_summary_events.get(fid)
            entry = by_fact.get(fid)
            if entry is None:
                entry = {"fact_id": fid, "kind": item["kind"], "at_sec": item["at_sec"],
                         "source": event.source if event else "unknown", "cost": item["cost"]}
                decisions.append(entry)
                by_fact[fid] = entry
            before, after, increment, ok = _charge_new_summary_in_bucket(
                event, ordered, kept, required, by_id, start, budget, 0.0
            )
            paid = bool(ok and event is not None)
            if paid:
                kept.add(fid)
                diagnostic["tokens_spent"] = round(diagnostic["tokens_spent"] + increment, 9)
                spent = diagnostic["tokens_spent"]
            else:
                output = {**output, "facts": [fact for fact in output["facts"] if fact["fact_id"] != fid]}
                fill_diagnostic["filled_count"] -= 1
                fill_diagnostic["published_fact_count_after"] -= 1
                for stretch_row in fill_diagnostic.get("stretches", []):
                    for slot_row in stretch_row.get("slots", []):
                        if fid not in slot_row.get("filled_fact_ids", []):
                            continue
                        slot_row["filled_fact_ids"] = []
                        slot_row["filled"] = []
                        slot_row["empty_reason"] = "insufficient_tokens"
                        slot_row["rejected"].append({"fact_id": fid, "kind": item["kind"],
                                                     "at_sec": item["at_sec"],
                                                     "source": event.source if event else "unknown",
                                                     "reason": "insufficient_tokens"})
            summary_billing_rows.append({
                "fact_id": fid, "context_phase": item["context_phase"], "kind": item["kind"],
                "at_sec": item["at_sec"], "cost": item["cost"],
                "balance_before": before, "balance_after": after,
                "published": paid, "reason": "charged_in_shared_bucket" if paid else "insufficient_tokens",
            })
            entry.update({
                "selected": paid, "reason": QUIET_STRETCH_FILL_REASON if paid else "insufficient_tokens",
                "outside_billing_bucket": False if paid else True,
                "balance_before": before, "balance_after": after,
            })
        diagnostic["quiet_stretch_fill"]["new_summary_billing"] = summary_billing_rows
        diagnostic["quiet_stretch_fill"]["added_facts"] = [
            row for row in fill_diagnostic["added_facts"] if row["fact_id"] not in new_summary_events
            or row["fact_id"] in kept
        ]
        # 补发事实多半已在底账里有一行落选记录（候选或补充材料）；就地改这一行，
        # 不再追加第二行，否则同一 fact_id 会在决策账里出现两次。
        for row in fill_diagnostic["added_facts"]:
            if row["fact_id"] in new_summary_events:
                continue
            entry = by_fact.get(row["fact_id"])
            if entry is None:
                entry = {"fact_id": row["fact_id"], "kind": row["kind"], "at_sec": row["at_sec"],
                         "source": row["source"], "cost": _event_cost(by_id[row["fact_id"]], by_id)}
                decisions.append(entry)
                by_fact[row["fact_id"]] = entry
            entry.update({
                "selected": True, "reason": QUIET_STRETCH_FILL_REASON,
                "stretch_index": row["stretch_index"],
                "stretch_start_sec": row["stretch_start_sec"],
                "stretch_end_sec": row["stretch_end_sec"],
                "slot_index": row.get("slot_index"),
                "slot_center_sec": row.get("slot_center_sec"),
                "slot_start_sec": row.get("slot_start_sec"),
                "slot_end_sec": row.get("slot_end_sec"),
                "relative_pos_in_stretch": row.get("relative_pos_in_stretch"),
                "outside_billing_bucket": True,
            })
        diagnostic["output_fact_count"] = len(output["facts"])
    return output, diagnostic


def with_state_snapshots(
    output: dict,
    *,
    demo,
    demo_round_no: int,
    demo_sha256: str,
    align,
    settings: QuietStretchFill | None,
    stretched_slots: list[dict],
    snapshot_builder: Callable | None = None,
) -> tuple[dict, dict]:
    """S2：在已定稿的静段槽位上发布状态快照；关时产物逐字节不动。"""
    if settings is None or not settings.snapshot_enabled:
        return output, {"enabled": False}
    stretch_rows = stretched_slots
    if not stretch_rows:
        return output, {"enabled": True, "status": "no_slots"}
    if snapshot_builder is None:
        return output, {"enabled": True, "status": "no_demo_builder"}
    emitted, diagnostic = snapshot_builder(
        demo=demo, demo_round_no=demo_round_no, demo_sha256=demo_sha256,
        align=align, video_range=output["video_range"], settings=settings,
        stretched_slots=stretch_rows,
    )
    if not emitted:
        return output, diagnostic
    facts = list(output.get("facts") or []) + emitted
    facts.sort(key=lambda f: (float(f["established_at_sec"]), str(f["fact_id"])))
    return {**output, "facts": facts}, diagnostic
