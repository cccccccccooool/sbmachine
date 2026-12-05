"""地图模板加载、审核校验与 callout 邻接判定；供空间接触与空间事实模块复用。

未审核模板不得作为空间权威：点位判定退回未知，不能伪造默认层级。
"""
from __future__ import annotations

import json

from sbmachine.common import PROJECT_ROOT


def load_map_template(map_name: str | None) -> dict:
    if not map_name:
        return {}
    safe = "".join(ch for ch in str(map_name).lower() if ch.isalnum() or ch in "_-")
    candidates = [safe]
    if safe.startswith("de_"):
        candidates.append(safe[3:])
    else:
        candidates.append(f"de_{safe}")
    for candidate in candidates:
        path = PROJECT_ROOT / "database" / "maps" / f"{candidate}.json"
        if not path.exists():
            continue
        try:
            template = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        # 旧版或仅观测得到的模板不作为空间权威；降级为无模板，不伪造默认层级。
        return template if _is_reviewed_template(template) else {}
    return {}


def _callout_node(template: dict, callout: object) -> dict:
    nodes = template.get("callouts") or {}
    node = nodes.get(str(callout or "")) if isinstance(nodes, dict) else None
    return node if isinstance(node, dict) else {}


def _callout_label(template: dict, callout: object) -> str:
    raw = str(callout or "")
    return str(_callout_node(template, raw).get("zh") or raw)


def _is_vertical_edge(edge: dict) -> bool:
    if str(edge.get("kind") or "") in {"stairs", "ladder", "ramp", "vent", "drop", "lift"}:
        return True
    return int(edge.get("level_delta") or 0) != 0


def _is_reviewed_template(template: dict) -> bool:
    """v2 分层图即可约束局部关系；缺中文名的点位按原名回退。"""
    source = template.get("source") or {}
    callouts = template.get("callouts")
    if not (
        int(template.get("version") or 0) >= 2
        and isinstance(source, dict)
        and source.get("manual_review_required") is True
        and isinstance(callouts, dict)
        and bool(callouts)
    ):
        return False
    return all(
        isinstance(node, dict)
        and isinstance(node.get("level"), int)
        and bool(str(node.get("layer") or "").strip())
        for node in callouts.values()
    )


def _trusted_edges(template: dict) -> list[dict]:
    """全部已记录连边均作为空间事实（不按来源字段过滤）。"""
    return [
        edge for edge in (template.get("directed_transitions") or [])
        if isinstance(edge, dict)
    ]


def _callout_relation(template: dict, source: object, target: object) -> str:
    left, right = str(source or ""), str(target or "")
    if not _is_reviewed_template(template):
        return "coordinate_unverified"
    source_node, target_node = _callout_node(template, left), _callout_node(template, right)
    if not source_node or not target_node:
        return "coordinate_unverified"
    if left == right:
        return "same_callout"

    matching_edges = [
        edge for edge in _trusted_edges(template)
        if (
            str(edge.get("from")) == left
            and str(edge.get("to")) == right
        ) or (
            edge.get("one_way") is False
            and str(edge.get("from")) == right
            and str(edge.get("to")) == left
        )
    ]
    if any(_is_vertical_edge(edge) for edge in matching_edges):
        return "vertical_connected"
    if matching_edges:
        return "adjacent_callout"

    # 审核图优先于坐标巧合；无声明边时，不同点位不构成局部战术关系。
    source_level, target_level = source_node.get("level"), target_node.get("level")
    if source_node and target_node and isinstance(source_level, int) and isinstance(target_level, int) and source_level != target_level:
        return "separate_level"
    if source_node and target_node:
        return "map_disconnected"
    return "coordinate_unverified"


