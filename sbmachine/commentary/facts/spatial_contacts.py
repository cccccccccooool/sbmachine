"""M5-B 局部接触计算：先算每人的完整有向敌友集合，再计数、选材、限制展示。

计划：docs/plan/commentary-m5-spatial-focus-plan-20260910.md §5（M5-B）。
账本：docs/plan/done/m5-spatial-focus-ledger-20260911.md（M5-A 冻结口径）。

职责边界：
- 复用 spatial_context 的已审核模板判定与关系语义（same_callout/adjacent_callout/
  vertical_connected），不重造第二套地图知识；
- 对候选存活人物计算**完整**有向关系集合与计数，展示截断（nearby_limit_per_side）
  只作用于名单，不作用于计数——「先截断再计数」是验收反例；
- 未证明的否定不是否定：缺 callout、模板未审核一律「未计入」，不是「已证明没有敌人」；
- 不做导航/路径规划、不做视线模拟、不把接触解释为主观知情（M5 计划 §2.2）。

本模块全部为纯函数，不读 DEM、不调模型、不写文件。
"""
from __future__ import annotations

import math

from sbmachine.commentary.facts.spatial_context import (
    _callout_label,
    _callout_node,
    _callout_relation,
    _is_reviewed_template,
)

# 可接触关系集合：账本 §二-3 的三种已声明关系。
_CONTACT_RELATIONS = frozenset({"same_callout", "adjacent_callout", "vertical_connected"})


def _planar_distance(a: dict, b: dict) -> float:
    try:
        ax, ay = float(a["x"]), float(a["y"])
        bx, by = float(b["x"]), float(b["y"])
    except (KeyError, TypeError, ValueError):
        return float("inf")
    return math.hypot(ax - bx, ay - by)


def _alive_unique(players: list[dict]) -> list[dict]:
    """存活、按 name 去重（重复身份不凑人数）；顺序保持原始采样顺序。"""
    seen: set[str] = set()
    out: list[dict] = []
    for player in players:
        try:
            if int(player.get("hp") or 0) <= 0:
                continue
        except (TypeError, ValueError):
            continue
        name = str(player.get("name") or "")
        if not name or name in seen:
            continue
        seen.add(name)
        out.append(player)
    return out


def contact_relation(template: dict, source: dict, target: dict) -> str:
    """A→B 的单条关系判定：返回接触关系名或「不可接触」的原因。

    - reviewed_template_only：模板未审核或任一方 callout 未知 → coordinate_unverified
      （未证明的关系，不计入已知接触数）；
    - 已声明关系之外：无声明边即断（same 层级报 map_disconnected，跨层报
      separate_level）——地图拓扑约束不可被二维距离绕过；
    - 方向：one_way 边只允许声明方向（_callout_relation 已按此语义）。
    距离由调用方单独判定：本函数只表达地图/规则条件（账本 §二）。
    """
    return _callout_relation(template, source.get("callout"), target.get("callout"))


def _planar_distance_xy(player: dict) -> float:
    """单人的平面坐标可判定性：缺 x/y → inf（位置不可判断）。"""
    try:
        return math.hypot(float(player["x"]) - 0.0, float(player["y"]) - 0.0)
    except (KeyError, TypeError, ValueError):
        return float("inf")


def compute_local_contacts(
    template: dict,
    players: list[dict],
    *,
    contact_radius_units: float,
) -> dict[str, dict]:
    """对每个存活人物计算完整有向局部敌友集合与计数（M5-B 核心）。

    返回 {player_name: {"enemies": [entries], "teammates": [entries],
                        "enemy_count": int, "teammate_count": int,
                        "unproven_enemy_count": int, "unproven_teammate_count": int}}。
    entries 完整无截断；展示名单由调用方按 nearby_limit_per_side 截取。

    计算与选择边界的区分（M6 放行前整改 R2 §3/§4 + followup U1）：
    - 来源自身无有效 callout 或自身坐标缺失 → 不产生条目：
      "该来源没有可证明的空间依据"，不能成为可据此讲空间处境的候选；
    - 目标位置无法评估（callout 未知或坐标缺失）→ 计入 unproven_*_count：
      已确认集合只是已证明的部分，不得当作完整排除未知目标后的总数，
      更不得据此输出"无人可接触"等否定断言；
    - 计数语义始终是「已证明的可接触人数」，缺证据不伪装成正确的零人数。
    """
    reviewed = _is_reviewed_template(template)
    alive = _alive_unique(players)
    result: dict[str, dict] = {}
    for source in alive:
        source_name = str(source.get("name"))
        # 来源自身必须具备完整空间依据（followup U1）：有效 callout + 自身坐标。
        # 缺任一项 → 距离无法判定，该来源不产生候选条目——"位置不可判断"
        # 不是合法零接触，不能成为可据此讲空间处境的选材依据。
        if not reviewed or not _callout_node(template, source.get("callout")):
            continue
        if not math.isfinite(_planar_distance_xy(source)):
            continue
        source_side = str(source.get("side") or "")
        enemies: list[dict] = []
        teammates: list[dict] = []
        unproven_enemies = 0
        unproven_teammates = 0
        for target in alive:
            if str(target.get("name")) == source_name:
                continue
            same_side = str(target.get("side") or "") == source_side
            if not _callout_node(template, target.get("callout")):
                # 目标点位未知：未证明，不计入，也不当作已证明没有
                if same_side:
                    unproven_teammates += 1
                else:
                    unproven_enemies += 1
                continue
            distance = _planar_distance(source, target)
            if not math.isfinite(distance):
                # 目标坐标缺失：位置未知同样属于未证明
                if same_side:
                    unproven_teammates += 1
                else:
                    unproven_enemies += 1
                continue
            relation = contact_relation(template, source, target)
            if relation not in _CONTACT_RELATIONS:
                continue
            if distance > float(contact_radius_units):
                continue
            entry = {
                "name": str(target.get("name")),
                "side": str(target.get("side") or ""),
                "callout": str(target.get("callout") or ""),
                "callout_zh": _callout_label(template, target.get("callout")),
                "relation": relation,
                "distance_units": round(distance, 1),
            }
            if same_side:
                teammates.append(entry)
            else:
                enemies.append(entry)
        result[source_name] = {
            "enemies": enemies,
            "teammates": teammates,
            "enemy_count": len(enemies),
            "teammate_count": len(teammates),
            "unproven_enemy_count": unproven_enemies,
            "unproven_teammate_count": unproven_teammates,
        }
    return result


def limit_display_list(entries: list[dict], limit: int) -> list[dict]:
    """展示名单截断：只作用于列表，不作用于已完成的计数（账本 §二-6）。"""
    return list(entries[: max(0, int(limit))])
