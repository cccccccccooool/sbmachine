"""Phase2 硬事实与 Phase3 选题之间的确定性规则比较层（direct 链保全面）。

仅保留 direct 链 round_facts.py:26 现役引用的武器归一化面；windowed 簇的
比较函数（rule_label/rule_priority/compare_round_context/compare_kill/
pov_role/enrich_kill_actions 等）已随批 6 E24 删除。
"""

from __future__ import annotations

_SNIPER_WEAPONS = frozenset({"awp", "ssg 08", "ssg08", "scar 20", "scar20", "g3sg1"})


def _normalize_weapon(value: object) -> str:
    return (
        str(value or "")
        .replace("weapon_", "")
        .replace("-", " ")
        .replace("_", " ")
        .strip()
        .casefold()
    )