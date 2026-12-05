"""规则事实层的确定性武器归一化工具。

把解析器与模板中的武器名归一为比较用的规范形式，供规则身份与规则判定共用。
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