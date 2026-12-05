"""回合库存视图（MVP-S2）：由解析器 inventory.json 的「冻结结束初始状态＋变化记录」建回合视图。

数据源只有解析器 `inventory.json`（每名选手冻结结束时一行＋其后每次变化一行：
`tick` / `round_no` / `steamid` / `items` / `flash_count`）。旧解析件没有这个文件
（DemoQuery 读出空列表），本模块一律返回 None/空字典，调用方据此不写任何字段，
行为与 S0 完全一致——**不回退到 active_weapon 猜背包**：实测该列只是「当前手持」，
道具余量与双闪数量在旧件里不可得（见 s2-measurement.md §3/§4）。

纪律（sol 裁决单三）：
- 库存是「状态量」，只并入既有回合开始标记与既有快照事实的 payload；
  每次库存变化都另发一条 kind=state 会白送免费事实，本模块不提供这种出口；
- `items` 缺键（解析器判为未知）与空列表（确实没东西）必须区分：缺键的选手不
  参与计数，不按 0 计；`flash_count` 缺键同理；
- 双闪数量取 `flash_count`，不数 `items` 里 Flashbang 的条数（那只表示「有闪光」）。
"""
from __future__ import annotations

from typing import Any

# 解析器 items 里的道具名（Equipment.Type.String()）→ 事实层道具种类。
UTILITY_ITEM_KINDS = {
    "Flashbang": "flash",
    "Smoke Grenade": "smoke",
    "HE Grenade": "he",
    "Molotov": "molotov",
    "Incendiary Grenade": "incendiary",
    "Decoy Grenade": "decoy",
}

BOMB_ITEM = "C4"
AWP_ITEM = "AWP"


def _int_or_none(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def inventory_rows(demo, round_no: int) -> list[dict]:
    """本回合库存变化流（按 tick 稳定升序）；无 inventory 能力时返回 []。"""
    query = getattr(demo, "inventory_in_round", None)
    if not callable(query):
        return []
    try:
        rows = query(round_no) or []
    except (IndexError, ValueError, TypeError):
        return []
    return [row for row in rows if isinstance(row, dict)]


def loadout_at(demo, round_no: int, tick: int) -> dict[str, dict] | None:
    """截至 tick 可知的每名选手库存（steamid → {items, flash_count, tick}）。

    取「tick ≤ 目标」的最后一行为准（变化流本身就是全量快照行，不是增量），
    因此同一 tick 的多行只按文件顺序取最后一条。本回合无库存记录时返回 None
    （与「所有人都空背包」严格区分）。
    """
    rows = inventory_rows(demo, round_no)
    if not rows:
        return None
    target = int(tick)
    latest: dict[str, dict] = {}
    for row in rows:
        row_tick = _int_or_none(row.get("tick"))
        steamid = str(row.get("steamid") or "").strip()
        if row_tick is None or not steamid or row_tick > target:
            continue
        items = row.get("items")
        latest[steamid] = {
            "items": tuple(str(item) for item in items) if isinstance(items, list) else None,
            "flash_count": _int_or_none(row.get("flash_count")),
            "tick": row_tick,
        }
    return latest or None


def utility_counts(items: tuple[str, ...] | None, flash_count: int | None) -> dict[str, int] | None:
    """单人道具数量：闪光取 flash_count，其余按 items 出现次数；items 未知时返回 None。

    闪光条目在 items 里只出现一次（表示「有闪光」），真实颗数在 flash_count；
    缺 flash_count 时闪光不计（不按 1 补，也不按 0 断言）。
    """
    if items is None:
        return None
    counts: dict[str, int] = {}
    for item in items:
        kind = UTILITY_ITEM_KINDS.get(item)
        if kind is None or kind == "flash":
            continue
        counts[kind] = counts.get(kind, 0) + 1
    if flash_count is not None and flash_count > 0:
        counts["flash"] = int(flash_count)
    return counts


def utility_total(counts: dict[str, int] | None) -> int | None:
    if counts is None:
        return None
    return int(sum(counts.values()))


def _side_of(steamid: str, side_by_steamid: dict[str, str]) -> str | None:
    side = str(side_by_steamid.get(steamid) or "").strip().upper()
    return side if side in ("CT", "T") else None


def round_start_loadout(
    *,
    demo,
    round_no: int,
    freeze_tick: int,
    side_by_steamid: dict[str, str],
    name_by_steamid: dict[str, str],
) -> dict[str, Any] | None:
    """冻结结束时的装载摘要：AWP 持有者、携包者、双方道具总数。

    并入既有回合开始事实的 payload，不另发 state。库存不可得（旧件）时返回 None，
    调用方不写该字段。任一选手 items 未知时，该选手不计入道具总数并把
    `utility_total_complete` 置 False——不拿部分和冒充全队余量。
    """
    state = loadout_at(demo, round_no, freeze_tick)
    if not state:
        return None
    awp_holders: list[str] = []
    bomb_carrier = ""
    totals: dict[str, int] = {"CT": 0, "T": 0}
    complete = True
    for steamid, entry in sorted(state.items()):
        items = entry["items"]
        if items is None:
            complete = False
            continue
        side = _side_of(steamid, side_by_steamid)
        name = str(name_by_steamid.get(steamid) or "")
        if side is None:
            complete = False
            continue
        if AWP_ITEM in items and name:
            awp_holders.append(name)
        if BOMB_ITEM in items and name:
            bomb_carrier = name
        counts = utility_counts(items, entry["flash_count"])
        total = utility_total(counts)
        if total is None:
            complete = False
            continue
        totals[side] += total
    payload: dict[str, Any] = {
        "source": "inventory.json",
        "tick": int(freeze_tick),
        "utility_total": {"CT": int(totals["CT"]), "T": int(totals["T"])},
        "utility_total_complete": bool(complete),
    }
    if awp_holders:
        payload["awp_holders"] = sorted(awp_holders)
    if bomb_carrier:
        payload["bomb_carrier"] = bomb_carrier
    return payload


def utility_left_by_side(
    *,
    demo,
    round_no: int,
    tick: int,
    side_by_name: dict[str, str],
) -> dict[str, Any] | None:
    """tick 时刻双方剩余道具总数（快照 payload 用）；库存不可得时返回 None。

    只给总数与分种类计数，不给每人背包（快照 payload 已有 players 列表，
    逐人道具会显著增大请求体且当前无消费者）。
    """
    state = loadout_at(demo, round_no, tick)
    if not state:
        return None
    name_by_steamid = {
        str(row.get("steamid") or ""): str(row.get("name") or "")
        for row in getattr(demo, "roster", []) or []
        if isinstance(row, dict)
    }
    totals: dict[str, int] = {"CT": 0, "T": 0}
    by_kind: dict[str, dict[str, int]] = {"CT": {}, "T": {}}
    complete = True
    for steamid, entry in sorted(state.items()):
        side = str(side_by_name.get(name_by_steamid.get(steamid, "")) or "").strip().upper()
        if side not in ("CT", "T"):
            complete = False
            continue
        counts = utility_counts(entry["items"], entry["flash_count"])
        total = utility_total(counts)
        if total is None:
            complete = False
            continue
        totals[side] += total
        for kind, count in (counts or {}).items():
            by_kind[side][kind] = by_kind[side].get(kind, 0) + int(count)
    return {
        "left": {"CT": int(totals["CT"]), "T": int(totals["T"])},
        "by_kind": {side: dict(sorted(values.items())) for side, values in by_kind.items()},
        "complete": bool(complete),
        "source_tick": int(tick),
    }
