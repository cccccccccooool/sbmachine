"""炸弹携包状态（MVP-S1）：由 bomb_events.json 逐变化写出 kind=state 的背景事实。

数据源只有解析器的 `bomb_events.json`（pickup/drop 逐变化行）与 `rounds.json` 的下包 tick。
旧解析件没有这个文件（DemoQuery 读出空列表），本模块一条事实都不产，行为与 S0 完全一致。

四种情形分别解释，不把一切变化都写成战术「掉包」：
- `round_start_hold`：冻局结束及以前就已持包（开局持有）；
- `death_drop`：携包者死亡导致掉落（drop tick 与该玩家本回合阵亡 tick 对齐）；
- `pickup_after_drop` / `pickup`：接包（前一条正是他人掉落）与正常拾取；
- `planted`：下包，携包状态消失（包在包点上，不再由人携带）。

每条变化一条事实；**每回合首条不带 arrival_marker**（沿 spec 口径：首条只是本局背景，
不算一次新到达），后续变化带 `spatial_arrival`。

事实身份：只用源事件身份，不用回合内序号。来源键 =
回合（stable_fact_id 已含）+ 原始事件 tick + 事件类型 + 参与者身份（优先解析器原生
`steamid`，缺失时退回玩家名）；片段起点前折叠成的局首背景另加显式背景类别。
视频对齐秒数、中文名、payload 文案与输出顺序都不进身份。同一来源行重复出现只保留首条，
真正不同的同 tick 事件靠事件类型/参与者区分。
"""
from __future__ import annotations

from typing import Any

BOMB_CARRIER_PHASE = "bomb_carrier"
BOMB_CARRIER_RULE_ID = "bomb_carrier"
BOMB_CARRIER_ARRIVAL_MARKER = "spatial_arrival"

# drop 与该玩家阵亡 tick 的允许错位：解析器写的是同一帧结束后的状态，只容许 1 tick。
_DEATH_ALIGN_TICKS = 1

_SITUATION_ZH = {
    "round_start_hold": "开局持包",
    "death_drop": "阵亡掉包",
    "pickup_after_drop": "捡包",
    "pickup": "持包",
    "planted": "已下包",
    "dropped": "掉包(原因未知)",
}


def _int_or_none(value: Any) -> int | None:
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _source_identity(row: dict) -> str:
    """参与者身份：优先解析器原生实体标识 steamid，缺失时退回玩家名。"""
    steamid = str(row.get("steamid") or "").strip()
    if steamid:
        return steamid
    return str(row.get("player") or "").strip()


def _source_key(point: dict, *, background: bool) -> str:
    """携包事实来源键：事件类型 + 参与者身份；局首背景另加显式背景类别。

    回合与原始 tick 由 stable_fact_id 拼入，此处不再重复；不用回合内序号、
    视频对齐秒数、situation 派生文案或 payload 显示字段。
    """
    kind = str(point.get("source_event") or "").strip().lower()
    participant = _source_identity(point.get("row") or {})
    category = "bomb_carrier:background" if background else "bomb_carrier"
    return f"{category}:{kind}:{participant}"


def _bomb_events(demo, demo_round_no: int) -> list[dict]:
    """只读本回合 bomb_events；无该方法/无行=旧件，返回空列表。"""
    query = getattr(demo, "bomb_events_in_round", None)
    if not callable(query):
        return []
    rows = [row for row in (query(demo_round_no) or []) if isinstance(row, dict)]
    # 解析器按 tick 顺序写；此处稳定排序只为防御乱序，不改变同 tick 的先后。
    return [row for _, row in sorted(
        enumerate(rows), key=lambda item: (_int_or_none(item[1].get("tick")) or -1, item[0])
    )]


def _death_ticks(demo, demo_round_no: int) -> dict[str, set[int]]:
    deaths: dict[str, set[int]] = {}
    for kill in getattr(demo, "kills_in_round", lambda _n: [])(demo_round_no) or []:
        if not isinstance(kill, dict) or kill.get("is_corpse_shoot"):
            continue
        tick = _int_or_none(kill.get("tick"))
        victim = str(kill.get("victim") or "").strip()
        if tick is None or not victim:
            continue
        deaths.setdefault(victim, set()).add(tick)
    return deaths


def _changes(demo, demo_round_no: int) -> list[dict]:
    """把 bomb_events 解释成携包状态变化点：[(tick, carrier, situation, row)]。"""
    events = _bomb_events(demo, demo_round_no)
    if not events:
        return []
    round_meta = demo.round_by_no(demo_round_no)
    freeze_tick = _int_or_none(round_meta.get("freeze_end_tick", round_meta.get("start_tick")))
    deaths = _death_ticks(demo, demo_round_no)
    changes: list[dict] = []
    previous: dict | None = None
    seen: set[tuple[int, str, str]] = set()
    for row in events:
        tick = _int_or_none(row.get("tick"))
        kind = str(row.get("event") or "").strip().lower()
        player = str(row.get("player") or "").strip()
        if tick is None or not player or kind not in {"pickup", "drop"}:
            continue
        # 同一来源行（tick+事件类型+参与者）重复生成时只保留首条：身份不再带序号，
        # 重复行会拼出同一个 fact_id，必须在生成前去掉。
        source_key = (tick, kind, _source_identity(row))
        if source_key in seen:
            continue
        seen.add(source_key)
        if kind == "pickup":
            if previous is not None and previous["situation"] in {"death_drop", "dropped"} \
                    and previous["player"] != player:
                situation = "pickup_after_drop"
            elif freeze_tick is not None and tick <= freeze_tick:
                situation = "round_start_hold"
            else:
                situation = "pickup"
            carrier = player
        else:
            death_near = any(abs(tick - death) <= _DEATH_ALIGN_TICKS for death in deaths.get(player, set()))
            situation = "death_drop" if death_near else "dropped"
            carrier = ""
        changes.append({"tick": tick, "carrier": carrier, "player": player,
                        "situation": situation, "source_event": kind, "row": row})
        previous = changes[-1]
    return changes


def bomb_carrier_at(demo, demo_round_no: int, tick: int) -> str | None:
    """tick 时刻的携包者名字；None=未知（无 bomb_events、包已掉落/已下或下包之后）。

    只读解析器变化流，不做推断：未持包与未知在这里同为 None，调用方不得据此
    声称「无人携包」以外的结论。
    """
    events = _bomb_events(demo, demo_round_no)
    if not events:
        return None
    round_meta = demo.round_by_no(demo_round_no)
    plant_tick = _int_or_none(round_meta.get("bomb_planted_tick"))
    if plant_tick is not None and int(tick) >= plant_tick:
        return None
    carrier: str | None = None
    for row in events:
        event_tick = _int_or_none(row.get("tick"))
        if event_tick is None or event_tick > int(tick):
            break
        kind = str(row.get("event") or "").strip().lower()
        player = str(row.get("player") or "").strip()
        if not player:
            continue
        if kind == "pickup":
            carrier = player
        elif kind == "drop" and carrier == player:
            carrier = None
    return carrier


def bomb_carrier_states(
    *,
    demo,
    demo_round_no: int,
    demo_sha256: str,
    align,
    video_range: dict[str, float],
) -> list[dict]:
    """本回合携包状态事实（kind=state，payload.context_phase=bomb_carrier）。

    无 bomb_events 行 → 空列表（旧件零影响）。片段起点前已成立的变化折成一条
    「片段起点时已成立」的背景状态；片段范围外（含片段末之后）的变化不发布。
    """
    changes = _changes(demo, demo_round_no)
    if not changes:
        return []
    from sbmachine.commentary.facts.round_facts import stable_fact_id

    start_sec = float(video_range["start_sec"])
    end_sec = float(video_range["end_sec"])
    points: list[dict] = []
    for change in changes:
        at = round(float(align.to_video_time(change["tick"])), 3)
        points.append({**change, "at_sec": at})
    round_meta = demo.round_by_no(demo_round_no)
    freeze_tick = _int_or_none(round_meta.get("freeze_end_tick")) or _int_or_none(round_meta.get("start_tick"))
    plant_tick = _int_or_none(round_meta.get("bomb_planted_tick"))
    plant_sec = round(float(align.to_video_time(plant_tick)), 3) if plant_tick is not None else None
    points.sort(key=lambda item: (item["at_sec"], item["tick"]))

    # MVP4 瘦身去抖：冻局结束前与片段起点前的反复扔接包折叠为唯一初始持包者；
    # 活局中 3 秒内连续非阵亡传包抖动只留最终落手者（阵亡掉包始终保留）；下包截止由 bomb_plant 承载。
    raw_published: list[dict] = []
    background: dict | None = None
    for point in points:
        if point["at_sec"] >= end_sec:
            break
        if plant_sec is not None and point["at_sec"] >= plant_sec - 1e-6:
            break
        if point["at_sec"] < start_sec or (freeze_tick is not None and int(point["tick"]) <= freeze_tick):
            background = point
            continue
        raw_published.append(point)
    published: list[dict] = []
    if background is not None:
        bg_at = max(start_sec, float(background["at_sec"])) if background["at_sec"] >= start_sec else start_sec
        bg_sit = "round_start_hold" if background.get("carrier") else str(background["situation"])
        published.append({**background, "at_sec": round(bg_at, 3), "situation": bg_sit, "background": True})
    for point in raw_published:
        sit = str(point["situation"])
        if (published and sit != "death_drop"
                and str(published[-1]["situation"]) != "death_drop"
                and float(point["at_sec"]) - float(published[-1]["at_sec"]) < 3.0):
            # 3 秒内传包抖动覆盖前一条瞬态，保留最初背景位置或落手后最终持包者。
            if published[-1].get("background") and point.get("carrier"):
                published[-1] = {**point, "at_sec": published[-1]["at_sec"], "situation": "round_start_hold", "background": True}
            else:
                published[-1] = point
            continue
        published.append(point)
    # 过滤无效无持包者的纯背景（例如冻局内刚好处于 dropped 瞬间又没人接）
    published = [p for p in published if p.get("carrier") or str(p.get("situation")) in {"death_drop", "dropped"}]

    facts: list[dict] = []
    cutoff_end = min(end_sec, plant_sec) if (plant_sec is not None and plant_sec > start_sec) else end_sec
    for index, point in enumerate(published):
        situation = str(point["situation"])
        payload: dict[str, Any] = {
            "context_phase": BOMB_CARRIER_PHASE,
            "rule_id": BOMB_CARRIER_RULE_ID,
            "situation": situation,
            "situation_zh": _SITUATION_ZH.get(situation, situation),
        }
        if point.get("carrier"):
            payload["carrier"] = point["carrier"]
        elif point.get("player") and situation in {"death_drop", "dropped"}:
            payload["carrier"] = point["player"]
        row = point.get("row") or {}
        callout = row.get("callout")
        if isinstance(callout, str) and callout.strip():
            payload["callout"] = callout.strip()
        if index > 0:
            # 每回合首条只是背景，不带到达标记（spec：the first of a round without a marker）。
            payload["arrival_marker"] = BOMB_CARRIER_ARRIVAL_MARKER
        valid_until = (
            float(published[index + 1]["at_sec"]) if index + 1 < len(published) else cutoff_end
        )
        facts.append({
            "fact_id": stable_fact_id(
                demo_sha256, demo_round_no, "state", int(point["tick"]),
                _source_key(point, background=bool(point.get("background"))),
            ),
            "kind": "state",
            "event_tick": int(point["tick"]),
            "established_at_sec": round(float(point["at_sec"]), 3),
            "observed_at_sec": None,
            "valid_until_sec": round(max(float(point["at_sec"]), valid_until), 3),
            "payload": payload,
            "depends_on": [],
            "evidence_ref": f"bomb_events:{demo_round_no}:{int(point['tick'])}",
        })
    return facts
