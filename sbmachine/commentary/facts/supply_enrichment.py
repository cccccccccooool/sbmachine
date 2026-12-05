"""P3A 供给侧 payload 富化：点位中文名、分区人数、站位码与局首局型事实。

只给已发布事实的 payload 加字段，不改既有事实的 kind/fact_id/established_at_sec；
按本单新增的局型与局终比分事实独立发布。地图模板仅用于标签审计；
没有人工复核的拓扑边不参与空间关系判断。
"""
from __future__ import annotations

import hashlib
import json
from typing import Any

from sbmachine.common import PROJECT_ROOT


def _map_template(map_name: str) -> dict[str, Any]:
    safe = "".join(ch for ch in str(map_name).lower() if ch.isalnum() or ch in "_-")
    path = PROJECT_ROOT / "database" / "maps" / f"{safe}.json"
    if not path.is_file():
        return {}
    try:
        template = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return template if isinstance(template, dict) else {}


def callout_dictionary_sha256(map_name: str) -> str:
    template = _map_template(map_name)
    return hashlib.sha256(json.dumps(template, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def enrich_location_payload(payload: dict, labels: dict[str, str], areas: dict[str, str]) -> None:
    """只通过生产字典补名称；无中文名保留可确定分区。"""
    for key, value in list(payload.items()):
        if key.endswith("callout") and isinstance(value, str):
            if value in labels:
                payload[f"{key}_zh"] = labels[value]
            area = areas.get(value)
            if area:
                payload["area" if key == "callout" else f"{key}_area"] = area
        elif isinstance(value, dict):
            enrich_location_payload(value, labels, areas)
        elif isinstance(value, list):
            for item in value:
                if isinstance(item, dict):
                    enrich_location_payload(item, labels, areas)


def load_callout_labels(map_name: str) -> dict[str, str]:
    callouts = _map_template(map_name).get("callouts")
    if not isinstance(callouts, dict):
        return {}
    return {
        str(name): str(node.get("zh") or "")
        for name, node in callouts.items()
        if isinstance(node, dict) and str(node.get("zh") or "").strip()
    }


def load_callout_areas(map_name: str) -> dict[str, str]:
    callouts = _map_template(map_name).get("callouts")
    if not isinstance(callouts, dict):
        return {}
    return {
        str(name): str(node.get("area") or "").strip()
        for name, node in callouts.items()
        if isinstance(node, dict) and str(node.get("area") or "").strip()
    }


STYLE_LABELS = {
    "pistol": "手枪局",
    "eco": "经济局",
    "force": "强起",
    "half": "半起",
    "full": "长枪局",
}
ZONE_CODE_NAMES = {"A区": "A", "B区": "B", "中路": "中", "A小道": "A小",
                  "警家": "警家", "匪家": "匪家"}
_CHINESE_DIGITS = "零一二三四五六七八九十"


def _buy_label(bank: int | None, spend: int | None, players: int | None = None) -> str:
    """阈值是单人口径；传入的 bank/spend 是全队合计，先按人数归一再判读。"""
    if bank is None or spend is None or players is None or players <= 0:
        return "unknown"
    per_bank, per_spend = bank / players, spend / players
    if per_bank <= 2000 and per_spend <= 1000:
        return "eco"
    if per_spend >= 4000:
        return "full"
    if per_spend >= 1500 and per_bank <= 3500:
        return "force"
    return "half"


def _is_pistol_round(demo_round_no: int | None, regular_half_rounds: int | None) -> bool:
    """上下半场首局：赛制给了半场局数就照赛制，否则只认解析层已知的 1/13。"""
    if demo_round_no is None:
        return False
    if regular_half_rounds is not None and regular_half_rounds > 0:
        return demo_round_no in (1, regular_half_rounds + 1)
    return demo_round_no in (1, 13)


def zone_code(zone_counts: dict[str, dict[str, int]], side: str) -> str:
    """把某侧分区人数写成「三A两B」形态；计数以人为单位，零人不写。"""
    parts = []
    for zone, sides in zone_counts.items():
        count = int(sides.get(side, 0))
        if count <= 0:
            continue
        digit = _CHINESE_DIGITS[count] if count < len(_CHINESE_DIGITS) else str(count)
        parts.append(f"{digit}{ZONE_CODE_NAMES.get(zone, zone)}")
    return "".join(parts)


def _enrich_economy(payload: dict[str, Any], sibling_values: dict[str, int],
                     players: int | None, demo_round_no: int | None,
                     regular_half_rounds: int | None) -> str | None:
    """挂回单条经济事实的标签，返回本方局型 key（供方-局成品事实聚合）。"""
    if payload.get("context_phase") != "round_start_economy":
        return None
    field = str(payload.get("field") or "")
    side = str(payload.get("side") or "")
    if not side or not field.startswith(f"{side.lower()}_") or "value" not in payload:
        return None
    metric = field[len(side) + 1:]
    if metric not in {"money", "money_spent_this_round"}:
        return None
    bank = sibling_values.get(f"{side.lower()}_money") if metric != "money" else int(payload["value"])
    spend = sibling_values.get(f"{side.lower()}_money_spent_this_round") if metric != "money_spent_this_round" else int(payload["value"])
    style = "pistol" if _is_pistol_round(demo_round_no, regular_half_rounds) else _buy_label(bank, spend, players)
    payload["buy_label"] = style
    return style


def _enrich_snapshot(payload: dict[str, Any], labels: dict[str, str], areas: dict[str, str]) -> None:
    """按字典给快照选手补中文点位，并保留分区计数供下游聚合（不再写重复的 callout_counts）。"""
    if payload.get("context_phase") != "state_snapshot":
        return
    players = payload.get("players")
    if not isinstance(players, list):
        return
    by_zone: dict[str, dict[str, int]] = {}
    for player in players:
        if not isinstance(player, dict):
            continue
        callout = str(player.get("callout") or "")
        side = str(player.get("side") or "").upper()
        if callout and callout in labels:
            player["callout_zh"] = labels[callout]
        if callout and side in {"CT", "T"}:
            zone = areas.get(callout)
            if zone:
                by_zone.setdefault(zone, {"CT": 0, "T": 0})[side] += 1
    if areas and by_zone:
        payload["zone_counts"] = by_zone
    payload.pop("callout_counts", None)


def _buy_style_fact(stream: dict, styles: dict[str, str]) -> dict | None:
    """把已确认的双方局型聚合成一条 state，供写手直接引用。"""
    if not styles:
        return None
    start = next((fact for fact in stream.get("facts") or []
                  if (fact.get("payload") or {}).get("context_phase") == "round_start_economy"), None)
    if start is None:
        return None
    new_id = f"{stream['round_id']}_buy_style"
    payload = {"context_phase": "round_buy_style", "rule_id": "round_buy_style",
               "arrival_marker": "round_start_arrival"}
    for side in ("CT", "T"):
        style = styles.get(side)
        if style is None:
            continue
        payload[f"{side.lower()}_style"] = style
        payload[f"{side.lower()}_style_zh"] = STYLE_LABELS.get(style, "")
    return {
        "fact_id": new_id, "kind": "state",
        "event_tick": int(start["event_tick"]),
        "established_at_sec": float(start["established_at_sec"]),
        "observed_at_sec": None,
        "valid_until_sec": start.get("valid_until_sec"),
        "payload": payload,
        "depends_on": [start["fact_id"]],
        "evidence_ref": f"round_buy_style:{stream['round_id']}",
    }


def enrich_round_facts(payload: list[dict], map_name: str, *,
                       regular_half_rounds: int | None = None) -> dict[str, int]:
    """就地富化已发布事实的 payload，返回本次补写的字段数与新增事实数。"""
    labels = load_callout_labels(map_name)
    areas = load_callout_areas(map_name)
    changed = 0
    added_facts = 0
    for entry in payload:
        stream = entry.get("round_fact_stream") if isinstance(entry, dict) else None
        if not isinstance(stream, dict):
            continue
        facts = [fact for fact in stream.get("facts") or [] if isinstance(fact, dict)]
        economy_values: dict[str, int] = {}
        economy_players: dict[str, int] = {}
        for fact in facts:
            fact_payload = fact.get("payload")
            if not isinstance(fact_payload, dict) or fact_payload.get("context_phase") != "round_start_economy":
                continue
            # 兼容新合并经济形态（ct_money/ct_spent/t_money/t_spent）与历史拆分形态。
            for side_key in ("CT", "T"):
                prefix = side_key.lower()
                if isinstance(fact_payload.get(f"{prefix}_money"), int):
                    economy_values[f"{prefix}_money"] = fact_payload[f"{prefix}_money"]
                if isinstance(fact_payload.get(f"{prefix}_spent"), int):
                    economy_values[f"{prefix}_money_spent_this_round"] = fact_payload[f"{prefix}_spent"]
                if isinstance(fact_payload.get(f"{prefix}_players"), int):
                    economy_players[side_key] = fact_payload[f"{prefix}_players"]
            field = str(fact_payload.get("field") or "")
            if field.startswith(("ct_", "t_")) and isinstance(fact_payload.get("value"), int):
                economy_values[field] = fact_payload["value"]
            team_key = fact_payload.get("team_key")
            if isinstance(team_key, list) and team_key:
                economy_players[str(fact_payload.get("side") or "")] = len(team_key)
        demo_round_no = (stream.get("source") or {}).get("demo_round_no")
        styles: dict[str, str] = {}
        for fact in facts:
            fact_payload = fact.get("payload")
            if not isinstance(fact_payload, dict):
                continue
            before = len(fact_payload)
            enrich_location_payload(fact_payload, labels, areas)
            if fact_payload.get("context_phase") == "round_start_economy" and not fact_payload.get("field"):
                for side_key in ("CT", "T"):
                    prefix = side_key.lower()
                    bank = economy_values.get(f"{prefix}_money")
                    spend = economy_values.get(f"{prefix}_money_spent_this_round")
                    style = (
                        "pistol" if _is_pistol_round(demo_round_no, regular_half_rounds)
                        else _buy_label(bank, spend, economy_players.get(side_key) or 5)
                    )
                    if style != "unknown":
                        fact_payload[f"{prefix}_style"] = style
                        fact_payload[f"{prefix}_style_zh"] = STYLE_LABELS.get(style, "")
                        styles[side_key] = style
            else:
                side = str(fact_payload.get("side") or "")
                label = _enrich_economy(fact_payload, economy_values,
                                         economy_players.get(side), demo_round_no, regular_half_rounds)
                if label is not None and side in {"CT", "T"}:
                    styles[side] = label
            if fact_payload.get("context_phase") == "state_snapshot":
                _enrich_snapshot(fact_payload, labels, areas)
                for side in ("CT", "T"):
                    code = zone_code(fact_payload.get("zone_counts") or {}, side)
                    if code:
                        fact_payload[f"{side.lower()}_zone_code"] = code
            changed += len(fact_payload) - before
        style_fact = _buy_style_fact(stream, styles)
        if style_fact is not None:
            stream.setdefault("facts").append(style_fact)
            added_facts += 1
    return {"labels": len(labels), "areas": len(areas),
            "fields_added": changed, "facts_added": added_facts}
