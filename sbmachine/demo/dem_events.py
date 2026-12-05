"""DEM 事件异常局号归局。合法局号原样保留，仅修复缺失、0 与越界值。

`bomb_events.json` 额外按 tick 边界重判局号：pickup/drop 由解析器写成上一局冻结阶段
最后一条状态，tick 常恰等于下一局 start_tick。这种「局号合法但与 tick 边界矛盾」
的行必须归下一局，否则查询端按 round_no 过滤时整条落到旧局，新局开局持包背景丢失。
"""
from __future__ import annotations

import json
import math
from pathlib import Path


_EVENT_FILES = {
    "kills.json": ("tick", ("tick", "round_no", "attacker", "victim")),
    "damages.json": ("tick", ("tick", "round_no", "victim", "attacker")),
    "grenades.json": ("throw_tick", ()),
    "smokes.json": ("start_tick", ()),
    "infernos.json": ("start_tick", ()),
    "flashes.json": ("tick", ()),
    "fired.json": ("tick", ()),
    "equips.json": ("tick", ()),
    "bomb_events.json": ("tick", ("tick", "round_no", "event")),
}


def _finite_int(value: object) -> int | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number) or not number.is_integer():
        return None
    return int(number)


def _round_interval(bounds: list[tuple[int, int, int]], tick: int) -> int:
    return next((round_no for start, end, round_no in bounds if start <= tick < end), 0)


def _round_bounds(parsed_dir: Path) -> list[tuple[int, int, int]]:
    rounds = json.loads((parsed_dir / "rounds.json").read_text(encoding="utf-8"))
    bounds = []
    for round_meta in rounds if isinstance(rounds, list) else []:
        if not isinstance(round_meta, dict):
            continue
        start_tick = _finite_int(round_meta.get("start_tick"))
        end_tick = _finite_int(round_meta.get("end_tick"))
        round_no = _finite_int(round_meta.get("round_no"))
        if start_tick is None or end_tick is None or round_no is None or start_tick > end_tick:
            continue
        bounds.append((start_tick, end_tick, round_no))
    bounds.sort(key=lambda item: (item[0], item[1]))
    return bounds


def _assign_rows(rows: list, tick_key: str, bounds: list[tuple[int, int, int]]) -> list[dict]:
    valid_rounds = {round_no for _, _, round_no in bounds}
    assigned = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        tick = _finite_int(row.get(tick_key))
        if tick is None:
            continue
        round_no = _finite_int(row.get("round_no"))
        if round_no not in valid_rounds or round_no == 0:
            round_no = _round_interval(bounds, tick)
        if round_no > 0 and round_no in valid_rounds:
            row["round_no"] = round_no
            assigned.append(row)
    return assigned


def _rebound_by_tick(rows: list[dict], tick_key: str, bounds: list[tuple[int, int, int]]) -> list[dict]:
    """在既有 repair 之后按 tick 边界再判一次局号，返回被改判的行。

    用于 bomb_events.json：解析器写 pickup/drop 时取的是冻结阶段最后一条状态，tick 常
    恰等于下一局 start_tick，行内 round_no 却是旧局号。这类行必须归下一局，否则查询端
    按 round_no 过滤会把新局的开局持包背景整条留给旧局。区间左闭右开，tick 恰等于
    start_tick 归下一局。tick 不落在任何区间（赛前热身、局末下包 tick 等边界外）的行
    保持既有 repair 的结果，不因重判而丢行。
    """
    valid_rounds = {round_no for _, _, round_no in bounds}
    rebound = []
    for row in rows:
        tick = _finite_int(row.get(tick_key))
        if tick is None:
            continue
        round_no = _round_interval(bounds, tick)
        if round_no <= 0 or round_no not in valid_rounds:
            continue
        if _finite_int(row.get("round_no")) != round_no:
            row["round_no"] = round_no
            rebound.append(row)
    return rebound


def _assign_snapshots(rows: list, bounds: list[tuple[int, int, int]]) -> list[dict]:
    valid_rounds = {round_no for _, _, round_no in bounds}
    assigned = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        tick = _finite_int(row.get("event_tick"))
        if tick is None:
            continue
        round_no = _finite_int(row.get("event_round", row.get("round_no")))
        if round_no not in valid_rounds or round_no == 0:
            round_no = _round_interval(bounds, tick)
        if round_no > 0 and round_no in valid_rounds:
            row["event_round"] = round_no
            assigned.append(row)
    return assigned


def assign_demo_event_rounds(parsed_dir: Path) -> dict[str, dict[str, int]]:
    """在 demo 发布前修正异常局号；无法归局的单条事件丢弃并在原文件内计数。"""
    parsed_dir = Path(parsed_dir)
    bounds = _round_bounds(parsed_dir)
    if not bounds:
        raise ValueError("rounds.json has no usable round tick intervals")
    dropped: dict[str, int] = {}
    rebound: dict[str, int] = {}
    for name, (tick_key, required_keys) in _EVENT_FILES.items():
        path = parsed_dir / name
        if not path.is_file():
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, list):
            continue
        complete = [
            row for row in payload
            if isinstance(row, dict) and all(key in row for key in required_keys)
        ]
        assigned = _assign_rows(complete, tick_key, bounds)
        # bomb_events.json 的局号还要按 tick 边界再判一次：解析器给的是冻结阶段的状态
        # 标签，跨回合开局 pickup 的 tick 恰等于下一局 start_tick 却仍写旧局号，只修
        # 缺失/0/越界不足。此处只改这类与区间矛盾的行，其余行内容不动。
        if name == "bomb_events.json":
            rebound[name] = len(_rebound_by_tick(assigned, tick_key, bounds))
        dropped[name] = len(payload) - len(assigned)
        path.write_text(
            json.dumps(assigned, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    snapshots_path = parsed_dir / "event_snapshots.json"
    if snapshots_path.is_file():
        snapshots = json.loads(snapshots_path.read_text(encoding="utf-8"))
        if isinstance(snapshots, list):
            assigned = _assign_snapshots(snapshots, bounds)
            dropped["event_snapshots.json"] = len(snapshots) - len(assigned)
            snapshots_path.write_text(
                json.dumps(assigned, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )

    return {"dropped": dropped, "rebound": rebound}
