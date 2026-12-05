"""人工战术书的严格编译与实际求值能力检查。

合法空书/未启用仍可继续；损坏的人工配置与未接通语法显式报错。
运行时缺少快照或事件字段由 tactic_facts 记 indeterminate，不阻断 P3。
hint 必填，label 不代替提示；规则命中不限制 B/C 的正常常识解释。
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sbmachine.commentary.facts.utility_projection import normalize_utility_kind

# 哨兵：区分"配置无 tactics 段"（合法未启用）与"节存在但值为 null"
#（C1：null 是节存在且损坏，必须显式失败，不得与缺节混同）。
_MISSING = object()


_SUPPORTED_VERSION = 1
_SIDES = {"T", "CT"}
_KINDS = {"zone_count", "alive_count", "event_count", "bomb_planted"}
_EVENTS = {"utility_throw", "kill", "flash", "bomb_planted", "defuse_started"}

# M3 只登记正式求值器已实现的子集。其余既有语法仍可编译保存，但不能启用。
WIRED_CONDITION_KINDS = frozenset({"alive_count", "bomb_planted", "zone_count", "event_count"})
WIRED_EVENT_FILTERS = {
    "utility_throw": frozenset({"actor_side", "types_any", "window_sec"}),
    "kill": frozenset({"actor_side", "window_sec"}),
    "bomb_planted": frozenset({"window_sec"}),
    "defuse_started": frozenset({"window_sec"}),
}
WIRED_UTILITY_TYPES = frozenset({"smoke", "molotov", "flash", "he", "decoy"})


class TacticBookError(ValueError):
    """规则书输入错误：启用状态下必须显式暴露，绝不静默回退空集。"""


@dataclass(frozen=True)
class CompiledTactic:
    rule_id: str
    label: str
    hint: str
    side: str
    scene: tuple[str, ...] | None
    time_window_sec: tuple[float, float] | None
    when: tuple[dict[str, Any], ...]
    priority: int


@dataclass(frozen=True)
class CompiledTacticBook:
    map_name: str
    tactics: tuple[CompiledTactic, ...] = ()


def require_wired_tactic(tactic: CompiledTactic) -> None:
    """resolver 与求值器共用能力表；不能只放开 condition kind 而忽略子语法。"""
    prefix = f"rule {tactic.rule_id!r}: "
    if tactic.scene is not None or tactic.time_window_sec is not None:
        raise TacticBookError(prefix + "scene/time_window_sec qualifiers are not wired")
    for condition in tactic.when:
        kind = condition["kind"]
        if kind not in WIRED_CONDITION_KINDS:
            raise TacticBookError(prefix + f"condition kind {kind!r} is not wired")
        if kind != "event_count":
            continue
        event = condition["event"]
        filters = WIRED_EVENT_FILTERS.get(event)
        if filters is None:
            raise TacticBookError(
                prefix + f"event {event!r} is not wired; flash throws do not prove blinding"
            )
        unsupported = set(condition) - {"kind", "event", "count"} - filters
        if unsupported:
            raise TacticBookError(
                prefix + f"event {event!r} filters {sorted(unsupported)} are not wired "
                f"(supported: {sorted(filters)})"
            )
        if "window_sec" in condition:
            window = condition["window_sec"]
            if not _is_number(window) or window < 0.001 or window != round(window, 3):
                raise TacticBookError(
                    prefix + "event_count.window_sec must be >= 0.001 in millisecond steps"
                )
        if "types_any" in condition:
            types = {normalize_utility_kind(value) for value in condition["types_any"]}
            if not types.issubset(WIRED_UTILITY_TYPES):
                raise TacticBookError(
                    prefix + f"utility types {sorted(types - WIRED_UTILITY_TYPES)} are not wired"
                )


def _is_number(value: object) -> bool:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(float(value))
    except (ValueError, OverflowError):
        return False


def _valid_count(value: object) -> bool:
    if not isinstance(value, list) or len(value) != 2:
        return False
    lower, upper = value
    if not _is_number(lower) or lower < 0:
        return False
    return upper is None or (_is_number(upper) and upper >= lower)


def _valid_bbox(value: object) -> bool:
    if not isinstance(value, dict) or set(value) != {"x", "y", "z"}:
        return False
    for axis in ("x", "y", "z"):
        bounds = value.get(axis)
        if not isinstance(bounds, list) or len(bounds) != 2:
            return False
        if not _is_number(bounds[0]) or not _is_number(bounds[1]) or bounds[0] > bounds[1]:
            return False
    return True


def _valid_zone(value: object) -> bool:
    if not isinstance(value, dict) or len(value) != 1:
        return False
    if "callouts_any" in value:
        callouts = value["callouts_any"]
        return isinstance(callouts, list) and bool(callouts) and all(isinstance(item, str) and item for item in callouts)
    return "bbox" in value and _valid_bbox(value["bbox"])


def _valid_condition(condition: object) -> bool:
    if not isinstance(condition, dict) or condition.get("kind") not in _KINDS:
        return False
    kind = condition["kind"]
    if kind == "zone_count":
        return (
            set(condition) == {"kind", "side", "zone", "count"}
            and condition.get("side") in _SIDES
            and _valid_zone(condition.get("zone"))
            and _valid_count(condition.get("count"))
        )
    if kind == "alive_count":
        return (
            set(condition) == {"kind", "side", "count"}
            and condition.get("side") in _SIDES
            and _valid_count(condition.get("count"))
        )
    if kind == "bomb_planted":
        return set(condition) == {"kind", "value"} and isinstance(condition.get("value"), bool)

    allowed = {"kind", "event", "actor_side", "actor_zone", "types_any", "destination_bbox", "window_sec", "count"}
    if not set(condition).issubset(allowed) or set(condition) != {"kind", "event", "count"} | (set(condition) & {"actor_side", "actor_zone", "types_any", "destination_bbox", "window_sec"}):
        return False
    if condition.get("event") not in _EVENTS or not _valid_count(condition.get("count")):
        return False
    if "actor_side" in condition and condition["actor_side"] not in _SIDES:
        return False
    if "actor_zone" in condition and not _valid_zone(condition["actor_zone"]):
        return False
    if "types_any" in condition:
        values = condition["types_any"]
        if not isinstance(values, list) or not values or not all(isinstance(item, str) and item for item in values):
            return False
    if "destination_bbox" in condition and not _valid_bbox(condition["destination_bbox"]):
        return False
    if "window_sec" in condition and (not _is_number(condition["window_sec"]) or condition["window_sec"] < 0):
        return False
    return True


def _compile_tactic(raw: object, index: int) -> CompiledTactic:
    """编译单条规则；任何格式错误抛 TacticBookError（含规则定位与原因）。"""
    where = f"tactics[{index}]"
    if not isinstance(raw, dict):
        raise TacticBookError(f"{where}: rule must be an object, got {type(raw).__name__}")
    allowed = {"id", "label", "hint", "side", "scene", "time_window_sec", "when", "priority"}
    unknown = set(raw) - allowed
    if unknown:
        raise TacticBookError(f"{where}: unknown fields {sorted(unknown)}")
    rule_id = raw.get("id")
    if not isinstance(rule_id, str) or not rule_id:
        raise TacticBookError(f"{where}: 'id' must be a non-empty string")
    where = f"{where} ({rule_id})"
    label = raw.get("label")
    if not isinstance(label, str) or not label:
        raise TacticBookError(f"{where}: 'label' must be a non-empty string")
    side = raw.get("side")
    if side not in _SIDES:
        raise TacticBookError(f"{where}: 'side' must be one of {sorted(_SIDES)}, got {side!r}")
    priority = raw.get("priority")
    if not isinstance(priority, int) or isinstance(priority, bool):
        raise TacticBookError(f"{where}: 'priority' must be an int, got {priority!r}")
    # hint 必填（M6-A）：label 是管理名称，不能自动作为已授权提示。
    hint = raw.get("hint")
    if not isinstance(hint, str) or not hint:
        raise TacticBookError(
            f"{where}: 'hint' is required and must be a non-empty string; "
            "label is a management name and must not silently fill the hint"
        )
    when = raw.get("when")
    if not isinstance(when, list) or not when:
        raise TacticBookError(f"{where}: 'when' must be a non-empty list of conditions")
    compiled_when: list[dict[str, Any]] = []
    for cond_index, condition in enumerate(when):
        if not _valid_condition(condition):
            raise TacticBookError(f"{where}.when[{cond_index}]: invalid condition {condition!r}")
        compiled_when.append(dict(condition))
    scene_value = raw.get("scene")
    if scene_value is not None and (
        not isinstance(scene_value, list)
        or not scene_value
        or not all(isinstance(item, str) and item for item in scene_value)
    ):
        raise TacticBookError(f"{where}: 'scene' must be a non-empty list of strings")
    time_value = raw.get("time_window_sec")
    if time_value is not None and (
        not isinstance(time_value, list)
        or len(time_value) != 2
        or not all(_is_number(item) for item in time_value)
        or time_value[0] > time_value[1]
    ):
        raise TacticBookError(f"{where}: 'time_window_sec' must be [start, end] with start <= end")
    return CompiledTactic(
        rule_id=rule_id,
        label=label,
        hint=hint,
        side=side,
        scene=tuple(scene_value) if scene_value is not None else None,
        time_window_sec=(float(time_value[0]), float(time_value[1])) if time_value is not None else None,
        when=tuple(compiled_when),
        priority=priority,
    )


def compile_tactic_book(map_name: str, source: object) -> CompiledTacticBook:
    """将单图 JSON 编译为只读规则；任何格式错误抛 TacticBookError。

    空 tactics=[] 是合法编译结果，也可合法启用，不新增无规则禁说门禁。
    """
    if not isinstance(map_name, str) or not map_name:
        raise TacticBookError(f"map_name must be a non-empty string, got {map_name!r}")
    if not isinstance(source, dict):
        raise TacticBookError(f"tactic book for {map_name!r} must be a JSON object")
    if set(source) != {"version", "map", "tactics"}:
        raise TacticBookError(
            f"tactic book for {map_name!r}: top-level fields must be exactly "
            f"version/map/tactics, got {sorted(source)}"
        )
    if source.get("version") != _SUPPORTED_VERSION:
        raise TacticBookError(
            f"tactic book for {map_name!r}: version must be {_SUPPORTED_VERSION}, "
            f"got {source.get('version')!r}"
        )
    if source.get("map") != map_name:
        raise TacticBookError(
            f"tactic book map mismatch: file declares {source.get('map')!r}, expected {map_name!r}"
        )
    raw_tactics = source.get("tactics")
    if not isinstance(raw_tactics, list):
        raise TacticBookError(f"tactic book for {map_name!r}: 'tactics' must be a list")
    tactics = [_compile_tactic(raw, index) for index, raw in enumerate(raw_tactics)]
    ids = [tactic.rule_id for tactic in tactics]
    if len(set(ids)) != len(ids):
        duplicated = sorted({rule_id for rule_id in ids if ids.count(rule_id) > 1})
        raise TacticBookError(f"tactic book for {map_name!r}: duplicate rule ids {duplicated}")
    return CompiledTacticBook(map_name=map_name, tactics=tuple(tactics))


def load_tactic_book(
    map_name: str,
    *,
    database_root: Path | None = None,
) -> CompiledTacticBook:
    """只从 ``database/tactics/<map>.json`` 读取并编译（单一语义）。

    2026-09-16 用户裁定（authorization-tactic-book-auto-create）：enabled=true
    且书缺失 → 自动创建合法空书并按"该图暂无战术规则"继续，非错误；坏 JSON、
    非法语法仍抛 TacticBookError。合法"未启用"由 resolve_tactic_book 的
    tactics.enabled 开关控制。文件名以 demo_meta.json 的 map_name 为准
    （如 de_dust2），不是 P2 产物的显示名（如 Dust2）。注意本函数在缺文件时
    产生写盘副作用（database_root 下建空书）——测试传临时 database_root
    即在临时目录内创建，不污染真库。
    """
    if not isinstance(map_name, str) or not map_name or Path(map_name).name != map_name:
        raise TacticBookError(f"invalid map name: {map_name!r}")
    root = database_root or Path(__file__).resolve().parents[3] / "database"
    path = root / "tactics" / f"{map_name}.json"
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {"version": _SUPPORTED_VERSION, "map": map_name, "tactics": []},
                ensure_ascii=False, indent=2,
            ) + "\n",
            encoding="utf-8",
        )
    try:
        source = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise TacticBookError(f"tactic book unreadable: {path} ({exc})") from exc
    except json.JSONDecodeError as exc:
        raise TacticBookError(f"tactic book is not valid JSON: {path}") from exc
    return compile_tactic_book(map_name, source)


def resolve_tactic_book(
    map_name: str,
    rules: dict | None,
    *,
    database_root: Path | None = None,
) -> CompiledTacticBook | None:
    """M6 唯一启用入口：cs_game_rules.tactics.enabled 决定是否加载规则书。

    - 配置无 tactics 段 → None（合法未启用，不运行战术匹配）；
    - tactics 段存在但不是对象（列表/布尔/字符串/null 等）→ TacticBookError
      （C1：节损坏与未启用必须区分，不得伪装 disabled 的成功产物）；
    - tactics 段存在但缺 enabled 或 enabled 非布尔 → TacticBookError
      （配置损坏如实暴露）；
    - enabled=false → None（合法未启用）；
    - enabled=true → 加载；书缺失时自动创建空书（2026-09-16 用户裁定，
      authorization-tactic-book-auto-create），空书=该图暂无规则、一律放行
      （含自动创建与手写留空，重跑同素材不再断链）；未接通条件/事件过滤器或规则级限定仍由 require_wired_tactic
      显式拒绝；运行时缺证据不是配置错误。
    """
    raw_config = (rules or {}).get("tactics", _MISSING)
    if raw_config is _MISSING:
        return None
    if not isinstance(raw_config, dict):
        raise TacticBookError(
            f"cs_game_rules.json: tactics section must be an object, got "
            f"{type(raw_config).__name__} ({raw_config!r}); a malformed section is "
            "an explicit error, not 'disabled'"
        )
    tactics_config = raw_config
    if "enabled" not in tactics_config:
        raise TacticBookError(
            "cs_game_rules.json: tactics section exists but tactics.enabled is missing"
        )
    enabled = tactics_config.get("enabled")
    if not isinstance(enabled, bool):
        raise TacticBookError(
            f"cs_game_rules.json: tactics.enabled must be a bool, got {enabled!r}"
        )
    if not enabled:
        return None
    book = load_tactic_book(map_name, database_root=database_root)
    for tactic in book.tactics:
        require_wired_tactic(tactic)
    return book
