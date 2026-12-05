"""P3A 在线视觉供给：按 3 秒网格抽帧、调用云端 VLM、加工为 visual_desc 状态事实。

DEM 决定事件、成立时间与点位；画面只补充观察。图片仅在内存中解码与编码，
诊断文件是唯一的复用记录。视频、端点或单块返回不可用时只记诊断，不增加
视觉事实，确定性规则 A 保持完整独立。

调用口径：显式 VLM scope 覆盖 → P3B 生效模型/端点 → 通用 cloud，三层都读
同一套 `.env`；`max_tokens` 保持 None（不截断输出）。
"""
from __future__ import annotations

import argparse
import base64
import bisect
import hashlib
import json
import math
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import requests

from sbmachine.common import PROJECT_ROOT, read_json, resolve_llm_timeout_fields, resolve_p3_concurrency, write_json
from sbmachine.commentary.style.prompt import _extract_json_obj
from sbmachine.demo.query import DemoQuery
from sbmachine.inference.adapter import cloud_generate
from sbmachine.inference.protocol import _is_loopback_url, _load_secrets, strip_think_block

CONFIG_KEY = "p3a_visual_desc"
SOURCE = "p3a_visual_desc"
RESPONSE_CONTRACT = "p3a_visual_window_response_v1"
DIAGNOSTICS_NAME = "phase3a_visual_desc.json"
ADOPTION_NAME = "desc_adoption_account.json"
ADOPTION_CONTRACT = "desc_adoption_account_v1"
_SCENES = {"live_pov", "live_free", "replay", "off_game"}
_ASPECTS = {"moment", "ongoing"}
_TYPES = {"action", "utility", "standoff", "camera"}
_ASPECT_ALIASES = {
    "moment": "moment",
    "instant": "moment",
    "event": "moment",
    "once": "moment",
    "ongoing": "ongoing",
    "continuous": "ongoing",
    "state": "ongoing",
}
_TYPE_ALIASES = {
    "action": "action",
    "movement": "action",
    "move": "action",
    "moving": "action",
    "fire": "action",
    "firing": "action",
    "shoot": "action",
    "attack": "action",
    "kill": "action",
    "damage": "action",
    "hit": "action",
    "death": "action",
    "death_scene": "action",
    "plant": "action",
    "planting": "action",
    "bomb_plant": "action",
    "defuse": "action",
    "defusing": "action",
    "reload": "action",
    "throw": "action",
    "switch": "action",
    "process/fire": "action",
    "process/damage": "action",
    "process/exchange": "action",
    "utility": "utility",
    "smoke": "utility",
    "flash": "utility",
    "flashed": "utility",
    "molotov": "utility",
    "molotov_fire": "utility",
    "incendiary": "utility",
    "he": "utility",
    "grenade": "utility",
    "effect": "utility",
    "visual_effect": "utility",
    "fire_smoke": "utility",
    "tracer": "utility",
    "trajectory": "utility",
    "world_marker": "utility",
    "standoff": "standoff",
    "hold": "standoff",
    "holding": "standoff",
    "hold_angle": "standoff",
    "aim": "standoff",
    "aiming": "standoff",
    "scope": "standoff",
    "scoped_view": "standoff",
    "weapon": "standoff",
    "weapon_state": "standoff",
    "first_person": "standoff",
    "pov_weapon": "standoff",
    "pov_knife": "standoff",
    "posture": "standoff",
    "enemy_visible": "standoff",
    "process/hold": "standoff",
    "camera": "camera",
    "hud": "camera",
    "hud_text": "camera",
    "hud_plant": "camera",
    "hud_bomb": "camera",
    "ui": "camera",
    "info": "camera",
    "outline": "camera",
    "outline_visible": "camera",
    "xray": "camera",
    "killfeed": "camera",
    "kill_feed": "camera",
    "pip": "camera",
    "replay": "camera",
    "observer": "camera",
    "spectator_view": "camera",
    "free_camera": "camera",
}
_MAX_DIGEST_FACTS = 25

_SYSTEM_PROMPT = """你在看一段 CS2 职业比赛转播的连续抽帧。只把真正有解说价值的画面观察写成简短中文 seen，交给解说写手。你不是解说，不写台词，不评价选手。
1. 只写画面可见的实局细节：持枪/开镜架点、贴墙摸排、捏持道具、烟火闪光遮挡视野、切刀转点等；严禁写点位名、严禁判断位置、不读比分/经济/人数、不写 X 光轮廓或 HUD/人脸小窗。
2. 每块最多输出 3~5 条最有画面感的 items，画面无变化或纯重复走动宁可跳过，不要每帧都写。
3. frames=[首帧,末帧] 标明帧号范围（从 0 开始，不写秒数）。type 四选一：action / utility / standoff / camera（仅整屏回放/非实局）。
4. scenes 标主画面帧段：live_pov / live_free / replay / off_game；名签清楚写 pov，否则 null。
只输出一个 JSON 对象：
{"scenes":[{"frames":[0,3],"scene":"live_pov","pov":null}],"items":[{"frames":[0,3],"type":"standoff","seen":"简短具体画面观察"}]}
"""
_ROUND_TASK = (
    "3 秒一帧任务书：只挑选有画面感的实局动作、架点开镜、道具捏持或烟火遮挡，写简短 seen；"
    "无变化就跳过，不写点位/X光/HUD，不凑条数。"
)
_DROPPED_REASONS = (
    "invalid_scene_format", "invalid_frame_indices", "missing_seen_string", "invalid_aspect_or_type",
    "unresolved_scene_frames", "non_live", "unknown_names_or_labels", "outside_round_range",
    "no_segment_mapping_at_establishment", "invalid_sighting", "invalid_video_range",
)


def _number(value, name: str, *, minimum: float = 0.0, positive: bool = False) -> None:
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or value < minimum or (positive and value <= 0)):
        raise ValueError(f"semantic.{CONFIG_KEY}.{name} must be a finite number {'>' if positive else '>='} {minimum}")


def _config_values(cls, block, name: str):
    if not isinstance(block, dict):
        raise ValueError(f"semantic.{CONFIG_KEY}{name} must be a mapping")
    unknown = sorted(set(block) - {item.name for item in fields(cls)})
    if unknown:
        raise ValueError(f"semantic.{CONFIG_KEY}{name}: unknown keys {unknown}")
    return cls(**block)


@dataclass(frozen=True)
class VisualDescConfig:
    """唯一开关 semantic.visual_desc；关闭时不读视频、不调 VLM、零视觉事实。"""

    enabled: bool = False
    frame_width: int = 800
    webp_quality: int = 78
    max_frames_per_call: int = 16
    # 0 = 不人为截断整场后半段（BO1/BO3 不被静默砍帧），仍受 preflight 正数规则约束。
    max_frames_per_pass: int = 0
    frame_interval_sec: float = 3.0
    temperature: float = 0.2
    max_retries: int = 1
    thinking: bool | dict[str, Any] = False
    reasoning_effort: str | None = "none"
    enable_thinking: bool | None = False

    def __post_init__(self):
        if not isinstance(self.enabled, bool):
            raise ValueError(f"semantic.{CONFIG_KEY}.enabled must be a boolean")
        for name, minimum, maximum in (("frame_width", 1, None), ("webp_quality", 1, 100),
                                       ("max_frames_per_call", 3, 16), ("max_frames_per_pass", 0, 1500),
                                       ("max_retries", 0, 2)):
            value = getattr(self, name)
            if (isinstance(value, bool) or not isinstance(value, int) or value < minimum
                    or (maximum is not None and value > maximum)):
                raise ValueError(f"semantic.{CONFIG_KEY}.{name} must be an integer in [{minimum}, {maximum}]")
        if isinstance(self.thinking, dict):
            if self.thinking.get("type") not in {"enabled", "disabled"}:
                raise ValueError(f"semantic.{CONFIG_KEY}.thinking.type must be 'enabled' or 'disabled'")
        elif not isinstance(self.thinking, bool):
            raise ValueError(f"semantic.{CONFIG_KEY}.thinking must be a boolean or a mapping with type")
        if self.reasoning_effort is not None and (
                not isinstance(self.reasoning_effort, str) or not self.reasoning_effort.strip()):
            raise ValueError(f"semantic.{CONFIG_KEY}.reasoning_effort must be a non-empty string or null")
        if self.enable_thinking is not None and not isinstance(self.enable_thinking, bool):
            raise ValueError(f"semantic.{CONFIG_KEY}.enable_thinking must be a boolean or null")
        _number(self.temperature, "temperature")
        _number(self.frame_interval_sec, "frame_interval_sec", positive=True)

    @classmethod
    def from_config(cls, config: dict) -> VisualDescConfig:
        semantic = config.get("semantic") or {}
        if CONFIG_KEY not in semantic:
            return cls()
        raw_block = semantic[CONFIG_KEY]
        if isinstance(raw_block, dict) and "concurrency" in raw_block:
            # 旧配置残留的分阶段并发键统一交由 semantic.p3_concurrency 总闸接管，平滑忽略。
            raw_block = {k: v for k, v in raw_block.items() if k != "concurrency"}
        return _config_values(cls, raw_block, "")


@dataclass
class _Frame:
    time_sec: float
    image_base64: str

    @property
    def milliseconds(self) -> int:
        return round(self.time_sec * 1000)


class _VideoUnavailable(RuntimeError):
    pass


class _FrameBudget:
    """可选的全场帧预算；limit<=0 表示不截断（默认口径）。"""

    def __init__(self, limit: int):
        self.limit = max(0, int(limit))
        self.sent = 0
        self.calls = 0
        self._lock = threading.Lock()

    @property
    def unlimited(self) -> bool:
        return self.limit <= 0

    def allows(self, count: int) -> bool:
        if self.unlimited:
            return True
        with self._lock:
            return self.sent + count <= self.limit

    def take(self, count: int) -> bool:
        with self._lock:
            if not self.unlimited and self.sent + count > self.limit:
                return False
            self.sent += count
            self.calls += 1
            return True


_COMPAT_ERROR_STATUSES = {400, 422}
_STRICT_UNKNOWN_PARAM_HINTS = (
    "unknown parameter",
    "unrecognized",
    "unexpected keyword",
    "extra inputs are not permitted",
    "additional properties are not allowed",
    "unknown field",
)


def _effort_fallback_step(tried_llm: dict[str, Any], error_text: str) -> tuple[str, str, Any] | None:
    if "reasoning_effort" not in tried_llm:
        return None
    current = str(tried_llm.get("reasoning_effort") or "").strip().lower()
    mentions_value = any(tok in error_text for tok in ("value", "minimal", "'none'", '"none"'))
    unknown_field = any(tok in error_text for tok in _STRICT_UNKNOWN_PARAM_HINTS) and not mentions_value
    if current == "none" and not unknown_field:
        return ("set", "reasoning_effort", "minimal")
    return ("drop", "reasoning_effort", None)


def _next_compat_fallback(tried_llm: dict[str, Any], error_text: str) -> tuple[str, str, Any] | None:
    """HTTP 400/422 思考关闭参数兼容降级步进：按低通用度到高通用度逐项剥离/降档。"""
    text = (error_text or "").lower()
    if "enable_thinking" in text and "enable_thinking" in tried_llm:
        return ("drop", "enable_thinking", None)
    if (any(tok in text for tok in ("reasoning_effort", "reasoning.effort", "reasoning effort"))
            and "reasoning_effort" in tried_llm):
        return _effort_fallback_step(tried_llm, text)
    if "thinking" in text.replace("enable_thinking", "") and "thinking" in tried_llm:
        return ("drop", "thinking", None)
    if "enable_thinking" in tried_llm:
        return ("drop", "enable_thinking", None)
    if "reasoning_effort" in tried_llm:
        return _effort_fallback_step(tried_llm, text)
    if "thinking" in tried_llm:
        return ("drop", "thinking", None)
    return None


@dataclass
class VisualDescRun:
    """单次 P3A 在线视觉运行的缓存、预算、参数兼容降级与不可达标记（线程安全）。"""

    budget: _FrameBudget
    cached: dict[str, dict] = field(default_factory=dict)
    records: list[dict] = field(default_factory=list)
    unreachable: bool = False
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)
    _demo_lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)
    _compat_drop: set[str] = field(default_factory=set, repr=False, compare=False)
    _compat_reasoning_effort: str | None = field(default=None, repr=False, compare=False)
    _compat_actions: list[str] = field(default_factory=list, repr=False, compare=False)

    @classmethod
    def create(cls, settings: VisualDescConfig, cached: dict[str, dict] | None = None) -> "VisualDescRun":
        return cls(budget=_FrameBudget(settings.max_frames_per_pass), cached=dict(cached or {}))

    def is_unreachable(self) -> bool:
        with self._lock:
            return bool(self.unreachable)

    def mark_unreachable(self) -> None:
        with self._lock:
            self.unreachable = True

    def append_records(self, items: list[dict]) -> None:
        if not items:
            return
        with self._lock:
            self.records.extend(items)

    def apply_compat(self, llm: dict[str, Any]) -> dict[str, Any]:
        """叠加本轮已探明的思考参数兼容降级。"""
        adapted = dict(llm)
        with self._lock:
            drop = set(self._compat_drop)
            effort = self._compat_reasoning_effort
        for key in drop:
            adapted.pop(key, None)
        if "reasoning_effort" not in drop and effort is not None and "reasoning_effort" in adapted:
            adapted["reasoning_effort"] = effort
        return adapted

    def record_compat_fallback(self, tried_llm: dict[str, Any], exc: BaseException) -> str | None:
        """若 400/422 来自上游不支持思考关闭参数，线程安全记录兼容降级并返回动作名。"""
        response = getattr(exc, "response", None)
        status = getattr(response, "status_code", None)
        if status not in _COMPAT_ERROR_STATUSES:
            return None
        error_text = str(getattr(response, "text", "") or "")
        step = _next_compat_fallback(tried_llm, error_text)
        if step is None:
            return None
        op, key, value = step
        with self._lock:
            if op == "drop":
                if key not in self._compat_drop:
                    self._compat_drop.add(key)
                    if key == "reasoning_effort":
                        self._compat_reasoning_effort = None
                    action = f"drop:{key}"
                    self._compat_actions.append(action)
                    return action
                return f"reuse:drop:{key}"
            if "reasoning_effort" in self._compat_drop:
                return "reuse:drop:reasoning_effort"
            if self._compat_reasoning_effort != value:
                self._compat_reasoning_effort = str(value)
                action = f"reasoning_effort->{value}"
                self._compat_actions.append(action)
                return action
            return f"reuse:reasoning_effort->{value}"


def load_cached_records(path: Path | None) -> dict[str, dict]:
    """读取既有诊断里的可复用块记录；缺失或损坏时按空缓存处理。"""
    if path is None or not Path(path).is_file():
        return {}
    try:
        old = read_json(Path(path))
    except (OSError, ValueError, json.JSONDecodeError):
        return {}
    if not isinstance(old, dict):
        return {}
    return {
        str(record["identity"]): record
        for record in old.get("windows") or []
        if isinstance(record, dict) and record.get("identity") and record.get("status") == "ok"
    }


def _fingerprint(value) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _visual_fact(fact: dict) -> bool:
    return (fact.get("payload") or {}).get("context_phase") == "visual_desc"


def _grid(start: float, end: float, interval: float) -> list[float]:
    """固定步长网格：从 start 起逐格采样，尾巴不足步长不补帧。"""
    if not (math.isfinite(start) and math.isfinite(end)) or end < start:
        return []
    count = int(math.floor((end - start) / interval + 1e-7))
    return [round(start + index * interval, 6) for index in range(count + 1)]


def _chunks(items: list, maximum: int) -> list[list]:
    """顺序不重叠切块；每块最多 maximum 项。"""
    return [items[start:start + maximum] for start in range(0, len(items), maximum)]


def _read_frames(video_path: Path, targets: list[float], settings: VisualDescConfig) -> list[_Frame]:
    """按目标时刻顺序解码，只保留内存中的 WebP base64；不落任何临时图片。"""
    try:
        import cv2
    except ImportError as exc:
        raise _VideoUnavailable("cv2 is unavailable") from exc
    capture = cv2.VideoCapture(str(video_path))
    frames: list[_Frame] = []
    try:
        if not capture.isOpened():
            raise _VideoUnavailable(f"video cannot be opened: {video_path}")
        if not capture.set(cv2.CAP_PROP_POS_MSEC, max(0.0, targets[0] - 1.0) * 1000):
            raise _VideoUnavailable("video seek failed")
        target_index = 0
        previous_time = None
        while target_index < len(targets):
            ok, image = capture.read()
            if not ok:
                break
            at_sec = float(capture.get(cv2.CAP_PROP_POS_MSEC)) / 1000.0
            if not math.isfinite(at_sec) or (previous_time is not None and at_sec <= previous_time):
                raise _VideoUnavailable("decoded frame timestamps do not advance")
            previous_time = at_sec
            if at_sec + 1e-7 < targets[target_index]:
                continue
            if at_sec > targets[-1] + 1e-7:
                break
            height, width = image.shape[:2]
            resized = cv2.resize(image, (settings.frame_width, max(1, round(height * settings.frame_width / width))))
            encoded_ok, encoded = cv2.imencode(".webp", resized, [cv2.IMWRITE_WEBP_QUALITY, settings.webp_quality])
            if not encoded_ok:
                raise _VideoUnavailable("WebP encoding failed")
            frames.append(_Frame(at_sec, base64.b64encode(encoded).decode("ascii")))
            while target_index < len(targets) and targets[target_index] <= at_sec + 1e-7:
                target_index += 1
    except cv2.error as exc:
        raise _VideoUnavailable(str(exc)) from exc
    finally:
        capture.release()
    if not frames:
        raise _VideoUnavailable("no frame decoded in chunk range")
    return frames


def _clock_at(stream: dict, handoff_round: dict, at_sec: float) -> tuple[float, float] | None:
    # 按段取映射，不能把回合首段的 offset 套到后续重锚段。
    for segment in handoff_round.get("segments") or []:
        if (segment.get("alignment") not in {"anchored", "inferred"}
                or not float(segment["start_sec"]) <= at_sec <= float(segment["end_sec"])):
            continue
        mapping = segment.get("mapping") or {}
        if all(key in mapping for key in ("tick_rate", "anchor_tick", "anchor_video_sec")):
            rate = float(mapping["tick_rate"])
            return rate, float(mapping["anchor_tick"]) - rate * float(mapping["anchor_video_sec"])
    # 没有段列表的旧件，仍只使用已明确声明 usable 的回合映射。
    if not handoff_round.get("segments"):
        mapping = stream.get("alignment") or {}
        if mapping.get("status") == "usable" and mapping.get("slope_tick_per_sec"):
            return float(mapping["slope_tick_per_sec"]), float(mapping["offset_tick"])
    return None


def _render_fact(fact: dict) -> tuple[int, str, str] | None:
    """摘要事件行：只给对齐标签与画面/记录可见内容，不给点位名。"""
    payload = fact.get("payload") or {}
    kind, rule = fact.get("kind"), payload.get("rule_id")
    if kind == "kill":
        flags = [name for key, name in (("headshot", "爆头"), ("through_smoke", "穿烟"),
                                        ("is_wallbang", "穿墙"), ("attacker_blind", "攻击者被闪"),
                                        ("no_scope", "未开镜"), ("killer_airborne", "攻击者空中")) if payload.get(key) is True]
        text = (f"击杀 {payload.get('attacker', '')}({payload.get('attacker_side', '')})"
                f"→{payload.get('victim', '')}({payload.get('victim_side', '')})，{payload.get('weapon', '')}")
        if flags:
            text = f"{text}，{'、'.join(flags)}"
        return 0, "K", text.strip()
    bomb_names = {"bomb_plant": "下包", "bomb_defuse_start": "开始拆包",
                  "bomb_defused": "拆包完成", "bomb_exploded": "炸弹爆炸"}
    if kind in bomb_names:
        # 点位名不进任务书：下包点只由 DEM/P2 权威，画面侧不需要也不应被诱导。
        return 1, "B", f"{bomb_names[kind]} {payload.get('player') or payload.get('defuser') or ''}".strip()
    phase = payload.get("context_phase")
    if phase == "utility_wave":
        return 2, "W", f"道具波次 {payload.get('side', '')} {payload.get('count_by_kind', {})}；汇总依据已齐备"
    if kind in {"utility_result", "utility_effect"}:
        result = {key: payload[key] for key in ("enemies_blinded", "teammates_blinded", "victims",
                                                "health_damage", "result_note") if key in payload}
        return 2, "E", f"{payload.get('thrower', '')} {payload.get('utility_label') or payload.get('utility_kind') or '道具效果'} " \
                       f"{json.dumps(result, ensure_ascii=False) if result else ''}".strip()
    if kind == "utility_throw":
        return 3, "U", f"投掷 {payload.get('thrower', '')} {payload.get('utility_label') or payload.get('utility_kind') or ''}".strip()
    if rule in {"process/fire", "process/damage", "process/exchange", "process/hold"}:
        text = json.dumps({key: payload[key] for key in ("actor", "player", "attacker", "victim", "players",
                                                        "label", "weapon", "damage", "health_dmg") if key in payload},
                          ensure_ascii=False)
        return (5 if rule == "process/hold" else 4), "P", f"{rule} {text}".strip()
    if phase == "group_move":
        return 5, "G", f"共同转移 {payload.get('side', '')} {payload.get('players') or payload.get('related_players') or []}".strip()
    return None


def roster_aliases(demo: DemoQuery) -> dict[str, str]:
    canonical = {name.casefold(): name for _, name in demo.roster_names() if name}
    path = PROJECT_ROOT / "database" / "player_aliases.json"
    table = read_json(path) if path.is_file() else {}
    for name, info in table.items():
        roster_name = canonical.get(name.casefold())
        if roster_name and isinstance(info, dict):
            for alias in info.get("spoken_aliases") or info.get("aliases") or []:
                canonical[str(alias).casefold()] = roster_name
    return canonical


def _digest(stream: dict, handoff_round: dict, frames: list[_Frame], chunk_index: int, chunk_total: int,
            demo: DemoQuery, carry: dict | None,
            *, demo_lock: threading.Lock | None = None) -> tuple[str, dict[str, dict]]:
    """块任务书：名单、当刻状态、P2 视角与事件对齐标签；不喂点位译名。"""
    clock = _clock_at(stream, handoff_round, frames[0].time_sec)
    rows = []
    if clock is not None:
        rate, offset = clock
        target_tick = round(offset + frames[0].time_sec * rate)
        demo_round_no = int(stream["source"]["demo_round_no"])
        max_distance = max(1, round(rate))
        with demo_lock or nullcontext():
            rows, _ = demo.state_upto(target_tick, demo_round_no, max_distance_ticks=max_distance)
    roster = {side: [str(row.get("name") or "") for row in rows if str(row.get("side") or "").upper() == side]
              for side in ("CT", "T")}
    standing = [f"{row.get('name', '')}({str(row.get('side') or '').upper()}) {row.get('hp', '?')}血 "
                f"{row.get('active_weapon') or ''}".strip() for row in rows]
    if not rows:
        roster_text = "、".join(name for _, name in demo.roster_names())
    else:
        roster_text = "　".join(f"{side}：{'、'.join(names)}" for side, names in roster.items())
    selected = []
    for fact in stream.get("facts") or []:
        if _visual_fact(fact):
            continue
        at_sec = float(fact["established_at_sec"])
        active = (fact.get("kind") == "utility_effect" and at_sec < frames[0].time_sec
                  and fact.get("valid_until_sec") is not None and float(fact["valid_until_sec"]) >= frames[0].time_sec
                  and (fact.get("payload") or {}).get("utility_kind") in {"smoke", "molotov", "incendiary"})
        if not active and not frames[0].time_sec <= at_sec <= frames[-1].time_sec:
            continue
        rendered = _render_fact(fact)
        if rendered:
            selected.append((rendered[0], at_sec, fact, rendered[1], rendered[2], active))
    selected = sorted(sorted(selected, key=lambda row: (row[0], row[1], row[2]["fact_id"]))[:_MAX_DIGEST_FACTS],
                      key=lambda row: (row[1], row[2]["fact_id"]))
    counters = Counter()
    digest_facts = {}
    lines = []
    times = [frame.time_sec for frame in frames]
    for _, at_sec, fact, prefix, text, active in selected:
        counters[prefix] += 1
        label = f"{prefix}{counters[prefix]}"
        digest_facts[label] = fact
        index = bisect.bisect_left(times, at_sec - 1e-7)
        marker = "块开始前已生效" if active else f"≈帧{index:02d}（完整记录至此成立）"
        lines.append(f"[{label}] {marker} {text}")
    pov = []
    for observation in stream.get("pov_observations") or []:
        at_sec = observation.get("video_time", observation.get("at_sec"))
        if at_sec is not None and frames[0].time_sec <= float(at_sec) <= frames[-1].time_sec:
            index = bisect.bisect_left(times, float(at_sec))
            pov.append(f"≈帧{index:02d} {observation.get('pov_player') or observation.get('player') or '未知'}")
    header = [
        f"地图 {demo.map_name}｜第 {stream.get('round_no')} 局｜3 秒一帧｜第 {chunk_index + 1}/{chunk_total} 块｜{len(frames)} 帧",
        f"名单 {roster_text}",
        "本块开始时（demo）：" + ("；".join(standing) or "无可用过去状态"),
        "第一视角（P2 观测）：" + ("；".join(pov) or "无"),
        "对局记录：", *lines,
    ]
    if carry and frames[0].time_sec - float(carry["at_sec"]) <= 3.0 and frames[0].time_sec >= float(carry["at_sec"]):
        header.append(f"上一块末尾：主画面 {carry.get('scene')}，POV {carry.get('pov') or '未知'}。")
    return "\n".join(header), digest_facts


def _messages(frames: list[_Frame], digest: str) -> list[dict]:
    parts = [{"type": "text", "text": digest + "\n" + _ROUND_TASK}]
    for index, frame in enumerate(frames):
        parts.extend([{"type": "text", "text": f"帧 {index:02d}｜+{frame.time_sec - frames[0].time_sec:.3f} 秒"},
                      {"type": "image_url", "image_url": {"url": "data:image/webp;base64," + frame.image_base64}}])
    return [{"role": "system", "content": _SYSTEM_PROMPT}, {"role": "user", "content": parts}]


def _response_object(raw: str) -> dict | None:
    text = strip_think_block(str(raw))
    parsed = _extract_json_obj(text)
    if parsed is not None:
        return parsed
    decoder = json.JSONDecoder()
    for index, character in enumerate(text):
        if character != "{":
            continue
        try:
            parsed, _ = decoder.raw_decode(text[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict) and any(key in parsed for key in ("scenes", "items", "sightings")):
            return parsed
    return None


def _indices(value, count: int) -> tuple[int, int] | None:
    if (not isinstance(value, list) or len(value) != 2
            or any(isinstance(index, bool) or not isinstance(index, int) for index in value)):
        return None
    first, last = sorted(value)
    return (first, last) if 0 <= first <= last < count else None


def _normalize_enum(value: Any, aliases: dict[str, str], allowed: set[str]) -> str | None:
    """将常见近似标签映射到合同枚举；不在合同内的未知值返回 None。"""
    if not isinstance(value, str):
        return None
    cleaned = value.strip().casefold()
    mapped = aliases.get(cleaned, cleaned)
    return mapped if mapped in allowed else None


def _inspect_format(response: dict | None, count: int) -> tuple[list[str], list[str]]:
    """区分全块结构级错误（需重发）与单条字段偏差（不重发整块图片）。"""
    if response is None:
        msg = "没有可解析的 JSON 对象"
        return [msg], [msg]
    issues: list[str] = []
    retry_issues: list[str] = []
    for key in ("scenes", "items"):
        if not isinstance(response.get(key), list):
            msg = f"{key} 必须为数组"
            issues.append(msg)
            retry_issues.append(msg)
            continue
        for index, item in enumerate(response[key]):
            if not isinstance(item, dict):
                issues.append(f"{key}[{index}] 必须为对象")
                continue
            if _indices(item.get("frames"), count) is None:
                issues.append(f"{key}[{index}].frames 必须是 0..{count - 1} 内两个整数")
            if key == "items":
                if not isinstance(item.get("seen"), str):
                    issues.append(f"items[{index}].seen 必须是字符串")
                if item.get("type") is not None and _normalize_enum(item.get("type"), _TYPE_ALIASES, _TYPES) is None:
                    issues.append(f"items[{index}].type 必须是 action/utility/standoff/camera")
            if key == "scenes" and item.get("scene") not in _SCENES:
                issues.append(f"scenes[{index}].scene 必须是 live_pov/live_free/replay/off_game")
    if isinstance(response.get("scenes"), list):
        covered = set()
        for scene in response["scenes"]:
            pair = _indices(scene.get("frames"), count) if isinstance(scene, dict) else None
            if pair is not None and scene.get("scene") in _SCENES:
                covered.update(range(pair[0], pair[1] + 1))
        if len(covered) < count:
            msg = (
                f"scenes 必须按主画面帧段覆盖 0..{count - 1} 全部帧"
                "（scene 仅限 live_pov/live_free/replay/off_game），切 POV 时另起段"
            )
            issues.append(msg)
            retry_issues.append(msg)
    return issues, retry_issues


def _format_issues(response: dict | None, count: int) -> list[str]:
    return _inspect_format(response, count)[0]


def _list(value) -> list:
    return value if isinstance(value, list) else []


def _clean_seen_text(raw: Any) -> str:
    """彻底剥离思考标签与冗余前缀，只留下干净的一线画面观察正文。"""
    if not isinstance(raw, str):
        return ""
    cleaned = strip_think_block(raw).strip()
    for prefix in ("画面：", "画面:", "观察：", "观察:"):
        if cleaned.startswith(prefix):
            cleaned = cleaned[len(prefix):].strip()
    return " ".join(cleaned.split())


def _process_response(response: dict, *, stream: dict, handoff_round: dict, frames: list[_Frame],
                      digest_facts: dict, aliases: dict, video_sha: str, model: str, prompt_sha: str,
                      chunk_key: str) -> dict:
    """单块响应 → 精简 visual_desc 事实行（MVP4 拆信封，只留 seen 核心）。"""
    dropped, scenes, notes, sightings = [], [], [], []
    published = {fact["fact_id"] for fact in stream.get("facts") or [] if not _visual_fact(fact)}
    video_range = stream.get("video_range") or {}
    start_sec, end_sec = float(video_range.get("start_sec") or 0.0), float(video_range.get("end_sec") or 0.0)
    for index, item in enumerate(_list(response.get("scenes"))):
        pair = _indices(item.get("frames"), len(frames)) if isinstance(item, dict) else None
        if pair is None or item.get("scene") not in _SCENES:
            dropped.append({"section": "scenes", "index": index, "reason": "invalid_scene_format", "item": item})
            continue
        first, last = pair
        pov = aliases.get(str(item.get("pov") or "").casefold())
        scenes.append({"frames": [first, last], "frame_ms": [frames[first].milliseconds, frames[last].milliseconds],
                       "scene": item["scene"], "pov": pov})
    for index, item in enumerate(_list(response.get("items"))):
        pair = _indices(item.get("frames"), len(frames)) if isinstance(item, dict) else None
        raw_type = item.get("type") if isinstance(item, dict) else None
        item_type = _normalize_enum(raw_type, _TYPE_ALIASES, _TYPES) if raw_type is not None else "action"
        seen_text = _clean_seen_text(item.get("seen")) if isinstance(item, dict) else ""
        reason = None
        if pair is None:
            reason = "invalid_frame_indices"
        elif not seen_text:
            reason = "missing_seen_string"
        elif item_type is None:
            reason = "invalid_aspect_or_type"
        elif item_type == "camera":
            reason = "non_live"
        if reason:
            dropped.append({"section": "items", "index": index, "reason": reason, "item": item})
            continue
        first, last = pair
        relevant = [scene for scene in scenes if scene["frames"][0] <= last and scene["frames"][1] >= first]
        covered = {frame_index for scene in relevant
                   for frame_index in range(max(first, scene["frames"][0]), min(last, scene["frames"][1]) + 1)}
        if len(covered) != last - first + 1:
            dropped.append({"section": "items", "index": index, "reason": "unresolved_scene_frames", "item": item})
            continue
        if any(scene["scene"] in {"replay", "off_game"} for scene in relevant):
            dropped.append({"section": "items", "index": index, "reason": "non_live", "item": item})
            continue
        about_labels = [str(label) for label in _list(item.get("about"))]
        linked = [digest_facts[label] for label in dict.fromkeys(about_labels) if label in digest_facts]
        observed_at = frames[first].time_sec
        basis_sec = max((float(fact["established_at_sec"]) for fact in linked), default=frames[last].time_sec)
        established_at = round(max(frames[last].time_sec, basis_sec), 3)
        if established_at < start_sec - 1e-6 or established_at > end_sec + 1e-6:
            dropped.append({"section": "items", "index": index, "reason": "outside_round_range",
                            "established_at_sec": established_at, "video_range": dict(video_range)})
            continue
        clock = _clock_at(stream, handoff_round, established_at)
        if clock is None:
            dropped.append({"section": "items", "index": index, "reason": "no_segment_mapping_at_establishment",
                            "established_at_sec": established_at})
            continue
        rate, offset = clock
        povs = {scene["pov"] for scene in relevant if scene.get("pov")}
        pov = next(iter(povs)) if len(povs) == 1 else None
        frame_ms = [frames[first].milliseconds, frames[last].milliseconds]
        depends_on = [fact["fact_id"] for fact in linked if fact["fact_id"] in published]
        fact_id = "vd_" + _fingerprint([chunk_key, index, frame_ms[0], frame_ms[1],
                                        seen_text, established_at])[:16]
        # MVP4 拆信封：payload 只留 context_phase 与最核心的 seen（及未提及时的 pov），剔除全部冗余元数据。
        slim_payload: dict[str, Any] = {
            "context_phase": "visual_desc",
            "seen": seen_text,
        }
        if pov and pov.casefold() not in seen_text.casefold():
            slim_payload["pov"] = pov
        notes.append({
            "fact_id": fact_id,
            "kind": "state",
            "event_tick": round(offset + established_at * rate),
            "observed_at_sec": observed_at,
            "established_at_sec": established_at,
            "valid_until_sec": None,
            "payload": slim_payload,
            "depends_on": list(depends_on),
            "evidence_ref": f"video_frames:{chunk_key}:{frame_ms[0]}-{frame_ms[1]}",
        })
    return {"notes": notes, "scenes": scenes, "sightings": sightings, "dropped": dropped}


def _deduplicate_notes(notes: list[dict]) -> list[dict]:
    unique = {}
    for note in notes:
        unique.setdefault(note["fact_id"], note)
    return sorted(unique.values(), key=lambda fact: (fact["established_at_sec"], fact["event_tick"], fact["fact_id"]))


def _char_bigrams(text: str) -> set[str]:
    cleaned = "".join(ch for ch in text if not ch.isspace() and ch not in "，。！？、；：,.!?;:（）()【】[]")
    if len(cleaned) < 2:
        return {cleaned} if cleaned else set()
    return {cleaned[i:i + 2] for i in range(len(cleaned) - 1)}


def _seen_too_similar(a: str, b: str, threshold: float = 0.45) -> bool:
    ga, gb = _char_bigrams(a), _char_bigrams(b)
    if not ga or not gb:
        return False
    union = len(ga | gb)
    return (len(ga & gb) / union) >= threshold if union else False


def compress_visual_desc_facts(
    visual_facts: list[dict],
    *,
    non_visual_facts: list[dict],
    video_range: dict[str, Any],
    min_gap_sec: float = 8.0,
    combat_suppress_sec: float = 2.5,
    dead_zone_radius_sec: float = 20.0,
    max_per_dead_zone: int = 2,
) -> list[dict]:
    """MVP4 视觉事实硬压缩：拆信封清洗 + 剔除交火拥挤段与长无 DEM 死区刷屏 + 相邻去重 + 节流限额。

    同时用于 P3A 出口与 P3B 请求兜底（历史产物重跑 P3B 同样立即生效）。
    """
    if not visual_facts:
        return []
    start_sec = float(video_range.get("start_sec") or 0.0)
    end_sec = float(video_range.get("end_sec") or start_sec)
    span_sec = max(0.0, end_sec - start_sec)
    round_cap = max(4, min(10, int(span_sec // 14) + 1))

    # 关键激战时刻（附近 ±2.5s 已有击杀/下包时，视觉补充噪音大于价值）
    combat_times = [
        float(f["established_at_sec"]) for f in non_visual_facts
        if f.get("kind") in {"kill", "bomb_plant", "bomb_defused", "bomb_exploded", "round_result"}
        and f.get("established_at_sec") is not None
    ]
    # 全部实局 DEM 活动时刻（判断无 DEM 事件死区，如暂停/回合间隔被误切进长段）
    dem_active_times = [
        float(f["established_at_sec"]) for f in non_visual_facts
        if f.get("established_at_sec") is not None
        and (f.get("kind") != "state" or (f.get("payload") or {}).get("context_phase") in {"state_snapshot", "bomb_carrier"})
    ]

    ordered = sorted(visual_facts, key=lambda f: (float(f.get("established_at_sec") or 0.0), str(f.get("fact_id") or "")))
    kept: list[dict] = []
    last_kept_sec: float | None = None
    last_kept_seen: str = ""
    dead_zone_kept = 0
    last_dead_zone_sec: float | None = None
    for fact in ordered:
        pl = fact.get("payload") or {}
        if str(pl.get("type") or "") == "camera":
            continue
        seen_text = _clean_seen_text(pl.get("seen"))
        if not seen_text:
            continue
        at = float(fact.get("established_at_sec") or 0.0)
        if any(abs(at - ct) <= combat_suppress_sec for ct in combat_times):
            continue
        in_dead_zone = bool(dem_active_times) and all(abs(at - dt) > dead_zone_radius_sec for dt in dem_active_times)
        if in_dead_zone:
            if dead_zone_kept >= max_per_dead_zone:
                continue
            if last_dead_zone_sec is not None and at - last_dead_zone_sec < 25.0:
                continue
        if last_kept_sec is not None and at - last_kept_sec < min_gap_sec:
            continue
        if last_kept_seen and _seen_too_similar(seen_text, last_kept_seen):
            continue
        slim_pl: dict[str, Any] = {"context_phase": "visual_desc", "seen": seen_text}
        pov = pl.get("pov")
        if isinstance(pov, str) and pov.strip() and pov.strip().casefold() not in seen_text.casefold():
            slim_pl["pov"] = pov.strip()
        cleaned_fact = {**fact, "payload": slim_pl}
        kept.append(cleaned_fact)
        last_kept_sec = at
        last_kept_seen = seen_text
        if in_dead_zone:
            dead_zone_kept += 1
            last_dead_zone_sec = at
        if len(kept) >= round_cap:
            break
    return kept


def _vlm_config(config: dict, settings: VisualDescConfig) -> tuple[dict, dict]:
    """读取统一 `.env` 三字段（base_url / key / model）与 P3 并发总闸构造 VLM 调用配置。

    与 P3B/P3C 共用同一套 `.env` 与 `semantic.p3_concurrency` 总闸；无可用端点时返回空 llm，
    由调用方记 skipped_vlm_unconfigured，规则 A 不受影响。
    """
    secrets = _load_secrets()
    endpoint = {key: str(secrets.get(key) or "") for key in ("base_url", "api_key", "model")}
    endpoint.update({
        "resolved_model": endpoint["model"],
        "source": "env",
    })
    usable = bool(endpoint["base_url"] and endpoint["model"]
                  and (endpoint["api_key"] or _is_loopback_url(endpoint["base_url"])))
    endpoint["configured"] = usable
    if not usable:
        return {}, endpoint
    semantic = config.get("semantic") or {}
    llm = dict(config.get("llm") or {})
    thinking = dict(settings.thinking) if isinstance(settings.thinking, dict) else {
        "type": "enabled" if settings.thinking else "disabled"
    }
    thinking_enabled = thinking.get("type") == "enabled"
    total_timeout, queue_timeout = resolve_llm_timeout_fields(llm, semantic)
    llm.update({"model": endpoint["model"], "base_url": endpoint["base_url"],
                "temperature": settings.temperature,
                "thinking": thinking,
                "timeout_sec": llm.get("timeout_sec") or 120,
                "total_timeout_sec": total_timeout or 600,
                "cloud_request_concurrency": resolve_p3_concurrency(config),
                "queue_timeout_sec": queue_timeout or 120})
    effort = settings.reasoning_effort.strip() if settings.reasoning_effort is not None else None
    if effort is not None and not (thinking_enabled and effort.lower() in {"none", "off", "disable", "disabled"}):
        llm["reasoning_effort"] = effort
    if settings.enable_thinking is not None and not (thinking_enabled and settings.enable_thinking is False):
        llm["enable_thinking"] = settings.enable_thinking
    llm.pop("max_tokens", None)
    return llm, endpoint


def _call_vlm_with_compat(
    *,
    messages: list[dict],
    base_llm: dict[str, Any],
    run: VisualDescRun,
    round_no: int,
    resolved_endpoint: dict,
    compat_steps: list[dict],
):
    """发起单次 VLM 调用；遇 400/422 思考关闭参数报错时原地降级重发，不重复消耗帧预算。"""
    for attempt_idx in range(5):
        tried_llm = run.apply_compat(base_llm)
        try:
            return cloud_generate(
                messages, tried_llm, max_tokens=None,
                log_ctx={"round": round_no, "scene": "visual_desc"}, secret_scope="vlm",
                resolved_endpoint=resolved_endpoint,
            )
        except requests.HTTPError as exc:
            action = run.record_compat_fallback(tried_llm, exc)
            if action is None or attempt_idx == 4:
                raise
            status = getattr(getattr(exc, "response", None), "status_code", None)
            compat_steps.append({"http_status": status, "action": action})
            if run.is_unreachable() or run.apply_compat(base_llm) == tried_llm:
                raise


def resolve_vlm_endpoint(config: dict, settings: VisualDescConfig) -> dict:
    """供 preflight 复用的端点可用性视图；不发起任何请求。"""
    return _vlm_config(config, settings)[1]


def _chunk_record(*, stream: dict, chunk_key: str, start_sec: float, end_sec: float, video_sha: str) -> dict:
    return {"chunk_key": chunk_key, "round_no": int(stream.get("round_no") or 0),
            "round_id": str(stream.get("round_id") or ""), "start_sec": start_sec, "end_sec": end_sec,
            "video_sha256": video_sha, "status": "pending", "frame_times_sec": [], "frame_ms": [],
            "calls": [], "notes": [], "scenes": [], "sightings": [], "dropped": []}


def _new_round_diagnostics() -> dict[str, Any]:
    return {
        "source_items": 0, "valid_items": 0, "facts_deduplicated": 0, "injected_facts": 0,
        "rounds_with_desc": 0, "selected_facts": 0, "dropped_dependency_links": 0,
        "source_event_linked_items": 0, "sightings_diagnostic_only": 0,
        "frames_decoded": 0, "chunks": 0, "dropped": [],
    }


def _carry_from_record(record: dict, chunk: list[_Frame]) -> dict | None:
    if record.get("status") != "ok" or not record.get("scenes"):
        return None
    scene = max(record["scenes"], key=lambda item: item["frames"][1])
    last = min(int(scene["frames"][1]), len(chunk) - 1)
    return {"at_sec": chunk[last].time_sec, "scene": scene["scene"], "pov": scene["pov"]}


def build_round_visual_desc_facts(*, stream: dict, handoff_round: dict, video_path: Path | None,
                                  video_sha256: str, demo: DemoQuery, aliases: dict,
                                  settings: VisualDescConfig, llm: dict, run: VisualDescRun,
                                  resolved_endpoint: dict,
                                  records_out: list[dict] | None = None,
                                  ) -> tuple[list[dict], dict]:
    """单回合在线视觉构建：3 秒网格抽帧 → 16 帧顺序切块 → 事实行并入选择前事实池。"""
    diag = _new_round_diagnostics()
    round_no = int(stream.get("round_no") or 0)
    diag["round_no"] = round_no
    round_id = str(stream.get("round_id") or f"round{round_no}")
    video_range = stream.get("video_range") or {}
    start_sec, end_sec = float(video_range.get("start_sec") or 0.0), float(video_range.get("end_sec") or 0.0)
    round_records: list[dict] = []

    def finish_round(facts: list[dict]) -> tuple[list[dict], dict]:
        if records_out is not None:
            records_out.extend(round_records)
        else:
            run.append_records(round_records)
        return facts, diag

    targets = _grid(start_sec, end_sec, settings.frame_interval_sec)
    if not targets:
        round_records.append({**_chunk_record(stream=stream, chunk_key=f"{round_id}_c00",
                                              start_sec=start_sec, end_sec=end_sec,
                                              video_sha=video_sha256), "status": "skipped_invalid_range"})
        diag["dropped"].append({"round_no": round_no, "reason": "invalid_video_range",
                                "video_range": dict(video_range)})
        return finish_round([])

    def skip_all(status: str, reason: str | None = None) -> tuple[list[dict], dict]:
        for index, chunk_targets in enumerate(_chunks(targets, settings.max_frames_per_call)):
            record = _chunk_record(stream=stream, chunk_key=f"{round_id}_c{index:02d}",
                                   start_sec=chunk_targets[0], end_sec=chunk_targets[-1],
                                   video_sha=video_sha256)
            record["status"] = status
            if reason:
                record["reason"] = reason
            round_records.append(record)
        return finish_round([])

    if run.is_unreachable():
        return skip_all("skipped_vlm_unreachable", "vlm endpoint unreachable earlier in run")
    if not llm:
        return skip_all("skipped_vlm_unconfigured", "no usable cloud VLM/LLM endpoint")
    if video_path is None or not Path(video_path).is_file():
        return skip_all("skipped_video_unavailable", "video path is unavailable")
    if str((stream.get("alignment") or {}).get("status") or "") != "usable":
        return skip_all("skipped_alignment_unusable", "round alignment is not usable")

    chunk_targets_list = _chunks(targets, settings.max_frames_per_call)
    chunk_total = len(chunk_targets_list)
    diag["chunks"] = chunk_total
    carry = None
    for chunk_index, chunk_targets in enumerate(chunk_targets_list):
        chunk_key = f"{round_id}_c{chunk_index:02d}"
        record = _chunk_record(stream=stream, chunk_key=chunk_key,
                               start_sec=chunk_targets[0], end_sec=chunk_targets[-1], video_sha=video_sha256)
        round_records.append(record)
        if run.is_unreachable():
            record["status"] = "skipped_vlm_unreachable"
            record["reason"] = "vlm endpoint unreachable earlier in run"
            carry = None
            continue
        if not run.budget.allows(len(chunk_targets)):
            record["status"] = "skipped_frame_budget"
            carry = None
            continue
        try:
            frames = _read_frames(Path(video_path), chunk_targets, settings)
        except _VideoUnavailable as exc:
            record.update(status="skipped_video_unavailable", reason=str(exc))
            carry = None
            continue
        record["frame_times_sec"] = [frame.time_sec for frame in frames]
        record["frame_ms"] = [frame.milliseconds for frame in frames]
        diag["frames_decoded"] += len(frames)
        digest, digest_facts = _digest(stream, handoff_round, frames, chunk_index, chunk_total, demo, carry,
                                       demo_lock=run._demo_lock)
        identity_text = json.dumps([video_sha256, round_id, record["frame_ms"], digest, _SYSTEM_PROMPT,
                                    _ROUND_TASK, llm.get("model") or "", asdict(settings)],
                                   ensure_ascii=False, sort_keys=True)
        record["identity"] = hashlib.sha1(identity_text.encode()).hexdigest()
        cached = run.cached.get(record["identity"])
        if cached is not None and cached.get("status") == "ok":
            record = {**cached, "reused": True}
            round_records[-1] = record
            carry = _carry_from_record(record, frames)
            continue
        record["reused"] = False
        record["digest"] = digest
        messages = _messages(frames, digest)
        prompt_sha = _fingerprint([_SYSTEM_PROMPT, messages[1]["content"][0]["text"],
                                   [part["text"] for part in messages[1]["content"][1:] if part["type"] == "text"]])
        call = {"chunk": chunk_index, "frame_ms": list(record["frame_ms"]),
                "frame_times_sec": list(record["frame_times_sec"]), "digest": digest,
                "prompt_sha256": prompt_sha, "attempts": []}
        record["calls"].append(call)
        response = None
        for attempt in range(settings.max_retries + 1):
            if not run.budget.take(len(frames)):
                record.update(status="skipped_frame_budget", notes=[])
                break
            started = time.monotonic()
            attempt_record = {"attempt": attempt, "frames_sent": len(frames),
                              "request_bytes": len(json.dumps(messages, ensure_ascii=False).encode())}
            call["attempts"].append(attempt_record)
            compat_steps: list[dict] = []
            try:
                raw = _call_vlm_with_compat(
                    messages=messages, base_llm=llm, run=run,
                    round_no=round_no, resolved_endpoint=resolved_endpoint,
                    compat_steps=compat_steps,
                )
            except (requests.RequestException, ValueError) as exc:
                if compat_steps:
                    attempt_record["compat_fallbacks"] = compat_steps
                run.mark_unreachable()
                attempt_record.update(error=type(exc).__name__, elapsed_sec=time.monotonic() - started)
                response_status = getattr(getattr(exc, "response", None), "status_code", None)
                if response_status is not None:
                    attempt_record["http_status"] = response_status
                record.update(status="skipped_vlm_unreachable", notes=[], reason=type(exc).__name__)
                break
            if compat_steps:
                attempt_record["compat_fallbacks"] = compat_steps
            attempt_record.update(raw_response=str(raw), usage=getattr(raw, "usage", None),
                                  elapsed_sec=time.monotonic() - started,
                                  request_id=getattr(raw, "request_id", None),
                                  finish_reason=getattr(raw, "finish_reason", None))
            response = _response_object(raw)
            issues, retry_issues = _inspect_format(response, len(frames))
            attempt_record["format_issues"] = issues
            if retry_issues:
                attempt_record["retry_issues"] = retry_issues
            if not retry_issues or attempt == settings.max_retries:
                break
            # 只对全块结构不可用时重发整块图片；单条 aspect/type 偏差由 _process_response 归并或单条丢弃。
            messages = _messages(frames, digest)
            messages.extend([{"role": "assistant", "content": str(raw)},
                             {"role": "user", "content": "只修复 JSON 结构与 scenes 全帧覆盖，不补造观察。" + "；".join(retry_issues)}])
        if record.get("status") == "skipped_frame_budget":
            carry = None
            continue
        if record.get("status") == "skipped_vlm_unreachable":
            carry = None
            continue
        if response is None:
            record.update(status="unparsed", notes=[])
            carry = None
            continue
        call["response_items"] = len(_list(response.get("items")))
        call["response_scenes"] = len(_list(response.get("scenes")))
        call["response_sightings"] = len(_list(response.get("sightings")))
        processed = _process_response(response, stream=stream, handoff_round=handoff_round, frames=frames,
                                      digest_facts=digest_facts,
                                      aliases=aliases, video_sha=video_sha256, model=llm.get("model") or "",
                                      prompt_sha=prompt_sha, chunk_key=chunk_key)
        for key in ("notes", "scenes", "sightings", "dropped"):
            record[key].extend(processed[key])
        call["processed_notes"] = processed["notes"]
        record["status"] = "ok"
        carry = _carry_from_record(record, frames)
    notes = [note for record in round_records if record.get("status") == "ok"
             for note in record.get("notes") or []]
    for record in round_records:
        diag["dropped"].extend(record.get("dropped") or [])
        for call in record.get("calls") or []:
            diag["source_items"] += int(call.get("response_items") or 0)
            diag["sightings_diagnostic_only"] += int(call.get("response_sightings") or 0)
    facts = _deduplicate_notes(notes)
    diag["facts_deduplicated"] = len(notes) - len(facts)
    diag["valid_items"] = len(facts)
    diag["injected_facts"] = len(facts)
    diag["source_event_linked_items"] = sum(1 for fact in facts if fact.get("depends_on"))
    if facts:
        diag["rounds_with_desc"] = 1
    return finish_round(facts)


def _dropped_breakdown(records: list[dict]) -> dict[str, int]:
    """按 reason 汇总详细审计记录；固定类别无该类时为 0。"""
    counts = {reason: 0 for reason in _DROPPED_REASONS}
    for record in records:
        reason = str((record or {}).get("reason") or "")
        if reason in counts:
            counts[reason] += 1
    return counts


def finalize_visual_diagnostics(*, records: list[dict], round_diagnostics: list[dict],
                                settings: VisualDescConfig, video_path: Path | None, video_sha256: str,
                                endpoint: dict, diagnostics_path: Path, elapsed_sec: float) -> dict:
    """汇总单次在线视觉运行：块状态、事实计数、用量与可复用缓存。"""
    counts = Counter(str(record.get("status") or "") for record in records)
    if records and all(record.get("status") == "ok" for record in records):
        status = "ok"
    elif counts.get("ok"):
        status = "partial"
    elif not endpoint.get("configured"):
        status = "skipped_vlm_unconfigured"
    else:
        status = next((key for key in ("skipped_vlm_unreachable", "skipped_video_unavailable", "unparsed",
                                       "skipped_frame_budget", "skipped_alignment_unusable", "skipped_invalid_range")
                       if counts.get(key)), next(iter(counts), "ok"))
    dropped = [item for diag in round_diagnostics for item in diag.get("dropped") or []]
    facts_by_round = {str(diag.get("round_no") or 0): int(diag.get("injected_facts") or 0)
                      for diag in round_diagnostics if diag.get("injected_facts")}
    usage: Counter = Counter()
    compat_fallbacks: list[str] = []
    seen_compat: set[str] = set()
    frames_sent = calls = 0
    for record in records:
        if record.get("reused"):
            continue
        for call in record.get("calls") or []:
            for attempt in call.get("attempts") or []:
                frames_sent += int(attempt.get("frames_sent") or 0)
                calls += 1
                for step in attempt.get("compat_fallbacks") or []:
                    action = str((step or {}).get("action") or "")
                    if action and not action.startswith("reuse:") and action not in seen_compat:
                        seen_compat.add(action)
                        compat_fallbacks.append(action)
                for key, value in (attempt.get("usage") or {}).items():
                    if isinstance(value, int) and not isinstance(value, bool):
                        usage[key] += value
    origin = urlsplit(str(endpoint.get("base_url") or ""))
    summary = {
        "status": status,
        "response_contract": RESPONSE_CONTRACT,
        "frames": frames_sent,
        "calls": calls,
        "frame_interval_sec": settings.frame_interval_sec,
        "max_frames_per_call": settings.max_frames_per_call,
        "max_frames_per_pass": settings.max_frames_per_pass,
        "model": endpoint.get("model"),
        "model_resolved": endpoint.get("resolved_model"),
        "model_source": endpoint.get("source"),
        "endpoint_origin": f"{origin.scheme}://{origin.hostname or ''}",
        "windows_by_status": dict(counts),
        "windows_reused": sum(bool(record.get("reused")) for record in records),
        "chunks_total": len(records),
        "source_items": sum(int(diag.get("source_items") or 0) for diag in round_diagnostics),
        "valid_items": sum(int(diag.get("valid_items") or 0) for diag in round_diagnostics),
        "facts_deduplicated": sum(int(diag.get("facts_deduplicated") or 0) for diag in round_diagnostics),
        "injected_facts": sum(int(diag.get("injected_facts") or 0) for diag in round_diagnostics),
        "rounds_with_desc": sum(int(diag.get("rounds_with_desc") or 0) for diag in round_diagnostics),
        "source_event_linked_items": sum(int(diag.get("source_event_linked_items") or 0)
                                         for diag in round_diagnostics),
        "sightings_diagnostic_only": sum(int(diag.get("sightings_diagnostic_only") or 0)
                                         for diag in round_diagnostics),
        "selected_facts": sum(int(diag.get("selected_facts") or 0) for diag in round_diagnostics),
        "dropped_dependency_links": sum(int(diag.get("dropped_dependency_links") or 0)
                                        for diag in round_diagnostics),
        "outside_round_range": {"count": sum(1 for item in dropped
                                             if item.get("reason") == "outside_round_range")},
        "dropped": _dropped_breakdown(dropped),
        "facts_by_round": facts_by_round,
        "usage": dict(usage),
        "compat_fallbacks": compat_fallbacks,
        "elapsed_sec": round(elapsed_sec, 3),
        "diagnostics_path": str(diagnostics_path),
        "video_path": str(video_path) if video_path else None,
        "video_sha256": video_sha256,
    }
    return {"response_contract": RESPONSE_CONTRACT, "summary": summary,
            "settings": asdict(settings), "windows": records}


def write_visual_diagnostics(*, diagnostics_dir: Path, diagnostics: dict) -> Path:
    diagnostics_dir = Path(diagnostics_dir)
    diagnostics_dir.mkdir(parents=True, exist_ok=True)
    path = diagnostics_dir / DIAGNOSTICS_NAME
    write_json(path, diagnostics)
    return path


def sync_selected_visual_dependencies(facts: list[dict], kept_ids: set[str] | None = None) -> int:
    """交付态依赖只保留本局 kept 非视觉事实 ID，并同步 source_event_ids。

    kept_ids 缺省时以同一 facts 列表内的非视觉事实为保留集；返回被剥离的依赖条数。
    """
    if kept_ids is None:
        kept_ids = {str(fact.get("fact_id")) for fact in facts
                    if isinstance(fact, dict) and fact.get("fact_id") and not _visual_fact(fact)}
    dropped = 0
    for fact in facts:
        if not _visual_fact(fact):
            continue
        payload = fact.get("payload") if isinstance(fact.get("payload"), dict) else None
        if payload is None:
            continue
        original = list(fact.get("depends_on") or [])
        depends_on = [fact_id for fact_id in original if str(fact_id) in kept_ids]
        dropped += len(original) - len(depends_on)
        fact["depends_on"] = list(depends_on)
        payload.pop("source_event_ids", None)
    return dropped


def _streams_by_round(entries: list[dict] | None) -> dict[int, dict]:
    """payload/full_payload 的逐局流视图；只取元数据容器，不做任何增强过滤。"""
    streams: dict[int, dict] = {}
    for entry in entries or []:
        if not isinstance(entry, dict):
            continue
        stream = entry.get("round_fact_stream")
        if not isinstance(stream, dict):
            continue
        try:
            round_no = int(entry.get("round_no", stream.get("round_no") or 0))
        except (TypeError, ValueError):
            continue
        streams[round_no] = stream
    return streams


def _base_facts(base_facts_by_round, round_no: int) -> list[dict]:
    """Stage 1 冻结的选材前基准事实；跳过自有视觉事实，避免旧视觉进任务书。"""
    if not isinstance(base_facts_by_round, dict):
        return []
    value = base_facts_by_round.get(round_no)
    if value is None:
        value = base_facts_by_round.get(str(round_no))
    if isinstance(value, dict):
        value = value.get("facts")
    return [fact for fact in value or [] if isinstance(fact, dict) and not _visual_fact(fact)]


def _task_stream(meta_stream: dict, facts: list[dict]) -> dict:
    """元数据取自交付流，facts 只取 Stage 1 冻结基准：正向来源隔离。"""
    stream = {key: deepcopy(value) for key, value in meta_stream.items() if key != "facts"}
    stream["facts"] = deepcopy(facts)
    stream["round_no"] = int(stream.get("round_no") or 0)
    return stream


def publish_visual_descs(*, payload: list[dict], full_payload: list[dict] | None,
                         base_facts_by_round, handoff_by_round, demo: DemoQuery,
                         video_path: Path | None, video_sha256: str, config: dict,
                         settings: VisualDescConfig, diagnostics_dir: Path) -> dict:
    """整场内存视觉入口：只读既有块缓存，事实并入两视图，返回完整视觉诊断。

    元数据取 full_payload（None 时取 payload）；每局任务书 facts 只取 Stage 1 冻结的
    base_facts_by_round。full 侧保留完整依赖，交付侧独立深拷贝后只保留本局 kept
    非视觉事实 ID。本函数不写任何文件，诊断目录仅用于读取既有块记录。
    """
    started = time.monotonic()
    diagnostics_dir = Path(diagnostics_dir)
    diagnostics_path = diagnostics_dir / DIAGNOSTICS_NAME
    selected_streams = _streams_by_round(payload)
    full_streams = _streams_by_round(full_payload)
    meta_streams = full_streams or selected_streams
    llm, endpoint = _vlm_config(config, settings)
    run = VisualDescRun.create(settings, load_cached_records(diagnostics_path))
    aliases = roster_aliases(demo)
    round_diagnostics: list[dict] = []
    round_items = list(meta_streams.items())
    workers = min(resolve_p3_concurrency(config), len(round_items)) if round_items else 1

    def _run_round(round_no: int, meta_stream: dict) -> tuple[int, list[dict], dict, list[dict]]:
        task_stream = _task_stream(meta_stream, _base_facts(base_facts_by_round, round_no))
        handoff_round = (handoff_by_round or {}).get(round_no) \
            or (handoff_by_round or {}).get(str(round_no)) or {}
        round_records: list[dict] = []
        facts, round_diag = build_round_visual_desc_facts(
            stream=task_stream, handoff_round=handoff_round, video_path=video_path,
            video_sha256=video_sha256, demo=demo, aliases=aliases, settings=settings,
            llm=llm, run=run, resolved_endpoint=endpoint, records_out=round_records,
        )
        return round_no, facts, round_diag, round_records

    def _round_span(item: tuple[int, dict]) -> float:
        video_range = (item[1] or {}).get("video_range") or {}
        return max(0.0, float(video_range.get("end_sec") or 0.0) - float(video_range.get("start_sec") or 0.0))

    if workers <= 1:
        ordered_results = [_run_round(round_no, meta_stream) for round_no, meta_stream in round_items]
    else:
        schedule_order = list(range(len(round_items)))
        if run.budget.unlimited:
            # 长回合优先入池，避免 3–4 块的局落在最后一波拉长尾延迟；合并阶段仍严格按局序写回。
            schedule_order.sort(key=lambda idx: _round_span(round_items[idx]), reverse=True)
        ordered_slots: list[tuple[int, list[dict], dict, list[dict]] | None] = [None] * len(round_items)
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="p3a-visual-desc") as executor:
            futures = {
                executor.submit(_run_round, round_items[idx][0], round_items[idx][1]): idx
                for idx in schedule_order
            }
            for future, idx in futures.items():
                ordered_slots[idx] = future.result()
        ordered_results = [slot for slot in ordered_slots if slot is not None]

    for round_no, facts, round_diag, round_records in ordered_results:
        run.append_records(round_records)
        round_diagnostics.append(round_diag)
        if not facts:
            continue
        full_stream = full_streams.get(round_no)
        if full_stream is not None:
            full_stream["facts"] = list(full_stream.get("facts") or []) + [deepcopy(fact) for fact in facts]
        selected_stream = selected_streams.get(round_no)
        if selected_stream is None:
            continue
        non_visual = [f for f in (selected_stream.get("facts") or []) if isinstance(f, dict) and not _visual_fact(f)]
        kept_ids = {str(f.get("fact_id")) for f in non_visual if f.get("fact_id")}
        selected_facts = compress_visual_desc_facts(
            [deepcopy(fact) for fact in facts],
            non_visual_facts=non_visual,
            video_range=selected_stream.get("video_range") or {},
        )
        round_diag["selected_facts"] = len(selected_facts)
        round_diag["dropped_dependency_links"] = sync_selected_visual_dependencies(
            selected_facts, kept_ids=kept_ids)
        selected_stream["facts"] = list(selected_stream.get("facts") or []) + selected_facts
    return finalize_visual_diagnostics(
        records=run.records, round_diagnostics=round_diagnostics, settings=settings,
        video_path=video_path, video_sha256=video_sha256, endpoint=endpoint,
        diagnostics_path=diagnostics_path, elapsed_sec=time.monotonic() - started,
    )


def _visual_ids_in_rounds(draft: dict) -> set[str]:
    ids: set[str] = set()
    for round_row in draft.get("rounds") or []:
        if not isinstance(round_row, dict):
            continue
        for fact in round_row.get("facts") or []:
            if _visual_fact(fact) and fact.get("fact_id"):
                ids.add(str(fact["fact_id"]))
    return ids


def build_adoption_account(draft: dict, *, options: dict | None = None,
                           legal: dict | None = None) -> dict:
    """采用账三分：进入请求 / C 候选引用 / legal 安放；正文显式表达待裁定。"""
    visual_ids = _visual_ids_in_rounds(draft)
    entered: set[str] = set()
    candidate_facts: set[str] = set()
    candidate_sentences = 0
    for round_row in draft.get("rounds") or []:
        if not isinstance(round_row, dict):
            continue
        numbering = round_row.get("fact_numbering")
        if isinstance(numbering, dict) and numbering:
            entered.update(fid for fid in visual_ids if fid in numbering)
        else:
            matched_raw: set[str] = set()
            compact_vd_count = 0
            for message in round_row.get("request_messages") or []:
                content = str(message.get("content") or "") if isinstance(message, dict) else ""
                matched_raw.update(fid for fid in visual_ids if fid in content)
                if not matched_raw and isinstance(message, dict) and message.get("role") == "user":
                    try:
                        decoded, _ = json.JSONDecoder().raw_decode(content)
                    except ValueError:
                        decoded = None
                    if isinstance(decoded, dict):
                        found_in_msg = sum(
                            1 for bucket in ("facts", "background_state")
                            for item in (decoded.get(bucket) or [])
                            if isinstance(item, dict) and item.get("type") == "visual_desc"
                        )
                        compact_vd_count = max(compact_vd_count, found_in_msg)
            if matched_raw:
                entered.update(matched_raw)
            elif compact_vd_count:
                # 无 fact_numbering 且请求已拆信封去 fact_id 时，按本回合实际视觉事实上限计数
                round_vids = [
                    str(f.get("fact_id")) for f in (round_row.get("facts") or [])
                    if isinstance(f, dict) and _visual_fact(f) and f.get("fact_id")
                ]
                entered.update(round_vids[:compact_vd_count])
        for candidate in round_row.get("candidates") or []:
            if not isinstance(candidate, dict):
                continue
            cited = [fid for fid in (candidate.get("fact_ids") or []) if fid in visual_ids]
            if cited:
                candidate_sentences += 1
                candidate_facts.update(cited)
    placed_facts: set[str] = set()
    placed_units = 0
    formal = legal.get("formal_account") if isinstance(legal, dict) else None
    for round_row in (formal or {}).get("rounds") or []:
        selected = set(round_row.get("selected_ids") or [])
        for line in round_row.get("lines") or []:
            if not isinstance(line, dict) or line.get("variant_id") not in selected:
                continue
            cited = [fid for fid in (line.get("support_fact_ids") or []) if fid in visual_ids]
            if cited:
                placed_units += 1
                placed_facts.update(cited)
    return {
        "contract": ADOPTION_CONTRACT,
        "entered_request_facts": len(entered),
        "c_candidate_cited_facts": len(candidate_facts),
        "c_candidate_cited_sentences": candidate_sentences,
        "legal_placed_facts": len(placed_facts) if legal is not None else None,
        "legal_placed_units": placed_units if legal is not None else None,
        "legal_explicit_expression_sentences": None,
        "legal_explicit_expression_status": "needs_ruling" if legal is not None else "pending_c_stage",
        "legal_explicit_expression_note": (
            "C 文本为自由文本，现有一文件范围内没有写手显式表达标记；"
            "不自行用关键词命中替代判据，待上级裁定口径"),
        "sources": {
            "draft": "llmb_draft_package.json",
            "options": "commentary_content_options.json" if options is not None else None,
            "legal": "legal-account.json" if legal is not None else None,
        },
    }


def write_adoption_account(*, draft_path: Path, diagnostics_dir: Path,
                           options_path: Path | None = None, legal_path: Path | None = None) -> dict:
    draft = read_json(Path(draft_path))
    if not isinstance(draft, dict):
        raise ValueError(f"draft package must be an object: {draft_path}")
    options = read_json(Path(options_path)) if options_path is not None and Path(options_path).is_file() else None
    legal = read_json(Path(legal_path)) if legal_path is not None and Path(legal_path).is_file() else None
    account = build_adoption_account(draft, options=options, legal=legal)
    diagnostics_dir = Path(diagnostics_dir)
    diagnostics_dir.mkdir(parents=True, exist_ok=True)
    write_json(diagnostics_dir / ADOPTION_NAME, account)
    return account


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", help="运行配置文件（YAML，采用账模式可不提供）")
    parser.add_argument("--facts", required=True, help="规则 A 事实流 JSON")
    parser.add_argument("--output", help="采用账输出目录")
    parser.add_argument("--adoption-account", action="store_true", help="离线复算采用账，不跑管线")
    parser.add_argument("--draft", help="采用账用的 llmb_draft_package.json")
    parser.add_argument("--options", help="采用账用的 commentary_content_options.json")
    parser.add_argument("--legal", help="采用账用的 legal-account.json")
    args = parser.parse_args(argv)
    if not args.adoption_account:
        parser.error("only --adoption-account mode is supported; P3A visual_desc runs inside run_phase3a_rule_facts")
    if not args.draft:
        parser.error("--adoption-account requires --draft")
    account = write_adoption_account(
        draft_path=Path(args.draft), diagnostics_dir=Path(args.output or Path(args.facts).parent),
        options_path=Path(args.options) if args.options else None,
        legal_path=Path(args.legal) if args.legal else None,
    )
    print(json.dumps(account, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
