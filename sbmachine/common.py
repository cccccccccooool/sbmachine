"""公共工具函数。提供路径解析、JSON 读写、hype 规则加载以及配置文件的集成读取支持。"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def resolve_path(value: str | Path | None, *, base: Path | None = None) -> Path | None:
    """将相对路径解析为绝对路径。"""
    if value is None or value == "":
        return None
    path = Path(value)
    if path.is_absolute():
        return path
    return (base or PROJECT_ROOT) / path


def require_path(value: str | Path | None, name: str, *, base: Path | None = None) -> Path:
    """解析路径并在为空时报错。"""
    path = resolve_path(value, base=base)
    if path is None:
        raise ValueError(f"缺少必填参数:{name}")
    return path


def require_debug_output(path: Path, name: str) -> Path:
    """防止单独运行的阶段覆盖已发布的流水线产物目录。"""
    resolved = path.resolve()
    for published_dir in (PROJECT_ROOT / "output" / "demo", PROJECT_ROOT / "output" / "sbmachine"):
        try:
            resolved.relative_to(published_dir.resolve())
        except ValueError:
            continue
        raise ValueError(
            f"{name} points at published output ({path}); use run.py or configure a custom debug output"
        )
    return path


def read_json(path: Path) -> Any:
    """读取 JSON 文件并返回解析后的对象。"""
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Any) -> Path:
    """将对象写入 JSON 文件。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def load_config(path_or_dir: Path | str | None = None) -> dict:
    """从 config/ 目录（递归合并所有 yaml 文件）或单个 yaml 文件中加载配置。"""
    from core.config_loader import load_config as _load
    return _load(path_or_dir)


# ── hype rules（模块级缓存，避免热路径每局读磁盘） ──
_HYPE_RULES_CACHE: dict | None = None
_CS_GAME_RULES_CACHE: dict | None = None


# K6 单源（2026-09-14 铁律清理）：CS2 回合时长（秒）——原 115.0 跨 4 文件
# 重复硬编码，改配置/改游戏版本时只动这里。
CS2_ROUND_DURATION_SEC = 115.0


def load_hype_rules() -> dict:
    """加载 Prompt/json/hype_rules.json，结果模块级缓存（进程内单例）。"""
    global _HYPE_RULES_CACHE
    if _HYPE_RULES_CACHE is None:
        path = PROJECT_ROOT / "Prompt" / "json" / "hype_rules.json"
        _HYPE_RULES_CACHE = json.loads(path.read_text(encoding="utf-8"))
    return _HYPE_RULES_CACHE


def load_cs_game_rules() -> dict:
    """加载 Phase3 的确定性 CS2 规则，热路径只读一次。"""
    global _CS_GAME_RULES_CACHE
    if _CS_GAME_RULES_CACHE is None:
        path = PROJECT_ROOT / "Prompt" / "json" / "cs_game_rules.json"
        _CS_GAME_RULES_CACHE = json.loads(path.read_text(encoding="utf-8"))
    return _CS_GAME_RULES_CACHE


def require_kill_chain_gap_sec(rules: dict | None = None) -> float:
    """从唯一配置来源取 kill_chain_gap_sec，必需字段非法即失败，不落任何默认值（二次整改 R3）。

    合法值：非布尔、有限的非负实数（间隔语义：0 = 仅同 tick 算连续）。
    缺字段 / 字符串 / null / 布尔 / NaN / Inf / 负值 → ValueError，定位配置文件与字段。
    """
    import math

    if rules is None:
        rules = load_cs_game_rules()
    scene = rules.get("scene")
    if not isinstance(scene, dict) or "kill_chain_gap_sec" not in scene:
        raise ValueError(
            "cs_game_rules.json: scene.kill_chain_gap_sec is required "
            "(Prompt/json/cs_game_rules.json); refusing to fall back to any default"
        )
    value = scene["kill_chain_gap_sec"]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(
            f"cs_game_rules.json: scene.kill_chain_gap_sec must be a number, "
            f"got {type(value).__name__!r} ({value!r})"
        )
    result = float(value)
    if not math.isfinite(result) or result < 0:
        raise ValueError(
            f"cs_game_rules.json: scene.kill_chain_gap_sec must be a finite non-negative number, "
            f"got {value!r}"
        )
    return result


def _output_cap(llm_config: dict, max_tokens: int | None) -> int | None:
    """输出 token 上限：显式参数 > 配置 max_tokens > 无上限(None)。
    封死失控生成（思考链/复读跑满 num_ctx 撞超时）——同时治速度和输出端爆上下文。"""
    cap = int(max_tokens or llm_config.get("max_tokens", 0) or 0)
    return cap if cap > 0 else None


def debug_output_dir(run_id: str) -> Path:
    """返回 output/debug/<run_id>/ 目录路径。"""
    return PROJECT_ROOT / "output" / "debug" / run_id


P3_CONCURRENCY_DEFAULT = 15
P3_CONCURRENCY_MAX = 32


def resolve_p3_concurrency(config_or_semantic: dict | None, *, default: int = P3_CONCURRENCY_DEFAULT) -> int:
    """P3 统一并发总闸（P3a 视觉 / P3b 写稿与修订 / P3c 选版 / 云端信号量共用）。

    优先读取唯一规范键 `semantic.p3_concurrency`；旧配置缺该键时依次平滑回退
    `direct_round_concurrency`、`cloud_request_concurrency`，并夹紧到 [1, 32]。
    """
    if not isinstance(config_or_semantic, dict):
        semantic: dict = {}
    elif isinstance(config_or_semantic.get("semantic"), dict):
        semantic = config_or_semantic["semantic"]
    else:
        semantic = config_or_semantic
    raw = None
    for key in ("p3_concurrency", "direct_round_concurrency", "cloud_request_concurrency"):
        candidate = semantic.get(key)
        if candidate is not None and not isinstance(candidate, bool):
            raw = candidate
            break
    if raw is None:
        value = int(default)
    else:
        try:
            value = int(raw)
        except (TypeError, ValueError):
            value = int(default)
    return max(1, min(P3_CONCURRENCY_MAX, value))


def resolve_llm_timeout_fields(llm_cfg: dict | None, semantic_cfg: dict | None = None) -> tuple[float | None, float | None]:
    """统一解析 (total_timeout_sec, queue_timeout_sec)：llm 段优先，兼容回退旧 semantic.cloud_* 键。"""
    llm = llm_cfg if isinstance(llm_cfg, dict) else {}
    semantic = semantic_cfg if isinstance(semantic_cfg, dict) else {}
    raw_total = llm.get("total_timeout_sec")
    if raw_total is None:
        raw_total = semantic.get("cloud_total_timeout_sec")
    raw_queue = llm.get("queue_timeout_sec")
    if raw_queue is None:
        raw_queue = llm.get("cloud_queue_timeout_sec")
    if raw_queue is None:
        raw_queue = semantic.get("cloud_queue_timeout_sec")
    total = float(raw_total) if raw_total else None
    queue = float(raw_queue) if raw_queue else None
    return total, queue


def resolve_backend(config: dict, stage: str) -> str:
    """解析推理后端：现行 P3 全线走云端 OpenAI 兼容 API（llm.backend 缺省固定 api）。"""
    del stage
    llm = config.get("llm", {}) if isinstance(config.get("llm", {}), dict) else {}
    return str(llm.get("backend") or "api").lower()

_SPOKEN_LATIN_RE = re.compile(r"[A-Za-z0-9]+")
_SPOKEN_LATIN_VOWELS = frozenset("aeiouy")


def _latin_run_syllables(run: str) -> int:
    """拉丁/数字连串的近似音节数（元音组计法，最少 1）。

    含数字的串（gr1ks、9mm）TTS 倾向逐字符拼读，按字符数计；
    纯字母词按元音组近似音节：blameF→2、hypex→2、NertZ→1、ZywOo→2、HeavyGod→3。
    """
    if any(ch.isdigit() for ch in run):
        return len(run)
    groups = 0
    prev_vowel = False
    for ch in run.lower():
        is_vowel = ch in _SPOKEN_LATIN_VOWELS
        if is_vowel and not prev_vowel:
            groups += 1
        prev_vowel = is_vowel
    return max(1, groups)


def count_spoken_chars(text: str) -> int:
    """口播字数：中文/符号逐字符计 1，拉丁/数字连串按近似音节数计。

    例："blameF击杀Tauson" → blameF(2) + 击杀(2) + Tauson(2) = 6。
    旧口径"整词记 1"在英文专名密集的解说里系统性低估朗读时长
    （vitg2 实测：8 个名字记 8 字，TTS 实读 ~40 音节，语音被压出槽位），
    故改为元音组近似音节：名字越密集预算消耗越快，门禁提前收紧。
    """
    if not text:
        return 0
    total = len(_SPOKEN_LATIN_RE.sub("", text))
    return total + sum(_latin_run_syllables(run) for run in _SPOKEN_LATIN_RE.findall(text))
