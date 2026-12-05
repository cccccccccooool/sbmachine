"""统一语音测量：speech_units_v1 特征提取与时长估算。

设计依据：docs/plan/phase3-rule-tiny-one-way-voice-task-implementation-plan.md §11。
- `parse_features`：从文本提取可发音单位特征，不做任何时长假设。
- `measure_text`：在线测量入口；只有 validated profile 才给出安全上界。
- `load_profile` / `check_profile_match`：不可变 profile 的读取与指纹核对。
- `estimate_required_speed_factor`：只有 validated profile 且速度缩放已验证时才给建议。

本模块只使用 stdlib；不依赖 TTS 引擎或外部服务。
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

from sbmachine.common import count_spoken_chars

METRIC_VERSION = "speech_units_v1"
PROFILE_SCHEMA_VERSION = 1
BASE_SPEED_FACTOR = 1.0
MAX_SPEED_FACTOR = 1.5

_ZH_RE = re.compile(r"[\u4e00-\u9fff]")
_PAUSE_RE = re.compile(r"[，。！？、；：…,—]")
_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:[-.][A-Za-z0-9]+)*")
_ALNUM_ONLY_RE = re.compile(r"^[0-9]+$")
_NUMERIC_RE = re.compile(r"^[0-9]+(?:[.-][0-9]+)+$")
_TAG_RE = re.compile(r"[【\[][^】\]]{1,12}[】\]]")
_MD_NOISE_RE = re.compile(r"[*_`#>|~\-]")
_SPACE_RE = re.compile(r"\s+")

FEATURE_ORDER = [
    "zh_units",
    "english_words",
    "number_groups",
    "alnum_tokens",
    "pause_units",
]


class SpeechFeatureError(ValueError):
    """特征解析失败。"""


class ProfileError(ValueError):
    """profile 结构或状态错误。"""


class ProfileUnavailableError(ProfileError):
    """profile 缺失或指纹不匹配。"""


def _normalize_text(text: str) -> str:
    """归一化：剥离情绪标签、markdown 噪音、压缩空白。返回空串表示无可发音内容。"""
    if not isinstance(text, str):
        raise SpeechFeatureError(f"text must be str, got {type(text).__name__}")
    stripped = _TAG_RE.sub("", text)
    stripped = _MD_NOISE_RE.sub("", stripped)
    # 压缩为单空格而非删除：英文词边界依赖空白（"Snax throws a flash" 是 4 词，
    # 不是 1 个 token）；中文计数不受影响。
    stripped = _SPACE_RE.sub(" ", stripped)
    return stripped.strip()


def parse_features(text: str) -> dict:
    """提取 speech_units_v1 特征计数。

    规则（§11.1）：
    - 每个可发音汉字 1 个 zh_units。
    - 连续英文词/选手名按 1 个 english_words（Tauson 不算 6 个字符）。
    - 数字、小数、比分按 1 个 number_groups（3-2、1.5 都算一个组）。
    - C4、武器代号、混合字母数字串按 1 个 alnum_tokens（既含字母又含数字）。
    - 停顿标点进入 pause_units；情绪标签不计正文；空白/markdown 噪音剔除。
    """
    normalized = _normalize_text(text)
    if not normalized:
        return {
            "zh_units": 0,
            "english_words": 0,
            "number_groups": 0,
            "alnum_tokens": 0,
            "pause_units": 0,
        }

    zh_units = len(_ZH_RE.findall(normalized))
    pause_units = len(_PAUSE_RE.findall(normalized))

    english_words = 0
    number_groups = 0
    alnum_tokens = 0
    for match in _TOKEN_RE.finditer(normalized):
        token = match.group(0)
        if _NUMERIC_RE.match(token) or _ALNUM_ONLY_RE.match(token):
            number_groups += 1
        elif re.search(r"[A-Za-z]", token) and re.search(r"[0-9]", token):
            alnum_tokens += 1
        else:
            english_words += 1

    return {
        "zh_units": zh_units,
        "english_words": english_words,
        "number_groups": number_groups,
        "alnum_tokens": alnum_tokens,
        "pause_units": pause_units,
    }


def spoken_units_from_features(features: dict) -> int:
    """默认单位合计：各特征 1:1 相加。有 profile 时由 profile 系数决定，此处仅诊断。"""
    return int(sum(int(features.get(k, 0)) for k in FEATURE_ORDER))


_PROFILE_ROOT_OVERRIDE: Path | None = None


def configure_profile_root(path) -> None:
    """运行期覆盖 profile 根目录（实验工作树经 config 指向主树 data，不复制不链接）。"""
    global _PROFILE_ROOT_OVERRIDE
    _PROFILE_ROOT_OVERRIDE = Path(path) if path else None


def configure_profile_root_from_config(config: dict) -> None:
    from sbmachine.runtime.voice_task import get_voice_task

    voice_task = get_voice_task(config)
    configure_profile_root(voice_task.get("speech_profile_dir"))


def _profile_root(profile_id: str) -> Path:
    base = _PROFILE_ROOT_OVERRIDE if _PROFILE_ROOT_OVERRIDE is not None else Path("data")
    return base / "speech_profiles" / profile_id


def load_profile(profile_id: str) -> dict | None:
    """读取不可变 profile；缺失/损坏/字段不齐返回 None。"""
    if not profile_id:
        return None
    path = _profile_root(profile_id) / "profile.json"
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    if payload.get("profile_schema_version") != PROFILE_SCHEMA_VERSION:
        return None
    estimator = payload.get("duration_estimator") or {}
    safety = payload.get("safety") or {}
    required = [
        payload.get("profile_id"),
        payload.get("status"),
        estimator.get("feature_order"),
        estimator.get("coefficients_sec"),
        estimator.get("intercept_sec"),
        safety.get("upper_residual_sec"),
        safety.get("fixed_margin_sec"),
    ]
    if any(v is None for v in required):
        return None
    return payload


def validate_profile_status(profile: dict) -> str:
    """返回 status；非法状态抛 ProfileError。"""
    status = profile.get("status")
    if status not in {"validated", "exploration", "stale"}:
        raise ProfileError(f"invalid profile status: {status!r}")
    return status


def check_profile_match(
    profile: dict,
    *,
    engine_fingerprint: str,
    voice_fingerprint: str,
    preprocess_fingerprint: str,
) -> bool:
    """指纹一致性校验（Phase4 与任务单 profile 必须完全一致）。"""
    if not isinstance(profile, dict):
        return False
    return (
        profile.get("engine_fingerprint") == engine_fingerprint
        and profile.get("voice_fingerprint") == voice_fingerprint
        and profile.get("preprocess_fingerprint") == preprocess_fingerprint
    )


def _expected_duration_sec(profile: dict, features: dict) -> float | None:
    """按 profile 的线性估计器计算基准速度期望时长。"""
    estimator = profile.get("duration_estimator") or {}
    feature_order = list(estimator.get("feature_order") or [])
    coefficients = list(estimator.get("coefficients_sec") or [])
    intercept = float(estimator.get("intercept_sec") or 0.0)
    if len(feature_order) != len(coefficients):
        raise ProfileError("duration_estimator feature_order/coefficients length mismatch")
    total = intercept
    for name, coef in zip(feature_order, coefficients):
        total += float(coef) * float(features.get(name, 0))
    return max(0.0, total)


def _safe_upper_sec(profile: dict, features: dict) -> float | None:
    """safe upper = expected + calibrated upper residual + fixed margin（基准速度，与 speed 无关）。"""
    expected = _expected_duration_sec(profile, features)
    if expected is None:
        return None
    safety = profile.get("safety") or {}
    return expected + float(safety.get("upper_residual_sec") or 0.0) + float(safety.get("fixed_margin_sec") or 0.0)


def measure_text(
    text: str,
    emotion: str = "",
    profile_id: str | None = None,
    speed_factor: float = 1.0,
) -> dict:
    """在线测量：特征 + 估算时长 + 安全上界。

    - 无 profile / exploration / stale：不给出 safe_duration_upper_bound（禁止入分级）。
    - validated profile 才产生 estimated_duration_sec 与安全上界。
    """
    if not isinstance(speed_factor, (int, float)) or speed_factor <= 0:
        raise SpeechFeatureError(f"speed_factor must be positive, got {speed_factor!r}")

    features = parse_features(text)
    display_chars = count_spoken_chars(text)

    result = {
        "metric_version": METRIC_VERSION,
        "display_chars": display_chars,
        "spoken_units": spoken_units_from_features(features),
        "feature_counts": features,
        "estimated_duration_sec": None,
        "safe_duration_upper_bound_at_base_speed_sec": None,
        "profile_id": profile_id,
        "profile_status": "unavailable",
    }

    if profile_id:
        profile = load_profile(profile_id)
        if profile is None:
            return result
        status = validate_profile_status(profile)
        result["profile_status"] = status
        if status != "validated":
            return result
        expected = _expected_duration_sec(profile, features)
        if expected is not None:
            result["estimated_duration_sec"] = round(expected / float(speed_factor), 3)
        safe_upper = _safe_upper_sec(profile, features)
        if safe_upper is not None:
            result["safe_duration_upper_bound_at_base_speed_sec"] = round(safe_upper, 3)

    return result


def estimate_required_speed_factor(
    text: str,
    profile: dict,
    slot_duration_sec: float,
) -> float | None:
    """minimum_required_speed_factor = max(1.0, safe_upper / slot_duration_sec)。

    仅 validated profile 且速度缩放已验证（speed_scaling_verified=true 或缺省按 true 语义）时给出；
    否则返回 None（禁止用估算冒充安全分级）。
    """
    if not isinstance(profile, dict):
        return None
    if validate_profile_status(profile) != "validated":
        return None
    if slot_duration_sec <= 0:
        raise SpeechFeatureError(f"slot_duration_sec must be positive, got {slot_duration_sec!r}")
    if profile.get("speed_scaling_verified") is False:
        return None
    features = parse_features(text)
    safe_upper = _safe_upper_sec(profile, features)
    if safe_upper is None:
        return None
    return max(1.0, safe_upper / float(slot_duration_sec))


def resolve_speech_profile(config: dict) -> dict | None:
    """从主配置解析排程用 speech profile；不可用返回 None（调用方回退字数估时）。

    读取链与 phase4 同源：voice_task（规范来源 semantic.voice_task，迁移期
    兼容 phase4.voice_task）的 speech_profile_dir / speech_profile_id /
    三指纹。require_validated_profile（默认 true）时只认 validated 且指纹匹配的
    profile；指纹不配置时跳过匹配（profile_id 仍须解析到）。
    """
    from sbmachine.runtime.voice_task import get_voice_task

    voice_task = get_voice_task(config)
    profile_id = str(voice_task.get("speech_profile_id") or "")
    if not profile_id:
        return None
    configured_root = str(voice_task.get("speech_profile_dir") or "")
    if configured_root:
        # 兼容两种配置形态：根目录本身（…/speech_profiles）或其父目录（…/data）
        # ——configure_profile_root 期望父目录（root/speech_profiles/{id}）。
        root = Path(configured_root)
        if root.name != "speech_profiles":
            root = root / "speech_profiles"
        configure_profile_root(root.parent)
    profile = load_profile(profile_id)
    if profile is None:
        return None
    if validate_profile_status(profile) != "validated":
        return None
    if bool(voice_task.get("require_validated_profile", True)) is False:
        return profile
    engine = str(voice_task.get("engine_fingerprint") or "")
    voice = str(voice_task.get("voice_fingerprint") or "")
    preprocess = str(voice_task.get("preprocess_fingerprint") or "")
    if not all((engine, voice, preprocess)):
        return profile
    if not check_profile_match(
        profile,
        engine_fingerprint=engine,
        voice_fingerprint=voice,
        preprocess_fingerprint=preprocess,
    ):
        return None
    return profile


def estimated_duration_sec(
    text: str,
    emotion: str,
    profile: dict | None,
    units_per_sec: float,
    duration_margin: float,
) -> tuple[float, str]:
    """排程估时统一入口（p4r W2）：profile 优先，无 profile 回退字数估时。

    返回 (needed_sec, sizing_source)：
    - profile（validated）就绪：safe_duration_upper_bound_at_base_speed_sec
      （悲观占位——排程宁松勿紧，实测超窗由 P4A 三级处理兜底），
      sizing_source="estimated"；
    - 无 profile：units / (units_per_sec × duration_margin)（兼容旧字数口径，
      与 B 包 speech_capacity.safe_upper_sec 同式），sizing_source="estimate"。
    emotion 当前统一模型不区分（三情绪分档待用户补充分情绪参考音频后重标定
    v2），但签名保留——接线先通，模型切换时调用方不改。
    """
    if profile is not None:
        features = parse_features(text)
        upper = _safe_upper_sec(profile, features)
        if upper is not None:
            return round(max(0.0, float(upper)), 3), "estimated"
    units = count_spoken_chars(text)
    fallback = units / max(1e-6, float(units_per_sec) * float(duration_margin))
    return round(max(0.0, fallback), 3), "estimate"


def planned_duration_sec(
    text: str,
    emotion: str,
    profile: dict | None,
    units_per_sec: float,
    planning_speed_factor: float,
    feature_unit_weights: dict | None = None,
) -> tuple[float, str]:
    """C 排程乐观占位入口（p4r 融合 O1，2026-09-18）。

    base_estimate = profile 的 expected 预测（不叠加 upper_residual/fixed
    margin——悲观上界仍由 estimated_duration_sec 提供给其他安全上界调用者，
    不为本任务更改）；无可用预测时回退：E2（2026-09-19）起 feature_unit_weights
    （zh_unit 等效倍数，semantic.speech_rate 下配置，系数来自 E1 标定
    tools/calibrate_tts_baseline.py）非空时按特征加权口播量
    base = Σ(w_f × 特征计数) / units_per_sec（未配置的特征键按 1.0；负值/
    非数 fail-fast——英文/数字串系统性低估按标定数据修正）；weights 空/缺省
    保持原字数直除（合入即零行为漂移）。planned_slot_duration = base_estimate
    / planning_speed_factor。

    planning_speed_factor 是 C 排程容量规划参数（semantic.phase3c 下，缺省
    1.25——主动计入 P4 已有加速能力；旧配置未写不暗用旧悲观模式），不是
    要求 P4 无条件执行的语速——P4 按实测比值兑现，不重复乘该倍率（O3）。
    F1（2026-09-19 晚）：该参数退役（批次 F 情绪带模型取代 ÷1.25，计划书
    §二），调用方传 1.0——本函数返回修正中位估时；形参保留仅为签名兼容。
    只除一次：容量反馈、排程占位、计划输出使用同一结果，调用方不得各自
    再估或二次压缩（大纲 §3）。emotion 签名与 estimated_duration_sec 同
    （统一模型当前忽略，接线保留——三情绪重标定 v2 时调用方不改）。
    返回 (needed_sec, sizing_source)：profile 就绪 "estimated"，否则 "estimate"
    （E2 特征加权同样记 "estimate"，不新增枚举）。
    """
    if profile is not None:
        features = parse_features(text)
        expected = _expected_duration_sec(profile, features)
        if expected is not None:
            planned = float(expected) / max(1e-6, float(planning_speed_factor))
            return round(max(0.0, planned), 3), "estimated"
    if feature_unit_weights:
        features = parse_features(text)
        weighted = 0.0
        for name in FEATURE_ORDER:
            weight = feature_unit_weights.get(name, 1.0)
            if isinstance(weight, bool) or not isinstance(weight, (int, float)) or float(weight) < 0:
                raise ValueError(
                    f"feature_unit_weights[{name}] must be a non-negative number, got {weight!r}"
                )
            weighted += float(weight) * float(features.get(name, 0))
        base = weighted / max(1e-6, float(units_per_sec))
    else:
        units = count_spoken_chars(text)
        base = units / max(1e-6, float(units_per_sec))
    planned = base / max(1e-6, float(planning_speed_factor))
    return round(max(0.0, planned), 3), "estimate"
