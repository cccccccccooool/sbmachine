"""Phase4A：TTS 合成独立阶段。

正式 options_v1 → render_v4 与兼容 final_script_v1 → render_v5：完整实排
优先；局部失效或整体不可呈现时，独立消费视图按原序剔除单元后继续，
保留原求解结果、来源身份及责任缺口。旧 schedule_v1 → render_v3 路径不变。

- synthesis_fn adapter：(runtime_cfg, tts_text, out_path, speed_factor) ->
  duration_sec。本地实现走 audio_service/gpt_sovits_client；远端 API 引擎
  只留接口注释与引擎指纹位，暂不实现（硬边界）。
- 幂等：缓存键 = 运行时指纹 + 文本 + speed（tts_cache_fingerprint），
  缓存命中 = 零成本重跑（缓存目录构造时创建）。
- 以下范围化实排（三段式）仅说明旧 schedule_v1 → render_v3 路径：
  A 逐单元合成与带判定：名义（C 修正中位估时）× 情绪带 = 接受目标
    （并被回合终点收紧）；带内自然语速直发（多数单元不再 atempo）；超带
    对同一条音频 ffmpeg atempo 保调变速压入带（tempo 一次计算、1% 样本级
    余量、≤max_speed_factor）；required tempo 超限或变速后仍超带 → 重抽
    （删该单元基准缓存键重新合成，≤ synthesis_max_retries，config 可调）；
    仍败 SynthesisError（fail-closed 保留：不删句/不截音频/不跨窗口搬句）。
  B 回合实排器（P4A 内部，不新增阶段）：按锚点顺序贪心——起点首选
    max(锚点, 前一名义头+前一名义)（按头跑：头按名义推进防漂移）；与前一条
    实际音频尾冲突时窗口内右移至该音频尾（妥协规则：不冲突位置必须优先）；
    窗口容不下则取窗口内最靠后偏好位接受有界重叠（重叠量 ≤ 前一条
    nominal×(band−1)，带封顶；违反=理论不可达兜底 → SynthesisError）。
    窗口右缘 = min(latest_start, 回合终点−本单元跨度)——回合终点硬限由此
    结构性保证。
  C 发布载荷：render_slot 写实排真实 start/end（end=起点+完整音频跨度，
    可越过下一条名义头=有界重叠）+ 实测时长 + 实际总倍率；新增
    nominal_duration_sec / emotion_band 两字段（preflight 核验与审计依据）。
- 融合透传：schedule 单元的 expression/expression_source/placement
  原样写进发布单元（旧包缺字段 → None，照常执行）；P4B 不重新解析。
- 发布包 v3 字段与 preflight._validate_render_package_v3 对齐：measured
  占位、资产绑定、槽位容纳实测、有界重叠。情绪标签进合成文本（[情绪]文本，
  现口径）；applied speed_factor 写进单元（required_speed_factor）。
"""
from __future__ import annotations

import hashlib
import json
import math
import shutil
import subprocess
from pathlib import Path
from typing import Callable

from sbmachine.commentary.editing.options_contract import resolve_speed_eligibility, validate_options_identity
from sbmachine.common import require_path, resolve_path
from sbmachine.media.av import _wav_info

_SCHEDULE_CONTRACT = "commentary_schedule_package_v1"
_RENDER_CONTRACT = "commentary_render_package_v3"
_RENDER_CONTRACT_V4 = "commentary_render_package_v4"
_RENDER_CONTRACT_V5 = "commentary_render_package_v5"
_FINAL_SCRIPT_CONTRACT = "commentary_final_script_v1"

SynthesisFn = Callable[[dict, str, Path, float], object]

# 情绪带缺省（正式值随计划包 tts_policy 下发，
# config semantic.phase3c.emotion_bands 兜底，此处为最后防线）。
_DEFAULT_EMOTION_BANDS = {"平述": 1.2, "激动": 1.4, "惊叹": 1.4}


def _tts_cache_key(text: str, fingerprint: str) -> str:
    return hashlib.sha256(f"{fingerprint}\0{text}".encode("utf-8")).hexdigest()


def default_synthesis_fn(tts_runtime: dict, tts_text: str, out_path: Path, speed_factor: float) -> float:
    """本地 sovits 实现。

    远端 API adapter（暂不实现）：签名同本函数——按引擎指纹区分缓存身份，
    实现时只需替换本函数并在 profile 重标定（新版本新目录）。
    """
    from audio_service.gpt_sovits_client import synthesize_emotional

    synthesize_emotional(tts_runtime, tts_text, out_path, speed_factor=float(speed_factor))
    _, _frames, duration = _wav_info(out_path)
    return duration


class SynthesisError(RuntimeError):
    """P4A 合成失败：不静默降级（发布包必须 measured；超带明确失败）。"""


def _synthesize_with_cache(
    tts_runtime: dict,
    tts_text: str,
    fingerprint: str,
    asset_path: Path,
    cache_root: Path,
    synthesis_fn: SynthesisFn,
    *,
    speed_factor: float = 1.0,
) -> float:
    """缓存命中复用，否则合成后回写缓存；返回实测时长（秒）。"""
    from audio_service.gpt_sovits_client import tts_cache_fingerprint  # noqa: F401  (接口位说明)

    cache_path = cache_root / f"{_tts_cache_key(tts_text, fingerprint)}.wav"
    if cache_path.exists():
        try:
            _wav_info(cache_path)
        except ValueError:
            cache_path.unlink()
        else:
            asset_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(cache_path, asset_path)
            _, _params, duration = _wav_info(asset_path)
            return duration
    asset_path.parent.mkdir(parents=True, exist_ok=True)
    synthesis_fn(tts_runtime, tts_text, asset_path, float(speed_factor))
    _, _params, verified = _wav_info(asset_path)
    if not math.isfinite(float(verified)) or float(verified) <= 0:
        raise SynthesisError("synthesized WAV has non-positive measured duration")
    cache_root.mkdir(parents=True, exist_ok=True)
    shutil.copy2(asset_path, cache_path)
    return float(verified)


def _slot_frames(slot_sec: float, sample_rate: int) -> int:
    return int(math.ceil(slot_sec * sample_rate - 1e-6))


def _ceil_ms(value: float) -> float:
    """毫秒网格向上取整：序列化 round(x, 3) 不得让起点早于计划允许的起点。"""
    return math.ceil(float(value) * 1000.0 - 1e-9) / 1000.0


def _required_slot_span(frames: int, sample_rate: int) -> float:
    """容纳边界：完整音频的毫秒网格外量化。

    span*sr 为整数时画布双端 round_half_even 平移不变（差恰为 span*sr
    ≥ frames）；非整数时最坏差为 floor(span*sr)，不足 frames 则再向外补
    1 毫秒。不裁音频、不放宽 preflight/画布检查、不提前播放来凑空间。
    """
    span = _ceil_ms(frames / float(sample_rate))
    product = span * sample_rate
    if float(product).is_integer() or product >= frames + 1:
        return span
    return _ceil_ms((frames + 1) / float(sample_rate))


_ATEMPO_SLACK_FRAMES = 2

# atempo 余量依据：ffmpeg atempo 输出长度存在 ±0.03%~0.9% 的重写漂移
# 且方向不定（本机 ffmpeg 7.1 实测 +570/-769/-641/+150 帧），固定 2 样本
# 不足以覆盖——按目标跨度 1% 取相对余量，2 样本为下限；变速后实测仍超带
# 则走重抽/fail-closed。
_ATEMPO_SLACK_RATIO = 0.01


def _atempo_wav(src: Path, dst: Path, tempo: float) -> None:
    """ffmpeg atempo 保调变速：对同一条基准音频变速，产物由调用方实测。

    atempo 取值域 0.5-100 覆盖 1.0-1.5；任何失败（缺 ffmpeg/非零退出/
    超时/产物不可读）按合成失败处理——fail-closed，不静默用原音频顶替。
    """
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        proc = subprocess.run(
            ["ffmpeg", "-y", "-i", str(src), "-filter:a", f"atempo={tempo:.6f}", "-vn", str(dst)],
            capture_output=True,
            timeout=300,
        )
    except subprocess.TimeoutExpired as exc:
        raise SynthesisError(f"ffmpeg atempo timed out after 300s: {src} -> {dst}") from exc
    if proc.returncode != 0 or not dst.exists():
        detail = proc.stderr.decode("utf-8", errors="replace")[-400:]
        raise SynthesisError(
            f"ffmpeg atempo failed for {src} -> {dst} (exit {proc.returncode}): {detail}"
        )
    try:
        _wav_info(dst)
    except ValueError as exc:
        raise SynthesisError(f"ffmpeg atempo produced unreadable WAV {dst}: {exc}") from exc


def _schedule_round_units(entries: list[dict]) -> list[dict]:
    """回合实排器：按锚点顺序贪心。

    输入 entries（锚点升序）：anchor/latest/span/nominal/band/unit_id 等。
    - 按头跑：后续起点首选 max(锚点, 前一名义头+前一名义)——头按名义推进防漂移。
    - 妥协规则（必须优先）：首选位与前一条实际音频尾冲突时，窗口内右移至
      该音频尾（零重叠位置存在则必须取）。
    - 有界重叠：窗口容不下零重叠位 → 取窗口内最靠后的偏好位
      （重叠最小化），重叠量 ≤ 前一条 nominal×(band−1)（带
      封顶）；违反 = 理论不可达兜底 → SynthesisError。
    窗口右缘 latest 由调用方给足 min(latest_start, 回合终点−本单元跨度)，
    回合终点硬限结构性保证。
    """
    placed: list[dict] = []
    prev_start: float | None = None
    prev_audio_end: float | None = None
    prev_nominal: float | None = None
    prev_band: float | None = None
    for entry in entries:
        anchor = float(entry["anchor"])
        latest = float(entry["latest"])
        span = float(entry["span"])
        if prev_start is None:
            start = anchor
        else:
            nominal_floor = prev_start + float(prev_nominal)
            preferred = max(anchor, nominal_floor)
            if preferred >= prev_audio_end - 1e-9 and preferred <= latest + 1e-9:
                # 名义推进位已无音频冲突（前一条自然收尾或已收完）且未出窗。
                # 头跑位同样受窗口右缘约束（回合终点硬限）——名义推进累积可把
                # preferred 推过 latest（r012_u023 卡点：头跑 1618.977+3.68s
                # 超回合终点），出窗时落零重叠妥协位。
                start = preferred
            elif prev_audio_end <= latest + 1e-9:
                # 妥协规则：窗口内存在不冲突位置，必须优先摆过去。
                start = _ceil_ms(prev_audio_end)
            else:
                # 窗口容不下零重叠位：取窗口内最靠后的偏好位（重叠最小化）。
                start = max(anchor, min(preferred, latest))
                overlap = prev_audio_end - start
                cap = float(prev_nominal) * (float(prev_band) - 1.0)
                if overlap > cap + 1e-6:
                    raise SynthesisError(
                        f"unit {entry['unit_id']}: bounded overlap {overlap:.3f}s "
                        f"exceeds band cap {cap:.3f}s (prev nominal "
                        f"{prev_nominal:.3f}s x band {prev_band:.2f}); publication "
                        "stopped (no auto-defer/drop/rearrange)"
                    )
        placed.append({**entry, "start": start, "end": start + span})
        prev_start = start
        prev_audio_end = start + span
        prev_nominal = float(entry["nominal"])
        prev_band = float(entry["band"])
    return placed


def synthesize_schedule_package(
    *,
    schedule_path: Path,
    output_render_path: Path,
    config: dict,
    dry_run: bool = False,
    synthesis_fn: SynthesisFn | None = None,
    progress_sink=None,
) -> dict:
    """P4A 主入口：计划包 → 逐单元合成（带判定）→ 回合实排 → 发布包 v3。

    dry_run：不合成不写文件（结构演练，估时占位推演，不产出可发布包）。
    synthesis_fn：可注入替身（测试）；缺省本地 sovits。
    """
    schedule = json.loads(Path(schedule_path).read_text(encoding="utf-8"))
    if str(schedule.get("contract")) != _SCHEDULE_CONTRACT:
        raise ValueError(f"P4A requires {_SCHEDULE_CONTRACT}, got {schedule.get('contract')!r}")

    from sbmachine.runtime.voice_task import get_voice_task

    p4 = config.get("phase4", {}) if isinstance(config.get("phase4", {}), dict) else {}
    voice_task = get_voice_task(config)
    sample_rate = int(p4.get("sample_rate", 32000))
    max_speed_factor = float((schedule.get("tts_policy") or {}).get("max_speed_factor")
                             or voice_task.get("max_speed_factor") or 1.5)
    # raw 音频身份不混入估时 profile 名（profile 若真选了不同
    # 参考音频，会让解析后的音频参数变化入 key，而非仅去掉名称）。voice_task
    # 的 max_speed_factor 仍取用；speech_profile_id 仅用于估时策略身份（llmc）。
    speech_profile_id = str(voice_task.get("speech_profile_id") or "")
    # 保留语义声明：profile_id 变量仅作向后兼容占位；raw 缓存键不消费。

    # F1：情绪带——计划包 tts_policy（C 随包下发）优先，config
    # semantic.phase3c.emotion_bands 兜底，代码缺省最后防线。
    bands = dict(_DEFAULT_EMOTION_BANDS)
    semantic_cfg = config.get("semantic") if isinstance(config.get("semantic"), dict) else {}
    phase3c_cfg = semantic_cfg.get("phase3c") if isinstance(semantic_cfg.get("phase3c"), dict) else {}
    cfg_bands = phase3c_cfg.get("emotion_bands")
    if isinstance(cfg_bands, dict) and cfg_bands:
        bands.update({str(k): float(v) for k, v in cfg_bands.items()})
    sched_bands = (schedule.get("tts_policy") or {}).get("emotion_bands")
    if isinstance(sched_bands, dict) and sched_bands:
        bands.update({str(k): float(v) for k, v in sched_bands.items()})
    for name, value in bands.items():
        if not math.isfinite(value) or value <= 1.0:
            raise ValueError(f"emotion band for {name!r} must be > 1.0, got {value!r}")
    synthesis_max_retries = max(0, int(phase3c_cfg.get("synthesis_max_retries", 3)))

    from audio_service.gpt_sovits_client import read_config as read_tts_config, tts_cache_fingerprint

    tts_runtime_path = (
        require_path(p4.get("tts_config", "audio_service/gpt_sovits_runtime.yaml"), "phase4.tts_config")
        if not dry_run
        else resolve_path(p4.get("tts_config", "audio_service/gpt_sovits_runtime.yaml"))
    )
    tts_runtime: dict = config.get("tts_runtime") or {}
    if not tts_runtime and tts_runtime_path is not None and tts_runtime_path.is_file():
        tts_runtime = read_tts_config(tts_runtime_path)

    asset_root = (
        resolve_path(p4.get("phase4a_asset_dir", "output/sbmachine/p4a_tts_assets"))
        or Path("output/sbmachine/p4a_tts_assets")
    )
    cache_root = (
        resolve_path(p4.get("tts_cache_dir", "output/tts_cache"))
        or Path("output/tts_cache")
    )
    synth = synthesis_fn or default_synthesis_fn
    if not dry_run:
        # W3 缓存修复：目录创建提前到阶段启动（命中/回写两分支都不再依赖既有目录）
        cache_root.mkdir(parents=True, exist_ok=True)
        asset_root.mkdir(parents=True, exist_ok=True)

    totals = {"units": 0, "synthesized": 0, "cache_hits": 0, "atempo_applied": 0, "resynthesized": 0}
    rounds_out: list[dict] = []
    total_rounds = len(schedule.get("rounds", []))
    fps = float((schedule.get("timeline") or {}).get("render_timebase_fps", 30))
    from sbmachine.commentary.editing.arrangement import slot_ticks

    for round_index, round_entry in enumerate(schedule.get("rounds", []), start=1):
        round_id = str(round_entry.get("round_id"))
        round_out = dict(round_entry)
        units_out: list[dict] = []
        # C 侧 gate_notes（表达 default 留痕等）原样透传进发布包
        gate_notes: list[dict] = list(round_entry.get("gate_notes") or [])
        units = sorted(
            round_entry.get("render_units") or [],
            key=lambda u: float((u.get("render_slot") or {}).get("start_sec", 0.0)),
        )
        video_range = round_entry.get("video_range") if isinstance(round_entry.get("video_range"), dict) else {}
        round_end = float(video_range.get("end_sec") or 0.0)
        if round_end <= 0:
            raise SynthesisError(f"round {round_id}: video_range.end_sec missing/invalid for band scheduling")

        # ---- A 段：逐单元合成与带判定（名义×带=接受目标，回合终点收紧） ----
        prepared: list[dict] = []
        for unit in units:
            slot = unit.get("render_slot") or {}
            text = str(unit.get("final_text") or "")
            emotion = str(unit.get("emotion") or "")
            unit_id = str(unit.get("unit_id"))
            if not text.strip():
                continue
            if slot.get("start_sec") is None:
                raise SynthesisError(
                    f"unit {unit_id}: schedule unit missing render_slot.start_sec "
                    "(band scheduling anchors on C slots)"
                )
            anchor = _ceil_ms(float(slot.get("start_sec")))
            nominal = float(unit.get("estimated_duration_sec") or 0.0)
            if nominal <= 0:
                raise SynthesisError(
                    f"unit {unit_id}: estimated_duration_sec must be positive for band "
                    f"scheduling, got {nominal}"
                )
            band = float(bands.get(emotion, 1.4))
            totals["units"] += 1
            tts_text = f"[{emotion}]{text}" if emotion else text

            def _synthesize(speed: float) -> tuple[float, str, Path]:
                fingerprint = tts_cache_fingerprint(
                    tts_runtime, tts_text, speed_factor=float(speed),
                )
                asset_path = asset_root / f"{unit_id}.{_tts_cache_key(tts_text, fingerprint)[:16]}.wav"
                cache_path = cache_root / f"{_tts_cache_key(tts_text, fingerprint)}.wav"
                if not dry_run and cache_path.exists():
                    totals["cache_hits"] += 1
                else:
                    totals["synthesized"] += 1
                if dry_run:
                    # 结构演练：不合成——按估时占位推演（不产出可发布包）
                    return float(unit.get("estimated_duration_sec") or 0.0), fingerprint, asset_path
                duration = _synthesize_with_cache(
                    tts_runtime, tts_text, fingerprint, asset_path, cache_root, synth,
                    speed_factor=float(speed),
                )
                return duration, fingerprint, asset_path

            # 接受目标：名义×带，且被回合终点硬限收紧（锚点+完整音频不得出回合）。
            target = min(nominal * band, round_end - anchor)
            if target <= 0:
                raise SynthesisError(
                    f"unit {unit_id}: non-positive band target {target:.3f}s "
                    f"(nominal {nominal:.3f}s x band {band:.2f}, round end {round_end:.3f}s, "
                    f"anchor {anchor:.3f}s)"
                )
            fingerprint_base = tts_cache_fingerprint(
                tts_runtime, tts_text, speed_factor=1.0,
            )
            duration = fingerprint = asset_path = applied_speed = span_sec = None
            attempts = synthesis_max_retries + 1
            for attempt in range(1, attempts + 1):
                duration, fingerprint, asset_path = _synthesize(1.0)
                if dry_run:
                    span_sec = _ceil_ms(float(duration))
                    applied_speed = 1.0
                    break
                wav_params, asset_frames, _ = _wav_info(asset_path)
                span_sec = _required_slot_span(asset_frames, wav_params.framerate)
                if span_sec <= target + 1e-6:
                    # 带内：自然语速直发（多数单元走这里，不再 atempo）。
                    applied_speed = 1.0
                    break
                # 超带 → atempo 压入带（tempo 一次计算，1% 样本级余量，≤1.5）。
                target_frames = _slot_frames(target, wav_params.framerate)
                slack = max(_ATEMPO_SLACK_FRAMES, math.ceil(target_frames * _ATEMPO_SLACK_RATIO))
                tempo = max(1.0, asset_frames / max(1, target_frames - slack))
                if tempo <= max_speed_factor + 1e-9:
                    # 派生文件：命名含单元标识+倍率；只落 asset_root 不进缓存
                    # （可由基准 WAV+倍率确定性重建，不新增第二套缓存体系）。
                    fitted_path = asset_root / f"{unit_id}.atempo-{tempo:.6f}.wav"
                    _atempo_wav(asset_path, fitted_path, tempo)
                    fitted_params, fitted_frames, fitted_duration = _wav_info(fitted_path)
                    fitted_span = _required_slot_span(fitted_frames, fitted_params.framerate)
                    if fitted_span <= target + 1e-6:
                        totals["atempo_applied"] += 1
                        duration = fitted_duration
                        asset_path = fitted_path
                        applied_speed = tempo
                        span_sec = fitted_span
                        break
                # 本次抽签压不进带 → 重抽（删基准缓存键重合成）或最终失败。
                if attempt >= attempts:
                    raise SynthesisError(
                        f"unit {unit_id}: measured {duration:.3f}s (span {span_sec:.3f}s) "
                        f"exceeds band target {target:.3f}s (nominal {nominal:.3f}s x band "
                        f"{band:.2f}, round-end capped at {round_end:.3f}s); required tempo "
                        f"{tempo:.3f}x vs max {max_speed_factor:.3f}x after "
                        f"{synthesis_max_retries} resynthesis; publication stopped "
                        "(no auto-defer/drop/rearrange)"
                    )
                totals["resynthesized"] += 1
                stale_cache = cache_root / f"{_tts_cache_key(tts_text, fingerprint_base)}.wav"
                if stale_cache.exists():
                    stale_cache.unlink()
            prepared.append({
                "unit": unit,
                "unit_id": unit_id,
                "slot": slot,
                "text": text,
                "emotion": emotion,
                "anchor": anchor,
                "span": span_sec,
                # 自然时长（变速前）与最终时长（后处理）分记（
                # 原 WAV 与变速 WAV 不能互相冒充；渲染包写自然及最终时长）。
                "duration": float(duration),
                "natural_duration_sec": round(float(duration) * float(applied_speed), 6)
                if float(applied_speed) > 1.0 else round(float(duration), 6),
                "processed_duration_sec": round(float(duration), 6),
                "fingerprint": fingerprint,
                "asset_path": asset_path,
                "applied_speed": float(applied_speed),
                "nominal": nominal,
                "band": band,
            })

        # ---- B 段：回合实排器 ----
        entries: list[dict] = []
        for item in prepared:
            latest_raw = item["unit"].get("latest_start_sec")
            latest = round_end - float(item["span"])
            if latest_raw is not None and float(latest_raw) >= float(item["anchor"]) - 1e-9:
                # C 可把槽位排在 latest_start 之后（过期限不淘汰，照常排）。
                # 已过期
                # 的 deadline 不得倒挂窗口——右缘维持回合终点，零重叠妥协位回归
                # 可达；仅仍未过期的 deadline 参与收紧（r012_u015 卡点）。
                latest = min(latest, float(latest_raw))
            entries.append({**item, "latest": latest})
        placed = _schedule_round_units(entries)

        # ---- C 段：发布载荷（实排真实 start/end + 实测时长 + 实际总倍率） ----
        for item in placed:
            unit = item["unit"]
            slot = item["slot"]
            start_sec = _ceil_ms(float(item["start"]))
            end_sec = start_sec + float(item["span"])
            start_tick, end_tick = slot_ticks(start_sec, end_sec, fps)
            units_out.append({
                "unit_id": item["unit_id"],
                "sequence": int(unit.get("sequence") or 0),
                "source_edit_id": unit.get("source_edit_id"),
                "source_candidate_ids": list(unit.get("source_candidate_ids") or []),
                "final_text": item["text"],
                "fact_ids": list(unit.get("fact_ids") or []),
                "requires_edit_ids": list(unit.get("requires_edit_ids") or []),
                # 融合透传（修改 6）：C 的表达与位置声明原样写进发布单元；
                # 旧 schedule 缺字段 → None，照常执行（P4B 不重新解析）。
                "expression": unit.get("expression"),
                "expression_source": unit.get("expression_source"),
                "placement": unit.get("placement"),
                "established_at_sec": unit.get("established_at_sec"),
                "latest_start_sec": unit.get("latest_start_sec"),
                "valid_until_sec": unit.get("valid_until_sec"),
                "sizing_source": "measured",
                "measured_duration_sec": round(float(item["duration"]), 6),
                # 自然时长与后处理时长分记（atempo 单元二者不同；
                # 未变速单元相等）。渲染包写自然及最终时长、资产哈希、选择档。
                "natural_duration_sec": round(float(item["natural_duration_sec"]), 6),
                "processed_duration_sec": round(float(item["processed_duration_sec"]), 6),
                "audio_asset": str(item["asset_path"]),
                "cache_fingerprint": item["fingerprint"],
                # C 修正中位名义与本单元生效带（preflight
                # 核验与审计依据；语义变更说明见计划书 §五）。
                "nominal_duration_sec": round(float(item["nominal"]), 6),
                "emotion_band": round(float(item["band"]), 3),
                "render_slot": {
                    "slot_id": slot.get("slot_id") or item["unit_id"],
                    "timeline_id": slot.get("timeline_id") or "",
                    "start_sec": round(start_sec, 3),
                    "end_sec": round(end_sec, 3),
                    "start_tick": int(start_tick),
                    "end_tick": int(end_tick),
                },
                "emotion": item["emotion"],
                "emotion_score": unit.get("emotion_score"),
                "text_source": unit.get("text_source") or "llmc_arranged",
                "required_speed_factor": round(float(item["applied_speed"]), 3),
                "max_speed_factor": round(max_speed_factor, 3),
            })
        round_out["render_units"] = units_out
        round_out["gate_notes"] = gate_notes
        rounds_out.append(round_out)
        if progress_sink is not None:
            try:
                progress_sink(round_index, total_rounds, "round", round_id)
            except Exception:
                pass

    payload = {
        "contract": _RENDER_CONTRACT,
        "pipeline_mode": schedule.get("pipeline_mode", "direct_round_v1"),
        "producer": "phase4a",
        "package_status": schedule.get("package_status", "ready"),
        "source": dict(schedule.get("source") or {}),
        "timeline": dict(schedule.get("timeline") or {}),
        "tts_policy": {
            "max_speed_factor": max_speed_factor,
            "emotion_bands": dict(bands),
            "emotion_text_prefix": True,
        },
        "rounds": rounds_out,
    }
    if not dry_run:
        Path(output_render_path).parent.mkdir(parents=True, exist_ok=True)
        Path(output_render_path).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    return {"pipeline_mode": payload["pipeline_mode"], **totals}



# ── 联合选择与排程（P4A 唯一最终排程者）──

OUTCOME_FEASIBLE = "feasible"
OUTCOME_INFEASIBLE_PROVEN = "infeasible_proven"
OUTCOME_UNKNOWN_BUDGET = "unknown_budget_exhausted"
OUTCOME_INVALID_INPUT = "invalid_input_or_asset"


def _unit_release_sec(unit: dict, round_start: float) -> float:
    """变体最早开口：证据事实最大成立时刻（含回合起点）。"""
    established = unit.get("established_at_sec")
    if established is not None:
        return max(round_start, float(established))
    return round_start


def _unit_hard_end_sec(unit: dict, round_end: float) -> float | None:
    """变体最晚说完：当前状态断言的最小有效期（整变体保守口径）；
    无当前状态断言为 None（仅受回合终点约束）。"""
    valid_until = unit.get("valid_until_sec")
    if valid_until is not None:
        return min(round_end, float(valid_until))
    return round_end


def _place_edf(variants: list[dict], round_end: float) -> dict | None:
    """EDF（最早期限优先）放置：单机、释放时间、截止期限。

    对已选变体集合做可行性放置：按 hard_end 升序排，逐个贪心放置
    （start = max(release, prev_end)），检查 end ≤ hard_end。
    返回 {variant_id: (start, end)} 或 None（不可行）。
    """
    placement: dict[str, tuple[float, float]] = {}
    prev_end = 0.0
    ordered = sorted(variants, key=lambda v: (
        v["hard_end_sec"] if v["hard_end_sec"] is not None else round_end,
        v["release_sec"],
        v["variant_id"],
    ))
    for variant in ordered:
        start = max(variant["release_sec"], prev_end)
        end = start + variant["duration_sec"]
        hard_end = variant["hard_end_sec"] if variant["hard_end_sec"] is not None else round_end
        if end > hard_end + 1e-6:
            return None
        placement[variant["variant_id"]] = (round(start, 3), round(end, 3))
        prev_end = end
    return placement


def _place_release_order(variants: list[dict], round_end: float) -> dict | None:
    """释放顺序放置（第二启发式）：按 release 升序贪心。"""
    placement: dict[str, tuple[float, float]] = {}
    prev_end = 0.0
    ordered = sorted(variants, key=lambda v: (v["release_sec"], v["variant_id"]))
    for variant in ordered:
        start = max(variant["release_sec"], prev_end)
        end = start + variant["duration_sec"]
        hard_end = variant["hard_end_sec"] if variant["hard_end_sec"] is not None else round_end
        if end > hard_end + 1e-6:
            return None
        placement[variant["variant_id"]] = (round(start, 3), round(end, 3))
        prev_end = end
    return placement


def _expand_dependency_closure(unit_ids: set[str], units_by_id: dict[str, dict]) -> set[str]:
    """依赖闭包展开：选中单元的 all_of 前提（含传递）全部入选。"""
    closure = set(unit_ids)
    stack = list(unit_ids)
    while stack:
        current = stack.pop()
        unit = units_by_id.get(current)
        if unit is None:
            continue
        for dep in unit.get("requires_edit_ids") or []:
            if dep not in closure:
                closure.add(dep)
                stack.append(dep)
    return closure


def _infeasibility_certificate(variants: list[dict], round_end: float,
                               placement_failure: str) -> dict | None:
    """独立不可行证书（V3 红线：贪心失败 ≠ 无解证明；须独立依据）。

    优先出具结构证书（单变体跨度 > 硬窗），否则出具放置冲突证书
    （EDF+释放双启发式均失败的具体冲突单元）。
    """
    for variant in variants:
        hard_end = variant["hard_end_sec"] if variant["hard_end_sec"] is not None else round_end
        span = variant["duration_sec"]
        available = hard_end - variant["release_sec"]
        if span > available + 1e-6:
            return {
                "kind": "unit_span_exceeds_hard_window",
                "unit_id": variant["variant_id"],
                "span_sec": round(span, 3),
                "release_sec": round(variant["release_sec"], 3),
                "hard_end_sec": round(hard_end, 3),
                "available_sec": round(available, 3),
                "basis": "单变体最短跨度 > 硬窗可用（与放置顺序无关，结构不可行）",
            }
    # 无结构证书：双启发式放置失败 → 冲突证书（非独立证明，如实标注）
    return {
        "kind": "placement_conflict",
        "detail": placement_failure,
        "basis": "EDF 与释放顺序双启发式均无法放置（非独立无解证明；"
                 "正式不可行证书须穷举或独立约束推导）",
    }


def _joint_select_units(
    units: list[dict],
    durations: dict[str, float],
    round_start: float,
    round_end: float,
) -> dict:
    """候选表口径联合选择（内部核心）：核心优先 + 可选填充 + 四态。

    内部实现：契约级入口 joint_select_and_schedule(record,
    durations, budget) 消费内容选项记录后经本核心放置；单元列表口径
    （单元列表 + 显式回合区间）经同名公共入口的列表形态分派进入。

    输入：
    - units：变体列表（含 core 标记、established/valid_until、requires_edit_ids）
    - durations：variant_id → 真实时长（measured 或 simulated）
    - round_start / round_end：回合区间

    硬约束（五条）：
    1. 依赖闭包：核心单元的 all_of 前提全部入选
    2. mandatory 覆盖：核心单元全部入选（fixture 口径：core=True 即 mandatory）
    3. 时间窗：release ≤ start；start + duration ≤ hard_end
    4. 非重叠：已选变体互不重叠（单机放置）
    5. 回合边界：全部在 [round_start, round_end] 内

    输出四态 + 选择 + 放置 + 账本 + 证书（infeasible_proven 必附）。
    """
    import time as _time
    started = _time.monotonic()

    units_by_id = {str(u.get("edit_id") or u.get("variant_id")): u for u in units}
    all_ids = set(units_by_id)

    # 宇宙引用检查——requires 引用不在单元
    # 宇宙的单元不可选（账本 provider_absent）；不可选沿前提链反向传播
    # （前提不可选 ⇒ 依赖它的单元连带不可选，闭包约束 ② 的对偶）。
    # 核心单元（自身悬空或前提链断裂）遇此 → invalid_input_or_asset（fail-closed，
    # 不静默选带悬空依赖的核心）。
    unselectable: set[str] = set()
    for uid, unit in units_by_id.items():
        if any(str(dep) not in units_by_id for dep in unit.get("requires_edit_ids") or []):
            unselectable.add(uid)
    changed = True
    while changed:
        changed = False
        for uid, unit in units_by_id.items():
            if uid in unselectable:
                continue
            if any(str(dep) in unselectable for dep in unit.get("requires_edit_ids") or []):
                unselectable.add(uid)
                changed = True
    core_unselectable = sorted(uid for uid in unselectable
                               if bool(units_by_id[uid].get("core")))
    if core_unselectable:
        return {
            "outcome": OUTCOME_INVALID_INPUT,
            "certificate": {
                "kind": "provider_absent",
                "unit_ids": core_unselectable,
                "basis": "core unit requires outside the unit universe (dangling "
                         "provider chain); fail-closed, not silently selected",
            },
            "selected_ids": [], "placement": {}, "dropped": [],
            "solve_time_sec": round(_time.monotonic() - started, 6),
        }

    # 变体画像（release/hard_end/duration）
    profiles: dict[str, dict] = {}
    for uid, unit in units_by_id.items():
        duration = float(durations.get(uid, 0.0))
        if duration <= 0:
            return {
                "outcome": OUTCOME_INVALID_INPUT,
                "certificate": {"kind": "missing_duration", "unit_id": uid},
                "selected_ids": [], "placement": {}, "dropped": [],
                "solve_time_sec": round(_time.monotonic() - started, 6),
            }
        profiles[uid] = {
            "variant_id": uid,
            "duration_sec": duration,
            "release_sec": _unit_release_sec(unit, round_start),
            "hard_end_sec": _unit_hard_end_sec(unit, round_end),
            "core": bool(unit.get("core")),
            "requires": [str(r) for r in (unit.get("requires_edit_ids") or [])],
        }

    # 1) 核心集合 + 依赖闭包（硬约束 1+2）
    core_ids = {uid for uid, p in profiles.items() if p["core"]}
    must_select = _expand_dependency_closure(core_ids, units_by_id)
    # 闭包引入的单元视为核心（前提必须播出）
    for uid in must_select:
        profiles[uid]["core"] = True

    # 2) 核心放置（硬约束 3+4+5）：双启发式（EDF + 释放顺序）
    core_profiles = [profiles[uid] for uid in sorted(must_select)]
    placement = _place_edf(core_profiles, round_end)
    if placement is None:
        placement = _place_release_order(core_profiles, round_end)
    if placement is None:
        # 核心不可放置 → 尝试出独立证书
        certificate = _infeasibility_certificate(core_profiles, round_end, "core_placement_failed")
        return {
            "outcome": OUTCOME_INFEASIBLE_PROVEN,
            "certificate": certificate,
            "selected_ids": [], "placement": {},
            "dropped": [{"unit_id": uid, "reason": "core_unplaceable"}
                        for uid in sorted(all_ids)],
            "solve_time_sec": round(_time.monotonic() - started, 6),
        }

    # 3) 可选填充（授权降级：有空间再选，无空间舍弃留痕）。
    # 闭包适用于一切已选单元（可选含内）——选可选单元须其
    # 前提（含传递）同选；前提放不下 → 该可选连带放弃（不单独入选留下
    # 悬空依赖）。前提按 (release, id) 序先放、依赖者最后（承接语义）。
    selected = set(must_select)
    dropped: list[dict] = []
    optional_ids = sorted(all_ids - must_select)
    prev_end_map = {uid: placement[uid][1] for uid in placement}
    for uid in optional_ids:
        if uid in unselectable:
            dropped.append({"unit_id": uid, "reason": "provider_absent"})
            continue
        closure = _expand_dependency_closure({uid}, units_by_id)
        missing = sorted(closure - selected - {uid},
                         key=lambda m: (profiles[m]["release_sec"], m))
        trial: dict[str, tuple[float, float]] = {}
        trial_end = max(prev_end_map.values()) if prev_end_map else round_start
        placeable = True
        for mid in [*missing, uid]:
            profile = profiles[mid]
            start = max(profile["release_sec"], trial_end)
            end = start + profile["duration_sec"]
            hard_end = profile["hard_end_sec"] if profile["hard_end_sec"] is not None else round_end
            if end <= hard_end + 1e-6 and end <= round_end + 1e-6:
                trial[mid] = (round(start, 3), round(end, 3))
                trial_end = end
            else:
                placeable = False
                break
        if placeable:
            placement.update(trial)
            selected.update(trial)
            prev_end_map.update({mid: pos[1] for mid, pos in trial.items()})
        else:
            dropped.append({"unit_id": uid, "reason": "optional_closure_unsatisfiable"})

    # 4) 未入选可选的账本
    for uid in optional_ids:
        if uid not in selected and not any(d["unit_id"] == uid for d in dropped):
            dropped.append({"unit_id": uid, "reason": "optional_not_selected"})

    core_satisfied = core_ids <= selected
    outcome = OUTCOME_FEASIBLE if core_satisfied else OUTCOME_INFEASIBLE_PROVEN
    return {
        "outcome": outcome,
        "certificate": None,
        "selected_ids": sorted(selected),
        "placement": {uid: list(pos) for uid, pos in sorted(placement.items())},
        "dropped": dropped,
        "solve_time_sec": round(_time.monotonic() - started, 6),
        "core_placed": len(core_ids & selected),
        "core_total": len(core_ids),
    }


# ---------------------------------------------------------------------------
# 契约级入口（commentary_content_options_v1 回合记录 → 联合选择）：
# joint_select_and_schedule(record, durations=None, budget=None)。
# 消费完整选项合同：组互斥（at_most_one + drop_authorized 权限）、跨组冲突集、
# mandatory 覆盖责任、依赖闭包（all_of 传递 + any_of 每子表至少一）、时间窗、
# 批准速度档、预算参数（unknown_budget_exhausted 可触发）、选择账本
# （选中/变速/没合成/舍弃区分）。fixture 口径核心（_joint_select_units）
# 保留为内部实现，列表形态经公共入口兼容分派进入。
# ---------------------------------------------------------------------------

_SEARCH_NODE_CAP = 4096
_MANDATORY_TIERS = ("core_result", "core_process")


def _record_approved_speeds(record: dict) -> list[float]:
    """批准速度档：record 声明优先，未声明=仅自然速度。

    读取容错多键：approved_speed_factors / max_speed_factor /
    tts_policy.max_speed_factor / speed_policy.max_speed_factor。只升速不降速
    （<1 剔除）；自然速度 1.0 恒在档（未处理音频永远合法）；升序去重。
    """
    raw: list[float] = []

    def _collect(source: object) -> None:
        if source is None:
            return
        if isinstance(source, (int, float)) and not isinstance(source, bool):
            raw.append(float(source))
        elif isinstance(source, (list, tuple)):
            raw.extend(float(s) for s in source
                       if isinstance(s, (int, float)) and not isinstance(s, bool))

    _collect(record.get("approved_speed_factors"))
    _collect(record.get("max_speed_factor"))
    for policy_key in ("tts_policy", "speed_policy"):
        policy = record.get(policy_key)
        if isinstance(policy, dict):
            _collect(policy.get("max_speed_factor"))
    factors = sorted({f for f in raw if math.isfinite(f) and f >= 1.0})
    if 1.0 not in factors:
        factors.insert(0, 1.0)
    return factors


def _unit_speed_policy(unit: dict, speeds: list[float]) -> dict:
    """仅过滤既有批准档；normal 严格小于 1.5，不生成替代速度档。"""
    eligibility = resolve_speed_eligibility(unit)
    allowed = sorted({1.0, *(float(f) for f in speeds
                            if math.isfinite(f) and f >= 1.0
                            and (f < 1.5 or (eligibility == "short_reaction" and f <= 1.5)))})
    return {"speed_eligibility": eligibility,
            "eligibility_basis": "unit.speed_eligibility" if unit.get("speed_eligibility") in (
                "normal", "short_reaction") else "missing_or_invalid_defaults_normal",
            "approved_speed_factors": allowed, "max_speed_factor": max(allowed),
            "excluded_speed_factors": [f for f in speeds if f not in allowed]}


def _disposition_basis(view: dict, uid: str, natural: float | None, speeds: list[float],
                       *, start: float | None = None, end: float | None = None,
                       factor: float | None = None) -> dict:
    variant = view["variants_by_id"][uid]
    policy = _unit_speed_policy(variant, speeds)
    release = _ceil_ms(view["release_by_id"][uid])
    reference = view["reference_by_id"][uid]
    deadline = min(view["round_end"], reference) if reference is not None else view["round_end"]
    group = view["groups_by_id"].get(view["group_of"][uid], {})
    basis = {"speed_policy": policy, "release_sec": release, "deadline_sec": deadline,
             "natural_duration_sec": natural, "available_from_release_sec": max(0.0, deadline - release),
             "short_version_basis": "no_explicit_approved_short_version_contract",
             "group_id": view["group_of"][uid], "drop_authorized": group.get("drop_authorized") is True,
             "ladder_order": ["natural", "approved_short", "defer", "eligible_speed", "authorized_drop"],
             "requires": variant["requires"],
             "placement_attempts": list(view.get("placement_attempts_by_id", {}).get(uid, []))}
    if natural is not None:
        basis["natural_fits_from_release"] = _ceil_ms(natural) <= deadline - release + 1e-6
        basis["speed_candidates"] = [
            {"speed_factor": f, "duration_sec": d, "fits_from_release": d <= deadline - release + 1e-6}
            for d, f in _speed_duration_candidates(natural, policy["approved_speed_factors"])]
    if start is not None:
        deferred = round(max(0.0, start - release), 6)
        basis.update(start_sec=start, end_sec=end, speed_factor=factor, deferred_sec=deferred,
                     action="eligible_speed" if factor is not None and factor > 1.0 else
                            "defer" if deferred > 0 else "natural")
    return basis


def _parse_options_record(record: dict) -> tuple[dict | None, list[str]]:
    """回合选项记录结构解析（fail-closed）：悬空引用/形态缺陷 → (None, problems)。

    release_sec 或 established_at_sec 约束最早开口；缺省为回合起点。
    hard_end_sec/valid_until_sec 收紧事实有效期，与真实播放终点共同约束完整音频。
    """
    problems: list[str] = []
    if not isinstance(record, dict):
        return None, ["record is not a dict"]
    if "variants" not in record and "rounds" in record:
        return None, ["package record passed; per-round options record required"]
    for key in ("variants", "groups", "coverage_obligations", "conflict_sets"):
        entries = record.get(key, [])
        if not isinstance(entries, list) or any(not isinstance(entry, dict) for entry in entries):
            return None, [f"record.{key} must be a list of objects"]
    if record.get("status") == "ready" and not record.get("variants"):
        return None, ["ready round has no content variants"]
    if not isinstance(record.get("gate_notes", []), list):
        return None, ["record.gate_notes must be a list"]
    video_range = record.get("playback_range") or record.get("video_range") or {}
    try:
        round_start = float(video_range["start_sec"])
        round_end = float(video_range["end_sec"])
    except (KeyError, TypeError, ValueError):
        return None, ["record.video_range.start_sec/end_sec required"]
    if not math.isfinite(round_start) or not math.isfinite(round_end) or round_end <= round_start:
        return None, [f"record.video_range degenerate: [{round_start}, {round_end}]"]

    variants_by_id: dict[str, dict] = {}
    for variant in record.get("variants") or []:
        vid = str(variant.get("variant_id") or "")
        if not vid:
            problems.append("variant missing variant_id")
            continue
        if vid in variants_by_id:
            problems.append(f"duplicate variant_id: {vid}")
            continue
        if "sequence" in variant and (type(variant["sequence"]) is not int or variant["sequence"] < 1):
            problems.append(f"variant {vid} sequence must be a positive integer")
        if not isinstance(variant.get("text"), str) or not variant["text"].strip():
            problems.append(f"variant {vid} text must be non-empty")
        variants_by_id[vid] = variant
    groups_by_id: dict[str, dict] = {}
    for group in record.get("groups") or []:
        gid = str(group.get("group_id") or "")
        if not gid:
            problems.append("group missing group_id")
            continue
        if gid in groups_by_id:
            problems.append(f"duplicate group_id: {gid}")
            continue
        mode = str(group.get("selection_mode") or "at_most_one")
        if mode != "at_most_one":
            problems.append(f"unsupported selection_mode {mode!r} (group {gid})")
        members_raw = group.get("variant_ids", [])
        if not isinstance(members_raw, list):
            problems.append(f"group {gid} variant_ids must be a list")
            continue
        members = [str(v) for v in members_raw]
        drop_authorized = group.get("drop_authorized") is True
        if not members and not drop_authorized:
            problems.append(f"required group {gid} has no variants")
        groups_by_id[gid] = {
            "group_id": gid, "variant_ids": members,
            "selection_mode": mode, "drop_authorized": drop_authorized,
        }
    obligations: list[dict] = []
    obligations_by_id: dict[str, dict] = {}
    for obligation in record.get("coverage_obligations") or []:
        oid = str(obligation.get("obligation_id") or "")
        if not oid:
            problems.append("obligation missing obligation_id")
            continue
        if oid in obligations_by_id:
            problems.append(f"duplicate obligation_id: {oid}")
            continue
        tier = str(obligation.get("tier") or "")
        entry = {
            "obligation_id": oid, "tier": tier,
            "mandatory": obligation.get("mandatory") is True,
        }
        obligations_by_id[oid] = entry
        obligations.append(entry)
    conflicts: list[dict] = []
    for conflict in record.get("conflict_sets") or []:
        cid = str(conflict.get("conflict_id") or "")
        try:
            max_selected = int(conflict.get("max_selected", 1))
        except (TypeError, ValueError):
            problems.append(f"conflict {cid} max_selected not int")
            continue
        if max_selected < 1:
            problems.append(f"conflict {cid} max_selected < 1")
            continue
        conflicts.append({
            "conflict_id": cid,
            "variant_ids": [str(v) for v in conflict.get("variant_ids") or []],
            "max_selected": max_selected,
        })

    # 引用完整性（悬空 → fail-closed）
    group_of: dict[str, str] = {}
    release_by_id: dict[str, float] = {}
    hard_end_by_id: dict[str, float | None] = {}
    for vid, variant in variants_by_id.items():
        gid = str(variant.get("group_id") or "")
        if gid not in groups_by_id:
            problems.append(f"variant {vid} references unknown group {gid!r}")
        else:
            group_of[vid] = gid
            if vid not in groups_by_id[gid]["variant_ids"]:
                problems.append(f"variant {vid} not listed in group {gid} variant_ids")
        release = variant.get("release_sec")
        if release is None:
            release = variant.get("established_at_sec")
        hard_end = variant.get("hard_end_sec")
        if hard_end is None:
            hard_end = variant.get("valid_until_sec")
        if release is None:
            release_by_id[vid] = round_start
        else:
            try:
                release_by_id[vid] = float(release)
                if not math.isfinite(release_by_id[vid]):
                    problems.append(f"variant {vid} release_sec must be finite")
            except (TypeError, ValueError):
                problems.append(f"variant {vid} non-numeric release_sec")
                release_by_id[vid] = round_start
        hard_end_by_id[vid] = None
        if hard_end is not None:
            if (isinstance(hard_end, bool) or not isinstance(hard_end, (int, float))
                    or not math.isfinite(hard_end)):
                problems.append(f"variant {vid} hard_end_sec must be finite")
            else:
                hard_end_by_id[vid] = min(round_end, float(hard_end))
        for cover in variant.get("covers") or []:
            if str(cover) not in obligations_by_id:
                problems.append(f"variant {vid} covers unknown obligation {cover!r}")
        requires = variant.get("requires") or {}
        if not isinstance(requires, dict):
            problems.append(f"variant {vid} requires must be an object")
            continue
        if (not isinstance(requires.get("all_of", []), list)
                or not isinstance(requires.get("any_of", []), list)
                or any(not isinstance(group, list) for group in requires.get("any_of", []))):
            problems.append(f"variant {vid} requires must contain lists")
            continue
        for dep in requires.get("all_of") or []:
            if str(dep) not in variants_by_id:
                problems.append(f"variant {vid} requires.all_of dangling: {dep!r}")
        for subgroup in requires.get("any_of") or []:
            members = [str(m) for m in subgroup or []]
            if not members:
                problems.append(f"variant {vid} requires.any_of empty subgroup")
            for member in members:
                if member not in variants_by_id:
                    problems.append(f"variant {vid} requires.any_of dangling: {member!r}")
    for gid, group in groups_by_id.items():
        for vid in group["variant_ids"]:
            if vid not in variants_by_id:
                problems.append(f"group {gid} references unknown variant {vid!r}")
    for conflict in conflicts:
        for vid in conflict["variant_ids"]:
            if vid not in variants_by_id:
                problems.append(f"conflict {conflict['conflict_id']} references unknown variant {vid!r}")
    covered_obligations: set[str] = set()
    for variant in variants_by_id.values():
        covered_obligations.update(str(c) for c in variant.get("covers") or [])
    for oid, obligation in obligations_by_id.items():
        if obligation["mandatory"] and oid not in covered_obligations:
            problems.append(f"mandatory obligation {oid} has no provider variant")
    if problems:
        return None, problems
    ordered_groups = list(dict.fromkeys(group_of.values()))
    return {
        "round_start": round_start, "round_end": round_end,
        "variants_by_id": variants_by_id, "groups_by_id": groups_by_id,
        "obligations": obligations, "obligations_by_id": obligations_by_id,
        "conflicts": conflicts, "group_of": group_of,
        "sequence_by_id": {
            vid: variant.get("sequence", ordered_groups.index(group_of[vid]) + 1)
            for vid, variant in variants_by_id.items()
        },
        "release_by_id": release_by_id, "hard_end_by_id": hard_end_by_id,
    }, []


def _variant_preference(vid: str, variant: dict, known: dict[str, float]) -> tuple:
    """确定性偏好：已知实测时长优先（缓存命中先于新合成），再短时长，再 id。"""
    if vid in known:
        size = known[vid]
    else:
        audit = variant.get("estimate_audit") if isinstance(variant.get("estimate_audit"), dict) else {}
        try:
            size = float(audit.get("estimated_duration_sec"))
        except (TypeError, ValueError):
            size = float("inf")
    return (0 if vid in known else 1, size, vid)


def _closure_all_of(selected: set[str], variants_by_id: dict[str, dict]) -> set[str]:
    """all_of 传递闭包：选中变体的必要前提（含传递）全部入选（共享前提只计一份）。"""
    closure = set(selected)
    stack = list(selected)
    while stack:
        current = stack.pop()
        variant = variants_by_id.get(current)
        if variant is None:
            continue
        requires = variant.get("requires") or {}
        for dep in requires.get("all_of") or []:
            dep = str(dep)
            if dep not in closure:
                closure.add(dep)
                stack.append(dep)
    return closure


def _pending_anyof(selected: set[str], variants_by_id: dict[str, dict]) -> list[tuple[str, list[str]]]:
    """已选变体未满足的 any_of 前提子表 (dependent_id, 成员列表)，依赖者 id 序。"""
    pending: list[tuple[str, list[str]]] = []
    for vid in sorted(selected):
        variant = variants_by_id.get(vid)
        if variant is None:
            continue
        requires = variant.get("requires") or {}
        for subgroup in requires.get("any_of") or []:
            members = [str(m) for m in subgroup or []]
            if members and not any(m in selected for m in members):
                pending.append((vid, members))
    return pending


def _group_conflict_violation(selected: set[str], parsed: dict) -> str | None:
    """组互斥 + 冲突集检查：违反返回描述，否则 None。"""
    group_of = parsed["group_of"]
    per_group: dict[str, int] = {}
    for vid in selected:
        gid = group_of.get(vid)
        if gid is None:
            continue
        per_group[gid] = per_group.get(gid, 0) + 1
    for gid, count in sorted(per_group.items()):
        if count > 1:
            return f"group {gid} at_most_one violated ({count} selected)"
    for conflict in parsed["conflicts"]:
        overlap = sorted(vid for vid in conflict["variant_ids"] if vid in selected)
        if len(overlap) > conflict["max_selected"]:
            return (f"conflict_set {conflict['conflict_id']} max_selected="
                    f"{conflict['max_selected']} exceeded: {overlap}")
    return None


def _speed_duration_candidates(natural: float, speeds: list[float]) -> list[tuple[float, float]]:
    """批准速度档进入联合决策——单元时长候选序列。

    自然速度恒首选（能不变速就不变速）；f>1 按毫秒网格向上取整（放置按
    不小于压缩时长规划，实测复验在 R 层 atempo 复量复验）。只升速不降速
    （<1 档剔除，与 _record_approved_speeds 同口径）。
    返回 [(duration_sec, factor)]，时长降序（自然在前）。
    """
    natural = float(natural)
    candidates: list[tuple[float, float]] = [(natural, 1.0)]
    seen = {round(natural, 6)}
    for factor in sorted(speeds):
        if factor <= 1.0 + 1e-9:
            continue
        compressed = math.ceil(natural / factor * 1000.0) / 1000.0
        if compressed <= 0 or round(compressed, 6) in seen:
            continue
        seen.add(round(compressed, 6))
        candidates.append((compressed, float(factor)))
    return candidates


def _place_precedence_complete(
    specs: list[dict],
    round_start: float,
    round_end: float,
    speeds: list[float],
    node_cap: int = _SEARCH_NODE_CAP,
    fixed: dict[str, tuple[float, float, float]] | None = None,
    duration_candidates_by_id: dict[str, list[tuple[float, float]]] | None = None,
) -> tuple[dict[str, tuple[float, float]], dict[str, float], dict[str, float], str]:
    """表达依赖时序 + 速度档联合决策的完备回溯放置。

    约束（每个已选单元）：release ≤ start；start+duration ≤ hard_end（无
    hard_end 受回合终点）；已放置互不重叠（单机）；**前提先说**——
    全部 all_of 与实际选中的 any_of 提供者的结束 ≤ 依赖者开始。

    fixed：预置固定单元（vid → (start, end, factor)），占位不动，新单元
    在其周围空闲带落位（可选填充复用）。duration_candidates_by_id 仅供生产
    复量填入真实速度档时长；缺省保持通用求解器原语义。

    完备性：分支 = 「下一放置单元」（前提齐备者）×「时长候选」（自然
    优先、批准档内升速）×「候选起点」（release / 提供者结束 / 已放置
    单元结束中 ≥ 下界的规范时刻）。任一可行排程可经该分支达（规范起点
    论证：可行排程中每个单元的起点必受 release/提供者结束/他单元结束之
    一约束），穷尽 = 模型内不可行的独立依据；节点上限截断 = 未证明
    （capped，调用方如实返回 unknown，不出伪 proven）。

    返回 (placement, factors, eff, status)；status ∈ feasible /
    infeasible_exhausted / capped。
    """
    specs_by_id = {spec["id"]: spec for spec in specs}
    candidates_by_id = (duration_candidates_by_id if duration_candidates_by_id is not None else {
        spec["id"]: _speed_duration_candidates(spec["natural"], spec.get("speeds", speeds))
        for spec in specs
    })
    placement: dict[str, tuple[float, float]] = {}
    factors: dict[str, float] = {}
    eff: dict[str, float] = {}
    fixed_count = 0
    if fixed:
        for fid, (fs, fe, ff) in fixed.items():
            placement[fid] = (float(fs), float(fe))
            factors[fid] = float(ff)
            eff[fid] = float(fe) - float(fs)
            fixed_count += 1
    nodes = 0
    capped = False

    def remaining_can_fit() -> bool:
        # 先放宽到“所有剩余句都用最快批准档、仅等待前提”。连这个下界也
        # 超时，枚举前文速度没有意义；能过下界仍须走原来的完整排程。
        earliest_end = {vid: end for vid, (_start, end) in placement.items()}
        remaining = set(specs_by_id) - earliest_end.keys()
        while remaining:
            progressed = False
            for vid in sorted(remaining):
                spec = specs_by_id[vid]
                if any(provider not in earliest_end for provider in spec["providers"]):
                    continue
                start = max([spec["release"], *(
                    earliest_end[provider] for provider in spec["providers"]
                )])
                duration = min(duration for duration, _factor in candidates_by_id[vid])
                end = start + duration
                ceiling = spec["hard_end"] if spec["hard_end"] is not None else round_end
                if end > min(ceiling, round_end) + 1e-6:
                    return False
                # 实际放置会四舍五入到毫秒。下界向下取整，不能因累计
                # 舍入误差把原本可行的毫秒边界误剪掉。
                earliest_end[vid] = math.floor(end * 1000.0) / 1000.0
                remaining.remove(vid)
                progressed = True
            if not progressed:
                return False
        return True

    def recurse() -> bool:
        nonlocal nodes, capped
        if len(placement) == len(specs_by_id) + fixed_count:
            return True
        if not remaining_can_fit():
            return False
        nodes += 1
        if nodes > node_cap:
            capped = True
            return False
        for spec in sorted(specs, key=lambda item: item["id"]):
            vid = spec["id"]
            if vid in placement:
                continue
            if any(provider not in placement for provider in spec["providers"]):
                continue
            floor = spec["release"]
            for provider in spec["providers"]:
                floor = max(floor, placement[provider][1])
            ceiling = spec["hard_end"] if spec["hard_end"] is not None else round_end
            starts = {floor}
            for _pid, (_ps, pe) in placement.items():
                if pe >= floor:
                    starts.add(pe)
            for duration, factor in candidates_by_id[vid]:
                for start in sorted(starts):
                    end = start + duration
                    if start > spec.get("latest_start", round_end) + 1e-6:
                        continue
                    if end > ceiling + 1e-6 or end > round_end + 1e-6:
                        continue
                    if any(start < pe - 1e-6 and ps < end - 1e-6
                           for ps, pe in placement.values()):
                        continue
                    placement[vid] = (round(start, 3), round(end, 3))
                    factors[vid] = factor
                    eff[vid] = duration
                    if recurse():
                        return True
                    del placement[vid]
                    del factors[vid]
                    del eff[vid]
                    if capped:
                        return False
        return False

    if recurse():
        return placement, factors, eff, "feasible"
    return {}, {}, {}, ("capped" if capped else "infeasible_exhausted")


def _place_presentation_ladder(
    specs: list[dict], round_start: float, round_end: float, speeds: list[float],
    *, duration_candidates_by_id: dict[str, list[tuple[float, float]]] | None = None,
    attempts: list[dict] | None = None,
) -> tuple[dict, dict, dict, str]:
    """正文不变：原位自然语速 → 合法后移 → 逐单元批准档；截断不越级。

    当前合同无独立的已批准短版声明，不将同组备选或短反应资格冒充短版许可。
    """
    candidates = duration_candidates_by_id if duration_candidates_by_id is not None else {
        spec["id"]: _speed_duration_candidates(spec["natural"], spec.get("speeds", speeds))
        for spec in specs
    }
    natural = {uid: [(duration, factor) for duration, factor in values if factor == 1.0]
               for uid, values in candidates.items()}
    stages = ("natural", "defer", "eligible_speed")
    for stage in stages:
        current = candidates if stage == "eligible_speed" else natural
        stage_specs = [{**spec, "latest_start": spec["release"]} for spec in specs] if stage == "natural" else specs
        if any(not values for values in current.values()):
            result = ({}, {}, {}, "asset_unavailable")
        else:
            result = _place_precedence_complete(
                stage_specs, round_start, round_end, speeds,
                duration_candidates_by_id=current)
        status = result[3]
        if attempts is not None:
            attempts.append({"stage": stage, "placement_status": status,
                             "unit_ids": [spec["id"] for spec in specs],
                             "speed_factors_by_id": {uid: [factor for _duration, factor in values]
                                                     for uid, values in current.items()}})
            if stage == "natural" and status != "feasible":
                attempts.append({"stage": "approved_short", "placement_status": "skipped",
                                 "basis": "no_explicit_approved_short_version_contract"})
        if status in {"feasible", "capped"}:
            return result
    return result


def _trial_topological_order(
    ids: set[str], variants_by_id: dict[str, dict], release_by_id: dict[str, float],
) -> list[str]:
    """填充试放的时序安全序——前提先于依赖者（all_of 与试放集内
    any_of 成员同约束），(release, id) 定并列确定性；环（合同校验外赘）按
    (release, id) 兜底序出，不死循环。"""
    remaining = set(ids)
    ordered: list[str] = []
    while remaining:
        progressed = False
        for vid in sorted(remaining, key=lambda m: (release_by_id.get(m, 0.0), m)):
            requires = variants_by_id.get(vid, {}).get("requires") or {}
            providers = ({str(d) for d in (requires.get("all_of") or [])}
                         | {str(m) for subgroup in (requires.get("any_of") or [])
                            for m in (subgroup or [])})
            if providers & remaining:
                continue
            ordered.append(vid)
            remaining.discard(vid)
            progressed = True
            break
        if not progressed:
            ordered.extend(sorted(remaining, key=lambda m: (release_by_id.get(m, 0.0), m)))
            break
    return ordered


def _joint_select_record(record: dict, durations: dict | None, budget: float | None) -> dict:
    """契约级联合选择：消费 commentary_content_options_v1 回合记录。

    硬约束（五条，合同口径）：
    1. 组互斥 at_most_one + 跨组冲突集 max_selected；
    2. 显式 mandatory=true 的覆盖责任至少有一个已选提供者；tier 不授予必播权限；
    3. 依赖闭包：all_of 传递全选、any_of 每子表至少选一、共享前提一份；
    4. 事实 release/有效期、播放边界、非重叠与 C 的已选叙事顺序；
    5. 只在批准速度档内变速（record 声明，未声明=仅自然速度）。

    预算语义：durations 缺失的必选变体=需实测；budget=剩余获批获取额度
    （变体数），None=0（未申报预算=未获批）。必选时长缺失不可宣称可行 →
    unknown_budget_exhausted（诊断含缺口与预算账），不编不可行证书；
    可选变体时长缺失 → 不选（账本 not_synthesized）。

    求解：确定性回溯（mandatory 提供者 + 必选组代表 + any_of 前提联合
    指派，节点上限 _SEARCH_NODE_CAP），首个可行即止（未证明最优，如实
    标注）；放置用 _place_precedence_complete 完备回溯（表达依赖
    时序——提供者结束 ≤ 依赖者开始；穷尽=独立依据、截断=unknown 不出
    伪 proven；批准速度档联合决策）。drop_authorized=false 的组=无舍弃
    授权：组内容要么入选、要么回合不可行（证书留痕），无静默丢弃通道；
    true 的组=可授权舍弃（账本记权限依据）。
    """
    import time as _time
    started = _time.monotonic()

    parsed, problems = _parse_options_record(record)
    if parsed is None:
        return {
            "round_id": record.get("round_id") if isinstance(record, dict) else None,
            "outcome": OUTCOME_INVALID_INPUT,
            "certificate": {"kind": "invalid_record", "problems": problems[:20]},
            "selected_ids": [], "placement": {}, "selection_ledger": [],
            "dropped": [], "budget": None,
            "solve_time_sec": round(_time.monotonic() - started, 6),
            "search": {"nodes": 0, "capped": False, "not_proven_optimal": False},
            "mandatory_covered": 0, "mandatory_total": 0,
        }

    round_start = parsed["round_start"]
    round_end = parsed["round_end"]
    variants_by_id = parsed["variants_by_id"]
    groups_by_id = parsed["groups_by_id"]
    obligations = parsed["obligations"]
    group_of = parsed["group_of"]
    sequence_by_id = parsed["sequence_by_id"]
    unavailable = set(record.get("unavailable_variant_ids") or [])

    known: dict[str, float] = {}
    for vid, seconds in (durations or {}).items():
        try:
            value = float(seconds)
        except (TypeError, ValueError):
            continue
        if value > 0:
            known[str(vid)] = value
    speeds = _record_approved_speeds(record)
    speed_policies = {vid: _unit_speed_policy(variant, speeds)
                      for vid, variant in variants_by_id.items()}
    placement_attempts_by_id: dict[str, list[dict]] = {}
    budget_available = budget if isinstance(budget, (int, float)) and budget >= 0 else 0

    def preference(vid: str) -> tuple:
        return _variant_preference(vid, variants_by_id[vid], known)

    mandatory_obs = sorted(
        (o for o in obligations if o["mandatory"]), key=lambda o: o["obligation_id"])
    providers: dict[str, list[str]] = {}
    for ob in mandatory_obs:
        providers[ob["obligation_id"]] = sorted(
            (vid for vid, v in variants_by_id.items()
             if ob["obligation_id"] in {str(c) for c in (v.get("covers") or [])}),
            key=preference)
    required_groups = sorted(
        (gid for gid, g in groups_by_id.items() if not g["drop_authorized"]),
        key=lambda gid: gid)
    choice_points: list[tuple[str, str, list[str]]] = [
        ("obligation", ob["obligation_id"], providers[ob["obligation_id"]])
        for ob in mandatory_obs
    ] + [
        ("group", gid, sorted(groups_by_id[gid]["variant_ids"], key=preference))
        for gid in required_groups
    ]

    nodes = 0
    capped = False
    placement_capped = False
    incumbent: dict | None = None
    unknown_candidate: dict | None = None
    infeasible_example: dict | None = None

    def evaluate(selected: set[str]) -> None:
        nonlocal incumbent, unknown_candidate, infeasible_example, placement_capped
        missing = sorted(vid for vid in selected if vid not in known)
        if missing:
            if unknown_candidate is None:
                unknown_candidate = {"selected": set(selected), "missing": missing}
            return
        # 表达依赖时序随放置求解——all_of 全部 + 实际选中的 any_of
        # 提供者作为时序前提（提供者结束 ≤ 依赖者开始），不再只保证同选。
        specs: list[dict] = []
        previous = None
        for vid in sorted(selected, key=lambda item: (sequence_by_id[item], item)):
            requires = variants_by_id[vid].get("requires") or {}
            providers = sorted(
                {str(dep) for dep in (requires.get("all_of") or [])}
                | {str(member)
                   for subgroup in (requires.get("any_of") or [])
                   for member in (subgroup or [])
                   if str(member) in selected})
            if previous is not None:
                providers.append(previous)
            previous = vid
            specs.append({
                "id": vid,
                "natural": known[vid],
                "speeds": speed_policies[vid]["approved_speed_factors"],
                "release": parsed["release_by_id"][vid],
                "hard_end": parsed["hard_end_by_id"][vid],
                "providers": providers,
            })
        # 完备回溯放置（速度档联合决策）：启发式失败不伪称 proven
        # （穷尽=独立依据；截断=capped→unknown）。
        attempts: list[dict] = []
        placement, factors, eff, status = _place_presentation_ladder(
            specs, round_start, round_end, speeds, attempts=attempts)
        for vid in selected:
            placement_attempts_by_id[vid] = attempts
        if status == "capped":
            placement_capped = True
            return
        if status == "feasible":
            if incumbent is None:
                incumbent = {"selected": set(selected), "placement": placement,
                             "speeds_by_id": factors, "eff": eff}
        elif infeasible_example is None:
            infeasible_example = {"selected": set(selected), "status": status}

    def point_fulfilled(kind: str, key: str, closure: set[str]) -> bool:
        if kind == "obligation":
            return any(
                key in {str(c) for c in (variants_by_id[vid].get("covers") or [])}
                for vid in closure)
        return any(vid in closure for vid in groups_by_id[key]["variant_ids"])

    def recurse(selected: set[str], pending_points: list[tuple[str, str, list[str]]]) -> None:
        nonlocal nodes, capped
        if incumbent is not None or capped:
            return
        nodes += 1
        if nodes > _SEARCH_NODE_CAP:
            capped = True
            return
        closure = _closure_all_of(selected, variants_by_id)
        if closure & unavailable:
            return
        if _group_conflict_violation(closure, parsed) is not None:
            return
        if pending_points:
            kind, key, candidates = pending_points[0]
            rest = pending_points[1:]
            if point_fulfilled(kind, key, closure):
                recurse(closure, rest)
                return
            for vid in candidates:
                recurse(closure | {vid}, rest)
            return
        pending_anyof = _pending_anyof(closure, variants_by_id)
        if pending_anyof:
            _dependent, members = pending_anyof[0]
            for vid in sorted(members, key=preference):
                recurse(closure | {vid}, [])
            return
        evaluate(closure)

    recurse(set(), choice_points)

    search_stats = {"nodes": nodes, "capped": capped or placement_capped,
                    "not_proven_optimal": incumbent is not None,
                    "placement_search": "exhaustive_precedence_speed"}
    base = {
        "round_id": record.get("round_id"),
        "solve_time_sec": round(_time.monotonic() - started, 6),
        "search": search_stats,
    }

    # ---- 结局 1：可行（首个可行指派 + 可选填充 + 选择账本）----
    if incumbent is not None:
        selected = set(incumbent["selected"])
        placement = {vid: list(pos)
                     for vid, pos in incumbent["placement"].items()}
        speeds_by_id = dict(incumbent["speeds_by_id"])
        eff = dict(incumbent["eff"])
        entered_groups = {group_of[vid] for vid in selected if vid in group_of}

        fill_groups = sorted(
            (gid for gid, g in groups_by_id.items()
             if g["drop_authorized"] and gid not in entered_groups),
            key=lambda gid: gid)

        def _expand_fill_trial(vid: str) -> set[str] | None:
            """填充候选的同选集合：all_of 传递闭包 +
            any_of 每未满足子表补最佳成员（偏好序），迭代至不动点。

            不可满足（子表无可补成员）→ None（连带放弃）。
            """
            trial = _closure_all_of({vid}, variants_by_id)
            for _ in range(len(variants_by_id) + 1):
                pending = _pending_anyof(trial, variants_by_id)
                if not pending:
                    return trial
                _dependent, members = pending[0]
                choice = next((m for m in sorted(members, key=preference)
                               if m not in trial), None)
                if choice is None:
                    return None
                trial = _closure_all_of(trial | {choice}, variants_by_id)
            return None

        fill_notes: dict[str, str] = {}
        for gid in fill_groups:
            for vid in sorted(groups_by_id[gid]["variant_ids"], key=preference):
                if vid in selected:
                    break
                if vid not in known or vid in unavailable:
                    continue
                trial = _expand_fill_trial(vid)
                if trial is None or trial & unavailable:
                    # 前提链不可满足 → 连带放弃（账本留痕）
                    fill_notes[vid] = "closure_unsatisfiable"
                    continue
                missing = _trial_topological_order(
                    trial - selected - {vid}, variants_by_id, parsed["release_by_id"])
                if any(m not in known for m in missing):
                    # 前提时长未知：本轮不选（补测后重选会再试，不视为放弃）
                    continue
                if _group_conflict_violation(selected | set(missing) | {vid}, parsed) is not None:
                    if missing:
                        fill_notes[vid] = "closure_group_conflict"
                    continue
                # 加入可选内容后对已选集合整体重排；固定后句的旧槽位会
                # 错误挤掉本来放得下的前句，或把铺垫排到结论后面。
                trial_ids = selected | set(missing) | {vid}
                trial_specs: list[dict] = []
                previous = None
                for tid in sorted(trial_ids, key=lambda item: (sequence_by_id[item], item)):
                    requires = variants_by_id[tid].get("requires") or {}
                    providers = sorted(
                        ({str(dep) for dep in (requires.get("all_of") or [])}
                         | {str(member) for subgroup in (requires.get("any_of") or [])
                            for member in (subgroup or [])}) & trial_ids)
                    if previous is not None:
                        providers.append(previous)
                    previous = tid
                    trial_specs.append({
                        "id": tid,
                        "natural": known[tid],
                        "speeds": speed_policies[tid]["approved_speed_factors"],
                        "release": parsed["release_by_id"][tid],
                        "hard_end": parsed["hard_end_by_id"][tid],
                        "providers": providers,
                    })
                attempts = []
                trial_placement, trial_factors, trial_eff, trial_status = (
                    _place_presentation_ladder(trial_specs, round_start, round_end, speeds,
                                               attempts=attempts))
                placeable = trial_status == "feasible"
                for tid in (trial_ids if placeable else trial_ids - selected):
                    placement_attempts_by_id[tid] = attempts
                if placeable:
                    for tid in sorted(trial_ids):
                        placement[tid] = list(trial_placement[tid])
                        speeds_by_id[tid] = trial_factors[tid]
                        eff[tid] = trial_eff[tid]
                    selected.update(trial_ids)
                    break
                if missing:
                    # 前提连带或整体无空闲带 → 连带放弃（账本留痕）；候选自身
                    # 放不下（无前提缺失）不记 fill_notes（账本按
                    # authorized_drop 归因，不混淆闭包语义）。
                    fill_notes[vid] = "closure_unsatisfiable"

        ledger: list[dict] = []
        dropped: list[dict] = []
        for vid in sorted(variants_by_id):
            gid = group_of.get(vid)
            group = groups_by_id.get(gid)
            entry: dict = {
                "variant_id": vid, "group_id": gid,
                "duration_source": "provided" if vid in known else None,
                "speed_policy": speed_policies[vid],
            }
            if vid in selected:
                entry["status"] = "selected"
                entry["duration_sec"] = eff.get(vid)
                entry["natural_duration_sec"] = known.get(vid)
                entry["speed_factor"] = speeds_by_id.get(vid, 1.0)
                entry["covers"] = [str(c) for c in (variants_by_id[vid].get("covers") or [])]
            elif vid not in known:
                entry["status"] = "not_synthesized"
                entry["reason"] = "duration_unknown"
                dropped.append({"variant_id": vid, "reason": "duration_unknown",
                                "permission": None})
            else:
                entry["status"] = "dropped"
                if group is not None and any(m in selected for m in group["variant_ids"]):
                    reason = "group_alternative_not_chosen"
                    permission = None
                elif vid in fill_notes:
                    # 闭包连带放弃（前提不可同选）——留痕具体
                    # 归因，权限依据随组授权。
                    reason = fill_notes[vid]
                    permission = ("group_drop_authorized"
                                  if group is not None and group["drop_authorized"] else None)
                elif group is not None and group["drop_authorized"]:
                    reason = "authorized_drop"
                    permission = "group_drop_authorized"
                else:
                    reason = "conflict_or_window_excluded"
                    permission = None
                entry["reason"] = reason
                entry["permission"] = permission
                dropped.append({"variant_id": vid, "reason": reason,
                                "permission": permission})
            entry["placement_basis"] = {
                "release_sec": parsed["release_by_id"][vid],
                "deadline_sec": parsed["hard_end_by_id"][vid] if parsed["hard_end_by_id"][vid] is not None else round_end,
                "natural_duration_sec": known.get(vid),
                "speed_candidates": [{"duration_sec": d, "speed_factor": f} for d, f in
                                     _speed_duration_candidates(known[vid], speed_policies[vid]["approved_speed_factors"])]
                                    if vid in known else [],
                "short_version_basis": "no_explicit_approved_short_version_contract",
                "drop_authorized": group is not None and group["drop_authorized"],
                "placement": placement.get(vid),
                "placement_attempts": placement_attempts_by_id.get(vid, []),
            }
            ledger.append(entry)

        selected_covers: set[str] = set()
        for vid in selected:
            selected_covers.update(
                str(c) for c in (variants_by_id[vid].get("covers") or []))
        covered = sum(1 for ob in mandatory_obs
                      if ob["obligation_id"] in selected_covers)
        return {
            **base,
            "outcome": OUTCOME_FEASIBLE,
            "certificate": None,
            "selected_ids": sorted(selected),
            "placement": {vid: placement[vid] for vid in sorted(placement)},
            "selection_ledger": ledger,
            "dropped": dropped,
            "budget": {"available": budget_available, "needed": 0,
                       "missing_variant_ids": []},
            "covered_obligations": sorted(selected_covers),
            "mandatory_covered": covered,
            "mandatory_total": len(mandatory_obs),
        }

    # ---- 结局 2：必选时长缺失（不可宣称可行；不编不可行证书）----
    if unknown_candidate is not None:
        missing = unknown_candidate["missing"]
        needed = len(missing)
        pending_selected = set(unknown_candidate["selected"])
        ledger = []
        for vid in sorted(variants_by_id):
            entry = {"variant_id": vid, "group_id": group_of.get(vid)}
            if vid in missing:
                entry["status"] = "not_synthesized"
                entry["reason"] = "duration_unknown"
            elif vid in pending_selected:
                entry["status"] = "unresolved"
                entry["reason"] = "round_unknown_pending_measurement"
            else:
                entry["status"] = "unresolved"
                entry["reason"] = "round_unknown_not_entered"
            ledger.append(entry)
        note = ("acquisition authorized but durations absent at call time; "
                "measure within budget and re-call" if budget_available >= needed
                else "budget exhausted before required durations acquired")
        return {
            **base,
            "outcome": OUTCOME_UNKNOWN_BUDGET,
            "certificate": None,
            "selected_ids": [], "placement": {},
            "selection_ledger": ledger,
            "dropped": [],
            "budget": {"available": budget_available, "needed": needed,
                       "missing_variant_ids": missing, "note": note},
            "mandatory_covered": 0,
            "mandatory_total": len(mandatory_obs),
        }

    # ---- 结局 3：搜索截断（选择回溯或放置搜索达节点上限；未证明，不伪称）----
    if capped or placement_capped:
        return {
            **base,
            "outcome": OUTCOME_UNKNOWN_BUDGET,
            "certificate": None,
            "selected_ids": [], "placement": {},
            "selection_ledger": [],
            "dropped": [],
            "budget": {"available": budget_available, "needed": 0,
                       "missing_variant_ids": [],
                       "note": "search node cap reached without incumbent; "
                               "not proven infeasible",
                       "search_capped": True},
            "mandatory_covered": 0,
            "mandatory_total": len(mandatory_obs),
        }

    # ---- 结局 4：完整指派×放置穷尽 → 不可行（穷举即独立依据）----
    if infeasible_example is not None:
        certificate = {
            "kind": "exhaustive_search_infeasible",
            "assignments_explored": nodes,
            "basis": ("契约级完备回溯穷尽：每个合法必选指派 × 表达依赖时序放置"
                      "（批准速度档联合决策）均无可行排程——完备搜索穷尽为模型"
                      "内不可行的独立依据，非启发式失败（节点上限内未截断）"),
        }
        return {
            **base,
            "outcome": OUTCOME_INFEASIBLE_PROVEN,
            "certificate": certificate,
            "selected_ids": [], "placement": {},
            "selection_ledger": [{"variant_id": vid, "status": "dropped",
                                  "reason": "round_infeasible"}
                                 for vid in sorted(variants_by_id)],
            "dropped": [{"variant_id": vid, "reason": "round_infeasible"}
                        for vid in sorted(variants_by_id)],
            "budget": None,
            "mandatory_covered": 0,
            "mandatory_total": len(mandatory_obs),
        }

    # ---- 结局 5：结构性无解（覆盖/必选组/冲突约束冲突）----
    return {
        **base,
        "outcome": OUTCOME_INFEASIBLE_PROVEN,
        "certificate": {
            "kind": "coverage_or_constraint_conflict",
            "mandatory_obligations": [ob["obligation_id"] for ob in mandatory_obs],
            "required_groups": required_groups,
            "assignments_explored": nodes,
            "basis": "mandatory 覆盖/必选组/冲突集在组互斥与冲突约束下无共同"
                     "满足指派（确定性回溯穷举）",
        },
        "selected_ids": [], "placement": {},
        "selection_ledger": [{"variant_id": vid, "status": "dropped",
                              "reason": "round_infeasible"}
                             for vid in sorted(variants_by_id)],
        "dropped": [{"variant_id": vid, "reason": "round_infeasible"}
                    for vid in sorted(variants_by_id)],
        "budget": None,
        "mandatory_covered": 0,
        "mandatory_total": len(mandatory_obs),
    }


def joint_select_and_schedule(
    record,
    durations=None,
    budget=None,
    round_end=None,
):
    """联合选择与排程公共入口。

    - record 为内容选项回合记录（commentary_content_options_v1 的 rounds
      条目）：契约级消费——组互斥/冲突集/mandatory 覆盖/依赖闭包/时间窗/
      批准速度/预算/选择账本，四态结局。
    - record 为单元列表（fixture 口径兼容形态）：分派进内部核心
      _joint_select_units(units, durations, round_start, round_end)——此形态
      下 budget 形参承载 round_start、round_end 形参即回合终点（旧四参
      位置调用兼容）。
    """
    if isinstance(record, list):
        return _joint_select_units(
            record, durations or {}, float(budget or 0.0), float(round_end or 0.0))
    return _joint_select_record(record, durations, budget)


# ---------------------------------------------------------------------------
# R 层入口（内容选项包 → 联合选择 → 合成 → 渲染包 v4）。
# P4A 主入口：消费 commentary_content_options_v1，缓存优先取真实
# 时长、按批准预算逐步补测，联合选择定选后合成/变速落资产，
# 输出四态回合状态（core_satisfied / core_unsatisfied / input_asset_error /
# legal_silent）的渲染包——阻断回合无伪成片、批次显式不完整（package_status
# = incomplete），失败计数不从总数消失（totals 逐态分记）。
# ---------------------------------------------------------------------------

_OPTIONS_CONTRACT_V1 = "commentary_content_options_v1"
_RENDER_CONTRACT_V4 = "commentary_render_package_v4"

ROUND_STATUS_CORE_SATISFIED = "core_satisfied"
ROUND_STATUS_CORE_UNSATISFIED = "core_unsatisfied"
ROUND_STATUS_INPUT_ASSET_ERROR = "input_asset_error"
ROUND_STATUS_LEGAL_SILENT = "legal_silent"

# 求解四态 → 回合四态映射（unknown 折入 input_asset_error：必选时长在预算内
# 不可得=资产域阻断；诊断与求解 outcome 原样随回合保留，不吞「未证明」语义）。
_OUTCOME_TO_ROUND_STATUS = {
    OUTCOME_FEASIBLE: ROUND_STATUS_CORE_SATISFIED,
    OUTCOME_INFEASIBLE_PROVEN: ROUND_STATUS_CORE_UNSATISFIED,
    OUTCOME_UNKNOWN_BUDGET: ROUND_STATUS_INPUT_ASSET_ERROR,
    OUTCOME_INVALID_INPUT: ROUND_STATUS_INPUT_ASSET_ERROR,
}


def _variant_tts_text(variant: dict) -> str:
    emotion = str(variant.get("emotion") or "")
    text = str(variant.get("text") or "")
    return f"[{emotion}]{text}" if emotion else text


_EXPRESSIONS = {
    "从容叙述": "平述",
    "克制调侃": "平述",
    "紧张推进": "激动",
    "爆发赞叹": "惊叹",
}



_INDEPENDENT_DROP_POLICY = "p4a_independent_unit_drop_v1"
_B_CONTENT_UNPARSEABLE_POLICY = "p4a_b_content_unparseable_v1"


def _unit_problem(unit_id: str, reason: str, category: str, **detail) -> dict:
    return {"unit_id": unit_id, "reason": reason, "category": category, **detail}


def _presentation_bounds(record: dict) -> tuple[float, float]:
    """只检查真实范围，不要求存在可呈现单元。"""
    bounds = record.get("playback_range") or record.get("video_range")
    for key in ("video_range", "playback_range"):
        if key == "playback_range" and record.get(key) is None:
            continue
        value = record.get(key)
        if not isinstance(value, dict):
            raise ValueError(f"round {key} must be an object")
        start, end = value.get("start_sec"), value.get("end_sec")
        if (isinstance(start, bool) or isinstance(end, bool)
                or not isinstance(start, (int, float)) or not isinstance(end, (int, float))
                or not math.isfinite(start) or not math.isfinite(end) or start < 0 or end <= start):
            raise ValueError(f"round {key} must have finite 0 <= start_sec < end_sec")
    return float(bounds["start_sec"]), float(bounds["end_sec"])


def _b_content_unparseable_round(record: dict, *, final_script: bool = False) -> dict | None:
    """统一资格与审计：仅完整的 B 纯内容失败可无 AI 呈现，其余留给原失败分支。

    包级身份由调用边界校验；此处还核对回合身份、全部尝试与真实范围。
    不调用 TTS/求解器，不把没有产生过的独立单元记作被删除。
    """
    if not isinstance(record, dict):
        return None
    round_id, round_no = record.get("round_id"), record.get("round_no")
    if (not isinstance(round_id, str) or not round_id.strip()
            or type(round_no) is not int or round_no < 1):
        return None
    if (record.get("status") != "failed" or record.get("script_status") != "failed"
            or record.get("status_reason") != "upstream_failed:unparseable"):
        return None
    diagnostics = record.get("b_response_diagnostics")
    if (not isinstance(diagnostics, dict)
            or diagnostics.get("contract") != "b_response_diagnostics_v1"
            or diagnostics.get("final_status") != "failed"
            or diagnostics.get("final_reason") != "unparseable"):
        return None
    attempts, count = diagnostics.get("attempts"), record.get("b_attempts")
    if (type(count) is not int or count < 1 or not isinstance(attempts, list)
            or len(attempts) != count):
        return None
    for index, attempt in enumerate(attempts):
        if (not isinstance(attempt, dict) or type(attempt.get("attempt")) is not int
                or attempt["attempt"] != index
                or attempt.get("outcome") != "content_unparseable"
                or attempt.get("reason") != diagnostics["final_reason"]
                or "exception_type" in attempt
                or not isinstance(attempt.get("gate_notes"), list)
                or any(not isinstance(note, dict) for note in attempt["gate_notes"])):
            return None
    # 空缺与坏结构不能靠 truthiness 混同；已有任一版本的单元就不走回合入口。
    if any(record.get(key, []) != [] for key in ("variants", "segments")):
        return None
    if (not isinstance(record.get("gate_notes", []), list)
            or ("c_attempts" in record
                and (type(record["c_attempts"]) is not int or record["c_attempts"] != 0))):
        return None
    if "playback_range" in record and not isinstance(record["playback_range"], dict):
        return None
    try:
        _presentation_bounds(record)
    except (ValueError, OverflowError):
        return None

    source_failure = {key: record[key] for key in (
        "round_id", "round_no", "video_range", "playback_range", "playback_basis",
        "status", "script_status", "status_reason", "b_attempts", "c_attempts",
        "b_response_diagnostics", "gate_notes", "variants", "segments",
    ) if key in record}
    return {
        **{key: record[key] for key in (
            "round_id", "round_no", "video_range", "playback_range", "playback_basis",
        ) if key in record},
        "gate_notes": list(record.get("gate_notes") or []),
        ("presentation_status" if final_script else "round_status"): "source_only",
        "status_reason": "b_content_unparseable", "render_units": [],
        **({"pending_segment_ids": []} if final_script else {}),
        "solver": {"outcome": "not_run", "reason": "b_content_unparseable"},
        "degradation": {
            "policy_id": _B_CONTENT_UNPARSEABLE_POLICY, "granularity": "round",
            "original_failure_category": "content_unparseable", "source_failure": source_failure,
            "source_unit_ids": [], "kept_ids": [], "dropped_ids": [], "dropped": [],
            "dropped_unit_count": 0, "technical_failures": [],
        },
    }


def _presentation_view(record: dict, *, final_script: bool = False) -> dict:
    """只读生产消费视图；原权限、正文与身份不变，局部缺陷不拖累无关单元。

    身份歧义、不可解释的回合时基和责任结构仍是技术错误。可定位的文本、
    引用、顺序缺陷记在 issues；依赖引用留到选集阶段判断 any_of 合法分支。
    """
    round_start, round_end = _presentation_bounds(record)
    unit_key, id_key = ("segments", "segment_id") if final_script else ("variants", "variant_id")

    def index_entries(key: str, identity_key: str) -> dict[str, dict]:
        entries = record.get(key, [])
        if not isinstance(entries, list):
            raise ValueError(f"round {key} must be a list")
        indexed: dict[str, dict] = {}
        for entry in entries:
            uid = entry.get(identity_key) if isinstance(entry, dict) else None
            if not isinstance(uid, str) or not uid.strip() or uid in indexed:
                raise ValueError(f"round {key} has missing/duplicate {identity_key}")
            indexed[uid] = entry
        return indexed

    originals = index_entries(unit_key, id_key)
    if not originals:
        raise ValueError(f"ready round has no {unit_key}")
    facts = index_entries("facts", "fact_id")
    candidates = index_entries("candidates", "candidate_id")
    groups = ({uid: {"group_id": uid, "variant_ids": [uid], "drop_authorized": False}
               for uid in originals} if final_script else index_entries("groups", "group_id"))
    obligations = index_entries("coverage_obligations", "obligation_id")
    conflicts_raw = record.get("conflict_sets", [])
    if not isinstance(conflicts_raw, list):
        raise ValueError("round conflict_sets must be a list")
    conflicts = []
    for entry in conflicts_raw:
        if not isinstance(entry, dict):
            raise ValueError("round conflict_sets must contain objects")
        members = (entry.get("segment_ids", entry.get("variant_ids", [])) if final_script
                   else entry.get("variant_ids", []))
        limit = entry.get("max_selected", 1)
        if (not isinstance(members, list) or any(not isinstance(m, str) for m in members)
                or type(limit) is not int or limit < 1):
            raise ValueError("round conflict_set has invalid members/max_selected")
        conflicts.append({"conflict_id": entry.get("conflict_id"),
                          "variant_ids": list(members), "max_selected": limit})
    for gid, group in groups.items():
        if (not isinstance(group.get("variant_ids"), list)
                or any(not isinstance(m, str) for m in group["variant_ids"])):
            raise ValueError(f"group {gid} has invalid variant_ids")

    group_order = list(dict.fromkeys(str(v.get("group_id") or "") for v in originals.values()))
    issues: dict[str, dict] = {}
    variants: dict[str, dict] = {}
    sequence: dict[str, int] = {}
    release: dict[str, float] = {}
    references: dict[str, float | None] = {}
    fact_ids_by_id: dict[str, list[str]] = {}
    source_ids_by_id: dict[str, list[str]] = {}
    candidate_segments: dict[str, list[str]] = {}
    if final_script:
        for uid, unit in originals.items():
            raw_ids = unit.get("source_candidate_ids", [])
            if isinstance(raw_ids, list):
                for cid in raw_ids:
                    if isinstance(cid, str):
                        candidate_segments.setdefault(cid, []).append(uid)

    for index, (uid, original) in enumerate(originals.items(), start=1):
        def invalid(reason: str, **detail) -> None:
            issues.setdefault(uid, _unit_problem(uid, reason, "content_input", **detail))

        def id_list(value: object, field: str) -> list[str]:
            if not isinstance(value, list) or any(not isinstance(v, str) or not v for v in value):
                invalid("invalid_reference_list", field=field)
                return []
            return list(value)

        if uid in (record.get("unavailable_variant_ids") or []):
            issues[uid] = _unit_problem(uid, "upstream_unit_unavailable", "uncertainty")
        text = original.get("text")
        if not isinstance(text, str) or not text.strip():
            invalid("empty_or_invalid_text")
        gid = uid if final_script else str(original.get("group_id") or "")
        group = groups.get(gid)
        if group is None or uid not in group.get("variant_ids", []):
            invalid("invalid_group_reference", group_id=gid)
        elif group.get("selection_mode", "at_most_one") != "at_most_one":
            invalid("unsupported_group_selection_mode", group_id=gid)
        seq = original.get("sequence")
        if seq is None and not final_script and "sequence" not in original:
            seq = group_order.index(gid) + 1
        if type(seq) is not int or seq < 1:
            invalid("invalid_sequence")
            seq = index  # 仅供剔除审计排序；有此缺陷的单元不进入排程。
        sequence[uid] = seq
        source_ids = id_list(original.get("source_candidate_ids", []), "source_candidate_ids")
        if "candidates" in record:
            unknown = [cid for cid in source_ids if cid not in candidates]
            if unknown:
                invalid("unknown_source_candidate", reference_ids=unknown)
        fact_ids, explicit_facts = [], False
        for field in ("support_fact_ids", "fact_ids"):
            if field not in original:
                continue
            values = id_list(original[field], field)
            if values or not final_script:
                fact_ids, explicit_facts = values, True
                break
        if not explicit_facts:
            # 旧定稿的空引用列表沿用 candidate 事实回退，不能因空列表绕过最早成立时间。
            for cid in source_ids:
                for fid in id_list(candidates.get(cid, {}).get("fact_ids", []), "candidate.fact_ids"):
                    if fid not in fact_ids:
                        fact_ids.append(fid)
        if "facts" in record:
            unknown = [fid for fid in fact_ids if fid not in facts]
            if unknown:
                invalid("unknown_fact_reference", reference_ids=unknown)
        earliest = [round_start]
        reference_ends: list[float] = []
        anchor_sources = [original, *(facts[fid] for fid in fact_ids if fid in facts)]
        for anchor in anchor_sources:
            for field in ("release_sec", "established_at_sec", "not_before_sec"):
                value = anchor.get(field)
                if value is None:
                    continue
                if (isinstance(value, bool) or not isinstance(value, (int, float))
                        or not math.isfinite(value)):
                    invalid("invalid_release_anchor", field=field)
                else:
                    earliest.append(float(value))
            for field in ("valid_until_sec", "hard_end_sec"):
                value = anchor.get(field)
                if value is None:
                    continue
                if (isinstance(value, bool) or not isinstance(value, (int, float))
                        or not math.isfinite(value)):
                    invalid("invalid_deadline_anchor", field=field)
                else:
                    reference_ends.append(float(value))
        requires = original.get("requires") or {}
        if not isinstance(requires, dict):
            invalid("invalid_dependencies")
            requires = {}
        all_of = id_list(requires.get("all_of", []), "requires.all_of")
        any_of_raw = requires.get("any_of", [])
        if not isinstance(any_of_raw, list):
            invalid("invalid_dependencies")
            any_of_raw = []
        any_of = [id_list(members, "requires.any_of") for members in any_of_raw]
        if final_script:
            all_of.extend(id_list(original.get("requires_segment_ids", []), "requires_segment_ids"))
            for cid in source_ids:
                for dep in id_list(candidates.get(cid, {}).get("requires_candidate_ids", []),
                                   "candidate.requires_candidate_ids"):
                    if dep in source_ids:
                        continue  # 同一独立段内已有前提，不人为拆句。
                    providers = list(candidate_segments.get(dep, []))
                    if not providers:
                        invalid("unknown_candidate_dependency", reference_ids=[dep])
                    any_of.append(providers)
        covers = id_list(original.get("covers", []), "covers")
        unknown_covers = [oid for oid in covers if oid not in obligations]
        if unknown_covers:
            invalid("unknown_coverage_reference", reference_ids=unknown_covers)
        if final_script:
            expression = original.get("expression")
            emotion = _EXPRESSIONS.get(expression, "平述") if isinstance(expression, str) else "平述"
        else:
            emotion = str(original.get("emotion") or "")
        variants[uid] = {**original, "variant_id": uid, "group_id": gid, "emotion": emotion,
                         "speed_eligibility": resolve_speed_eligibility(
                             original, [candidates[cid] for cid in source_ids if cid in candidates]
                             if len(source_ids) == 1 else []),
                         "requires": {"all_of": list(dict.fromkeys(all_of)), "any_of": any_of},
                         "covers": covers}
        release[uid] = max(earliest)
        references[uid] = min(reference_ends) if reference_ends else None
        fact_ids_by_id[uid] = fact_ids
        source_ids_by_id[uid] = source_ids

    return {
        "round_start": round_start, "round_end": round_end,
        "variants_by_id": variants, "originals_by_id": originals,
        "groups_by_id": groups, "obligations": list(obligations.values()),
        "obligations_by_id": obligations, "conflicts": conflicts,
        "group_of": {uid: v["group_id"] for uid, v in variants.items()},
        "sequence_by_id": sequence, "release_by_id": release,
        "reference_by_id": references, "fact_ids_by_id": fact_ids_by_id,
        "source_ids_by_id": source_ids_by_id, "issues": issues,
        "source_order": {uid: i for i, uid in enumerate(originals)},
        "granularity": "segment" if final_script else "variant",
    }


def _presentation_order(view: dict, ids) -> list[str]:
    return sorted(ids, key=lambda uid: (view["sequence_by_id"][uid], view["source_order"][uid]))


def _presentation_dependency_gaps(view: dict, selected: set[str]) -> list[dict]:
    gaps = []
    for uid in _presentation_order(view, view["variants_by_id"]):
        req = view["variants_by_id"][uid]["requires"]
        earlier = {dep for dep in selected
                   if view["sequence_by_id"][dep] < view["sequence_by_id"][uid]}
        missing = [dep for dep in req["all_of"] if dep not in earlier]
        any_of = [list(members) for members in req["any_of"] if not earlier.intersection(members)]
        if missing or any_of:
            gaps.append({"unit_id": uid, "missing_all_of": missing, "unmet_any_of": any_of})
    return gaps


def _presentation_responsibilities(view: dict, selected: set[str]) -> dict:
    covered = {oid for uid in selected for oid in view["variants_by_id"][uid]["covers"]}
    mandatory = [oid for oid, ob in view["obligations_by_id"].items() if ob.get("mandatory") is True]
    required = [gid for gid, group in view["groups_by_id"].items()
                if group.get("drop_authorized") is not True]
    chosen_groups = {view["group_of"][uid] for uid in selected}
    result = {
        "mandatory_basis": "coverage_obligations",
        "mandatory_total": len(mandatory), "mandatory_covered": len(set(mandatory) & covered),
        "unmet_mandatory_obligation_ids": sorted(set(mandatory) - covered),
        "required_group_total": len(required),
        "required_group_covered": len(set(required) & chosen_groups),
        "unmet_required_group_ids": sorted(set(required) - chosen_groups),
    }
    if view["granularity"] == "segment":
        # 兼容定稿的原责任是全部 segment；不可把它换成空 coverage 列表的 0/0。
        result.update(mandatory_basis="final_script_segments",
                      mandatory_total=len(view["originals_by_id"]), mandatory_covered=len(selected),
                      unmet_mandatory_segment_ids=_presentation_order(
                          view, set(view["originals_by_id"]) - selected))
    return result


class _RoundAudio:
    """只管理当前回合的实测资产与原有合成预算，不决定内容删除权限。"""

    def __init__(self, view: dict, *, tts_runtime: dict, asset_root: Path, cache_root: Path,
                 synthesis_fn: SynthesisFn, retries: int, budget: int, totals: dict,
                 dry_run: bool):
        from audio_service.gpt_sovits_client import tts_cache_fingerprint

        self.view, self.tts_runtime = view, tts_runtime
        self.asset_root, self.cache_root = asset_root, cache_root
        self.synth, self.retries, self.budget_remaining = synthesis_fn, retries, budget
        self.totals, self.dry_run = totals, dry_run
        self.known: dict[str, float] = {}
        self.assets: dict[tuple[str, float], dict] = {}
        self.failures: dict[str, dict] = {}
        self.factor_failures: dict[tuple[str, float], dict] = {}
        self.fingerprints: dict[str, str] = {}
        self.cache_errors: dict[str, dict] = {}
        for uid, unit in view["variants_by_id"].items():
            if uid in view["issues"]:
                continue
            text = _variant_tts_text(unit)
            fingerprint = tts_cache_fingerprint(tts_runtime, text, speed_factor=1.0)
            self.fingerprints[uid] = fingerprint
            if dry_run:
                estimate_audit = unit.get("estimate_audit")
                estimate = estimate_audit.get("estimated_duration_sec") if isinstance(estimate_audit, dict) else None
                if view["granularity"] == "segment":
                    estimate = max(1.0, len(unit["text"]) * 0.25)
                if isinstance(estimate, (int, float)) and math.isfinite(estimate) and estimate > 0:
                    self.known[uid] = float(estimate)
                continue
            path = self.cache_root / f"{_tts_cache_key(text, fingerprint)}.wav"
            if path.is_file():
                try:
                    self.known[uid] = self._duration(path)
                    totals["cache_hits"] += 1
                except (OSError, ValueError) as exc:
                    # 坏缓存可在原重试/预算内修复；未修复的异常不会变成内容性静默。
                    self.cache_errors[uid] = self._exception(uid, "cache_wav_error", exc)

    @staticmethod
    def _duration(path: Path) -> float:
        _params, _frames, duration = _wav_info(path)
        if not math.isfinite(float(duration)) or float(duration) <= 0:
            raise ValueError(f"invalid measured WAV duration: {duration!r}")
        return float(duration)

    @staticmethod
    def _exception(uid: str, reason: str, exc: Exception) -> dict:
        failure = _unit_problem(uid, reason, "technical", exception_type=type(exc).__name__,
                                exception_message=str(exc))
        causes, seen = [], {id(exc)}
        cause = exc.__cause__ or (None if exc.__suppress_context__ else exc.__context__)
        while cause is not None and id(cause) not in seen:
            seen.add(id(cause))
            causes.append({"exception_type": type(cause).__name__, "exception_message": str(cause)})
            cause = cause.__cause__ or (None if cause.__suppress_context__ else cause.__context__)
        if causes:
            failure["exception_causes"] = causes
        return failure

    def path_for(self, uid: str) -> Path:
        text = _variant_tts_text(self.view["variants_by_id"][uid])
        return self.asset_root / f"{uid}.{_tts_cache_key(text, self.fingerprints[uid])[:16]}.wav"

    def acquire(self, uid: str) -> bool:
        if uid in self.known:
            return True
        if uid in self.failures or uid in self.view["issues"] or self.dry_run:
            return False
        errors = []
        text = _variant_tts_text(self.view["variants_by_id"][uid])
        for _attempt in range(self.retries + 1):
            if self.budget_remaining <= 0:
                break
            self.budget_remaining -= 1
            self.totals["synthesis_attempts"] += 1
            try:
                duration = _synthesize_with_cache(
                    self.tts_runtime, text, self.fingerprints[uid], self.path_for(uid),
                    self.cache_root, self.synth, speed_factor=1.0)
                if not math.isfinite(float(duration)) or float(duration) <= 0:
                    raise SynthesisError(f"unit {uid}: non-positive measured duration")
            except Exception as exc:
                # 外部合成边界按单资产隔离，保存异常类型/信息；不吞成容量失败。
                errors.append(self._exception(uid, "synthesis_error", exc))
                continue
            self.known[uid] = float(duration)
            self.cache_errors.pop(uid, None)
            self.totals["synthesized"] += 1
            return True
        if errors:
            self.failures[uid] = {**errors[-1], "attempt_errors": errors}
        elif uid in self.cache_errors:
            self.failures[uid] = self.cache_errors[uid]
        return False

    def technical_failures(self) -> list[dict]:
        return [*self.failures.values(), *self.factor_failures.values()]

    def materialize(self, uid: str, factor: float) -> dict | None:
        key = (uid, factor)
        if uid in self.failures or key in self.factor_failures:
            return None
        if key in self.assets:
            return self.assets[key]
        path = self.path_for(uid)
        stage = "asset_binding_error"
        try:
            if (uid, 1.0) not in self.assets:
                if not self.dry_run:
                    if not path.is_file():
                        text = _variant_tts_text(self.view["variants_by_id"][uid])
                        cache = self.cache_root / f"{_tts_cache_key(text, self.fingerprints[uid])}.wav"
                        path.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(cache, path)
                    stage = "wav_error"
                    self.known[uid] = self._duration(path)
                self.assets[(uid, 1.0)] = {"path": path, "duration": self.known[uid], "factor": 1.0}
            if factor == 1.0:
                return self.assets[(uid, 1.0)]
            stage = "atempo_error"
            fitted = path.with_name(f"{path.stem}.atempo-{factor:.6f}.wav")
            if self.dry_run:
                duration = self.known[uid] / factor
            else:
                _atempo_wav(path, fitted, factor)
                stage = "processed_wav_error"
                duration = self._duration(fitted)
                self.totals["atempo_applied"] += 1
            self.assets[key] = {"path": fitted, "duration": duration, "factor": factor}
            return self.assets[key]
        except Exception as exc:
            failure = {**self._exception(uid, stage, exc), "speed_factor": factor}
            if stage in {"atempo_error", "processed_wav_error"}:
                # 某速度档坏掉不抹掉此单元已真实可用的自然音频/其他批准档。
                self.factor_failures[key] = failure
            else:
                self.failures[uid] = failure
            return None


def _realize_presentation(view: dict, selected: set[str], audio: _RoundAudio,
                          speeds: list[float]) -> tuple[dict | None, dict | None]:
    """先完整放置，再复量并重排；已测变速档替代估算，不截音、不越过真实边界。"""
    conflict = _group_conflict_violation(selected, view)
    if conflict:
        return None, {"reason": "group_or_conflict_constraint", "category": "content", "detail": conflict}
    ordered = _presentation_order(view, selected)
    if len({view["sequence_by_id"][uid] for uid in selected}) != len(selected):
        return None, {"reason": "narrative_sequence_conflict", "category": "content"}
    gaps = [g for g in _presentation_dependency_gaps(view, selected) if g["unit_id"] in selected]
    if gaps:
        return None, {"reason": "dependency_unsatisfied", "category": "content", "dependency_gaps": gaps}
    missing = [uid for uid in ordered if uid not in audio.known]
    if missing:
        return None, {"reason": "duration_unknown", "category": "uncertainty", "unit_ids": missing}
    # 每次迭代至少确定一个此前未知的实际速度档；上限不是无解证书。
    for _attempt in range(len(selected) * max(1, len(speeds)) + 2):
        specs, durations = [], {}
        previous = None
        for uid in ordered:
            specs.append({"id": uid, "natural": audio.known[uid],
                          "release": _ceil_ms(view["release_by_id"][uid]),
                          "hard_end": view["reference_by_id"][uid],
                          "providers": [previous] if previous is not None else []})
            previous = uid
            durations[uid] = [
                (_ceil_ms(audio.assets.get((uid, factor), {}).get("duration", duration)), factor)
                for duration, factor in _speed_duration_candidates(
                    audio.known[uid], _unit_speed_policy(
                        view["variants_by_id"][uid], speeds)["approved_speed_factors"])
                if (uid, factor) not in audio.factor_failures
            ]
            if not durations[uid]:
                return None, dict(next(failure for (fid, _factor), failure in audio.factor_failures.items()
                                       if fid == uid))
        attempts: list[dict] = []
        placement, factors, effective, status = _place_presentation_ladder(
            specs, _ceil_ms(view["round_start"]), view["round_end"], speeds,
            duration_candidates_by_id=durations, attempts=attempts)
        history = view.setdefault("placement_attempts_by_id", {})
        for uid in ordered:
            history[uid] = attempts
        if status != "feasible":
            failed_speed = next((failure for (uid, _factor), failure in audio.factor_failures.items()
                                 if uid in selected), None)
            if failed_speed is not None:
                return None, {**failed_speed, "placement_status": status,
                              "detail": "unavailable measured speed assets; not proven capacity infeasible"}
            return None, {"reason": "placement_capped" if status == "capped" else "capacity",
                          "category": "uncertainty" if status == "capped" else "content",
                          "placement_status": status}
        changed = False
        for uid in ordered:
            asset = audio.materialize(uid, factors[uid])
            if asset is None:
                if uid in audio.failures:
                    return None, dict(audio.failures[uid])
                changed = True
                break  # 重新用其余合法档求解，不因新增句所需的变速失败卡死已保留句。
            if abs(_ceil_ms(asset["duration"]) - effective[uid]) > 1e-9:
                changed = True
        if not changed:
            return {"selected_ids": ordered, "placement": placement, "factors": factors,
                    "placement_attempts": attempts,
                    "assets": {uid: audio.assets[(uid, factors[uid])] for uid in ordered}}, None
    return None, {"reason": "measurement_replan_limit", "category": "uncertainty"}


def _select_independent_units(view: dict, audio: _RoundAudio, speeds: list[float]) -> tuple[dict, dict]:
    """按原 sequence 首可行贪心；失败跳到下一个组，不求最长前缀、不声称最优。"""
    selected: set[str] = set()
    plan = {"selected_ids": [], "placement": {}, "factors": {}, "assets": {}}
    decisions = dict(view["issues"])
    attempted: list[dict] = []
    ordered = _presentation_order(view, view["variants_by_id"])
    group_order = list(dict.fromkeys(view["group_of"][uid] for uid in ordered))
    for gid in group_order:
        if any(view["group_of"][uid] == gid for uid in selected):
            continue
        for uid in (item for item in ordered if view["group_of"][item] == gid):
            notes: list[dict] = []
            nodes = 0

            def try_closure(trial: set[str]) -> tuple[set[str], dict] | None:
                nonlocal nodes
                nodes += 1
                if nodes > _SEARCH_NODE_CAP:
                    notes.append({"reason": "dependency_search_capped", "category": "uncertainty"})
                    return None
                # all_of 必须真实早于依赖句；叙事前驱不是内容依赖，跳过中段不制造悬空。
                closure = set(trial)
                stack = list(trial)
                while stack:
                    tid = stack.pop()
                    if tid in view["issues"] or tid in audio.failures:
                        notes.append(dict(view["issues"].get(tid) or audio.failures[tid]))
                        return None
                    for dep in view["variants_by_id"][tid]["requires"]["all_of"]:
                        if (dep not in view["variants_by_id"]
                                or view["sequence_by_id"][dep] >= view["sequence_by_id"][tid]):
                            notes.append({"reason": "dependency_unsatisfied", "category": "content",
                                          "dependent_id": tid, "missing_all_of": [dep]})
                            return None
                        if dep not in closure:
                            closure.add(dep)
                            stack.append(dep)
                conflict = _group_conflict_violation(closure, view)
                if conflict:
                    notes.append({"reason": "group_or_conflict_constraint", "category": "content", "detail": conflict})
                    return None
                for tid in _presentation_order(view, closure):
                    for members in view["variants_by_id"][tid]["requires"]["any_of"]:
                        earlier = [dep for dep in members if dep in view["variants_by_id"]
                                   and view["sequence_by_id"][dep] < view["sequence_by_id"][tid]]
                        if closure.intersection(earlier):
                            continue
                        for dep in _presentation_order(view, earlier):
                            found = try_closure(closure | {dep})
                            if found is not None:
                                return found
                            if nodes > _SEARCH_NODE_CAP:
                                break
                        notes.append({"reason": "dependency_unsatisfied", "category": "content",
                                      "dependent_id": tid, "unmet_any_of": [list(members)]})
                        return None
                for tid in _presentation_order(view, closure):
                    if not audio.acquire(tid):
                        notes.append(dict(audio.failures.get(tid) or _unit_problem(
                            tid, "duration_unknown", "uncertainty")))
                        return None
                candidate_plan, failure = _realize_presentation(view, closure, audio, speeds)
                if failure is not None:
                    notes.append(failure)
                    return None
                return closure, candidate_plan

            found = try_closure(selected | {uid})
            if found is not None:
                selected, plan = found
                attempted.append({"unit_id": uid, "status": "kept", "nodes": nodes})
                break
            direct = view["issues"].get(uid) or audio.failures.get(uid)
            # 子分支的技术/预算/截断原因不可被最后一个依赖缺口盖成内容性无解。
            cause = direct or next((n for n in notes if n.get("category") == "uncertainty"), None)
            cause = cause or next((n for n in notes if n.get("category") == "technical"), None)
            cause = cause or next((n for n in notes if n.get("reason") == "capacity"), None)
            cause = cause or (notes[-1] if notes else {"reason": "constraint_excluded", "category": "content"})
            decisions[uid] = {**cause, "unit_id": uid}
            attempted.append({"unit_id": uid, "status": "dropped", "nodes": nodes,
                              "reason": cause["reason"], "branches": notes[:20],
                              "branch_note_count": len(notes)})
    selected_groups = {view["group_of"][uid] for uid in selected}
    dropped = []
    for uid in ordered:
        if uid in selected:
            continue
        alternative = view["group_of"][uid] in selected_groups
        entry = decisions.get(uid) or audio.failures.get(uid)
        if alternative and uid not in view["issues"] and uid not in audio.failures:
            entry = _unit_problem(uid, "group_alternative_not_chosen", "alternative")
        if entry is None:
            entry = _unit_problem(uid, "not_selected_after_independent_trials", "content")
        basis = _disposition_basis(view, uid, audio.known.get(uid), speeds)
        mandatory_ids = {ob["obligation_id"] for ob in view["obligations"] if ob.get("mandatory") is True}
        covered = {oid for tid in selected for oid in view["variants_by_id"][tid]["covers"]}
        authorized = (entry["category"] == "content" and basis["drop_authorized"]
                      and not (mandatory_ids & set(view["variants_by_id"][uid]["covers"]) - covered))
        action = ("alternative" if entry["category"] == "alternative" else
                  "authorized_drop" if authorized else "pending_unresolved")
        dropped.append({**entry, "policy_drop": entry["category"] != "alternative",
                        "disposition": {**basis, "action": action},
                        "permission": "group_drop_authorized" if authorized else None})
    audit = {
        "policy_id": _INDEPENDENT_DROP_POLICY, "granularity": view["granularity"],
        "strategy": "sequence_first_feasible_skip_and_continue", "not_proven_optimal": True,
        "source_unit_ids": list(view["originals_by_id"]), "kept_ids": plan["selected_ids"],
        "dropped_ids": [d["unit_id"] for d in dropped], "dropped": dropped,
        "dropped_unit_count": sum(d["policy_drop"] for d in dropped),
        "alternative_count": sum(not d["policy_drop"] for d in dropped),
        "authorized_drop_ids": [d["unit_id"] for d in dropped
                                if d["disposition"]["action"] == "authorized_drop"],
        "pending_unit_ids": [d["unit_id"] for d in dropped
                             if d["disposition"]["action"] == "pending_unresolved"],
        "dependency_gaps": _presentation_dependency_gaps(view, selected),
        **_presentation_responsibilities(view, selected),
        "technical_failures": audio.technical_failures(), "attempts": attempted,
        "budget_remaining": audio.budget_remaining,
    }
    return plan, audit


def _presentation_units(view: dict, plan: dict, audio: _RoundAudio, *, fps: float,
                        max_speed_factor: float, bands: dict, gate_notes: list,
                        speeds: list[float]) -> list[dict]:
    from sbmachine.commentary.editing.arrangement import slot_ticks

    units = []
    for uid in plan["selected_ids"]:
        variant = view["variants_by_id"][uid]
        asset = plan["assets"][uid]
        start, end = plan["placement"][uid]
        start_tick, end_tick = slot_ticks(start, end, fps)
        reference = view["reference_by_id"][uid]
        if not view["fact_ids_by_id"][uid] or (reference is not None and end > reference + 1e-6):
            gate_notes.append({"kind": "timing_unanchored", "unit_id": uid,
                               "detail": "no fact anchor or reference period exceeded; playback boundary remains hard",
                               "valid_until_sec": reference, "end_sec": end})
        natural, processed = audio.known[uid], asset["duration"]
        estimate_audit = variant.get("estimate_audit")
        estimate = estimate_audit.get("estimated_duration_sec") if isinstance(estimate_audit, dict) else None
        nominal = estimate if isinstance(estimate, (int, float)) and math.isfinite(estimate) and estimate > 0 else natural
        text, factor = variant["text"], asset["factor"]
        unit = {
            "unit_id": uid, "sequence": view["sequence_by_id"][uid],
            "source_candidate_ids": view["source_ids_by_id"][uid], "final_text": text,
            "fact_ids": view["fact_ids_by_id"][uid],
            "established_at_sec": view["release_by_id"][uid], "latest_start_sec": None,
            "valid_until_sec": reference, "expression": variant.get("expression"),
            "expression_source": variant.get("expression_source"), "sizing_source": "measured",
            "measured_duration_sec": round(processed, 6), "natural_duration_sec": round(natural, 6),
            "processed_duration_sec": round(processed, 6), "audio_asset": str(asset["path"]),
            "cache_fingerprint": audio.fingerprints[uid], "nominal_duration_sec": round(nominal, 6),
            "emotion_band": round(float(bands.get(variant["emotion"], 1.4)), 3),
            "speed_factor": factor, "required_speed_factor": factor,
            "speed_eligibility": resolve_speed_eligibility(variant),
            "max_speed_factor": _unit_speed_policy(variant, speeds)["max_speed_factor"],
            "disposition": {**_disposition_basis(
                view, uid, natural, speeds, start=start, end=end, factor=factor),
                "placement_attempts": plan.get("placement_attempts", [])},
            "render_slot": {"slot_id": uid, "timeline_id": "", "start_sec": start, "end_sec": end,
                            "start_tick": int(start_tick), "end_tick": int(end_tick)},
            "emotion": variant["emotion"], "emotion_score": None,
            "text_source": ("c_final_script" if view["granularity"] == "segment"
                            else str(variant.get("text_source") or "llmc_edited")),
        }
        if view["granularity"] == "segment":
            unit["segment_id"] = uid
        units.append(unit)
    return units


def _degraded_round_state(plan: dict, audit: dict, *, final_script: bool) -> str:
    if plan["selected_ids"]:
        return "partial"
    uncertain = any(d["category"] in {"technical", "uncertainty"} for d in audit["dropped"])
    if audit["technical_failures"] or uncertain or not audit["source_unit_ids"]:
        return "failed" if final_script else ROUND_STATUS_INPUT_ASSET_ERROR
    if audit.get("pending_unit_ids"):
        return "failed" if final_script else ROUND_STATUS_CORE_UNSATISFIED
    return "source_only"



def _solve_options_with_audio(record: dict, view: dict, audio: _RoundAudio,
                              max_speed_factor: float) -> dict:
    # 原始 C 权限照常进入完整求解。技术缺测不注入 unavailable 后伪造结构无解。
    speeds = [factor for factor in _record_approved_speeds({
        **record, "tts_policy": {"max_speed_factor": max_speed_factor}})
              if factor <= max_speed_factor]
    full_record = {**record, "approved_speed_factors": speeds, "max_speed_factor": 1.0,
                   "tts_policy": {}, "speed_policy": {},
                   "variants": [{**variant, "hard_end_sec": view["reference_by_id"][uid]}
                                for uid, variant in view["variants_by_id"].items()]}
    if view["issues"]:
        # 原始输入已有可定位缺陷，完整呈现前提不成立；不让旧解析器把坏引用扩散成异常。
        responsibilities = _presentation_responsibilities(view, set())
        return {"outcome": OUTCOME_INVALID_INPUT, "selected_ids": [], "placement": {},
                "mandatory_total": responsibilities["mandatory_total"], "mandatory_covered": 0,
                "certificate": {"kind": "local_input_invalid", "problems": list(view["issues"].values())},
                "budget": {"available": audio.budget_remaining},
                "search": {"not_run": "local_input_invalid"}}
    while True:
        result = joint_select_and_schedule(full_record, dict(audio.known), audio.budget_remaining)
        if result["outcome"] == OUTCOME_UNKNOWN_BUDGET:
            candidates = [uid for uid in (result.get("budget") or {}).get("missing_variant_ids", [])
                          if uid in view["variants_by_id"] and uid not in view["issues"]
                          and uid not in audio.failures and uid not in audio.known]
        elif result["outcome"] == OUTCOME_FEASIBLE:
            selected_groups = {view["group_of"][uid] for uid in result.get("selected_ids", [])}
            candidates = [uid for uid in view["variants_by_id"]
                          if uid not in audio.known and uid not in audio.failures
                          and uid not in view["issues"] and view["group_of"][uid] not in selected_groups]
            candidates.sort(key=lambda uid: _variant_preference(uid, view["variants_by_id"][uid], audio.known))
            candidates = candidates[:1]
        else:
            break
        if not candidates or audio.budget_remaining <= 0 or audio.dry_run:
            break
        before = (len(audio.known), len(audio.failures))
        for uid in candidates:
            audio.acquire(uid)
        if before == (len(audio.known), len(audio.failures)):
            break
    return result


def _solve_full_script(view: dict, audio: _RoundAudio, speeds: list[float]) -> dict:
    ordered = _presentation_order(view, view["variants_by_id"])
    for uid in ordered:
        audio.acquire(uid)
    missing = [uid for uid in ordered if uid not in audio.known]
    result = {"selected_ids": [], "placement": {}, "selection_ledger": [], "dropped": [],
              "certificate": None, "mandatory_total": len(ordered), "mandatory_covered": 0,
              "budget": {"available": audio.budget_remaining, "needed": len(missing),
                         "missing_segment_ids": missing},
              "search": {"not_proven_optimal": True, "placement_search": "full_script_precedence_speed"}}
    if view["issues"]:
        return {**result, "outcome": OUTCOME_INVALID_INPUT,
                "certificate": {"kind": "local_input_invalid", "problems": list(view["issues"].values())}}
    if missing:
        return {**result, "outcome": OUTCOME_UNKNOWN_BUDGET}
    gaps = _presentation_dependency_gaps(view, set(ordered))
    if gaps:
        return {**result, "outcome": OUTCOME_INVALID_INPUT,
                "certificate": {"kind": "dependency_unsatisfied", "dependency_gaps": gaps}}
    specs = [{"id": uid, "natural": _ceil_ms(audio.known[uid]),
              "speeds": _unit_speed_policy(view["variants_by_id"][uid], speeds)["approved_speed_factors"],
              "release": _ceil_ms(view["release_by_id"][uid]), "hard_end": view["reference_by_id"][uid],
              "providers": [ordered[i - 1]] if i else []} for i, uid in enumerate(ordered)]
    placement, factors, eff, status = _place_presentation_ladder(
        specs, _ceil_ms(view["round_start"]), view["round_end"], speeds)
    if status != "feasible":
        return {**result, "outcome": OUTCOME_UNKNOWN_BUDGET if status == "capped" else OUTCOME_INFEASIBLE_PROVEN,
                "certificate": None if status == "capped" else {"kind": "full_script_placement_exhausted"},
                "search": {**result["search"], "capped": status == "capped"}}
    return {**result, "outcome": OUTCOME_FEASIBLE, "selected_ids": ordered, "placement": placement,
            "mandatory_covered": len(ordered),
            "selection_ledger": [{"variant_id": uid, "status": "selected", "speed_factor": factors[uid],
                                  "duration_sec": eff[uid]} for uid in ordered]}


def _finish_presentation(view: dict, audio: _RoundAudio, speeds: list[float],
                         original_result: dict, *, final_script: bool) -> tuple[dict, dict | None, str]:
    plan, realization_failure = None, None
    if (original_result["outcome"] == OUTCOME_FEASIBLE and original_result.get("selected_ids")
            and not view["issues"] and not audio.failures):
        plan, realization_failure = _realize_presentation(
            view, set(original_result["selected_ids"]), audio, speeds)
    if plan is not None and not audio.technical_failures():
        return plan, None, "complete" if final_script else ROUND_STATUS_CORE_SATISFIED
    if plan is not None:
        realization_failure = dict(audio.technical_failures()[0])
    if realization_failure is not None:
        cause = realization_failure["category"] + ":" + realization_failure["reason"]
    elif audio.technical_failures():
        cause = "technical:asset_acquisition"
    elif view["issues"]:
        issue = next(iter(view["issues"].values()))
        cause = issue["category"] + ":" + issue["reason"]
    elif original_result["outcome"] == OUTCOME_UNKNOWN_BUDGET:
        cause = "uncertainty:placement_capped" if (original_result.get("search") or {}).get("capped") else "uncertainty:duration_unknown"
    elif original_result["outcome"] == OUTCOME_INVALID_INPUT:
        cause = "content_input:original_record_invalid"
    else:
        cause = "content:capacity_or_constraints"
    plan, audit = _select_independent_units(view, audio, speeds)
    audit.update(original_outcome=original_result["outcome"], original_failure_category=cause,
                 original_realization_failure=realization_failure)
    return plan, audit, _degraded_round_state(plan, audit, final_script=final_script)


def synthesize_final_script(
    *,
    script_path: Path,
    output_render_path: Path,
    config: dict,
    dry_run: bool = False,
    synthesis_fn: SynthesisFn | None = None,
    progress_sink=None,
) -> dict:
    """兼容定稿 v5：完整实排优先，局部降级按 segment 原序跳过后继续。

    partial/source_only 只描述内容交付，不改原文、身份和原完整求解结果；
    合成预算、批准速度和真实播放边界不放宽，技术故障单独记账。
    """
    import time as _time
    started = _time.monotonic()

    from sbmachine.pipeline.preflight import validate_content_options_package

    validate_content_options_package(Path(script_path), stage="phase4a")
    script_pkg = json.loads(Path(script_path).read_text(encoding="utf-8"))
    contract = str(script_pkg.get("contract"))
    if contract != _FINAL_SCRIPT_CONTRACT:
        raise ValueError(f"P4A requires {_FINAL_SCRIPT_CONTRACT}, got {contract!r}")

    from sbmachine.runtime.voice_task import get_voice_task

    p4 = config.get("phase4", {}) if isinstance(config.get("phase4", {}), dict) else {}
    voice_task = get_voice_task(config)
    max_speed_factor = float(voice_task.get("max_speed_factor") or 1.5)
    if not math.isfinite(max_speed_factor) or max_speed_factor < 1.0:
        raise ValueError("max_speed_factor must be finite and >= 1.0")
    synthesis_max_retries = max(0, int(voice_task.get("synthesis_max_retries", 3)))
    budget_config = voice_task.get("synthesis_budget_per_round")
    if budget_config is None and isinstance(p4, dict):
        budget_config = p4.get("synthesis_budget_per_round")

    bands = dict(_DEFAULT_EMOTION_BANDS)
    cfg_bands = voice_task.get("emotion_bands")
    if isinstance(cfg_bands, dict) and cfg_bands:
        bands.update({str(k): float(v) for k, v in cfg_bands.items()})
    for name, value in bands.items():
        if not math.isfinite(value) or value <= 1.0:
            raise ValueError(f"emotion band for {name!r} must be > 1.0, got {value!r}")

    from audio_service.gpt_sovits_client import read_config as read_tts_config

    tts_runtime_path = (
        require_path(p4.get("tts_config", "audio_service/gpt_sovits_runtime.yaml"), "phase4.tts_config")
        if not dry_run
        else resolve_path(p4.get("tts_config", "audio_service/gpt_sovits_runtime.yaml"))
    )
    tts_runtime: dict = config.get("tts_runtime") or {}
    if not tts_runtime and tts_runtime_path is not None and tts_runtime_path.is_file():
        tts_runtime = read_tts_config(tts_runtime_path)
    asset_root = (
        resolve_path(p4.get("phase4a_asset_dir", "output/sbmachine/p4a_tts_assets"))
        or Path("output/sbmachine/p4a_tts_assets")
    )
    cache_root = (
        resolve_path(p4.get("tts_cache_dir", "output/tts_cache"))
        or Path("output/tts_cache")
    )
    synth = synthesis_fn or default_synthesis_fn
    if not dry_run:
        cache_root.mkdir(parents=True, exist_ok=True)
        asset_root.mkdir(parents=True, exist_ok=True)

    fps = float((script_pkg.get("timebase") or {}).get("render_timebase_fps", 30))

    totals = {
        "rounds": 0,
        "complete": 0,
        "silent": 0,
        "incomplete": 0,
        "failed": 0,
        "partial": 0, "source_only": 0, "dropped_units": 0,
        "cache_hits": 0,
        "synthesized": 0,
        "synthesis_attempts": 0,
        "atempo_applied": 0,
    }
    rounds_out: list[dict] = []
    script_rounds = script_pkg.get("rounds", [])
    total_rounds = len(script_rounds)

    for round_index, round_entry in enumerate(script_rounds, start=1):
        round_id = str(round_entry.get("round_id"))
        totals["rounds"] += 1
        video_range = dict(round_entry.get("video_range") or {})
        gate_notes = list(round_entry.get("gate_notes") or [])
        base_round = {
            "round_id": round_id,
            "round_no": round_entry.get("round_no"),
            "video_range": video_range,
            **({"playback_range": round_entry["playback_range"],
                "playback_basis": round_entry.get("playback_basis")}
               if "playback_range" in round_entry else {}),
            "gate_notes": gate_notes,
        }
        upstream_status = str(round_entry.get("status") or "ready")
        script_status = str(round_entry.get("script_status") or "")

        source_only = _b_content_unparseable_round(round_entry, final_script=True)
        if source_only is not None:
            totals["source_only"] += 1
            rounds_out.append(source_only)
            _progress_round(progress_sink, round_index, total_rounds, round_id)
            continue

        # 1. 阻断态（failed）：上游阻断/失败或最终稿失败/截断打捞
        if upstream_status in {"blocked", "failed"} or script_status in {"failed", "unresolved"}:
            totals["failed"] += 1
            rounds_out.append({
                **base_round,
                "presentation_status": "failed",
                "status_reason": round_entry.get("status_reason") or f"upstream_{upstream_status if upstream_status in {'blocked', 'failed'} else script_status}",
                "render_units": [],
                "pending_segment_ids": [],
            })
            _progress_round(progress_sink, round_index, total_rounds, round_id)
            continue

        # 2. 合法静默态（silent）：上游明确空稿
        segments = list(round_entry.get("segments") or [])
        if script_status == "silent" or not segments:
            totals["silent"] += 1
            rounds_out.append({
                **base_round,
                "presentation_status": "silent",
                "status_reason": round_entry.get("status_reason") or "model_declared_empty",
                "render_units": [],
                "pending_segment_ids": [],
            })
            _progress_round(progress_sink, round_index, total_rounds, round_id)
            continue

        try:
            view = _presentation_view(round_entry, final_script=True)
        except ValueError as exc:
            totals["failed"] += 1
            rounds_out.append({
                **base_round, "presentation_status": "failed", "render_units": [],
                "pending_segment_ids": [str(s.get("segment_id")) for s in segments if isinstance(s, dict)],
                "status_reason": f"input_asset_error:{type(exc).__name__}:{exc}",
                "solver": {"outcome": OUTCOME_INVALID_INPUT, "certificate": {
                    "kind": "invalid_round_asset", "exception_type": type(exc).__name__,
                    "exception_message": str(exc)}},
            })
            _progress_round(progress_sink, round_index, total_rounds, round_id)
            continue
        audio = _RoundAudio(
            view, tts_runtime=tts_runtime, asset_root=asset_root, cache_root=cache_root,
            synthesis_fn=synth, retries=synthesis_max_retries,
            budget=len(segments) if budget_config is None else max(0, int(budget_config)),
            totals=totals, dry_run=dry_run)
        speeds = [1.0]
        curr_s = 1.05
        while curr_s <= max_speed_factor + 1e-6:
            speeds.append(round(curr_s, 3))
            curr_s += 0.05
        if max_speed_factor > 1.0:
            speeds.append(max_speed_factor)
        speeds = sorted(set(speeds))
        original_result = _solve_full_script(view, audio, speeds)
        plan, degradation, pres_status = _finish_presentation(
            view, audio, speeds, original_result, final_script=True)
        units_out = _presentation_units(view, plan, audio, fps=fps,
                                         max_speed_factor=max_speed_factor, bands=bands,
                                         gate_notes=gate_notes, speeds=speeds)
        kept = set(plan["selected_ids"])
        pending_ids = [uid for uid in _presentation_order(view, view["originals_by_id"]) if uid not in kept]
        totals[pres_status] += 1
        if degradation is not None:
            totals["dropped_units"] += degradation["dropped_unit_count"]
        rounds_out.append({
            **base_round, "presentation_status": pres_status, "render_units": units_out,
            "pending_segment_ids": pending_ids, "solver": _solver_audit(original_result),
            "status_reason": (degradation["original_failure_category"] if degradation else None),
            **({"degradation": degradation} if degradation is not None else {}),
        })
        _progress_round(progress_sink, round_index, total_rounds, round_id)

    blocked = totals["incomplete"] + totals["failed"]
    package_status = "incomplete" if blocked else "ready"
    payload = {
        "contract": _RENDER_CONTRACT_V5,
        "producer": "phase4a",
        "pipeline_mode": "direct_round_v1",
        "package_status": package_status,
        "content_status": "incomplete" if blocked else ("degraded" if totals["partial"] or totals["source_only"] else "complete"),
        "source": {
            "script_contract": _FINAL_SCRIPT_CONTRACT,
            "approval_policy_id": str(script_pkg.get("approval_policy_id") or ""),
        },
        "timeline": dict(script_pkg.get("timebase") or {}),
        "tts_policy": {
            "max_speed_factor": max_speed_factor,
            "emotion_bands": dict(bands),
            "synthesis_budget_per_round": (
                None if budget_config is None else int(budget_config)
            ),
        },
        "rounds": rounds_out,
        "totals": {**totals, "blocked": blocked},
    }
    if not dry_run:
        Path(output_render_path).parent.mkdir(parents=True, exist_ok=True)
        Path(output_render_path).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    return {
        "pipeline_mode": "direct_round_v1",
        **totals,
        "blocked": blocked,
        "solve_time_sec": round(_time.monotonic() - started, 6),
    }


def synthesize_content_options(
    *,
    options_path: Path,
    output_render_path: Path,
    config: dict,
    dry_run: bool = False,
    synthesis_fn: SynthesisFn | None = None,
    progress_sink=None,
) -> dict:
    """P4A R 层主入口：内容选项包 / 定稿包 → 实排 → 渲染包。

    主链消费 commentary_content_options_v1 并输出 v4，兼容定稿包输出 v5。
    两路都先完整实排，再用独立删除授权跳过不可用单元；不改通用选择工具权限。
    """
    options = json.loads(Path(options_path).read_text(encoding="utf-8"))
    if not isinstance(options, dict):
        raise ValueError("options package must be an object")
    contract = str(options.get("contract"))
    if contract == _FINAL_SCRIPT_CONTRACT:
        return synthesize_final_script(
            script_path=options_path,
            output_render_path=output_render_path,
            config=config,
            dry_run=dry_run,
            synthesis_fn=synthesis_fn,
            progress_sink=progress_sink,
        )
    if contract != _OPTIONS_CONTRACT_V1:
        raise ValueError(
            f"P4A requires {_FINAL_SCRIPT_CONTRACT} or {_OPTIONS_CONTRACT_V1}, got {contract!r}")

    validate_options_identity(options)

    import time as _time
    started = _time.monotonic()

    from sbmachine.runtime.voice_task import get_voice_task

    p4 = config.get("phase4", {}) if isinstance(config.get("phase4", {}), dict) else {}
    voice_task = get_voice_task(config)
    max_speed_factor = float(voice_task.get("max_speed_factor") or 1.5)
    if not math.isfinite(max_speed_factor) or max_speed_factor < 1.0:
        raise ValueError("max_speed_factor must be finite and >= 1.0")
    semantic_cfg = config.get("semantic") if isinstance(config.get("semantic"), dict) else {}
    phase3c_cfg = semantic_cfg.get("phase3c") if isinstance(semantic_cfg.get("phase3c"), dict) else {}
    synthesis_max_retries = max(0, int(phase3c_cfg.get("synthesis_max_retries", 3)))
    budget_config = p4.get("synthesis_budget_per_round")

    bands = dict(_DEFAULT_EMOTION_BANDS)
    cfg_bands = phase3c_cfg.get("emotion_bands")
    if isinstance(cfg_bands, dict) and cfg_bands:
        bands.update({str(k): float(v) for k, v in cfg_bands.items()})
    for name, value in bands.items():
        if not math.isfinite(value) or value <= 1.0:
            raise ValueError(f"emotion band for {name!r} must be > 1.0, got {value!r}")

    from audio_service.gpt_sovits_client import read_config as read_tts_config

    tts_runtime_path = (
        require_path(p4.get("tts_config", "audio_service/gpt_sovits_runtime.yaml"), "phase4.tts_config")
        if not dry_run
        else resolve_path(p4.get("tts_config", "audio_service/gpt_sovits_runtime.yaml"))
    )
    tts_runtime: dict = config.get("tts_runtime") or {}
    if not tts_runtime and tts_runtime_path is not None and tts_runtime_path.is_file():
        tts_runtime = read_tts_config(tts_runtime_path)
    asset_root = (
        resolve_path(p4.get("phase4a_asset_dir", "output/sbmachine/p4a_tts_assets"))
        or Path("output/sbmachine/p4a_tts_assets")
    )
    cache_root = (
        resolve_path(p4.get("tts_cache_dir", "output/tts_cache"))
        or Path("output/tts_cache")
    )
    synth = synthesis_fn or default_synthesis_fn
    if not dry_run:
        cache_root.mkdir(parents=True, exist_ok=True)
        asset_root.mkdir(parents=True, exist_ok=True)

    fps = float((options.get("timebase") or {}).get("render_timebase_fps", 30))

    totals = {
        "rounds": 0, ROUND_STATUS_CORE_SATISFIED: 0,
        ROUND_STATUS_CORE_UNSATISFIED: 0, ROUND_STATUS_INPUT_ASSET_ERROR: 0,
        ROUND_STATUS_LEGAL_SILENT: 0,
        "partial": 0, "source_only": 0, "dropped_units": 0,
        "cache_hits": 0, "synthesized": 0, "synthesis_attempts": 0,
        "atempo_applied": 0,
    }
    rounds_out: list[dict] = []
    options_rounds = options.get("rounds", [])
    total_rounds = len(options_rounds)

    for round_index, round_entry in enumerate(options_rounds, start=1):
        round_id = str(round_entry.get("round_id"))
        totals["rounds"] += 1
        base_round = {
            "round_id": round_id,
            "round_no": round_entry.get("round_no"),
            "video_range": round_entry.get("video_range"),
            **({"playback_range": round_entry["playback_range"],
                "playback_basis": round_entry.get("playback_basis")}
               if "playback_range" in round_entry else {}),
            "gate_notes": (list(round_entry["gate_notes"])
                           if isinstance(round_entry.get("gate_notes"), list) else []),
        }
        phase3c_status = str(round_entry.get("status") or "ready")
        variants = round_entry.get("variants") or []
        source_only = _b_content_unparseable_round(round_entry)
        if source_only is not None:
            totals["source_only"] += 1
            rounds_out.append(source_only)
            _progress_round(progress_sink, round_index, total_rounds, round_id)
            continue
        if phase3c_status in {"blocked", "failed"}:
            # 上游状态先分派：blocked/failed 是失败，不是合法静默（阻断
            # 回合通常无 variants，若先按 silent/空变体判定会误落
            # legal_silent，失败计数从总数消失）。上游审计如实落
            # outcome=upstream_blocked：
            # 独立上游证据，不为过 v4 门禁编造求解结果。
            totals[ROUND_STATUS_INPUT_ASSET_ERROR] += 1
            rounds_out.append({
                **base_round,
                "round_status": ROUND_STATUS_INPUT_ASSET_ERROR,
                "status_reason": f"phase3c_{phase3c_status}:{round_entry.get('status_reason') or ''}",
                "solver": {
                    "outcome": "upstream_blocked",
                    "certificate": {
                        "kind": "upstream_phase3c_status",
                        "upstream_status": phase3c_status,
                        "basis": "上游 phase3c 状态阻断（本回合未求解；独立上游"
                                 "审计，非求解结论）",
                    },
                    "budget": None, "selection_ledger": [], "dropped": [],
                    "search": None,
                    "covered_obligations": [],
                    "mandatory_covered": None, "mandatory_total": None,
                },
                "render_units": [],
            })
            _progress_round(progress_sink, round_index, total_rounds, round_id)
            continue
        if phase3c_status == "silent":
            totals[ROUND_STATUS_LEGAL_SILENT] += 1
            rounds_out.append({
                **base_round,
                "round_status": ROUND_STATUS_LEGAL_SILENT,
                "status_reason": round_entry.get("status_reason") or (
                    "no_content_variants" if phase3c_status == "ready" else None),
                "solver": None, "render_units": [],
            })
            _progress_round(progress_sink, round_index, total_rounds, round_id)
            continue

        try:
            view = _presentation_view(round_entry)
        except ValueError as exc:
            totals[ROUND_STATUS_INPUT_ASSET_ERROR] += 1
            rounds_out.append({
                **base_round, "round_status": ROUND_STATUS_INPUT_ASSET_ERROR, "render_units": [],
                "status_reason": f"input_asset_error:{type(exc).__name__}:{exc}",
                "solver": {"outcome": OUTCOME_INVALID_INPUT, "certificate": {
                    "kind": "invalid_round_asset", "exception_type": type(exc).__name__,
                    "exception_message": str(exc)}, "mandatory_total": None, "mandatory_covered": None},
            })
            _progress_round(progress_sink, round_index, total_rounds, round_id)
            continue
        if any("sequence" not in variant for variant in variants):
            base_round["gate_notes"].append({
                "reason": "legacy_sequence_derived_from_variant_order",
                "detail": "只在消费视图按变体数组首次出现的组派生顺序，不回写上游身份。",
            })
        audio = _RoundAudio(
            view, tts_runtime=tts_runtime, asset_root=asset_root, cache_root=cache_root,
            synthesis_fn=synth, retries=synthesis_max_retries,
            budget=len(view["variants_by_id"]) if budget_config is None else max(0, int(budget_config)),
            totals=totals, dry_run=dry_run)
        result = _solve_options_with_audio(round_entry, view, audio, max_speed_factor)
        # 原配置批准上限仍是硬约束，C 自带的更高速率不能扩大生产权限。
        speeds = [factor for factor in _record_approved_speeds({
            **round_entry, "tts_policy": {"max_speed_factor": max_speed_factor}})
                  if factor <= max_speed_factor + 1e-9]
        plan, degradation, round_status = _finish_presentation(
            view, audio, speeds, result, final_script=False)
        units_out = _presentation_units(view, plan, audio, fps=fps,
                                         max_speed_factor=max_speed_factor, bands=bands,
                                         gate_notes=base_round["gate_notes"], speeds=speeds)
        totals[round_status] += 1
        if degradation is not None:
            totals["dropped_units"] += degradation["dropped_unit_count"]
        rounds_out.append({
            **base_round, "round_status": round_status, "render_units": units_out,
            "status_reason": (degradation["original_failure_category"] if degradation else None),
            "solver": _solver_audit(result),
            **({"degradation": degradation} if degradation is not None else {}),
        })
        _progress_round(progress_sink, round_index, total_rounds, round_id)

    blocked = sum(1 for r in rounds_out if r["round_status"] in {
        ROUND_STATUS_CORE_UNSATISFIED, ROUND_STATUS_INPUT_ASSET_ERROR})
    payload = {
        "contract": _RENDER_CONTRACT_V4,
        "pipeline_mode": "direct_round_v1",
        "producer": "phase4a",
        # 批次显式不完整：有阻断回合即 incomplete（成功回合照常交付）。
        "package_status": "incomplete" if blocked else "ready",
        "content_status": "incomplete" if blocked else ("degraded" if totals["partial"] or totals["source_only"] else "complete"),
        "source": {
            "options_contract": _OPTIONS_CONTRACT_V1,
            "approval_policy_id": options.get("approval_policy_id"),
        },
        "timeline": dict(options.get("timebase") or {}),
        "tts_policy": {
            "max_speed_factor": max_speed_factor,
            "emotion_bands": dict(bands),
            "emotion_text_prefix": True,
            "synthesis_budget_per_round": (
                None if budget_config is None else int(budget_config)),
        },
        "rounds": rounds_out,
        "totals": {**totals, "blocked": blocked},
    }
    if not dry_run:
        Path(output_render_path).parent.mkdir(parents=True, exist_ok=True)
        Path(output_render_path).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    return {"pipeline_mode": "direct_round_v1", **totals, "blocked": blocked,
            "solve_time_sec": round(_time.monotonic() - started, 6)}


def _solver_audit(result: dict) -> dict:
    """回合内求解审计（随渲染包落档）：四态结局 + 证书 + 预算账 + 选择账本。

    选择账本完整保留（选中/变速/没合成/舍弃与权限依据）；search 统计与
    dropped 便捷视图一并随包——批次阻断归因与配对验证的审计载体。
    """
    if not isinstance(result, dict):
        return None
    return {
        "outcome": result.get("outcome"),
        "selected_ids": result.get("selected_ids") or [],
        "placement": result.get("placement") or {},
        "solve_time_sec": result.get("solve_time_sec"),
        "certificate": result.get("certificate"),
        "budget": result.get("budget"),
        "selection_ledger": result.get("selection_ledger") or [],
        "dropped": result.get("dropped") or [],
        "search": result.get("search"),
        "covered_obligations": result.get("covered_obligations") or [],
        "mandatory_covered": result.get("mandatory_covered"),
        "mandatory_total": result.get("mandatory_total"),
    }


def _progress_round(progress_sink, round_index: int, total_rounds: int, round_id: str) -> None:
    if progress_sink is None:
        return
    try:
        progress_sink(round_index, total_rounds, "round", round_id)
    except Exception:
        pass
