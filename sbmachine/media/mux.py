"""Phase4B：混流出片阶段（p4r 重构）。

读 P4A 发布包（v3/v4/v5，只认 measured）→ 按回合
切片（strict_decode 逻辑原样）→ 混流（ffmpeg，含原声人声处理开关）→
round_XXX.mp4。

与 phase4_assemble 的关系：切片/混流部分自 _run_phase4_execution_v3 剥离；
P4B 不做 TTS 合成（P4A 已完成）、不做事件对位复核（P4A 发布包已过
preflight）。人声处理（方案 D：EQ + ducking）经 build_mux_command 落地，
pipeline.yaml 的 phase4b 节可配（vocal_suppression: none|eq|eq_ducking，
默认 none 不改变现有行为；vocal_eq 滤镜参数不写死）。
"""
from __future__ import annotations

import json
import math
import os
import subprocess
from dataclasses import replace
from pathlib import Path
from typing import Any

from sbmachine.common import resolve_path

_RENDER_CONTRACT = "commentary_render_package_v3"
_RENDER_CONTRACT_V4 = "commentary_render_package_v4"
_RENDER_CONTRACT_V5 = "commentary_render_package_v5"
_FINAL_SCRIPT_CONTRACT = "commentary_final_script_v1"
_RENDER_V4_BLOCKED_STATUSES = {"core_unsatisfied", "input_asset_error"}


def load_render_package_for_mux(render_path: Path) -> dict:
    """读取发布包身份与整体时基；v4/v5 的资产和状态在逐回合边界核验。

    完整/partial 有声结果必须 measured；source_only 带删除审计并走真实混流，
    原阻断与合法静默仍分别处理，不靠改旧状态标签宣称重合成成功。
    """
    package = json.loads(Path(render_path).read_text(encoding="utf-8"))
    contract = str(package.get("contract"))
    if contract not in {_RENDER_CONTRACT, _RENDER_CONTRACT_V4, _RENDER_CONTRACT_V5}:
        raise ValueError(
            f"P4B requires {_RENDER_CONTRACT}, {_RENDER_CONTRACT_V4}, or {_RENDER_CONTRACT_V5}, got {contract!r}"
        )
    if contract == _RENDER_CONTRACT_V5:
        source = package.get("source") if isinstance(package.get("source"), dict) else {}
        if source.get("script_contract") != _FINAL_SCRIPT_CONTRACT:
            raise ValueError(
                f"P4B v5 requires source.script_contract={_FINAL_SCRIPT_CONTRACT}, got {source.get('script_contract')!r}"
            )

    # 包身份/整体时基不能通过逐单元删除修复；资产与内容状态留在逐回合边界检查。
    if contract in {_RENDER_CONTRACT_V4, _RENDER_CONTRACT_V5}:
        from sbmachine.pipeline.preflight import _validate_render_identity

        errors: list[str] = []
        _validate_render_identity(package, errors)
        source = package.get("source") if isinstance(package.get("source"), dict) else {}
        keys = (["options_contract", "approval_policy_id"] if contract == _RENDER_CONTRACT_V4
                else ["script_contract"])
        for key in keys:
            if not isinstance(source.get(key), str) or not source[key].strip():
                errors.append(f"source.{key} is required")
        if contract == _RENDER_CONTRACT_V4 and source.get("options_contract") != "commentary_content_options_v1":
            errors.append("v4 source.options_contract must be commentary_content_options_v1")
        if errors:
            raise ValueError("P4B render identity error: " + "; ".join(errors))
        return package

    unmeasured: list[str] = []
    for round_entry in package.get("rounds", []):
        if contract == _RENDER_CONTRACT_V5 and str(round_entry.get("presentation_status")) != "complete":
            continue
        if contract == _RENDER_CONTRACT_V4 and str(round_entry.get("round_status")) != "core_satisfied":
            continue
        for unit in round_entry.get("render_units") or []:
            if str(unit.get("sizing_source")) != "measured":
                unmeasured.append(str(unit.get("unit_id") or unit.get("segment_id")))
    if unmeasured:
        raise ValueError(
            f"P4B consumes measured-only render packages; unmeasured units: {unmeasured[:6]}"
        )
    return package


def load_phase4b_policy(config: dict) -> dict:
    """phase4b 节（pipeline.yaml）→ 人声处理策略。"""
    p4 = config.get("phase4", {}) if isinstance(config.get("phase4", {}), dict) else {}
    phase4b = p4.get("phase4b", {}) if isinstance(p4.get("phase4b", {}), dict) else {}
    mode = str(phase4b.get("vocal_suppression") or "none")
    if mode not in {"none", "eq", "eq_ducking"}:
        raise ValueError(f"phase4.phase4b.vocal_suppression must be none|eq|eq_ducking, got {mode!r}")
    vocal_eq = phase4b.get("vocal_eq") if isinstance(phase4b.get("vocal_eq"), dict) else None
    return {"vocal_suppression": mode, "vocal_eq": vocal_eq}


def resolve_tail_cut_sec(round_entry: dict, units: list[dict], config: dict) -> dict:
    """P4b 交付切尾：按最后实际发声终点加固定短停顿，只裁未用到的借尾。

    口径：
    - 发声终点取自本回合 render_units 的 render_slot.end_sec（P4A 实测排播结果，
      end = 起点 + 完整音频跨度），不重新解析文本或估算时长；无 audio_asset 或
      render_slot 非有效正跨度的非发声单元不参与取终点。
    - 切点 = 终点 + 固定短停顿，并被已获准的播放尾界（playback_range.end_sec，
      即「下一登记片段起点与 8 秒上限中的较早者」）夹住，绝不越过；
      playback_range 缺失时以 video_range.end_sec 为界（v3 口径）。
    - 无尾部发声时回落到主体应交付终点（video_range.end_sec）+ 同一短停顿，
      不再交付未用到的延伸。
    - 原本应交付的主体一律保留：切点下限为主体的真实终点。

    返回 {cut_end_sec, last_voice_end_sec, pause_sec, bounded_by, source}，
    供 result 留档；不改 P4A 排播，也不改借尾批准逻辑。
    """
    p4 = config.get("phase4", {}) if isinstance(config.get("phase4", {}), dict) else {}
    phase4b = p4.get("phase4b", {}) if isinstance(p4.get("phase4b", {}), dict) else {}
    pause_sec = _tail_pause_sec(phase4b)
    playback = round_entry.get("playback_range") or {}
    video = round_entry.get("video_range") or {}
    body_end = float(video.get("end_sec")) if isinstance(video.get("end_sec"), (int, float)) else None
    playback_end = (float(playback.get("end_sec"))
                    if isinstance(playback.get("end_sec"), (int, float)) else None)
    # 已获准的播放尾界：切点只能在其内。playback_range 已按「下一登记片段起点
    # 与配置上限中的较早者」收紧，是唯一批准口径；缺该字段的旧包才退回事实范围。
    hard_cap = playback_end if playback_end is not None else body_end
    voice_ends = []
    for unit in units:
        slot = unit.get("render_slot") if isinstance(unit.get("render_slot"), dict) else None
        if not slot:
            continue
        # 只统计真正发声的单元：没有音频资产、或 render_slot 不是有效正跨度的
        # 单元不产生声音，不能把它们的时间点当成「最后发声终点」。
        if not str(unit.get("audio_asset") or "").strip():
            continue
        try:
            start = float(slot["start_sec"])
            end = float(slot["end_sec"])
        except (KeyError, TypeError, ValueError):
            continue
        if not (math.isfinite(start) and math.isfinite(end)) or end <= start:
            continue
        voice_ends.append(end)
    last_voice_end = max(voice_ends) if voice_ends else None
    if last_voice_end is not None:
        target = last_voice_end + pause_sec
        source = "last_voice_end"
    elif body_end is not None:
        # 无尾部发声：主体终点 + 同一短停顿口径，不交付多余延伸。
        target = body_end + pause_sec
        source = "body_end_no_voice"
    else:
        target = None
        source = "unavailable"
    cut_end = target
    bounded_by = None
    # 先抬下限再收紧上限：主体必须保留，切点不得早于已交付主体终点；
    # 而无论 body_end 与 playback_end 谁大谁小，最终切点都不得越过已获准的
    # 播放尾界（hard_cap）。顺序反置会让 body_end > playback_end 时切点回弹越界。
    floor_cap = body_end
    if cut_end is not None and floor_cap is not None and cut_end < floor_cap - 1e-9:
        cut_end = floor_cap
        bounded_by = "body_floor"
    if cut_end is not None and hard_cap is not None and cut_end > hard_cap + 1e-9:
        cut_end = hard_cap
        bounded_by = "playback_or_source_cap"
    return {
        "cut_end_sec": cut_end,
        "last_voice_end_sec": last_voice_end,
        "pause_sec": pause_sec,
        "bounded_by": bounded_by,
        "source": source,
    }


_TAIL_PAUSE_SEC = 0.5


def _tail_pause_sec(phase4b: dict) -> float:
    """固定短停顿取值点：单一可改常量 + 可选配置覆盖，非法值直接失败。

    默认取模块常量 ``_TAIL_PAUSE_SEC``（0.5 秒，既有裁决值）：发声终点后留
    半秒收尾，避免音频被切在最后一个音节上；``round_tail_padding_sec``（借尾
    上限）不是停顿，不能拿来顶替。需要调整时由
    ``phase4.phase4b.tail_cut_pause_sec`` 覆盖，配置值必须是有限非负数。
    """
    raw = phase4b.get("tail_cut_pause_sec", _TAIL_PAUSE_SEC)
    if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(raw) or raw < 0:
        raise ValueError("phase4.phase4b.tail_cut_pause_sec must be finite and non-negative")
    return float(raw)


def mux_rounds(
    *,
    render_path: Path,
    match,
    config: dict,
    dry_run: bool = False,
    progress_sink=None,
) -> dict:
    """P4B 主入口：发布包 → 逐回合切片+混流 → round_XXX.mp4。

    match：Phase1 回合集合（round_no/start_sec/end_sec/video_path）——与
    phase4_assemble 相同的输入口径。dry_run：只演练命令构造不落盘。
    交付状态：主动 make_video=false → audio_only；make_video=true
    但源缺失/探测失败 → 逐回合 failed + 可定位原因，不吞成 audio_only。
    """
    from sbmachine.media import media as phase4_media
    from sbmachine.media.operations import _strict_clip_for_round, _strict_probe_media

    package = load_render_package_for_mux(render_path)
    p4 = config.get("phase4", {}) if isinstance(config.get("phase4", {}), dict) else {}
    policy4b = load_phase4b_policy(config)
    probe_cfg = p4.get("media_probe") if isinstance(p4.get("media_probe"), dict) else {}
    output_dir = resolve_path(p4.get("output_dir", "output/sbmachine/rounds")) or Path("output/sbmachine/rounds")
    clip_cache_dir = resolve_path(p4.get("clip_cache_dir", "output/clips")) or Path("output/clips")
    make_video = bool(p4.get("make_video", False))
    if not dry_run:
        # 落盘边界：阶段真实运行才建目录（dry-run 只读）；全零句的
        # 成功交付 = 空目录 + 计数记录，与 checkpoint 声明工件
        # ("sbmachine/rounds",) 一致，不用空目录冒充产物。
        output_dir.mkdir(parents=True, exist_ok=True)

    rounds_by_no = {
        int(r.get("round_no") or 0): r
        for r in package.get("rounds", [])
    }
    source_video = resolve_path(getattr(match, "video_path", None))
    probe: dict | None = None
    video_failure: str | None = None
    if make_video:
        # S4：区分主动 make_video=false 与要求视频但源缺失/探测失败——后者
        # 是真实失败，保留可定位原因，不吞成 audio_only。
        if source_video is None:
            video_failure = "make_video=true but match carries no video_path"
        elif not source_video.is_file():
            video_failure = f"make_video=true but source video not found: {source_video}"
        else:
            probe, probe_error = _strict_probe_media(source_video, p4)
            if probe is None:
                video_failure = f"make_video=true but media probe failed: {probe_error or source_video}"

    totals = {"rounds": 0, "muxed": 0, "audio_only": 0, "silent": 0, "failed": 0, "blocked": 0,
              "partial": 0, "source_only": 0, "dropped_units": 0}
    results: list[dict] = []
    match_rounds = list(match.rounds)
    is_v5 = str(package.get("contract")) == _RENDER_CONTRACT_V5
    is_v4 = str(package.get("contract")) == _RENDER_CONTRACT_V4
    blocked_rounds: list[int] = []
    for index, round_record in enumerate(match_rounds, start=1):
        rno = round_record.round_no
        round_entry = rounds_by_no.get(rno, {})
        units = round_entry.get("render_units", [])
        totals["rounds"] += 1
        content_state = round_entry.get("presentation_status" if is_v5 else "round_status")
        degradation = round_entry.get("degradation")
        dropped_units = degradation.get("dropped_unit_count", 0) if isinstance(degradation, dict) else 0
        if type(dropped_units) is not int or dropped_units < 0:
            dropped_units = 0  # 形状错误仍在下方报技术失败，不把无效统计当交付证据。
        if content_state in {"partial", "source_only"}:
            totals[content_state] += 1
        totals["dropped_units"] += dropped_units
        result: dict[str, Any] = {"round_no": rno, "units": len(units) if isinstance(units, list) else 0,
                                  "video_path": None, "status": "silent", "dropped_units": dropped_units}
        if isinstance(degradation, dict):
            result["degradation_policy_id"] = degradation.get("policy_id")
        if content_state == "source_only":
            result["no_ai_commentary"] = True
        if is_v5:
            # 兼容定稿状态分派；partial/source_only 继续到真实媒体处理。
            presentation_status = str(round_entry.get("presentation_status") or "")
            if not round_entry:
                presentation_status = "__missing__"
            if presentation_status in {"incomplete", "failed", "__missing__"}:
                reason = (
                    round_entry.get("status_reason")
                    or (f"presentation_{presentation_status}" if presentation_status != "__missing__" else "round missing from render package")
                )
                result["status"] = "blocked"
                result["reason"] = reason
                result["presentation_status"] = presentation_status if presentation_status != "__missing__" else None
                totals["blocked"] += 1
                blocked_rounds.append(rno)
                results.append(result)
                _progress(progress_sink, index, len(match_rounds))
                continue
            result["presentation_status"] = presentation_status
        elif is_v4:
            # 正式选项状态分派：原阻断不出伪成片；legal_silent 与全删 source_only 分开。
            round_status = str(round_entry.get("round_status") or "")
            if not round_entry:
                round_status = "__missing__"
            if round_status in _RENDER_V4_BLOCKED_STATUSES or round_status == "__missing__":
                solver = round_entry.get("solver") or {}
                reason = (
                    f"solver_{solver.get('outcome') or 'unknown'}"
                    if round_status != "__missing__"
                    else "round missing from render package"
                )
                certificate = solver.get("certificate") or {}
                if certificate.get("kind"):
                    reason += f":{certificate.get('kind')}"
                status_reason = round_entry.get("status_reason")
                if status_reason:
                    reason = f"{reason} ({status_reason})"
                result["status"] = "blocked"
                result["reason"] = reason
                result["round_status"] = round_status if round_status != "__missing__" else None
                totals["blocked"] += 1
                blocked_rounds.append(rno)
                results.append(result)
                _progress(progress_sink, index, len(match_rounds))
                continue
            result["round_status"] = round_status
        try:
            if not isinstance(units, list) or any(not isinstance(unit, dict) for unit in units):
                raise ValueError("render_units must be an object list")
            playback = round_entry.get("playback_range") or {}
            if is_v4 or is_v5:
                from sbmachine.pipeline.preflight import (
                    _render_round_bounds, _validate_independent_degradation, _validate_render_audio_numbers,
                )

                silent_state = "legal_silent" if is_v4 else "silent"
                spoken_state = "core_satisfied" if is_v4 else "complete"
                if content_state not in {silent_state, spoken_state, "partial", "source_only"}:
                    raise ValueError("unknown render round status")
                if (content_state in {silent_state, "source_only"}) != (not units):
                    raise ValueError("render round status disagrees with render_units")
                errors: list[str] = []
                _validate_independent_degradation(round_entry, units, errors)
                if content_state != silent_state:
                    _render_round_bounds(round_entry, errors)
                    video = round_entry.get("video_range") or {}
                    if not errors:
                        registered_start, registered_end = float(round_record.start_sec), float(round_record.end_sec)
                        if (not math.isfinite(registered_start) or not math.isfinite(registered_end)
                                or not 0 <= registered_start < registered_end):
                            errors.append("invalid P1 round bounds")
                        # P2 对齐可以收窄有效区间，P1 登记区间只约束其归属边界。
                        elif (float(video["start_sec"]) < registered_start - 1e-6
                              or float(video["end_sec"]) > registered_end + 1e-6):
                            errors.append("source video_range exceeds P1 round bounds")
                for unit in units:
                    _validate_render_audio_numbers(package, unit, f"round {rno}", errors)
                if errors:
                    raise ValueError("; ".join(errors))
            if any(unit.get("sizing_source") != "measured" for unit in units):
                raise ValueError("measured-only assets required")
            # source_only 不借尾；未使用 playback 时，v4/v5 仍从绑定 C 的有效区间起片。
            if content_state == "source_only":
                playback = {}
            render_range = playback
            if (is_v4 or is_v5) and content_state != silent_state:
                render_range = playback or round_entry["video_range"]
            round_start = float(render_range.get("start_sec", round_record.start_sec))
            round_end = float(render_range.get("end_sec", round_record.end_sec))
            if not math.isfinite(round_start) or not math.isfinite(round_end) or not 0 <= round_start < round_end:
                raise ValueError("invalid real playback bounds")
            scene_inputs = []
            previous_sequence, previous_end = 0, None
            for unit in units:
                start, end = float(unit["render_slot"]["start_sec"]), float(unit["render_slot"]["end_sec"])
                if (not math.isfinite(start) or not math.isfinite(end) or end <= start
                        or start < round_start - 1e-6 or end > round_end + 1e-6):
                    raise ValueError("render slot exceeds real playback bounds")
                established = unit.get("established_at_sec")
                if established is not None and start < float(established) - 1e-6:
                    raise ValueError("render slot starts before established_at_sec")
                if is_v5 or content_state == "partial":
                    sequence = unit.get("sequence")
                    if type(sequence) is not int or sequence <= previous_sequence or (previous_end is not None and start < previous_end - 1e-6):
                        raise ValueError("narrative order/non-overlap constraint violated")
                    previous_sequence, previous_end = sequence, end
                scene_inputs.append({"unit_id": str(unit.get("unit_id") or unit.get("segment_id")),
                                     "audio_asset": unit["audio_asset"], "slot_start_sec": start, "slot_end_sec": end})
            scene_inputs.sort(key=lambda scene: scene["slot_start_sec"])
            # P4b 切尾：按最后实际发声终点 + 固定短停顿裁掉未用到的借尾。
            # 只改交付尾界；P4A 排播、借尾批准口径（playback_range）不动。
            # 只有带借尾批准范围（playback_range）的回合存在「未用到的延伸」；
            # source_only 与旧 v3 包不借尾，交付尾界保持原样。
            if isinstance(playback.get("end_sec"), (int, float)) and content_state != "source_only":
                try:
                    tail_cut = resolve_tail_cut_sec(round_entry, units, config)
                except ValueError as exc:
                    # 只可能是切尾配置非法：配置错误如实失败，不悄悄退回整段交付。
                    raise ValueError(f"tail_cut config: {exc}") from exc
                cut_end = tail_cut["cut_end_sec"]
                if (cut_end is not None and math.isfinite(float(cut_end))
                        and float(cut_end) > round_start + 1e-9
                        and float(cut_end) < round_end - 1e-9):
                    tail_cut["delivered_end_sec"] = float(cut_end)
                    tail_cut["trimmed_sec"] = round(round_end - float(cut_end), 6)
                    round_end = float(cut_end)
                    render_range = {**render_range, "end_sec": round_end}
                result["tail_cut"] = tail_cut
        except (KeyError, TypeError, ValueError) as exc:
            result.update(status="failed", reason=f"render_input:{type(exc).__name__}:{exc}",
                          failure_category="technical", exception_type=type(exc).__name__, exception_message=str(exc))
            totals["failed"] += 1
            results.append(result)
            _progress(progress_sink, index, len(match_rounds))
            continue
        if not units and content_state != "source_only":
            totals["silent"] += 1
            results.append(result)
            _progress(progress_sink, index, len(match_rounds))
            continue
        # 空 AI 画布仅供 source_only 混流；不是 legal_silent，也不是已生成视频的声明。
        from sbmachine.media.av import assemble_scene_canvas_v2

        audio_path = output_dir / f"round_{rno:03d}.wav"
        keep_debug = os.environ.get("AI6657_DEBUG_PHASE3") == "1"
        result["render_range"] = {"start_sec": round_start, "end_sec": round_end}
        clip_record = replace(round_record, start_sec=round_start, end_sec=round_end, segment_video="") if render_range else round_record
        if dry_run:
            result["status"] = "dry_run"
            results.append(result)
            _progress(progress_sink, index, len(match_rounds))
            continue
        media_stage = "audio_canvas"
        try:
            try:
                assemble_scene_canvas_v2(
                    scene_inputs, audio_path, round_start, round_end,
                    default_sample_rate=int(p4.get("sample_rate", 32000)),
                    timeline_origin_sec=float((package.get("timeline") or {}).get("timeline_origin_sec", 0.0)),
                )
            except (OSError, ValueError, RuntimeError) as exc:
                result["status"] = "failed"
                result["reason"] = f"audio_canvas:{type(exc).__name__}:{exc}"
                result.update(failure_category="technical", exception_type=type(exc).__name__, exception_message=str(exc))
                totals["failed"] += 1
                results.append(result)
                _progress(progress_sink, index, len(match_rounds))
                continue
            result["audio_path"] = str(audio_path)
            if not make_video:
                # 主动音频交付（用户选择 make_video=false，不是缺视频）
                result["status"] = "audio_only"
                result["audio_path"] = str(audio_path)
                result["audio_role"] = "ai_commentary_canvas"
                totals["audio_only"] += 1
                results.append(result)
                _progress(progress_sink, index, len(match_rounds))
                continue
            if video_failure is not None:
                # 要求视频但源缺失/探测失败：真实失败；已合成的音轨留在结果里
                # 供诊断，不冒充成功交付。
                result["status"] = "failed"
                result["reason"] = video_failure
                result["failure_category"] = "technical"
                totals["failed"] += 1
                results.append(result)
                _progress(progress_sink, index, len(match_rounds))
                continue
            media_stage = "strict_clip"
            clip_mode = str(p4.get("clip_mode", "legacy_copy"))
            if clip_mode != "strict_decode":
                raise ValueError("P4B requires phase4.clip_mode=strict_decode")
            clip_result = _strict_clip_for_round(
                clip_record, source_video, clip_cache_dir,
                probe=probe, p4=p4,
            )
            if clip_result.get("status") == "fail" and "frame boundary" in str(clip_result.get("reason") or ""):
                normalized_video = phase4_media.ensure_cfr_source(
                    source_video, clip_cache_dir,
                    ffmpeg_bin=str(probe_cfg.get("ffmpeg_bin") or p4.get("ffmpeg_bin") or "ffmpeg"),
                    ffprobe_bin=str(probe_cfg.get("ffprobe_bin") or "ffprobe"),
                    video_crf=int(p4.get("video_crf", 20)),
                    video_preset=str(p4.get("video_preset", "veryfast")),
                    video_codec=str(p4.get("clip_video_codec", "libx264")),
                )
                source_video = normalized_video
                clip_result = _strict_clip_for_round(
                    clip_record, source_video, clip_cache_dir,
                    probe=probe, p4=p4,
                )
            if clip_result.get("status") != "pass" or not clip_result.get("path"):
                result["status"] = "failed"
                result["reason"] = str(clip_result.get("reason") or "strict_clip_not_pass")
                result["failure_category"] = "technical"
                totals["failed"] += 1
                results.append(result)
                _progress(progress_sink, index, len(match_rounds))
                continue
            clip_path = Path(clip_result["path"])
            out_mp4 = output_dir / f"round_{rno:03d}.mp4"
            tolerance_cfg = p4.get("media_tolerances") if isinstance(p4.get("media_tolerances"), dict) else {}
            media_stage = "mux"
            mux_result = phase4_media.mux_clip_with_audio(
                clip_path, audio_path, out_mp4, clip_audit=clip_result,
                ffmpeg_bin=str(probe_cfg.get("ffmpeg_bin") or p4.get("ffmpeg_bin") or "ffmpeg"),
                ffprobe_bin=str(probe_cfg.get("ffprobe_bin") or "ffprobe"),
                game_vol=float(p4.get("game_audio_volume", 0.25)),
                comm_vol=float(p4.get("commentary_volume", 1.0)),
                video_codec=str(p4.get("strict_video_codec") or "libx264"),
                duration_tolerance_sec=float(tolerance_cfg.get("max_frame_boundary_error_sec", 0.05)),
                vocal_suppression=policy4b["vocal_suppression"],
                vocal_eq=policy4b["vocal_eq"],
            )
            if str(mux_result.get("status")) == "pass":
                result["status"] = "muxed"
                result["video_path"] = str(out_mp4)
                totals["muxed"] += 1
            else:
                result["status"] = "failed"
                result["reason"] = str(mux_result.get("reason") or "strict_mux_not_pass")
                result["failure_category"] = "technical"
                totals["failed"] += 1
            results.append(result)
            _progress(progress_sink, index, len(match_rounds))
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
            result.update(status="failed", reason=f"{media_stage}:{type(exc).__name__}:{exc}",
                          failure_category="technical", exception_type=type(exc).__name__, exception_message=str(exc))
            totals["failed"] += 1
            results.append(result)
            _progress(progress_sink, index, len(match_rounds))
        finally:
            if make_video and not keep_debug and (result["status"] == "muxed" or "audio_path" not in result):
                audio_path.unlink(missing_ok=True)
                result.pop("audio_path", None)
    return {**totals, "incomplete": bool(blocked_rounds or totals["failed"]),
            "content_status": ("incomplete" if blocked_rounds else
                               "degraded" if totals["partial"] or totals["source_only"] else "complete"),
            "blocked_rounds": blocked_rounds, "make_video": make_video, "results": results}


def _progress(sink, completed: int, total: int) -> None:
    if sink is None:
        return
    try:
        sink(completed, total, "round", None)
    except Exception:
        pass
