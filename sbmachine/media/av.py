"""媒体画布合成：将实测语音资产铺到按时基定位的 PCM 时间轴。"""
from __future__ import annotations

import array
import math
import wave
from pathlib import Path


def _wav_info(path: Path) -> tuple[wave._wave_params, int, float]:
    try:
        with wave.open(str(path), "rb") as wav:
            params = wav.getparams()
            if params.comptype != "NONE":
                raise ValueError(f"unsupported WAV compression {params.comptype}: {path}")
            if params.nchannels <= 0 or params.sampwidth <= 0 or params.framerate <= 0 or params.nframes <= 0:
                raise ValueError(f"invalid or empty WAV: {path}")
            frames = wav.readframes(params.nframes)
    except (EOFError, wave.Error) as exc:
        raise ValueError(f"invalid WAV: {path}") from exc
    expected_size = params.nframes * params.nchannels * params.sampwidth
    if len(frames) != expected_size:
        raise ValueError(f"truncated WAV: {path}")
    return params, params.nframes, params.nframes / params.framerate


def assemble_scene_canvas_v2(
    scenes: list[dict],
    output_path: Path,
    round_start_sec: float,
    round_end_sec: float,
    *,
    default_sample_rate: int = 32000,
    timeline_origin_sec: float = 0.0,
) -> dict:
    """将已渲染 WAV 按资产/回合/时间轴采样点铺入画布。

    只接受已落盘资产；格式不一致或越出槽位的帧范围直接失败，不截断音频凑位。
    """
    from sbmachine.media.clock import round_half_even, seconds_to_sample

    if not isinstance(scenes, list):
        raise ValueError("strict canvas scenes must be a list")
    if not math.isfinite(float(round_start_sec)) or not math.isfinite(float(round_end_sec)) or round_start_sec >= round_end_sec:
        raise ValueError("strict canvas requires finite round_start_sec < round_end_sec")
    if int(default_sample_rate) <= 0:
        raise ValueError("strict canvas sample rate must be positive")

    params: wave._wave_params | None = None
    loaded: list[tuple[dict, bytes, int, wave._wave_params]] = []
    for index, scene in enumerate(scenes):
        if not isinstance(scene, dict):
            raise ValueError(f"strict canvas scene[{index}] must be an object")
        audio_value = scene.get("audio_asset") or scene.get("audio_path")
        if not isinstance(audio_value, str) or not audio_value:
            raise ValueError(f"strict canvas scene[{index}] is missing audio_asset")
        audio_path = Path(audio_value)
        current_params, frame_count, _ = _wav_info(audio_path)
        if params is None:
            params = current_params
        elif current_params[:3] != params[:3] or current_params.comptype != params.comptype:
            raise RuntimeError(f"strict canvas WAV format mismatch: {audio_path}")
        with wave.open(str(audio_path), "rb") as wav:
            frames = wav.readframes(frame_count)
        loaded.append((scene, frames, frame_count, current_params))

    if params is None:
        sample_rate = int(default_sample_rate)
        channels = 1
        sample_width = 2
        comptype = "NONE"
        canvas_frames = round_half_even((float(round_end_sec) - float(round_start_sec)) * sample_rate)
        if canvas_frames <= 0:
            raise ValueError("strict canvas round duration must produce positive frames")
        canvas = bytearray(b"\x00" * (channels * sample_width * canvas_frames))
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(output_path), "wb") as wav:
            wav.setnchannels(channels)
            wav.setsampwidth(sample_width)
            wav.setframerate(sample_rate)
            wav.setcomptype(comptype, "not compressed")
            wav.writeframes(canvas)
        return {
            "sample_rate": sample_rate,
            "round_canvas_limit_sample": canvas_frames,
            "units": [],
        }

    sample_rate = params.framerate
    if sample_rate <= 0:
        raise ValueError("strict canvas WAV sample rate must be positive")
    canvas_frames = round_half_even((float(round_end_sec) - float(round_start_sec)) * sample_rate)
    if canvas_frames <= 0:
        raise ValueError("strict canvas round duration must produce positive frames")
    bytes_per_frame = params.nchannels * params.sampwidth
    silence_byte = b"\x80" if params.sampwidth == 1 else b"\x00"
    canvas = bytearray(silence_byte * bytes_per_frame * canvas_frames)
    result_units: list[dict] = []
    for index, (scene, frames, frame_count, current_params) in enumerate(loaded):
        try:
            slot_start_sec = float(scene["slot_start_sec"])
            slot_end_sec = float(scene["slot_end_sec"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"strict canvas scene[{index}] is missing slot seconds") from exc
        relative_start = slot_start_sec - float(round_start_sec)
        round_start_sample = round_half_even(relative_start * sample_rate)
        round_slot_end_sample = round_half_even((slot_end_sec - float(round_start_sec)) * sample_rate)
        round_end_sample = round_start_sample + frame_count
        if round_start_sample < 0 or round_slot_end_sample > canvas_frames or round_end_sample > round_slot_end_sample:
            raise RuntimeError(f"strict canvas scene {scene.get('unit_id')!r} exceeds its fixed slot")
        start_byte = round_start_sample * bytes_per_frame
        # 相邻语音有界重叠时按样本饱和相加，避免后写的语音覆盖前一句尾部；
        # 非重叠区加静音恒等。仅 16-bit PCM 采用混音，其余位宽维持覆写。
        if params.sampwidth == 2:
            existing = array.array("h")
            existing.frombytes(canvas[start_byte:start_byte + len(frames)])
            incoming = array.array("h")
            incoming.frombytes(frames)
            mixed = array.array("h", bytes(len(frames)))
            for index, (base, extra) in enumerate(zip(existing, incoming)):
                total = base + extra
                if total > 32767:
                    total = 32767
                elif total < -32768:
                    total = -32768
                mixed[index] = total
            canvas[start_byte:start_byte + len(frames)] = mixed.tobytes()
        else:
            canvas[start_byte:start_byte + len(frames)] = frames
        timeline_start_sample = seconds_to_sample(slot_start_sec, sample_rate, timeline_origin_sec=timeline_origin_sec)
        timeline_end_sample = timeline_start_sample + frame_count
        slot_timeline_end_sample = seconds_to_sample(slot_end_sec, sample_rate, timeline_origin_sec=timeline_origin_sec)
        timeline_canvas_end_sample = seconds_to_sample(round_end_sec, sample_rate, timeline_origin_sec=timeline_origin_sec)
        result_units.append({
            "unit_id": scene.get("unit_id"),
            "asset_start_frame": 0,
            "asset_end_frame": frame_count,
            "asset_frame_count": frame_count,
            "sample_rate": current_params.framerate,
            "round_canvas_start_sample": round_start_sample,
            "round_canvas_end_sample": round_end_sample,
            "round_slot_end_sample": round_slot_end_sample,
            "round_canvas_limit_sample": canvas_frames,
            "timeline_start_sample": timeline_start_sample,
            "timeline_end_sample": timeline_end_sample,
            "slot_timeline_end_sample": slot_timeline_end_sample,
            "timeline_canvas_end_sample": timeline_canvas_end_sample,
            "fit_state": "fit",
        })

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(output_path), "wb") as wav:
        wav.setparams(params)
        wav.writeframes(canvas)
    return {
        "sample_rate": sample_rate,
        "round_canvas_limit_sample": canvas_frames,
        "units": result_units,
    }

