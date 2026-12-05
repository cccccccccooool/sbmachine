"""媒体共享操作：探测、严格裁剪（重组自 phase4_assemble 的共享能力）。

P4B 与旧一体化 P4 共用这些实现；抽取后 P4B 不再依赖 phase4_assemble 的
私有函数。业务语义、阈值与错误类别保持。
"""
from __future__ import annotations

from pathlib import Path

from sbmachine.media import media as phase4_media


def _strict_probe_media(source_video: Path, p4: dict) -> tuple[dict | None, str | None]:
    """Probe a source once; missing tools become auditable not_checked state."""
    try:
        from sbmachine.media.probe import probe_media

        probe_cfg = p4.get("media_probe") if isinstance(p4.get("media_probe"), dict) else {}
        ffprobe_bin = str(probe_cfg.get("ffprobe_bin") or "ffprobe")
        result = probe_media(source_video, ffprobe_bin=ffprobe_bin)
        if result.get("probe_status") != "checked":
            details = result.get("not_checked") if isinstance(result.get("not_checked"), dict) else {}
            reason = details.get("reason") or result.get("media_sync_reason") or "media_probe_not_checked"
            return None, str(reason)
        return result, None
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"


def _strict_clip_for_round(
    round_record,
    source_video: Path,
    clip_cache_dir: Path,
    *,
    probe: dict,
    p4: dict,
) -> dict:
    """Create or reuse a decoded clip and preserve its audit result."""
    from sbmachine.media import media as phase4_media

    probe_cfg = p4.get("media_probe") if isinstance(p4.get("media_probe"), dict) else {}
    tolerance_cfg = p4.get("media_tolerances") if isinstance(p4.get("media_tolerances"), dict) else {}
    clip_video_codec = str(p4.get("clip_video_codec", "libx264"))
    result = phase4_media.strict_decode_clip(
        source_video,
        start_sec=float(round_record.start_sec),
        end_sec=float(round_record.end_sec),
        cache_dir=clip_cache_dir,
        ffmpeg_bin=str(probe_cfg.get("ffmpeg_bin") or p4.get("ffmpeg_bin") or "ffmpeg"),
        ffprobe_bin=str(probe_cfg.get("ffprobe_bin") or "ffprobe"),
        max_frame_boundary_error_sec=float(tolerance_cfg.get("max_frame_boundary_error_sec", 0.05)),
        # 切片时长受视频帧量化约束（60fps 粒度约 0.0167s），应使用帧界容差而非音频边界容差
        max_duration_error_sec=float(tolerance_cfg.get("max_frame_boundary_error_sec", 0.05)),
        reuse=True,
        video_codec=clip_video_codec,
    )
    if result.get("status") != "pass" and "nvenc" in clip_video_codec.lower():
        # NVENC 不可用时回退 CPU 编码重试一次，不硬失败
        result = phase4_media.strict_decode_clip(
            source_video,
            start_sec=float(round_record.start_sec),
            end_sec=float(round_record.end_sec),
            cache_dir=clip_cache_dir,
            ffmpeg_bin=str(probe_cfg.get("ffmpeg_bin") or p4.get("ffmpeg_bin") or "ffmpeg"),
            ffprobe_bin=str(probe_cfg.get("ffprobe_bin") or "ffprobe"),
            max_frame_boundary_error_sec=float(tolerance_cfg.get("max_frame_boundary_error_sec", 0.05)),
            max_duration_error_sec=float(tolerance_cfg.get("max_frame_boundary_error_sec", 0.05)),
            reuse=False,
            video_codec="libx264",
        )
    if not isinstance(result, dict):
        raise ValueError("strict clip helper returned a non-object audit")
    normalized = dict(result)
    clip_value = normalized.get("clip_path") or normalized.get("output_path")
    if isinstance(clip_value, (str, Path)):
        normalized["path"] = Path(clip_value)
    sidecar = normalized.get("sidecar")
    normalized["sidecar"] = dict(sidecar) if isinstance(sidecar, dict) else {}
    if normalized.get("status") == "pass":
        if not isinstance(normalized.get("path"), Path) or not normalized["path"].is_file():
            normalized.update({"status": "fail", "ok": False, "reason": "strict_clip_path_missing"})
        elif normalized["sidecar"].get("boundary_status") != "verified":
            normalized.update({"status": "fail", "ok": False, "reason": "strict_clip_sidecar_unverified"})
    return normalized
