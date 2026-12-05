"""只读的流水线配置与输入校验（不产生任何写入）。"""
from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any, Iterable

from audio_service.emotion import parse_emotional_text
from sbmachine.commentary.editing import voice_task_contract
from sbmachine.commentary.editing.options_contract import validate_options_identity
from sbmachine.common import count_spoken_chars, resolve_backend
from sbmachine.commentary.style.prompt import LLMB_HARD_CAP_FACTOR
from sbmachine.pipeline.stage_contracts import (
    _as_list,
    _raise_contract_errors,
    _read_json,
    _require_keys,
    _rounds,
    validate_demo_publishable,
    validate_phase2_publishable,
)


class PublishContractError(RuntimeError):
    def __init__(self, stage: str, message: str) -> None:
        super().__init__(message)
        self.stage = stage


def phase_enabled(phases: dict, new_key: str, old_key: str, default: bool = True) -> bool:
    return bool(phases.get(new_key, phases.get(old_key, default)))


def enabled_phases(config: dict) -> list[str]:
    phases = config.get("phases", {}) if isinstance(config.get("phases", {}), dict) else {}
    result: list[str] = []
    flags = (
        ("demo_parse", bool(phases.get("demo_parse", False))),
        ("video_marking", bool(phases.get("video_marking", False))),
        ("phase1", bool(phases.get("preprocess_slice", phases.get("phase1_slice", True)))),
        ("phase2", bool(phases.get("phase2_yolo", True))),
        ("phase3a", phase_enabled(phases, "phase3a_semantic", "phase3_semantic", True)),
        ("phase3b", phase_enabled(phases, "phase3b_semantic", "phase3_semantic", True)),
        ("phase3c", bool(phases.get("phase3c_render", False))),
        ("phase4a", bool(phases.get("phase4a_synthesize", False))),
        ("phase4b", bool(phases.get("phase4b_mux", False))),
    )
    for name, active in flags:
        if active:
            result.append(name)
    return result


def _resolve(value: Any, root: Path) -> Path | None:
    if value is None or value == "":
        return None
    path = Path(str(value))
    return path if path.is_absolute() else root / path


def _is_positive_field(name: str) -> bool:
    lowered = name.lower()
    return (
        "interval" in lowered
        or "timeout" in lowered
        or "window" in lowered
        or lowered in {"fps", "worker", "workers"}
        or lowered.endswith("_fps")
        or lowered.endswith("_worker")
        or lowered.endswith("_workers")
    )


def _validate_positive_values(value: Any, errors: list[str], path: tuple[str, ...] = ()) -> None:
    if isinstance(value, dict):
        for key, child in value.items():
            _validate_positive_values(child, errors, (*path, str(key)))
        return
    if not path or not _is_positive_field(path[-1]):
        return
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)) or value <= 0:
        errors.append(f"{'.'.join(path)} must be a positive number")


def _build_input(name: str, value: Any, root: Path) -> dict:
    path = _resolve(value, root)
    return {"name": name, "path": str(path) if path is not None else "", "exists": bool(path and path.exists())}


def _required_inputs(config: dict, active: set[str], root: Path) -> list[dict]:
    semantic_top = config.get("semantic", {}) if isinstance(config.get("semantic", {}), dict) else {}
    direct_mode = str(semantic_top.get("cloud_pipeline_mode") or "direct_round_v1") == "direct_round_v1"
    runtime = config.get("runtime", {}) if isinstance(config.get("runtime", {}), dict) else {}
    # 上游两阶段两线同路（P1 只认 P0 交接）；合流线 P2 另认人工清单与同场素材。
    workbench_line = runtime.get("workbench_line") is True
    paths = config.get("paths", {}) if isinstance(config.get("paths", {}), dict) else {}
    demo = config.get("demo", {}) if isinstance(config.get("demo", {}), dict) else {}
    slicer = config.get("slicer", {}) if isinstance(config.get("slicer", {}), dict) else {}
    yolo_root = config.get("yolo", {}) if isinstance(config.get("yolo", {}), dict) else {}
    yolo = yolo_root.get("yolo", {}) if isinstance(yolo_root.get("yolo", {}), dict) else {}
    phases = config.get("phases", {}) if isinstance(config.get("phases", {}), dict) else {}
    phase4 = config.get("phase4", {}) if isinstance(config.get("phase4", {}), dict) else {}
    required: list[dict] = []

    def add(name: str, value: Any) -> None:
        if any(item["name"] == name for item in required):
            return
        required.append(_build_input(name, value, root))

    if "demo_parse" in active:
        add("demo", paths.get("demo"))
    if "video_marking" in active:
        add("video", paths.get("video"))
        add("slicer_model", slicer.get("model", "models/qiepian/frame_type_classifier.pt"))
    if "phase1" in active:
        add("video", paths.get("video"))
        if "video_marking" not in active:
            # 上游两阶段两线同路：Coarse Slicing 的输入是 P0 单文件交接。
            add("p0_segments", paths.get("p0_segments_json"))
    if "phase2" in active:
        if bool(yolo.get("enabled", True)):
            add("vision_yolo_model", yolo.get("model_path"))
        if workbench_line:
            # 清单模式：输入是已提交清单与同场素材，不读 P1 单文件交接。
            add("video", paths.get("video"))
            output_root = _resolve(paths.get("output_root", "output"), root)
            selection_value = runtime.get("p2_selection_json")
            selection_path = (
                _resolve(selection_value, output_root) if output_root is not None else None
            )
            add("p2_selection", str(selection_path) if selection_path is not None else selection_value)
        elif "phase1" not in active:
            # 自动线 P2 的入口输入是 P1 单文件交接（原视频路径 + 粗片边界）。
            rough_value = paths.get("p1_rough_segments_json")
            add("p1_rough_segments", rough_value)
            rough_path = _resolve(rough_value, root)
            if rough_path is not None and rough_path.is_file():
                try:
                    rough_payload = json.loads(rough_path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    rough_payload = None
                if isinstance(rough_payload, dict) and rough_payload.get("video_path"):
                    add("phase2_video", rough_payload["video_path"])
        if "demo_parse" not in active:
            add("parsed_demo", demo.get("parsed_dir", "output/demo"))
    if "phase3a" in active or "phase3b" in active:
        if "phase2" not in active:
            if direct_mode or workbench_line:
                add("p2_handoff", paths.get("p2_handoff_json"))
            else:
                add("rounds_with_yolo", paths.get("rounds_with_yolo_json", "output/sbmachine/rounds_with_yolo.json"))
    if "phase3b" in active:
        if direct_mode:
            # direct_round_v1：B 消费 P2 事实流，不依赖 neutral；P2 同场激活时由本 run 产出
            pass
    if "phase3c" in active and "phase3b" not in active:
        add("llmb_draft_package", paths.get("llmb_draft_package_json", "output/sbmachine/llmb_draft_package.json"))
    if "phase4a" in active and "phase3c" not in active:
        # P4A 消费 C 的内容交付；C 同场时由本 run 产出。
        add("commentary_content_options", paths.get("commentary_content_options_json", "output/sbmachine/commentary_content_options.json"))
    if "phase4b" in active:
        if "phase4a" not in active:
            # B 消费 render 包——direct C 只产计划包不产 render，即使 C 激活
            # 也要求现成 render 包（A-only 读取磁盘发布包的入口核对）
            add("commentary_render_package", paths.get("commentary_render_package_json", "output/sbmachine/commentary_render_package.json"))
        if "phase1" not in active:
            # B 的回合集合来自 Phase1 rounds.json（P2 不生产该文件，不能替代
            # 该依赖）；make_video 时核对 match 真正使用的视频来源
            rounds_value = paths.get("rounds_json", "output/sbmachine/rounds.json")
            add("rounds", rounds_value)
            rounds_path = _resolve(rounds_value, root)
            if rounds_path is not None and rounds_path.is_file() and bool(phase4.get("make_video", False)):
                try:
                    rounds_payload = json.loads(rounds_path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    rounds_payload = None
                if isinstance(rounds_payload, dict) and rounds_payload.get("video_path"):
                    add("phase4b_source_video", rounds_payload["video_path"])
    return required


_HIGH_BIT_DEPTH_PIX_FMTS = {
    "yuv420p10le", "yuv422p10le", "yuv444p10le", "p010le", "p016le",
    "yuv444p16le", "gbrp10le", "gbrp16le", "gray10le", "gray16le",
}


def _probe_rate(value: Any) -> float | None:
    try:
        numerator, denominator = str(value).split("/")
        return float(numerator) / float(denominator)
    except (ValueError, ZeroDivisionError, AttributeError):
        return None


def probe_video_compat(video_value: Any, *, root: Path, ffprobe_bin: str = "ffprobe") -> list[str]:
    """素材自检：ffprobe 快速探明"随便丢一段视频"的常见不兼容点。

    只产出 warning 不阻断——无音轨等已由下游处理路径消化；VFR 需要人工
    知晓（帧级对齐有漂移风险），高比特深度由切片输出 format=yuv420p 归一化。
    """
    video_path = _resolve(video_value, root) if isinstance(video_value, str) else None
    if video_path is None or not video_path.is_file():
        return []  # 缺文件由 required inputs 的 errors 报告
    try:
        proc = subprocess.run(
            [ffprobe_bin, "-v", "error", "-show_streams", "-show_format", "-of", "json", str(video_path)],
            capture_output=True, text=True, timeout=60,
        )
        payload = json.loads(proc.stdout or "{}")
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError) as exc:
        return [f"material probe: ffprobe 不可用或无法解析 {video_path.name}: {exc}"]
    video_streams = [s for s in (payload.get("streams") or []) if s.get("codec_type") == "video"]
    if not video_streams:
        return [f"material probe: {video_path.name} 没有视频流，无法切片"]
    stream = video_streams[0]
    warnings: list[str] = []
    pix_fmt = str(stream.get("pix_fmt") or "")
    if pix_fmt in _HIGH_BIT_DEPTH_PIX_FMTS or "10le" in pix_fmt or "16le" in pix_fmt:
        warnings.append(
            f"material probe: 高比特深度源（pix_fmt={pix_fmt}）；切片输出将归一化为 yuv420p（8bit）"
        )
    real_rate = _probe_rate(stream.get("r_frame_rate"))
    avg_rate = _probe_rate(stream.get("avg_frame_rate"))
    if real_rate and avg_rate and avg_rate > 0 and abs(real_rate - avg_rate) / max(avg_rate, 1e-6) > 0.02:
        warnings.append(
            f"material probe: 疑似可变帧率（r_frame_rate={stream.get('r_frame_rate')} "
            f"vs avg_frame_rate={stream.get('avg_frame_rate')}），帧级对齐可能有毫秒级漂移；"
            f"建议转恒定帧率：ffmpeg -i <视频> -vsync cfr -r {avg_rate:.3f} -c:v libx264 -c:a copy <输出>"
        )
    return warnings


def preflight_config(config: dict, *, root: Path, only: Iterable[str] | None = None) -> dict:
    errors: list[str] = []
    if not isinstance(config, dict):
        errors.append("config root must be a mapping")
        config = {}
    _validate_positive_values(config, errors)
    semantic = config.get("semantic", {}) if isinstance(config.get("semantic", {}), dict) else {}
    minimum = semantic.get("window_min_sec")
    maximum = semantic.get("window_max_sec")
    if isinstance(minimum, (int, float)) and isinstance(maximum, (int, float)) and minimum > maximum:
        errors.append("semantic.window_min_sec must not exceed semantic.window_max_sec")

    try:
        import sbmachine.commentary.editing.speech_measure as speech_measure
        speech_measure.configure_profile_root_from_config(config)
    except Exception:
        pass
    phases = config.get("phases", {}) if isinstance(config.get("phases", {}), dict) else {}
    _pipeline_mode = str(semantic.get("cloud_pipeline_mode") or "direct_round_v1")
    _phase3c_cfg = semantic.get("phase3c") if isinstance(semantic.get("phase3c"), dict) else {}
    raw_p3_conc = semantic.get("p3_concurrency")
    if raw_p3_conc is not None:
        if isinstance(raw_p3_conc, bool) or not isinstance(raw_p3_conc, int) or not 1 <= raw_p3_conc <= 32:
            errors.append("semantic.p3_concurrency must be an integer in [1, 32]")
    if _pipeline_mode == "direct_round_v1":
        # direct 模式允许 phase3a 规则 A（语义）合法运行，
        # 「direct 模式禁 phase3a」的旧假设已退役。
        if _phase3c_cfg.get("mode", "required") != "required":
            errors.append("cloud_pipeline_mode=direct_round_v1 requires semantic.phase3c.mode=required")
        if _phase3c_cfg.get("contract_version", 3) != 3:
            errors.append("cloud_pipeline_mode=direct_round_v1 requires semantic.phase3c.contract_version=3")
        if resolve_backend(config, "style") != "api":
            errors.append("cloud_pipeline_mode=direct_round_v1 requires style backend=api")

    configured = enabled_phases(config)
    active = set(only) if only is not None else set(configured)
    phase4_requested = "phase4" in active

    if "phase3a" in active:
        try:
            from sbmachine.commentary.facts.visual_desc import VisualDescConfig, resolve_vlm_endpoint
            visual_settings = VisualDescConfig.from_config(config)
        except ValueError as exc:
            errors.append(f"semantic.p3a_visual_desc: {exc}")
        else:
            if visual_settings.enabled:
                # 开启在线视觉：视频必须可定位（paths.video 或 p2_handoff.video_path），
                # 且必须存在可用的云端 VLM/LLM 端点（与 P3B 同一套 .env）。
                video_path = _resolve((config.get("paths") or {}).get("video"), root)
                located = video_path is not None and video_path.is_file()
                if not located:
                    handoff = _resolve((config.get("paths") or {}).get("p2_handoff_json"), root)
                    if handoff is not None and handoff.is_file():
                        try:
                            handoff_video = json.loads(handoff.read_text(encoding="utf-8")).get("video_path")
                        except (OSError, ValueError, AttributeError):
                            handoff_video = None
                        resolved = _resolve(handoff_video, root)
                        located = resolved is not None and resolved.is_file()
                if not located:
                    errors.append(
                        "semantic.p3a_visual_desc.enabled requires a locatable video "
                        "(paths.video or p2_handoff.video_path)")
                endpoint = resolve_vlm_endpoint(config, visual_settings)
                if not endpoint.get("configured"):
                    errors.append(
                        "semantic.p3a_visual_desc.enabled requires a usable cloud VLM/LLM endpoint "
                        "(set base_url / key / model in .env)")

    if "phase3b" in active:
        density_cfg = semantic.get("density") if isinstance(semantic.get("density"), dict) else {}
        fill_ratio = density_cfg.get("fill_ratio")
        if fill_ratio is not None and (isinstance(fill_ratio, bool) or not isinstance(fill_ratio, (int, float)) or not 0 < float(fill_ratio) <= 1.5):
            errors.append("semantic.density.fill_ratio must be a number in (0, 1.5]")
        sr_cfg = semantic.get("speech_rate") if isinstance(semantic.get("speech_rate"), dict) else {}
        bps = sr_cfg.get("base_char_per_sec")
        if bps is not None and (isinstance(bps, bool) or not isinstance(bps, (int, float)) or float(bps) <= 0):
            errors.append("semantic.speech_rate.base_char_per_sec must be a positive number")

    # ── Phase3c 配置迁移校验（fail-closed，不允许静默兼容）──
    legacy_llmc = semantic.get("llmc")
    if isinstance(legacy_llmc, dict) and "enabled" in legacy_llmc:
        errors.append("semantic.llmc 已废弃，请迁移至 semantic.phase3c.mode")
    phase3c_render = bool(phases.get("phase3c_render", False))
    if phase3c_render:
        # 重组后 llmb_draft_package_json / commentary_render_package_json 由
        # output_root 推导（RunContext._effective_config 注入）；配置可缺省，
        # 但显式提供空字符串仍报错（fail-closed，不允许静默兼容）。
        paths_cfg = config.get("paths", {}) if isinstance(config.get("paths", {}), dict) else {}
        for key in ("llmb_draft_package_json", "commentary_render_package_json"):
            value = paths_cfg.get(key)
            if value is not None and not str(value).strip():
                errors.append(f"paths.{key} must not be empty when phase3c_render is enabled")
        phase3c_cfg = semantic.get("phase3c")
        phase3c_cfg = phase3c_cfg if isinstance(phase3c_cfg, dict) else {}
        if phase3c_cfg.get("mode", "required") not in {"off", "shadow", "optional", "required"}:
            errors.append("semantic.phase3c.mode must be one of off/shadow/optional/required")
        if "editor" not in phase3c_cfg:
            errors.append("semantic.phase3c.editor is required when phase3c_render is enabled")
        else:
            editor = phase3c_cfg["editor"]
            if not isinstance(editor, str) or editor not in {"off", "round", "match"}:
                errors.append("semantic.phase3c.editor must be one of off/round/match (as a string)")
        _allowed_contract_versions = {3} if _pipeline_mode == "direct_round_v1" else {1, 2}
        _default_contract_version = 3 if _pipeline_mode == "direct_round_v1" else 1
        if phase3c_cfg.get("contract_version", _default_contract_version) not in _allowed_contract_versions:
            errors.append(
                "semantic.phase3c.contract_version must be 3"
                if _pipeline_mode == "direct_round_v1"
                else "semantic.phase3c.contract_version must be 1 or 2"
            )

    # ── 三阶段兼容矩阵：A/B 只支持 direct 合同 ──
    phase4a_on = bool(phases.get("phase4a_synthesize", False))
    phase4b_on = bool(phases.get("phase4b_mux", False))
    if (phase4a_on or phase4b_on) and _pipeline_mode != "direct_round_v1":
        errors.append("phase4a_synthesize/phase4b_mux require semantic.cloud_pipeline_mode=direct_round_v1")
    if phase4b_on and not phase4a_on and phase3c_render:
        # C 重建计划会在事务 prepare 阶段失效旧 render（下游整体重算），B 却
        # 没有 A 同场重建 render——无法保证同源交接，配置阶段报错，不读旧包迁就。
        errors.append(
            "phase4b_mux requires phase4a_synthesize when phase3c_render is enabled "
            "(the schedule rebuild invalidates the previous render package)"
        )

    phase4_cfg = config.get("phase4", {}) if isinstance(config.get("phase4", {}), dict) else {}
    publish_profile = str(phase4_cfg.get("publish_profile", "legacy"))
    if publish_profile not in {"legacy", "strict_av", "strict_c", "broadcast"}:
        errors.append("phase4.publish_profile must be legacy/strict_av/strict_c/broadcast")
    clip_mode = str(phase4_cfg.get("clip_mode", "legacy_copy"))
    if clip_mode not in {"legacy_copy", "strict_decode"}:
        errors.append("phase4.clip_mode must be legacy_copy or strict_decode")
    if phase4_requested and publish_profile in {"strict_av", "strict_c", "broadcast"}:
        if clip_mode != "strict_decode":
            errors.append("strict Phase4 publish profiles require phase4.clip_mode=strict_decode")
        if not phase3c_render:
            errors.append("strict Phase4 publish profiles require phase3c_render")
        phase3c_cfg_for_phase4 = semantic.get("phase3c") if isinstance(semantic.get("phase3c"), dict) else {}
        if phase3c_cfg_for_phase4.get("contract_version", 1) != 2:
            errors.append("strict Phase4 publish profiles require semantic.phase3c.contract_version=2")
        if not bool(phase4_cfg.get("make_video", False)):
            errors.append("strict Phase4 publish profiles require phase4.make_video=true")
        media_probe_cfg = phase4_cfg.get("media_probe") if isinstance(phase4_cfg.get("media_probe"), dict) else {}
        for field in ("ffmpeg_bin", "ffprobe_bin"):
            configured_tool = str(media_probe_cfg.get(field) or "").strip()
            resolved_tool = _resolve(configured_tool, root) if configured_tool else None
            if not configured_tool or not ((resolved_tool is not None and resolved_tool.is_file()) or shutil.which(configured_tool)):
                errors.append(f"strict Phase4 requires executable phase4.media_probe.{field}")

    ordered_names = ("demo_parse", "video_marking", "phase1", "phase2", "phase3a", "phase3b", "phase3c", "phase4a", "phase4b", "phase4")
    inputs = _required_inputs(config, active, root)
    errors.extend(f"required input does not exist: {item['name']}={item['path']}" for item in inputs if not item["exists"])
    if "phase2" in active and "demo_parse" not in active:
        demo = config.get("demo", {}) if isinstance(config.get("demo", {}), dict) else {}
        parsed_dir = _resolve(demo.get("parsed_dir", "output/demo"), root)
        if parsed_dir is not None and parsed_dir.exists():
            try:
                validate_demo_publishable(parsed_dir)
            except PublishContractError as exc:
                errors.append(f"invalid parsed demo: {exc}")
    material_warnings: list[str] = []
    if active & {"video_marking", "phase1", "phase2", "phase4", "phase4b"}:
        paths_cfg = config.get("paths", {}) if isinstance(config.get("paths", {}), dict) else {}
        video_value = paths_cfg.get("video")
        if video_value:
            media_probe_cfg = config.get("phase4", {}) if isinstance(config.get("phase4", {}), dict) else {}
            probe_cfg = media_probe_cfg.get("media_probe") if isinstance(media_probe_cfg.get("media_probe"), dict) else {}
            material_warnings = probe_video_compat(
                video_value, root=root, ffprobe_bin=str(probe_cfg.get("ffprobe_bin") or "ffprobe")
            )
    return {
        "config_valid": not errors,
        "enabled_phases": [name for name in (ordered_names if only is not None else configured) if name in active],
        "required_inputs": inputs,
        "material_warnings": material_warnings,
        "services_started": [],
        "writes_performed": False,
        "errors": errors,
    }


def _read_manifest(path: Path, stage: str) -> dict:
    if not path.is_file():
        raise PublishContractError(stage, f"missing stage output: {path}")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PublishContractError(stage, f"invalid stage output: {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise PublishContractError(stage, f"stage output must be a JSON object: {path}")
    return value


_PHASE4_V2_CHECK_STATUSES = {"pass", "fail", "not_checked", "not_required", "degraded"}
_PHASE4_V2_PROFILES = {"legacy", "strict_av", "strict_c", "broadcast"}


def _phase4_v2_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _validate_phase4_execution_v2(
    manifest: Any,
    *,
    rounds_final: Any = None,
    render_package: Any = None,
    publish_profile: str | None = None,
) -> list[str]:
    """Validate the strict Phase4 execution contract without weakening legacy checks."""
    errors: list[str] = []
    payload = manifest if isinstance(manifest, dict) else {}
    if payload.get("phase4_execution_contract_version") != 2:
        errors.append("phase4 execution contract version must be 2")
    if payload.get("sync_schema_version") != 2:
        errors.append("phase4 sync_schema_version must be 2")
    profile = publish_profile or payload.get("publish_profile")
    if profile not in _PHASE4_V2_PROFILES:
        errors.append(f"phase4 publish_profile is invalid: {profile!r}")
    for key in ("media_sync_status", "content_gate_status", "delivery_status"):
        if payload.get(key) not in _PHASE4_V2_CHECK_STATUSES:
            errors.append(f"phase4 {key} is invalid")

    media_checks = payload.get("media_checks")
    if not isinstance(media_checks, dict):
        errors.append("phase4 media_checks must be an object")
        media_checks = {}
    for key in (
        "decoded_pts_monotone",
        "clip_boundary",
        "audio_within_slot",
        "canvas_bounds",
        "subtitle_within_audio",
    ):
        if key not in media_checks:
            errors.append(f"phase4 media_checks.{key} is required")
    for key, value in media_checks.items():
        if value not in _PHASE4_V2_CHECK_STATUSES:
            errors.append(f"phase4 media_checks.{key} is invalid")

    content_checks = payload.get("content_checks")
    if not isinstance(content_checks, dict):
        errors.append("phase4 content_checks must be an object")
        content_checks = {}
    if content_checks.get("package_status") not in {"ready", "blocked"}:
        errors.append("phase4 content_checks.package_status is invalid")
    if not isinstance(content_checks.get("text_sources"), list) or any(
        not isinstance(item, str) for item in content_checks.get("text_sources", [])
    ):
        errors.append("phase4 content_checks.text_sources must be a string list")
    if content_checks.get("fact_check_scope") not in {"disabled", "strong"}:
        errors.append("phase4 content_checks.fact_check_scope is invalid")
    if not isinstance(content_checks.get("blocked_rounds"), int) or isinstance(content_checks.get("blocked_rounds"), bool):
        errors.append("phase4 content_checks.blocked_rounds must be an integer")

    final_payload = rounds_final if isinstance(rounds_final, dict) else {}
    final_rounds = _rounds(final_payload)
    manifest_rounds = payload.get("rounds")
    if not isinstance(manifest_rounds, list) or not manifest_rounds:
        errors.append("phase4 v2 manifest rounds must be a non-empty list")
        manifest_rounds = []
    final_nos = [item.get("round_no") for item in final_rounds if isinstance(item, dict)]
    manifest_nos = [item.get("round_no") for item in manifest_rounds if isinstance(item, dict)]
    if final_nos and manifest_nos != final_nos:
        errors.append("phase4 v2 manifest round numbers must match rounds_final")

    if profile in {"strict_av", "strict_c", "broadcast"} and not isinstance(render_package, dict):
        errors.append("strict Phase4 requires commentary_render_package_v2")
    if isinstance(render_package, dict):
        if render_package.get("contract") != "commentary_render_package_v2":
            errors.append("strict Phase4 requires commentary_render_package_v2")
        package_status = render_package.get("package_status")
        if package_status in {"ready", "blocked"} and content_checks.get("package_status") != package_status:
            errors.append("phase4 content_checks.package_status does not match render package")

    seen_sources: set[str] = set()
    blocked_rounds = 0
    round_media_statuses: list[str] = []
    round_content_statuses: list[str] = []
    round_delivery_statuses: list[str] = []
    round_skipped_flags: list[bool] = []
    for index, item in enumerate(manifest_rounds):
        label = f"phase4.rounds[{index}]"
        if not isinstance(item, dict):
            errors.append(f"{label} must be an object")
            continue
        for key in ("round_no", "audio_path", "skipped", "aligned", "segments", "media_sync_status", "content_gate_status", "delivery_status"):
            if key not in item:
                errors.append(f"{label}.{key} is required")
        round_no = item.get("round_no")
        if not isinstance(round_no, int) or isinstance(round_no, bool) or round_no <= 0:
            errors.append(f"{label}.round_no must be a positive integer")
        for key in ("media_sync_status", "content_gate_status", "delivery_status"):
            if item.get(key) not in _PHASE4_V2_CHECK_STATUSES:
                errors.append(f"{label}.{key} is invalid")
        round_media_statuses.append(str(item.get("media_sync_status")))
        round_content_statuses.append(str(item.get("content_gate_status")))
        round_delivery_statuses.append(str(item.get("delivery_status")))
        round_skipped_flags.append(bool(item.get("skipped")))
        if not isinstance(item.get("audio_path"), str):
            errors.append(f"{label}.audio_path must be a string")
        if not isinstance(item.get("skipped"), bool):
            errors.append(f"{label}.skipped must be boolean")
        if not isinstance(item.get("aligned"), bool):
            errors.append(f"{label}.aligned must be boolean")
        elif item.get("aligned") is not (item.get("media_sync_status") == "pass"):
            errors.append(f"{label}.aligned must be derived from media_sync_status")
        segments = item.get("segments")
        if not isinstance(segments, list):
            errors.append(f"{label}.segments must be a list")
            segments = []
        if item.get("content_gate_status") == "fail":
            blocked_rounds += 1
        unit_ids: set[str] = set()
        for segment_index, segment in enumerate(segments):
            segment_label = f"{label}.segments[{segment_index}]"
            if not isinstance(segment, dict):
                errors.append(f"{segment_label} must be an object")
                continue
            for key in (
                "unit_id", "sequence", "final_text", "emotion", "text_source", "render_slot",
                "actual_duration_sec", "asset_frame_count", "sample_rate", "applied_speed_factor",
                "fit_state", "attempted_speed_factors",
            ):
                if key not in segment:
                    errors.append(f"{segment_label}.{key} is required")
            unit_id = segment.get("unit_id")
            if not isinstance(unit_id, str) or not unit_id:
                errors.append(f"{segment_label}.unit_id must be a non-empty string")
            elif unit_id in unit_ids:
                errors.append(f"{segment_label}.unit_id is duplicated")
            else:
                unit_ids.add(unit_id)
            if segment.get("sequence") != segment_index + 1:
                errors.append(f"{segment_label}.sequence must be {segment_index + 1}")
            if not isinstance(segment.get("final_text"), str) or not segment.get("final_text", "").strip():
                errors.append(f"{segment_label}.final_text must be non-empty")
            if not isinstance(segment.get("emotion"), str) or not segment.get("emotion"):
                errors.append(f"{segment_label}.emotion must be a non-empty string")
            text_source = segment.get("text_source")
            if text_source not in {"llmc", "llmb_passthrough"}:
                errors.append(f"{segment_label}.text_source is invalid")
            elif isinstance(text_source, str):
                seen_sources.add(text_source)
            slot = segment.get("render_slot")
            if not isinstance(slot, dict):
                errors.append(f"{segment_label}.render_slot must be an object")
                slot = {}
            for key in ("start_sec", "end_sec"):
                if not _phase4_v2_number(slot.get(key)):
                    errors.append(f"{segment_label}.render_slot.{key} must be finite")
            if _phase4_v2_number(slot.get("start_sec")) and _phase4_v2_number(slot.get("end_sec")) and slot["start_sec"] >= slot["end_sec"]:
                errors.append(f"{segment_label}.render_slot must have start_sec < end_sec")
            for key in ("start_tick", "end_tick"):
                if not isinstance(slot.get(key), int) or isinstance(slot.get(key), bool):
                    errors.append(f"{segment_label}.render_slot.{key} must be an integer")
            if isinstance(slot.get("start_tick"), int) and isinstance(slot.get("end_tick"), int) and slot["start_tick"] >= slot["end_tick"]:
                errors.append(f"{segment_label}.render_slot must have start_tick < end_tick")
            actual_duration = segment.get("actual_duration_sec")
            if not _phase4_v2_number(actual_duration) or float(actual_duration) < 0:
                errors.append(f"{segment_label}.actual_duration_sec must be non-negative")
            frame_count = segment.get("asset_frame_count")
            sample_rate = segment.get("sample_rate")
            if not isinstance(frame_count, int) or isinstance(frame_count, bool) or frame_count < 0:
                errors.append(f"{segment_label}.asset_frame_count must be a non-negative integer")
            if not isinstance(sample_rate, int) or isinstance(sample_rate, bool) or sample_rate <= 0:
                errors.append(f"{segment_label}.sample_rate must be a positive integer")
            if isinstance(frame_count, int) and isinstance(sample_rate, int) and _phase4_v2_number(actual_duration) and abs(float(actual_duration) - frame_count / sample_rate) > 1e-6:
                errors.append(f"{segment_label}.actual_duration_sec must equal frames/sample_rate")
            if not _phase4_v2_number(segment.get("applied_speed_factor")) or not 1.0 <= float(segment.get("applied_speed_factor")) <= 1.5:
                errors.append(f"{segment_label}.applied_speed_factor must be within [1.0, 1.5]")
            attempted = segment.get("attempted_speed_factors")
            if not isinstance(attempted, list) or any(not _phase4_v2_number(value) for value in attempted):
                errors.append(f"{segment_label}.attempted_speed_factors must be numeric list")
            fit_state = segment.get("fit_state")
            if fit_state not in {"fit", "render_unfit"}:
                errors.append(f"{segment_label}.fit_state is invalid")
            if fit_state == "fit" and (not isinstance(frame_count, int) or frame_count <= 0):
                errors.append(f"{segment_label}.fit asset must contain PCM frames")
            sample_fields = (
                "round_canvas_start_sample", "round_canvas_end_sample", "round_slot_end_sample",
                "round_canvas_limit_sample", "timeline_start_sample", "timeline_end_sample",
                "slot_timeline_end_sample", "timeline_canvas_end_sample",
            )
            for key in sample_fields:
                if key not in segment:
                    errors.append(f"{segment_label}.{key} is required")
            sample_values = {key: segment.get(key) for key in sample_fields if key in segment}
            for key, value in sample_values.items():
                if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                    errors.append(f"{segment_label}.{key} must be a non-negative integer")
            if all(key in sample_values for key in ("round_canvas_start_sample", "round_canvas_end_sample", "round_canvas_limit_sample", "round_slot_end_sample")):
                if sample_values["round_canvas_end_sample"] < sample_values["round_canvas_start_sample"]:
                    errors.append(f"{segment_label} round canvas end precedes start")
                if sample_values["round_canvas_end_sample"] > sample_values["round_slot_end_sample"]:
                    errors.append(f"{segment_label} audio exceeds slot sample end")
                if sample_values["round_slot_end_sample"] > sample_values["round_canvas_limit_sample"]:
                    errors.append(f"{segment_label} slot exceeds round canvas")
            if all(key in sample_values for key in ("timeline_start_sample", "timeline_end_sample", "slot_timeline_end_sample", "timeline_canvas_end_sample")):
                if sample_values["timeline_end_sample"] < sample_values["timeline_start_sample"]:
                    errors.append(f"{segment_label} timeline end precedes start")
                if sample_values["timeline_end_sample"] > sample_values["slot_timeline_end_sample"]:
                    errors.append(f"{segment_label} audio exceeds timeline slot")
                if sample_values["slot_timeline_end_sample"] > sample_values["timeline_canvas_end_sample"]:
                    errors.append(f"{segment_label} slot exceeds timeline canvas")

    if isinstance(content_checks.get("text_sources"), list) and sorted(set(content_checks["text_sources"])) != sorted(seen_sources):
        errors.append("phase4 content_checks.text_sources does not match execution segments")
    if isinstance(content_checks.get("blocked_rounds"), int) and content_checks.get("blocked_rounds") != blocked_rounds:
        errors.append("phase4 content_checks.blocked_rounds does not match execution rounds")

    expected_media_status = (
        "fail" if "fail" in round_media_statuses else
        "not_checked" if "not_checked" in round_media_statuses else
        "pass" if round_media_statuses else
        "not_required"
    )
    expected_content_status = (
        "fail" if "fail" in round_content_statuses else
        "degraded" if "degraded" in round_content_statuses else
        "pass" if round_content_statuses else
        "not_required"
    )
    if payload.get("media_sync_status") != expected_media_status:
        errors.append("phase4 media_sync_status does not match round media statuses")
    if payload.get("content_gate_status") != expected_content_status:
        errors.append("phase4 content_gate_status does not match round content statuses")
    if profile == "legacy":
        expected_delivery_status = "fail" if "fail" in round_delivery_statuses else "pass"
    elif profile == "strict_av":
        expected_delivery_status = (
            "pass"
            if expected_media_status == "pass" and expected_content_status in {"pass", "degraded"} and not blocked_rounds
            else "fail"
        )
    elif profile == "strict_c":
        expected_delivery_status = (
            "pass"
            if expected_media_status == "pass" and expected_content_status == "pass" and not blocked_rounds
            else "fail"
        )
    else:
        expected_delivery_status = "fail"
    if payload.get("delivery_status") != expected_delivery_status:
        errors.append("phase4 delivery_status does not match publish profile gate")
    if profile in {"strict_av", "strict_c"}:
        if not any(status == "pass" for status in round_media_statuses):
            errors.append(f"{profile} requires at least one checked media pass")
        if any(
            status not in {"pass", "not_required"}
            or (status == "not_required" and not skipped)
            for status, skipped in zip(round_media_statuses, round_skipped_flags)
        ):
            errors.append(f"{profile} cannot contain unchecked or failed media rounds")
        if any(
            status != "pass"
            and not (status == "not_required" and skipped)
            for status, skipped in zip(round_delivery_statuses, round_skipped_flags)
        ):
            errors.append(f"{profile} requires every delivered round to pass")

    if profile == "strict_av":
        if payload.get("media_sync_status") != "pass":
            errors.append("strict_av requires media_sync_status=pass")
        if payload.get("delivery_status") != "pass":
            errors.append("strict_av requires delivery_status=pass")
        if content_checks.get("package_status") != "ready" or blocked_rounds:
            errors.append("strict_av requires a ready render package with no blocked rounds")
    elif profile == "strict_c":
        if payload.get("media_sync_status") != "pass":
            errors.append("strict_c requires media_sync_status=pass")
        if payload.get("delivery_status") != "pass" or payload.get("content_gate_status") != "pass":
            errors.append("strict_c requires content and delivery status pass")
        if content_checks.get("package_status") != "ready" or content_checks.get("fact_check_scope") != "strong":
            errors.append("strict_c requires ready package and strong fact scope")
        if isinstance(render_package, dict):
            policy = render_package.get("content_policy") or {}
            if policy.get("phase3c_mode") != "required":
                errors.append("strict_c requires phase3c mode required")
        if "llmb_passthrough" in seen_sources:
            errors.append("strict_c does not allow llmb_passthrough text")
    elif profile == "broadcast":
        errors.append("broadcast profile requires the W7 global sync contract")
    return errors


def validate_phase4_execution_v2(
    manifest: Any,
    rounds_final: Any = None,
    render_package: Any = None,
    *,
    publish_profile: str | None = None,
) -> list[str]:
    """Public list-returning validator for execution v2 and publish gates."""
    return _validate_phase4_execution_v2(
        manifest,
        rounds_final=rounds_final,
        render_package=render_package,
        publish_profile=publish_profile,
    )


def validate_final_manifest(data: Any, commentary: Any = None) -> list[str]:
    errors: list[str] = []
    bundle = data if isinstance(data, dict) else {}
    rounds_final = bundle.get("rounds_final") or bundle.get("rounds") or bundle
    rounds = _rounds(rounds_final)
    if not rounds:
        errors.append("phase4 rounds_final must contain rounds")
    if commentary is not None:
        voice_manifest = bundle if isinstance(bundle.get("rounds_final"), dict) else {"rounds_final": rounds_final}
        errors.extend(voice_task_contract.validate_final_voice_task(voice_manifest, commentary=commentary))
    manifest = bundle.get("assemble_manifest") or bundle.get("manifest") or {}
    if not isinstance(manifest, dict):
        errors.append("phase4 assemble_manifest must be an object")
        return errors
    if manifest.get("phase4_execution_contract_version") == 2:
        errors.extend(
            validate_phase4_execution_v2(
                manifest,
                rounds_final=rounds_final,
                render_package=commentary if isinstance(commentary, dict) and commentary.get("contract") == "commentary_render_package_v2" else None,
            )
        )
        return errors
    manifest_rounds = _as_list(manifest.get("rounds"))
    if not manifest_rounds:
        errors.append("phase4 assemble_manifest must contain rounds")
    final_nos = [item.get("round_no") for item in rounds if isinstance(item, dict)]
    manifest_nos = [item.get("round_no") for item in manifest_rounds if isinstance(item, dict)]
    if final_nos and manifest_nos != final_nos:
        errors.append("phase4 assemble_manifest round numbers must match rounds_final")
    for index, item in enumerate(rounds):
        if not isinstance(item, dict):
            errors.append(f"phase4.rounds[{index}] must be an object")
            continue
        audio = item.get("_phase4_audio") or item.get("phase4_audio") or {}
        if not isinstance(audio, dict) or not isinstance(audio.get("audio_path"), str):
            errors.append(f"phase4.rounds[{index}] must contain a string audio_path")
    for index, item in enumerate(manifest_rounds):
        label = f"phase4.assemble_manifest.rounds[{index}]"
        _require_keys(item, ("round_no", "audio_path", "aligned", "segments"), label, errors)
        if isinstance(item, dict):
            if not isinstance(item.get("audio_path"), str):
                errors.append(f"{label}.audio_path must be a string")
            if item.get("aligned") is not True:
                errors.append(f"{label}.aligned must be true")
            if not isinstance(item.get("segments"), list):
                errors.append(f"{label}.segments must be a list")
    return errors


def validate_phase4_publishable(rounds_path: Path, manifest_path: Path, commentary_path: Path | None = None) -> None:
    manifest = _read_json(manifest_path, "phase4")
    if isinstance(manifest, dict) and manifest.get("phase4_execution_contract_version") == 3:
        # direct_round_v1：v3 交付门禁只看 manifest，不读 commentary（§8.4）。
        errors: list[str] = []
        if manifest.get("media_sync_status") == "fail":
            errors.append("media_sync_status=fail")
        if manifest.get("event_alignment_status") == "fail":
            errors.append("event_alignment_status=fail")
        if manifest.get("audio_completeness_status") != "pass":
            errors.append("audio_completeness_status=%r" % manifest.get("audio_completeness_status"))
        if manifest.get("delivery_status") != "pass":
            errors.append("delivery_status=%r" % manifest.get("delivery_status"))
        round_counts = manifest.get("round_counts")
        if not isinstance(round_counts, dict):
            errors.append("round_counts must be an object")
        else:
            for key in ("complete_round_count", "incomplete_round_count", "blocked_round_count", "silent_round_count"):
                value = round_counts.get(key)
                if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                    errors.append("round_counts.%s must be a non-negative integer" % key)
        rounds_iter = manifest.get("rounds") if isinstance(manifest.get("rounds"), list) else []
        for round_record in rounds_iter:
            if isinstance(round_record, dict) and round_record.get("delivery_status") == "fail":
                errors.append("round %s delivery_status=fail" % round_record.get("round_no"))
        _raise_contract_errors("phase4", errors)
        return
    commentary = None
    if commentary_path is not None:
        commentary = _read_json(commentary_path, "phase4")
    rounds_final = _read_json(rounds_path, "phase4")
    if isinstance(manifest, dict) and manifest.get("phase4_execution_contract_version") == 2:
        render_package = commentary if isinstance(commentary, dict) and commentary.get("contract") == "commentary_render_package_v2" else None
        _raise_contract_errors(
            "phase4",
            validate_phase4_execution_v2(
                manifest,
                rounds_final=rounds_final,
                render_package=render_package,
            ),
        )
        return
    payload = {
        "rounds_final": rounds_final,
        "assemble_manifest": manifest,
    }
    _raise_contract_errors("phase4", validate_final_manifest(payload, commentary=commentary))


def validate_llmb_draft_package(path: Path) -> None:
    """B1 出口封存门禁——direct_round_v1 只认 llmb_draft_package_v5（windowed v1/v2 已移除）。"""
    validate_llmb_draft_package_v5(path)


def validate_schedule_package(path: Path, *, stage: str = "phase3c") -> None:
    """[退役守卫] commentary_schedule_package_v1 已退役。

    内容选项合同（commentary_content_options_v1）替代估时排程包：C 交
    选项+权限，P4A 唯一最终排程。旧合同任何出现=显式失败（禁止混跑）。
    """
    raise PublishContractError(
        stage,
        "commentary_schedule_package_v1 retired by M4-1: content options contract "
        "(commentary_content_options_v1) replaces the estimate-schedule package; "
        "mixed running is forbidden. P4A consumption lands in M4-3.",
    )


def validate_content_options_package(path: Path, *, stage: str = "phase3c") -> None:
    """检查 C 交付包与旧终稿的可消费结构。"""
    payload = _read_manifest(path, stage)
    if payload.get("contract") == "commentary_content_options_v1":
        try:
            validate_options_identity(payload)
        except ValueError as exc:
            raise PublishContractError(stage, str(exc)) from exc
        return
    errors: list[str] = []
    contract = payload.get("contract")
    if contract not in {"commentary_content_options_v1", "commentary_final_script_v1"}:
        errors.append(f"unsupported content contract: {contract!r}")
    if type(payload.get("schema_version")) is not int or payload["schema_version"] != 1:
        errors.append(f"schema_version must be 1, got {payload.get('schema_version')!r}")
    if not str(payload.get("approval_policy_id") or ""):
        errors.append("approval_policy_id is required (estimate policy identity)")
    timebase = payload.get("timebase")
    if not isinstance(timebase, dict) or timebase.get("axis") != "video" or timebase.get("unit") != "seconds":
        errors.append(f"timebase must be axis=video/unit=seconds, got {timebase!r}")
    fps = timebase.get("render_timebase_fps", 30) if isinstance(timebase, dict) else None
    if not _phase4_v2_number(fps) or fps <= 0:
        errors.append("render_timebase_fps must be finite and positive")
    rounds_value = payload.get("rounds")
    if not isinstance(rounds_value, list):
        errors.append("rounds must be a list")
        rounds_value = []

    round_ids: set[str] = set()
    round_numbers: set[int] = set()
    for round_index, round_data in enumerate(rounds_value):
        label = f"rounds[{round_index}]"
        if not isinstance(round_data, dict):
            errors.append(f"{label} must be an object")
            continue
        round_id, round_no = round_data.get("round_id"), round_data.get("round_no")
        round_label = f"{label}({round_id})"
        if not isinstance(round_id, str) or not round_id.strip() or round_id in round_ids:
            errors.append(f"{round_label}: round_id must be non-empty and unique")
        else:
            round_ids.add(round_id)
        if type(round_no) is not int or round_no < 1 or round_no in round_numbers:
            errors.append(f"{round_label}: round_no must be positive and unique")
        else:
            round_numbers.add(round_no)
        # B 侧未就绪回合不携带最终稿，不判内容失败；回合身份仍不可损坏。
        if str(round_data.get("status") or "ready") != "ready":
            continue

        script_status = str(round_data.get("script_status") or "")
        if script_status not in {"ready", "silent", "failed", "unresolved"}:
            errors.append(f"{round_label}: script_status must be ready|silent|failed|unresolved, got {script_status!r}")
            continue
        segments = round_data.get("segments") or []
        if script_status == "ready":
            if not isinstance(segments, list) or not segments:
                errors.append(f"{round_label}: script_status=ready requires non-empty segments")
                continue
            segment_ids = [str(s.get("segment_id")) for s in segments if isinstance(s, dict)]
            if len(segment_ids) != len(set(segment_ids)):
                errors.append(f"{round_label}: duplicate segment_id")
            for seg_index, segment in enumerate(segments):
                if not isinstance(segment, dict):
                    errors.append(f"{round_label}: segments entries must be objects")
                    continue
                seg_label = f"{round_label}.segments[{seg_index}]"
                text = str(segment.get("text") or "")
                if stage != "phase4a" and not text.strip():
                    errors.append(f"{seg_label}: text must be non-empty")
                if stage != "phase4a" and (not isinstance(segment.get("sequence"), int) or isinstance(segment.get("sequence"), bool)):
                    errors.append(f"{seg_label}: sequence must be int")
                if not isinstance(segment.get("segment_id"), str) or not segment["segment_id"].strip():
                    errors.append(f"{seg_label}: segment_id required")
        elif segments:
            # 非 ready 回合不得携带最终段落（silent/failed/unresolved 无完整稿）。
            errors.append(f"{round_label}: script_status={script_status} must not carry segments")
    _raise_contract_errors(stage, errors)


def validate_render_package(path: Path, draft_package_path: Path | None = None) -> None:
    """出口封存 + P4 入场门禁，按 render package 版本分流。"""
    payload = _read_manifest(path, "phase3c")
    if payload.get("contract") == "commentary_render_package_v5":
        _validate_render_package_v5(payload)
        return
    if payload.get("contract") == "commentary_render_package_v4":
        _validate_render_package_v4(payload)
        return
    if payload.get("contract") == "commentary_render_package_v3":
        _validate_render_package_v3(payload, draft_package_path)
        return
    if payload.get("contract") == "commentary_render_package_v2":
        _validate_render_package_v2(payload, draft_package_path)
        return
    errors: list[str] = []
    if payload.get("contract") != "commentary_render_package_v1":
        errors.append(f"contract must be commentary_render_package_v1, got {payload.get('contract')!r}")
    if payload.get("producer") != "phase3c":
        errors.append(f"producer must be phase3c, got {payload.get('producer')!r}")
    if payload.get("status") != "render_ready":
        errors.append(f"status must be render_ready, got {payload.get('status')!r}")
    if payload.get("llmc_mode") not in {"off", "shadow", "optional", "required"}:
        errors.append(f"llmc_mode is invalid: {payload.get('llmc_mode')!r}")
    source = payload.get("source")
    if not isinstance(source, dict):
        errors.append("source must be an object")
    else:
        for key in ("neutral_run_id", "timeline_id"):
            if not isinstance(source.get(key), str) or not source.get(key):
                errors.append(f"source.{key} is required")
    rounds = payload.get("rounds")
    if not isinstance(rounds, list):
        errors.append("rounds must be a list")
    else:
        for round_index, round_data in enumerate(rounds):
            label = f"rounds[{round_index}]"
            if not isinstance(round_data, dict):
                errors.append(f"{label} must be an object")
                continue
            if not isinstance(round_data.get("round_id"), str) or not round_data.get("round_id"):
                errors.append(f"{label}.round_id is required")
            integration_status = round_data.get("integration_status")
            if integration_status not in {"llmc_accepted", "llmb_passthrough", "blocked", "skipped"}:
                errors.append(f"{label}.integration_status is invalid: {integration_status!r}")
            selected_source = round_data.get("selected_source")
            if selected_source not in {"llmc", "llmb_passthrough"}:
                errors.append(f"{label}.selected_source is invalid: {selected_source!r}")
            if integration_status == "llmc_accepted" and selected_source != "llmc":
                errors.append(f"{label} llmc_accepted must select llmc source")
            if integration_status in {"llmb_passthrough", "skipped"} and selected_source != "llmb_passthrough":
                errors.append(f"{label} {integration_status} must select llmb_passthrough source")
            render_units = round_data.get("render_units")
            if not isinstance(render_units, list):
                errors.append(f"{label}.render_units must be a list")
                continue
            if integration_status in {"blocked", "skipped"} and render_units:
                errors.append(f"{label}.render_units must be empty for {integration_status}")
            unit_ids: set[str] = set()
            for unit_index, unit in enumerate(render_units):
                unit_label = f"{label}.render_units[{unit_index}]"
                if not isinstance(unit, dict):
                    errors.append(f"{unit_label} must be an object")
                    continue
                unit_id = unit.get("unit_id")
                if not isinstance(unit_id, str) or not unit_id:
                    errors.append(f"{unit_label}.unit_id is required")
                elif unit_id in unit_ids:
                    errors.append(f"{unit_label} duplicate unit_id: {unit_id}")
                else:
                    unit_ids.add(unit_id)
                text = unit.get("text")
                if not isinstance(text, str) or not text.strip():
                    errors.append(f"{unit_label}.text must be non-empty")
                elif re.search(r"\[(平述|激动|惊叹)\]", text):
                    errors.append(f"{unit_label}.text must not contain emotion tags")
                if not isinstance(unit.get("emotion"), str) or not unit.get("emotion"):
                    errors.append(f"{unit_label}.emotion is required")
                slot = unit.get("render_slot")
                if not isinstance(slot, dict):
                    errors.append(f"{unit_label}.render_slot must be an object")
                else:
                    start_tick, end_tick = slot.get("start_tick"), slot.get("end_tick")
                    if not isinstance(start_tick, int) or isinstance(start_tick, bool) or not isinstance(end_tick, int) or isinstance(end_tick, bool):
                        errors.append(f"{unit_label}.render_slot start_tick/end_tick must be integers")
                    elif start_tick >= end_tick:
                        errors.append(f"{unit_label}.render_slot start_tick must be < end_tick")
                required_fact_ids = unit.get("required_fact_ids")
                if not isinstance(required_fact_ids, list) or not required_fact_ids:
                    errors.append(f"{unit_label}.required_fact_ids must be a non-empty list")
                speed = unit.get("required_speed_factor")
                if not isinstance(speed, (int, float)) or isinstance(speed, bool) or not 1.0 <= float(speed) <= 1.5:
                    errors.append(f"{unit_label}.required_speed_factor must be within [1.0, 1.5]")
                if unit.get("source") not in {"llmc", "llmb"}:
                    errors.append(f"{unit_label}.source must be llmc or llmb")
    if draft_package_path is not None and draft_package_path.is_file():
        try:
            package = _read_manifest(draft_package_path, "phase3c")
        except PublishContractError:
            package = None
        if isinstance(package, dict):
            b_by_round = {r.get("round_id"): r for r in _as_list(package.get("rounds")) if isinstance(r, dict)}
            for round_data in rounds:
                if not isinstance(round_data, dict) or not isinstance(round_data.get("round_id"), str):
                    continue
                b_round = b_by_round.get(round_data["round_id"])
                if b_round is None:
                    errors.append(f"{round_data['round_id']} missing from llmb draft package")
                    continue
                b_unit_ids = [u.get("unit_id") for u in _as_list(b_round.get("units")) if isinstance(u, dict)]
                render_ids = [u.get("unit_id") for u in _as_list(round_data.get("render_units")) if isinstance(u, dict)]
                if round_data.get("integration_status") in {"llmc_accepted", "llmb_passthrough"} and render_ids != b_unit_ids:
                    errors.append(f"{round_data['round_id']} render_units unit_ids must match llmb draft package units")
                if round_data.get("integration_status") == "llmb_passthrough":
                    b_texts = {u.get("unit_id"): u.get("draft_text") for u in _as_list(b_round.get("units")) if isinstance(u, dict)}
                    for unit in _as_list(round_data.get("render_units")):
                        if isinstance(unit, dict) and b_texts.get(unit.get("unit_id")) != unit.get("text"):
                            errors.append(f"{round_data['round_id']}.{unit.get('unit_id')} passthrough text must equal llmb draft_text")
    _raise_contract_errors("phase3c", errors)


def _validate_render_package_v2(payload: dict, draft_package_path: Path | None = None) -> None:
    """Validate the strict Phase4 input contract and its immutable B binding."""
    errors: list[str] = []
    if payload.get("producer") != "phase3c":
        errors.append(f"producer must be phase3c, got {payload.get('producer')!r}")
    package_status = payload.get("package_status")
    if package_status not in {"ready", "blocked"}:
        errors.append(f"package_status is invalid: {package_status!r}")
    source = payload.get("source")
    if not isinstance(source, dict):
        errors.append("source must be an object")
        source = {}
    for key in ("neutral_run_id",):
        if not isinstance(source.get(key), str):
            errors.append(f"source.{key} must be a string")
    content_policy = payload.get("content_policy")
    if not isinstance(content_policy, dict):
        errors.append("content_policy must be an object")
    else:
        if content_policy.get("phase3c_mode") not in {"off", "shadow", "optional", "required"}:
            errors.append("content_policy.phase3c_mode is invalid")
        if content_policy.get("fact_check_scope") not in {"disabled", "strong"}:
            errors.append("content_policy.fact_check_scope is invalid")
        if content_policy.get("allow_llmb_passthrough") not in {True, False}:
            errors.append("content_policy.allow_llmb_passthrough must be boolean")
    tts_policy = payload.get("tts_policy")
    if not isinstance(tts_policy, dict):
        errors.append("tts_policy must be an object")
    else:
        if tts_policy.get("profile_status") not in {"validated", "missing", "stale", "mismatch", "not_required"}:
            errors.append("tts_policy.profile_status is invalid")
        if not isinstance(tts_policy.get("speech_profile_id"), str):
            errors.append("tts_policy.speech_profile_id must be a string")
        if tts_policy.get("require_validated_profile") not in {True, False}:
            errors.append("tts_policy.require_validated_profile must be boolean")
        max_speed = tts_policy.get("max_speed_factor")
        if not isinstance(max_speed, (int, float)) or isinstance(max_speed, bool) or not 1.0 <= float(max_speed) <= 1.5:
            errors.append("tts_policy.max_speed_factor must be within [1.0, 1.5]")
    timeline = payload.get("timeline")
    if not isinstance(timeline, dict):
        errors.append("timeline must be an object")
        timeline = {}
    for key in ("timeline_id",):
        if not isinstance(timeline.get(key), str):
            errors.append(f"timeline.{key} must be a string")
    origin = timeline.get("timeline_origin_sec")
    fps = timeline.get("render_tick_rate")
    if isinstance(origin, bool) or not isinstance(origin, (int, float)) or not math.isfinite(float(origin)):
        errors.append("timeline.timeline_origin_sec must be finite")
    if isinstance(fps, bool) or not isinstance(fps, (int, float)) or not math.isfinite(float(fps)) or float(fps) <= 0:
        errors.append("timeline.render_tick_rate must be positive")
    rounds = payload.get("rounds")
    if not isinstance(rounds, list) or not rounds:
        errors.append("rounds must be a non-empty list")
        rounds = []
    blocked_rounds = 0
    for round_index, round_data in enumerate(rounds):
        label = f"rounds[{round_index}]"
        if not isinstance(round_data, dict):
            errors.append(f"{label} must be an object")
            continue
        round_id = round_data.get("round_id")
        round_no = round_data.get("round_no")
        if not isinstance(round_id, str) or not round_id:
            errors.append(f"{label}.round_id is required")
        if not isinstance(round_no, int) or isinstance(round_no, bool) or round_no <= 0:
            errors.append(f"{label}.round_no must be a positive integer")
        elif isinstance(round_id, str) and round_id != f"r{round_no:03d}":
            errors.append(f"{label}.round_id must match round_no")
        integration_status = round_data.get("integration_status")
        if integration_status not in {"llmc_accepted", "llmb_passthrough", "blocked", "skipped"}:
            errors.append(f"{label}.integration_status is invalid")
        if integration_status == "blocked":
            blocked_rounds += 1
        units = round_data.get("render_units")
        if not isinstance(units, list):
            errors.append(f"{label}.render_units must be a list")
            continue
        if integration_status in {"blocked", "skipped"} and units:
            errors.append(f"{label}.render_units must be empty for {integration_status}")
        unit_ids: set[str] = set()
        for unit_index, unit in enumerate(units):
            unit_label = f"{label}.render_units[{unit_index}]"
            if not isinstance(unit, dict):
                errors.append(f"{unit_label} must be an object")
                continue
            unit_id = unit.get("unit_id")
            if not isinstance(unit_id, str) or not unit_id:
                errors.append(f"{unit_label}.unit_id is required")
            elif unit_id in unit_ids:
                errors.append(f"{unit_label}.unit_id is duplicated")
            else:
                unit_ids.add(unit_id)
            if unit.get("sequence") != unit_index + 1:
                errors.append(f"{unit_label}.sequence must be {unit_index + 1}")
            if not isinstance(unit.get("final_text"), str) or not unit["final_text"].strip():
                errors.append(f"{unit_label}.final_text must be non-empty")
            if not isinstance(unit.get("emotion"), str) or not unit["emotion"]:
                errors.append(f"{unit_label}.emotion is required")
            expected_source = "llmc" if integration_status == "llmc_accepted" else "llmb_passthrough"
            if unit.get("text_source") != expected_source:
                errors.append(f"{unit_label}.text_source must be {expected_source}")
            slot = unit.get("render_slot")
            if not isinstance(slot, dict):
                errors.append(f"{unit_label}.render_slot must be an object")
            else:
                if not isinstance(slot.get("slot_id"), str) or slot.get("slot_id") != unit_id:
                    errors.append(f"{unit_label}.render_slot.slot_id must match unit_id")
                if not isinstance(slot.get("timeline_id"), str) or slot.get("timeline_id") != timeline.get("timeline_id"):
                    errors.append(f"{unit_label}.render_slot.timeline_id must match timeline.timeline_id")
                seconds = (slot.get("start_sec"), slot.get("end_sec"))
                ticks = (slot.get("start_tick"), slot.get("end_tick"))
                if any(isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)) for value in seconds):
                    errors.append(f"{unit_label}.render_slot seconds must be finite numbers")
                elif seconds[0] >= seconds[1]:
                    errors.append(f"{unit_label}.render_slot must have start_sec < end_sec")
                if any(isinstance(value, bool) or not isinstance(value, int) for value in ticks):
                    errors.append(f"{unit_label}.render_slot ticks must be integers")
                elif ticks[0] >= ticks[1]:
                    errors.append(f"{unit_label}.render_slot must have start_tick < end_tick")
                if all(isinstance(value, (int, float)) and not isinstance(value, bool) for value in seconds) and all(isinstance(value, int) and not isinstance(value, bool) for value in ticks) and isinstance(fps, (int, float)):
                    if abs(float(ticks[0]) - float(seconds[0]) * float(fps)) > 2.0 or abs(float(ticks[1]) - float(seconds[1]) * float(fps)) > 2.0:
                        errors.append(f"{unit_label}.render_slot seconds and ticks do not agree")
            speed = unit.get("required_speed_factor")
            max_unit_speed = unit.get("max_speed_factor")
            if not isinstance(speed, (int, float)) or isinstance(speed, bool) or not 1.0 <= float(speed) <= 1.5:
                errors.append(f"{unit_label}.required_speed_factor must be within [1.0, 1.5]")
            if not isinstance(max_unit_speed, (int, float)) or isinstance(max_unit_speed, bool) or not 1.0 <= float(max_unit_speed) <= 1.5:
                errors.append(f"{unit_label}.max_speed_factor must be within [1.0, 1.5]")
            if isinstance(speed, (int, float)) and isinstance(max_unit_speed, (int, float)) and float(speed) > float(max_unit_speed) + 1e-9:
                errors.append(f"{unit_label}.required_speed_factor must not exceed max_speed_factor")
            if not isinstance(unit.get("required_fact_ids"), list) or any(not isinstance(item, str) for item in unit.get("required_fact_ids", [])):
                errors.append(f"{unit_label}.required_fact_ids must be a string list")
    if (package_status == "blocked") != (blocked_rounds > 0):
        errors.append("package_status must be blocked iff a round is blocked")
    if draft_package_path is not None:
        package = _read_manifest(draft_package_path, "phase3c")
        if package.get("contract") != "llmb_draft_package_v2":
            errors.append("commentary_render_package_v2 requires llmb_draft_package_v2")
        else:
            if timeline.get("timeline_id") != (package.get("source") or {}).get("timeline_id"):
                errors.append("timeline.timeline_id does not match B v2 source.timeline_id")
            b_rounds = package.get("rounds") if isinstance(package.get("rounds"), list) else []
            if [item.get("round_id") for item in rounds if isinstance(item, dict)] != [item.get("round_id") for item in b_rounds if isinstance(item, dict)]:
                errors.append("C v2 rounds must match B v2 round order")
            b_by_round = {item.get("round_id"): item for item in b_rounds if isinstance(item, dict)}
            for round_data in rounds:
                if not isinstance(round_data, dict):
                    continue
                b_round = b_by_round.get(round_data.get("round_id"))
                if not isinstance(b_round, dict):
                    continue
                b_units = [item for item in b_round.get("units", []) if isinstance(item, dict)]
                c_units = [item for item in round_data.get("render_units", []) if isinstance(item, dict)]
                if round_data.get("integration_status") in {"llmc_accepted", "llmb_passthrough"}:
                    if [item.get("unit_id") for item in c_units] != [item.get("unit_id") for item in b_units]:
                        errors.append(f"{round_data.get('round_id')} render_units must match B v2 unit order")
                    b_by_id = {item.get("unit_id"): item for item in b_units}
                    for unit in c_units:
                        b_unit = b_by_id.get(unit.get("unit_id"))
                        if not isinstance(b_unit, dict):
                            continue
                        if unit.get("render_slot") != b_unit.get("render_slot"):
                            errors.append(f"{round_data.get('round_id')}.{unit.get('unit_id')} render_slot must match B v2")
                        if unit.get("required_fact_ids") != b_unit.get("allowed_fact_ids"):
                            errors.append(f"{round_data.get('round_id')}.{unit.get('unit_id')} required_fact_ids must match B v2")
                        if round_data.get("integration_status") == "llmb_passthrough" and unit.get("final_text") != b_unit.get("draft_text"):
                            errors.append(f"{round_data.get('round_id')}.{unit.get('unit_id')} passthrough final_text must equal B draft_text")
    _raise_contract_errors("phase3c", errors)


def require_outputs(stage: str, paths: Iterable[Path]) -> None:
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        raise PublishContractError(stage, f"missing stage outputs: {missing}")


# Cloud event-stream contracts are intentionally separate from the local/vLLM publish path.
def validate_cloud_round_style_contract(request: Any, response: Any) -> None:
    errors: list[str] = []
    if not isinstance(request, dict) or request.get("contract") != "cloud_round_style_request_v1":
        errors.append("request contract must be cloud_round_style_request_v1")
    if not isinstance(response, dict) or response.get("contract") != "cloud_round_style_response_v1":
        errors.append("response contract must be cloud_round_style_response_v1")
    if errors:
        _raise_contract_errors("phase3b", errors)
    if response.get("round_id") != request.get("round_id"):
        errors.append("round_id mismatch")
    req_units = request.get("units") if isinstance(request.get("units"), list) else []
    out_units = response.get("units") if isinstance(response.get("units"), list) else []
    expected = [item.get("unit_id") for item in req_units]
    actual = [item.get("unit_id") for item in out_units]
    if actual != expected:
        errors.append("response units must match request units in order")
    for source, styled in zip(req_units, out_units):
        if not isinstance(styled.get("text"), str) or not styled["text"].strip():
            errors.append(f"empty commentary text: {source.get('unit_id')}")
        limit = int(source.get("character_limit") or 0)
        if limit and len(styled.get("text", "")) > limit:
            errors.append(f"commentary exceeds character_limit: {source.get('unit_id')}")
    _raise_contract_errors("phase3b", errors)




def validate_llmb_draft_package_v5(path: Path) -> None:
    """direct_round_v1：B 封存包（llmb_draft_package_v5）结构门禁。

    M7-C：ready 回合候选必须含 requires_candidate_ids（表达承接声明）；
    旧 v3 包（无该字段）不补空数组冒充无依赖，直接拒绝。
    """
    payload = _read_manifest(path, "phase3b")
    errors: list[str] = []
    if payload.get("contract") != "llmb_draft_package_v5":
        errors.append("contract must be llmb_draft_package_v5, got %r" % payload.get("contract"))
    if payload.get("pipeline_mode") != "direct_round_v1":
        errors.append("pipeline_mode must be direct_round_v1, got %r" % payload.get("pipeline_mode"))
    source = payload.get("source")
    if not isinstance(source, dict):
        errors.append("source must be an object")
    else:
        if source.get("fact_contract") != "p2_round_facts_v2":
            errors.append(
                "source.fact_contract must be p2_round_facts_v2, got %r" % (source.get("fact_contract"),)
            )
        if not isinstance(source.get("rule_basis"), dict) or not source.get("rule_basis"):
            errors.append("source.rule_basis is required")
    round_ids: set[str] = set()
    rounds_iter = payload.get("rounds") if isinstance(payload.get("rounds"), list) else []
    for round_data in rounds_iter:
        if not isinstance(round_data, dict):
            errors.append("rounds entries must be objects")
            continue
        round_id = round_data.get("round_id")
        if not isinstance(round_id, str) or not round_id:
            errors.append("round_id is required")
            continue
        if round_id in round_ids:
            errors.append("duplicate round_id: %s" % round_id)
        round_ids.add(round_id)
        video_range = round_data.get("video_range")
        if not isinstance(video_range, dict) or not isinstance(video_range.get("start_sec"), (int, float)) \
                or not isinstance(video_range.get("end_sec"), (int, float)):
            errors.append("round %s: video_range requires numeric start/end_sec" % round_id)
        elif float(video_range["start_sec"]) >= float(video_range["end_sec"]):
            errors.append("round %s: video_range start must be < end" % round_id)
        facts_iter = round_data.get("facts") if isinstance(round_data.get("facts"), list) else []
        for fact in facts_iter:
            if not isinstance(fact, dict) or not fact.get("fact_id") or "established_at_sec" not in fact or not fact.get("kind"):
                errors.append("round %s: facts entries need fact_id/kind/established_at_sec" % round_id)
                break
        status = round_data.get("status")
        if status not in {"ready", "silent", "blocked", "failed"}:
            errors.append("round %s: invalid status %r" % (round_id, status))
        candidates = round_data.get("candidates") if isinstance(round_data.get("candidates"), list) else []
        if status == "ready" and not candidates:
            errors.append("round %s: ready requires non-empty candidates" % round_id)
        for candidate in candidates:
            if not isinstance(candidate, dict):
                errors.append("round %s: candidates entries must be objects" % round_id)
                break
            # felt_intensity 出口键删除（占位字段退役）
            missing = {key for key in ("candidate_id", "text", "fact_ids", "emotion", "requires_candidate_ids") if key not in candidate}
            if missing:
                errors.append("round %s: candidate missing %s" % (round_id, sorted(missing)))
                break
            if not isinstance(candidate.get("text"), str) or not candidate["text"].strip():
                errors.append("round %s: candidate text must be non-empty" % round_id)
                break
            if not isinstance(candidate.get("fact_ids"), list):
                errors.append("round %s: candidate fact_ids must be a list" % round_id)
                break
            # 空列表=纯气氛候选（v12 合同允许：v13 提示明文"纯气氛句可以不标
            # refs"，模型照做是学得好的表现）。下游 C 校验/排程/降级均已兼容
            # 空引用（整段任意开口，填空窗主力）。
        omitted_iter = round_data.get("omitted_facts") if isinstance(round_data.get("omitted_facts"), list) else []
        for omitted in omitted_iter:
            if not isinstance(omitted, dict) or not omitted.get("fact_id") or not omitted.get("reason"):
                errors.append("round %s: omitted_facts entries need fact_id/reason" % round_id)
                break
    _raise_contract_errors("phase3b", errors)


def _validate_render_identity(payload: dict, errors: list[str]) -> None:
    timeline = payload.get("timeline")
    if not isinstance(timeline, dict) or timeline.get("axis") != "video" or timeline.get("unit") != "seconds":
        errors.append("render timeline must use video seconds")
    else:
        fps = timeline.get("render_timebase_fps", 30)
        origin = timeline.get("timeline_origin_sec", 0.0)
        if not _phase4_v2_number(fps) or fps <= 0 or not _phase4_v2_number(origin):
            errors.append("render timeline fps/origin must be finite with positive fps")
    records = payload.get("rounds")
    if not isinstance(records, list) or not records:
        errors.append("render rounds must be a non-empty list")
        return
    ids: set[str] = set()
    numbers: set[int] = set()
    for record in records:
        if not isinstance(record, dict):
            errors.append("render rounds must contain identifiable objects")
            continue
        rid, rno = record.get("round_id"), record.get("round_no")
        if not isinstance(rid, str) or not rid or rid in ids:
            errors.append("render round_id must be non-empty and unique")
        else:
            ids.add(rid)
        if type(rno) is not int or rno < 1 or rno in numbers:
            errors.append("render round_no must be positive and unique")
        else:
            numbers.add(rno)


def _render_round_bounds(round_data: dict, errors: list[str]) -> tuple[float | None, float | None]:
    """真实 video/playback 边界不可由参考期限替代；source_only 也必须有合法源范围。"""
    valid: dict[str, tuple[float, float]] = {}
    for key in ("video_range", "playback_range"):
        if key == "playback_range" and round_data.get(key) is None:
            continue
        value = round_data.get(key)
        if (not isinstance(value, dict) or not _phase4_v2_number(value.get("start_sec"))
                or not _phase4_v2_number(value.get("end_sec"))
                or value["start_sec"] < 0 or value["end_sec"] <= value["start_sec"]):
            errors.append(f"round {round_data.get('round_id')}: {key} must have finite 0 <= start < end")
        else:
            valid[key] = (float(value["start_sec"]), float(value["end_sec"]))
    return valid.get("playback_range", valid.get("video_range", (None, None)))


def _validate_render_audio_numbers(payload: dict, unit: dict, label: str, errors: list[str]) -> None:
    for key in ("measured_duration_sec", "natural_duration_sec", "processed_duration_sec"):
        value = unit.get(key)
        if not _phase4_v2_number(value) or value <= 0:
            errors.append(f"{label}: {key} must be finite and positive")
    speed = unit.get("speed_factor", unit.get("required_speed_factor"))
    maximum = unit.get("max_speed_factor")
    if not _phase4_v2_number(speed) or speed < 1.0:
        errors.append(f"{label}: speed_factor must be finite and >= 1.0")
    if not _phase4_v2_number(maximum) or maximum < 1.0:
        errors.append(f"{label}: max_speed_factor must be finite and >= 1.0")
    if _phase4_v2_number(speed) and _phase4_v2_number(maximum) and speed > maximum + 1e-9:
        errors.append(f"{label}: speed_factor exceeds max_speed_factor")
    required = unit.get("required_speed_factor")
    if "required_speed_factor" in unit and (not _phase4_v2_number(required)
            or not _phase4_v2_number(speed) or abs(required - speed) > 1e-9):
        errors.append(f"{label}: required_speed_factor must match actual speed_factor")
    policy = payload.get("tts_policy")
    if isinstance(policy, dict) and "max_speed_factor" in policy:
        approved = policy["max_speed_factor"]
        if not _phase4_v2_number(approved) or approved < 1.0:
            errors.append(f"{label}: invalid package max_speed_factor")
        elif _phase4_v2_number(maximum) and maximum > approved + 1e-9:
            errors.append(f"{label}: unit max_speed_factor exceeds package approval")
    established = unit.get("established_at_sec")
    if established is not None and not _phase4_v2_number(established):
        errors.append(f"{label}: established_at_sec must be finite")


_INDEPENDENT_DROP_POLICY = "p4a_independent_unit_drop_v1"
_B_CONTENT_UNPARSEABLE_POLICY = "p4a_b_content_unparseable_v1"
_DEGRADED_RENDER_STATUSES = {"partial", "source_only"}


def _validate_b_content_unparseable_degradation(
    round_data: dict, errors: list[str], *, final_script: bool, original: dict | None = None,
) -> None:
    """按生产端同一资格/审计函数核对；有原 C 时直接与冻结来源配对。"""
    from sbmachine.media.synthesize import _b_content_unparseable_round

    audit = round_data.get("degradation")
    source_failure = (audit.get("source_failure") if isinstance(audit, dict) else None)
    expected = _b_content_unparseable_round(
        original if original is not None else source_failure, final_script=final_script,
    )
    label = f"round {round_data.get('round_id')}: B content degradation"
    if expected is None:
        errors.append(f"{label}: source must retain complete pure-content failure evidence, empty units and valid bounds")
        return
    # 只比较本入口负责的字段；类型也须相同，不能用 false 冒充零删句或改写来源。
    bound_fields = set(expected) | {
        "status", "script_status", "round_status", "presentation_status",
        "playback_range", "playback_basis", "pending_segment_ids",
    }
    actual = {key: round_data[key] for key in bound_fields if key in round_data}
    if (json.dumps(actual, ensure_ascii=False, sort_keys=True)
            != json.dumps(expected, ensure_ascii=False, sort_keys=True)):
        errors.append(f"{label}: source_only state, source failure, empty-unit audit or unsolved reason mismatch")


def _validate_independent_degradation(round_data: dict, units: list, errors: list[str]) -> None:
    """按 policy 分开核验；原独立单元策略仍不能接受空来源单元。"""
    rid = round_data.get("round_id")
    state = round_data.get("round_status", round_data.get("presentation_status"))
    audit = round_data.get("degradation")
    if audit is None and state not in _DEGRADED_RENDER_STATUSES:
        return
    if isinstance(audit, dict) and audit.get("policy_id") == _B_CONTENT_UNPARSEABLE_POLICY:
        _validate_b_content_unparseable_degradation(
            round_data, errors, final_script="presentation_status" in round_data,
        )
        return
    label = f"round {rid}: degradation"
    if not isinstance(audit, dict) or audit.get("policy_id") != _INDEPENDENT_DROP_POLICY:
        errors.append(f"{label} requires policy_id={_INDEPENDENT_DROP_POLICY}")
        return
    if state == "partial" and not units:
        errors.append(f"{label}: partial requires real render_units")
    if state == "source_only" and units:
        errors.append(f"{label}: source_only must have no AI render_units")
    if audit.get("granularity") not in {"variant", "segment"}:
        errors.append(f"{label}: granularity must be variant|segment")
    if (audit.get("strategy") != "sequence_first_feasible_skip_and_continue"
            or audit.get("not_proven_optimal") is not True):
        errors.append(f"{label}: sequential non-optimal strategy audit is required")
    solver = round_data.get("solver")
    if (not isinstance(solver, dict) or not solver.get("outcome")
            or audit.get("original_outcome") != solver.get("outcome")
            or not isinstance(audit.get("original_failure_category"), str)
            or not audit["original_failure_category"]):
        errors.append(f"{label}: original solver outcome/failure category must be retained")

    ids: dict[str, list[str]] = {}
    for field in ("source_unit_ids", "kept_ids", "dropped_ids"):
        value = audit.get(field)
        if (not isinstance(value, list) or any(not isinstance(v, str) or not v for v in value)
                or len(value) != len(set(value))):
            errors.append(f"{label}: {field} must contain unique unit IDs")
            return
        ids[field] = value
    actual = [str(u.get("segment_id") or u.get("unit_id")) for u in units if isinstance(u, dict)]
    if ids["kept_ids"] != actual or len(actual) != len(units):
        errors.append(f"{label}: kept_ids must match real render_units in order")
    source, kept, dropped_ids = (set(ids[key]) for key in ("source_unit_ids", "kept_ids", "dropped_ids"))
    if not source or kept & dropped_ids or kept | dropped_ids != source:
        errors.append(f"{label}: source units must be fully accounted without overlap")
    dropped = audit.get("dropped")
    if not isinstance(dropped, list) or any(not isinstance(d, dict) for d in dropped):
        errors.append(f"{label}: dropped must be an object list")
        return
    if [d.get("unit_id") for d in dropped] != ids["dropped_ids"]:
        errors.append(f"{label}: dropped IDs do not match dropped reasons")
    for entry in dropped:
        category = entry.get("category")
        if category not in {"content", "content_input", "technical", "uncertainty", "alternative"}:
            errors.append(f"{label}: invalid dropped category")
        if not isinstance(entry.get("reason"), str) or not entry["reason"]:
            errors.append(f"{label}: dropped unit requires a reason")
        if type(entry.get("policy_drop")) is not bool or entry["policy_drop"] != (category != "alternative"):
            errors.append(f"{label}: alternative counts must not inflate independent drops")
    dropped_count = sum(d.get("policy_drop") is True for d in dropped)
    if (audit.get("dropped_unit_count") != dropped_count
            or audit.get("alternative_count") != len(dropped) - dropped_count):
        errors.append(f"{label}: dropped/alternative counts mismatch")
    technical = audit.get("technical_failures")
    if not isinstance(technical, list) or any(not isinstance(e, dict) for e in technical):
        errors.append(f"{label}: technical_failures must be an object list")
        technical = []
    for entry in technical:
        if (not isinstance(entry.get("unit_id"), str) or entry["unit_id"] not in source
                or entry.get("category") != "technical"
                or not entry.get("reason") or not entry.get("exception_type")
                or not isinstance(entry.get("exception_message"), str)):
            errors.append(f"{label}: technical failures require original exception type/message")
    if state == "source_only" and (technical or any(d.get("category") in {"technical", "uncertainty", "alternative"} for d in dropped)):
        errors.append(f"{label}: technical/unknown outcomes cannot masquerade as source_only")
    gaps = audit.get("dependency_gaps")
    if (not isinstance(gaps, list) or any(not isinstance(g, dict) or not isinstance(g.get("unit_id"), str)
                                        or g["unit_id"] not in source or g["unit_id"] in kept for g in gaps)):
        errors.append(f"{label}: only dropped units may have dependency gaps")
    mandatory_gap = ("unmet_mandatory_segment_ids" if audit.get("granularity") == "segment"
                     else "unmet_mandatory_obligation_ids")
    for prefix, gap_key in (("mandatory", mandatory_gap),
                            ("required_group", "unmet_required_group_ids")):
        total, covered, unmet = audit.get(prefix + "_total"), audit.get(prefix + "_covered"), audit.get(gap_key)
        if (type(total) is not int or type(covered) is not int or not 0 <= covered <= total
                or not isinstance(unmet, list) or any(not isinstance(v, str) for v in unmet)
                or len(unmet) != len(set(unmet)) or len(unmet) != total - covered):
            errors.append(f"{label}: original {prefix} responsibility totals/gaps mismatch")


def _validate_content_delivery_totals(payload: dict, counts: dict, errors: list[str]) -> None:
    totals = payload.get("totals")
    rounds = payload.get("rounds") or []
    new_states = counts.get("partial", 0) + counts.get("source_only", 0)
    if not isinstance(totals, dict):
        if new_states:
            errors.append("degraded render package requires content totals")
        return
    expected = {"partial": counts.get("partial", 0), "source_only": counts.get("source_only", 0),
                "dropped_units": sum((r.get("degradation") or {}).get("dropped_unit_count", 0)
                                     for r in rounds if isinstance(r, dict)
                                     and isinstance(r.get("degradation"), dict)
                                     and type(r["degradation"].get("dropped_unit_count")) is int)}
    for key, count in expected.items():
        if (new_states or key in totals) and (type(totals.get(key)) is not int or totals[key] != count):
            errors.append(f"totals.{key} does not match per-round content audit")
    if "content_status" in payload:
        blocked = sum(counts.get(key, 0) for key in ("incomplete", "failed", "core_unsatisfied", "input_asset_error"))
        expected_status = "incomplete" if blocked else ("degraded" if new_states else "complete")
        if payload["content_status"] != expected_status:
            errors.append("content_status does not match content delivery states")


_RENDER_V5_PRESENTATION_STATUSES = {"complete", "silent", "incomplete", "failed", "partial", "source_only"}


def _validate_render_package_v5(payload: dict) -> None:
    """兼容定稿渲染包：旧四态保留，新增 partial/source_only 带独立删除审计。

    所有保留单元仍须 measured、完整音频槽位、原序非重叠；
    最早成立时间与真实播放边界是硬约束，参考期限不是。原 incomplete/failed
    仍记录未完成/技术失败；可消费性与内容降级分别写 package/content_status。
    """
    errors: list[str] = []
    _validate_render_identity(payload, errors)
    if payload.get("pipeline_mode") != "direct_round_v1":
        errors.append("pipeline_mode must be direct_round_v1, got %r" % payload.get("pipeline_mode"))
    if payload.get("producer") != "phase4a":
        errors.append("producer must be phase4a, got %r" % payload.get("producer"))
    package_status = payload.get("package_status")
    if package_status not in {"ready", "incomplete"}:
        errors.append("package_status must be ready|incomplete, got %r" % (package_status,))
    source = payload.get("source")
    if not isinstance(source, dict):
        errors.append("source must be an object")
    else:
        for key in ("script_contract",):
            if not isinstance(source.get(key), str) or not source.get(key):
                errors.append("source.%s is required" % key)
        if source.get("script_contract") != "commentary_final_script_v1":
            errors.append("source.script_contract must be commentary_final_script_v1, got %r"
                          % source.get("script_contract"))
    rounds = payload.get("rounds") if isinstance(payload.get("rounds"), list) else []
    counts = {state: 0 for state in _RENDER_V5_PRESENTATION_STATUSES}
    for round_data in rounds:
        if not isinstance(round_data, dict):
            errors.append("rounds entries must be objects")
            continue
        round_id = round_data.get("round_id")
        presentation_status = round_data.get("presentation_status")
        if presentation_status not in _RENDER_V5_PRESENTATION_STATUSES:
            errors.append("round %s: presentation_status must be one of %s, got %r"
                          % (round_id, sorted(_RENDER_V5_PRESENTATION_STATUSES), presentation_status))
            continue
        counts[presentation_status] += 1
        units = round_data.get("render_units", [])
        if not isinstance(units, list):
            errors.append("round %s: render_units must be a list" % round_id)
            units = []
        _validate_independent_degradation(round_data, units, errors)
        if presentation_status == "silent":
            # 静默 = 模型明确空稿：无段落无单元。
            if units:
                errors.append("round %s: silent round must not carry render_units" % round_id)
            continue
        if presentation_status == "complete":
            if round_data.get("pending_segment_ids"):
                errors.append("round %s: complete round must not carry pending_segment_ids" % round_id)
            if not units:
                errors.append("round %s: complete round must carry render_units" % round_id)
        elif presentation_status in {"incomplete", "partial", "source_only"}:
            pending = round_data.get("pending_segment_ids")
            audit = round_data.get("degradation")
            no_source_segments = (presentation_status == "source_only"
                                  and isinstance(audit, dict)
                                  and audit.get("policy_id") == _B_CONTENT_UNPARSEABLE_POLICY)
            if (not isinstance(pending, list)
                    or (presentation_status != "partial" and not no_source_segments and not pending)):
                errors.append("round %s: pending_segment_ids does not match presentation status" % round_id)
        # failed 回合按计划书 T04 可保留已得单元（不沿用 v4「未完成回合抹成
        # 零单元」的表示；已有单元≠完整回合，P4B 分派先看 presentation_status）；
        # pending 可空（上游失败无段落）也可记账（技术失败）。
        if presentation_status in {"incomplete", "failed", "partial", "source_only"}:
            pending = round_data.get("pending_segment_ids")
            if isinstance(pending, list) and pending:
                if any(not isinstance(pid, str) for pid in pending):
                    errors.append("round %s: pending_segment_ids must be strings" % round_id)
                    pending = []
                if len(pending) != len(set(pending)):
                    errors.append("round %s: duplicate pending_segment_ids" % round_id)
                u_ids = [str(u.get("segment_id") or u.get("unit_id")) for u in units if isinstance(u, dict)]
                overlap = set(pending) & set(u_ids)
                if overlap:
                    errors.append("round %s: pending_segment_ids overlaps with render_units: %s" % (round_id, sorted(overlap)))

        if presentation_status == "failed" and not units:
            continue  # 技术失败可保留坏回合的原边界作诊断，不阻断其他真实回合。
        vr_start, vr_end = _render_round_bounds(round_data, errors)

        timed_units: list[tuple[float, float, dict]] = []
        last_seq = 0
        for unit in units:
            if not isinstance(unit, dict):
                errors.append("round %s: render_units entries must be objects" % round_id)
                continue
            seg_id = unit.get("segment_id") or unit.get("unit_id")
            seq = unit.get("sequence")
            if not isinstance(seq, int) or isinstance(seq, bool) or seq <= last_seq:
                errors.append("round %s: unit %s sequence must be strictly increasing integer" % (round_id, seg_id))
            if isinstance(seq, int):
                last_seq = seq
            for key in (
                "sequence", "final_text", "render_slot",
                "sizing_source", "measured_duration_sec", "audio_asset",
                "natural_duration_sec", "processed_duration_sec",
            ):
                if key not in unit:
                    errors.append("round %s: render unit %s missing %s" % (round_id, seg_id, key))
            sizing_source = unit.get("sizing_source")
            if sizing_source != "measured":
                errors.append("round %s: publishable render unit must be sized measured, got %r"
                              % (round_id, sizing_source))
                continue
            _validate_render_audio_numbers(payload, unit, f"round {round_id}", errors)
            measured = unit.get("measured_duration_sec")
            if isinstance(measured, bool) or not isinstance(measured, (int, float)) or float(measured) <= 0:
                errors.append("round %s: measured sizing requires positive measured_duration_sec" % round_id)
            audio_asset = unit.get("audio_asset")
            if not isinstance(audio_asset, str) or not audio_asset.strip():
                errors.append("round %s: measured unit %s requires bound audio_asset" % (round_id, seg_id))
            elif not Path(audio_asset).is_file():
                errors.append("round %s: audio_asset %s not found on disk" % (round_id, audio_asset))

            speed_val = unit.get("speed_factor", unit.get("required_speed_factor"))
            max_speed_val = unit.get("max_speed_factor")
            if (isinstance(speed_val, (int, float)) and not isinstance(speed_val, bool)
                    and isinstance(max_speed_val, (int, float)) and not isinstance(max_speed_val, bool)
                    and float(speed_val) > float(max_speed_val) + 1e-9):
                errors.append("round %s: speed_factor %.3f exceeds max_speed_factor %.3f"
                              % (round_id, float(speed_val), float(max_speed_val)))
            slot = unit.get("render_slot") if isinstance(unit.get("render_slot"), dict) else {}
            start, end = slot.get("start_sec"), slot.get("end_sec")
            if not _phase4_v2_number(start) or not _phase4_v2_number(end) or end <= start:
                errors.append("round %s: render_slot requires start_sec < end_sec" % round_id)
                continue
            timed_units.append((float(start), float(end), unit))
            established = unit.get("established_at_sec")
            if _phase4_v2_number(established) and start < established - 1e-6:
                errors.append("round %s: render_slot starts before established_at_sec" % round_id)
            if vr_start is not None and float(start) < vr_start - 1e-6:
                errors.append("round %s: render_slot start %.3fs precedes video_range start %.3fs"
                              % (round_id, float(start), vr_start))
            if vr_end is not None and float(end) > vr_end + 1e-6:
                errors.append("round %s: render_slot end %.3fs exceeds video_range end %.3fs"
                              % (round_id, float(end), vr_end))
            if isinstance(measured, (int, float)) and not isinstance(measured, bool):
                if float(end) - float(start) + 1e-6 < float(measured):
                    errors.append("round %s: render_slot %.3fs cannot hold measured audio %.3fs"
                                  % (round_id, float(end) - float(start), float(measured)))
            final_text = str(unit.get("final_text") or "")
            if not final_text.strip():
                errors.append("round %s: final_text must be non-empty" % round_id)

        prev_end = None
        for start, end, u in timed_units:
            if prev_end is not None and start < prev_end - 1e-6:
                errors.append("round %s: render_slot overlap %.3fs at %.3fs (precedence chain requires non-overlapping slots)"
                              % (round_id, prev_end - start, start))
            prev_end = end

    blocked_count = counts["incomplete"] + counts["failed"]
    if package_status == "ready" and blocked_count:
        errors.append("package_status=ready but %d incomplete/failed rounds exist" % blocked_count)
    if package_status == "incomplete" and not blocked_count:
        errors.append("package_status=incomplete but no incomplete/failed rounds exist")
    totals = payload.get("totals")
    if not isinstance(totals, dict):
        errors.append("totals object is required")
    else:
        for status in ("complete", "silent", "incomplete", "failed"):
            if status not in totals:
                errors.append("totals missing status %r" % status)
            elif int(totals.get(status, 0) or 0) != counts[status]:
                errors.append("totals.%s (%r) does not match per-round count %d"
                              % (status, totals.get(status), counts[status]))
        if int(totals.get("rounds", 0) or 0) != len(rounds):
            errors.append("totals.rounds (%r) does not match rounds length %d"
                          % (totals.get("rounds"), len(rounds)))
        blocked_expected = counts["incomplete"] + counts["failed"]
        if "blocked" in totals and int(totals.get("blocked", 0) or 0) != blocked_expected:
            errors.append("totals.blocked (%r) does not match incomplete+failed count %d"
                          % (totals.get("blocked"), blocked_expected))
    _validate_content_delivery_totals(payload, counts, errors)
    _raise_contract_errors("phase4a", errors)


_RENDER_V4_ROUND_STATUSES = {
    "core_satisfied", "core_unsatisfied", "input_asset_error", "legal_silent", "partial", "source_only",
}
_RENDER_V4_BLOCKED_STATUSES = {"core_unsatisfied", "input_asset_error"}


def _validate_render_package_v4(payload: dict) -> None:
    """正式选项渲染包：完整成功、原阻断/静默及独立删除结果分别核验。

    partial 必须有真实有声单元，source_only 必须无 AI 单元并有合法源范围；
    新状态要求独立审计，原求解账本不改写，旧包无需补新增审计字段。
    """
    errors: list[str] = []
    _validate_render_identity(payload, errors)
    if payload.get("pipeline_mode") != "direct_round_v1":
        errors.append("pipeline_mode must be direct_round_v1, got %r" % payload.get("pipeline_mode"))
    if payload.get("producer") != "phase4a":
        errors.append("producer must be phase4a, got %r" % payload.get("producer"))
    package_status = payload.get("package_status")
    if package_status not in {"ready", "incomplete"}:
        errors.append("package_status must be ready|incomplete, got %r" % (package_status,))
    source = payload.get("source")
    if not isinstance(source, dict):
        errors.append("source must be an object")
    else:
        for key in ("options_contract", "approval_policy_id"):
            if not isinstance(source.get(key), str) or not source.get(key):
                errors.append("source.%s is required" % key)
        if source.get("options_contract") != "commentary_content_options_v1":
            errors.append("source.options_contract must be commentary_content_options_v1")
    rounds = payload.get("rounds") if isinstance(payload.get("rounds"), list) else []
    counts = {state: 0 for state in _RENDER_V4_ROUND_STATUSES}
    for round_data in rounds:
        if not isinstance(round_data, dict):
            errors.append("rounds entries must be objects")
            continue
        round_id = round_data.get("round_id")
        round_status = round_data.get("round_status")
        if round_status not in _RENDER_V4_ROUND_STATUSES:
            errors.append("round %s: round_status must be one of %s, got %r"
                          % (round_id, sorted(_RENDER_V4_ROUND_STATUSES), round_status))
            continue
        counts[round_status] += 1
        units = round_data.get("render_units", [])
        if not isinstance(units, list):
            errors.append("round %s: render_units must be a list" % round_id)
            units = []
        _validate_independent_degradation(round_data, units, errors)
        if round_status in _RENDER_V4_BLOCKED_STATUSES:
            if units:
                # 阻断回合出单元 = 伪成片（出口判据头号红线）
                errors.append("round %s: blocked round (%s) must not carry render_units"
                              % (round_id, round_status))
            solver = round_data.get("solver")
            if not isinstance(solver, dict) or not solver.get("outcome"):
                errors.append("round %s: blocked round requires solver audit (outcome)" % round_id)
            continue
        if round_status == "legal_silent":
            if units:
                errors.append("round %s: legal_silent round must not carry render_units" % round_id)
            continue
        if round_status == "core_satisfied" and not units:
            errors.append("round %s: core_satisfied round must carry render_units" % round_id)
        vr_start, vr_end = _render_round_bounds(round_data, errors)
        timed_units: list[tuple[float, float, dict]] = []
        previous_sequence = 0
        for unit in units:
            if not isinstance(unit, dict):
                errors.append("round %s: render_units entries must be objects" % round_id)
                continue
            if round_status == "partial":
                sequence = unit.get("sequence")
                if type(sequence) is not int or sequence <= previous_sequence:
                    errors.append("round %s: partial unit sequence must strictly increase" % round_id)
                else:
                    previous_sequence = sequence
            for key in (
                "unit_id", "sequence", "source_candidate_ids", "final_text", "fact_ids",
                "established_at_sec", "latest_start_sec", "valid_until_sec", "render_slot",
                "emotion", "text_source", "required_speed_factor", "max_speed_factor",
                "sizing_source", "measured_duration_sec", "audio_asset", "cache_fingerprint",
                "natural_duration_sec", "processed_duration_sec",
                "nominal_duration_sec", "emotion_band",
            ):
                if key not in unit:
                    errors.append("round %s: render unit missing %s" % (round_id, key))
            sizing_source = unit.get("sizing_source")
            if sizing_source != "measured":
                errors.append(
                    "round %s: publishable render unit must be sized measured, got %r"
                    % (round_id, sizing_source)
                )
                continue
            _validate_render_audio_numbers(payload, unit, f"round {round_id}", errors)
            measured = unit.get("measured_duration_sec")
            if isinstance(measured, bool) or not isinstance(measured, (int, float)) or float(measured) <= 0:
                errors.append("round %s: measured sizing requires positive measured_duration_sec" % round_id)
            if not isinstance(unit.get("cache_fingerprint"), str) or not unit.get("cache_fingerprint"):
                errors.append("round %s: measured unit %s requires cache_fingerprint"
                              % (round_id, unit.get("unit_id")))
            audio_asset = unit.get("audio_asset")
            if not isinstance(audio_asset, str) or not audio_asset.strip():
                errors.append("round %s: measured unit %s requires bound audio_asset"
                              % (round_id, unit.get("unit_id")))
            elif not Path(audio_asset).is_file():
                errors.append("round %s: audio_asset %s not found on disk" % (round_id, audio_asset))
            nominal_value = unit.get("nominal_duration_sec")
            if isinstance(nominal_value, bool) or not isinstance(nominal_value, (int, float)) or float(nominal_value) <= 0:
                errors.append("round %s: nominal_duration_sec must be positive" % round_id)
            band_value = unit.get("emotion_band")
            if isinstance(band_value, bool) or not isinstance(band_value, (int, float)) or float(band_value) <= 1.0:
                errors.append("round %s: emotion_band must be > 1.0" % round_id)
            speed_value = unit.get("required_speed_factor")
            max_speed_value = unit.get("max_speed_factor")
            if (isinstance(speed_value, (int, float)) and not isinstance(speed_value, bool)
                    and isinstance(max_speed_value, (int, float)) and not isinstance(max_speed_value, bool)
                    and float(speed_value) > float(max_speed_value) + 1e-9):
                # 只在批准速度范围内变速（出口核验）
                errors.append(
                    "round %s: required_speed_factor %.3f exceeds max_speed_factor %.3f"
                    % (round_id, float(speed_value), float(max_speed_value))
                )
            slot = unit.get("render_slot") if isinstance(unit.get("render_slot"), dict) else {}
            start, end = slot.get("start_sec"), slot.get("end_sec")
            if not _phase4_v2_number(start) or not _phase4_v2_number(end) or end <= start:
                errors.append("round %s: render_slot requires start_sec < end_sec" % round_id)
                continue
            timed_units.append((float(start), float(end), unit))
            # 物理边界核验（核程序自己的产物，不核事实真假）：
            # 槽位不得早于事实成立时刻或越过回合边界；有效期只供参考。
            established = unit.get("established_at_sec")
            if (isinstance(established, (int, float)) and not isinstance(established, bool)
                    and float(start) < float(established) - 1e-6):
                errors.append(
                    "round %s: render_slot start %.3fs precedes established_at_sec %.3fs"
                    % (round_id, float(start), float(established)))
            if vr_start is not None and float(start) < vr_start - 1e-6:
                errors.append(
                    "round %s: render_slot start %.3fs precedes video_range start %.3fs"
                    % (round_id, float(start), vr_start))
            if vr_end is not None and float(end) > vr_end + 1e-6:
                errors.append(
                    "round %s: render_slot end %.3fs exceeds video_range end %.3fs"
                    % (round_id, float(end), vr_end))
            if isinstance(measured, (int, float)) and not isinstance(measured, bool):
                if float(end) - float(start) + 1e-6 < float(measured):
                    errors.append(
                        "round %s: render_slot %.3fs cannot hold measured audio %.3fs"
                        % (round_id, float(end) - float(start), float(measured))
                    )
            start_tick, end_tick = slot.get("start_tick"), slot.get("end_tick")
            if (isinstance(start_tick, bool) or isinstance(end_tick, bool)
                    or not isinstance(start_tick, int) or not isinstance(end_tick, int)
                    or start_tick >= end_tick):
                errors.append("round %s: render_slot start_tick/end_tick must be int with start < end" % round_id)
            if not isinstance(unit.get("final_text"), str) or not unit["final_text"].strip():
                errors.append("round %s: final_text must be non-empty" % round_id)
            if not isinstance(unit.get("fact_ids"), list):
                errors.append("round %s: fact_ids must be a list" % round_id)
        # 非重叠核验（联合选择单机放置语义；有界重叠封顶）
        prev_item: tuple[float, float, dict] | None = None
        for start, end, unit_item in sorted(timed_units, key=lambda item: (item[0], item[1])):
            if prev_item is not None and start < prev_item[1] - 1e-6:
                p_unit = prev_item[2]
                p_nominal = float(p_unit.get("nominal_duration_sec") or 0.0)
                p_band = float(p_unit.get("emotion_band") or 0.0)
                overlap = prev_item[1] - start
                cap = 0.0 if round_status == "partial" else p_nominal * (p_band - 1.0)
                if overlap > cap + 1e-6:
                    errors.append(
                        "round %s: render_slot overlap %.3fs at %.3f exceeds band cap %.3fs"
                        % (round_id, overlap, start, cap)
                    )
            prev_item = (start, end, unit_item)
        if round_status == "core_satisfied":
            # 一致性核验（不能只读自报状态）：核心满足须 solver 结局
            # feasible、覆盖计数一致，且每段已选正文有资产有槽位（选择账本
            # ↔ render_units 一一对应——多选未投递/单元无账本出处都算交付
            # 不完整）。核程序产物一致性，不核事实真假/漏说。
            solver = round_data.get("solver") if isinstance(round_data.get("solver"), dict) else {}
            if solver.get("outcome") != "feasible":
                errors.append(
                    "round %s: core_satisfied requires solver outcome=feasible, got %r"
                    % (round_id, solver.get("outcome")))
            covered = solver.get("mandatory_covered")
            total = solver.get("mandatory_total")
            if (isinstance(covered, (int, float)) and not isinstance(covered, bool)
                    and isinstance(total, (int, float)) and not isinstance(total, bool)
                    and int(covered) != int(total)):
                errors.append(
                    "round %s: core_satisfied but solver coverage %s/%s mismatch"
                    % (round_id, covered, total))
            ledger = solver.get("selection_ledger")
            if isinstance(ledger, list):
                selected_ids = sorted(str(e.get("variant_id")) for e in ledger
                                      if isinstance(e, dict) and e.get("status") == "selected")
                unit_ids = sorted(str(u.get("unit_id")) for u in units if isinstance(u, dict))
                if selected_ids != unit_ids:
                    errors.append(
                        "round %s: delivery integrity: solver selected %s vs render units %s"
                        % (round_id, selected_ids[:8], unit_ids[:8]))
    blocked = sum(counts[s] for s in _RENDER_V4_BLOCKED_STATUSES)
    if package_status == "ready" and blocked:
        errors.append("package_status=ready but %d blocked rounds exist (must be incomplete)" % blocked)
    if package_status == "incomplete" and not blocked:
        errors.append("package_status=incomplete but no blocked rounds exist (must be ready)")
    totals = payload.get("totals")
    if isinstance(totals, dict):
        for status, count in counts.items():
            if status in totals and int(totals.get(status, 0) or 0) != count:
                errors.append("totals.%s (%r) does not match per-round count %d"
                              % (status, totals.get(status), count))
        if int(totals.get("rounds", 0) or 0) != len(rounds):
            errors.append("totals.rounds does not match rounds length")
        if int(totals.get("blocked", 0) or 0) != blocked:
            errors.append("totals.blocked does not match blocked round count")
    _validate_content_delivery_totals(payload, counts, errors)
    _raise_contract_errors("phase4a", errors)


def _validate_render_package_v3(payload: dict, draft_package_path: Path | None) -> None:
    """direct_round_v1：C v3 渲染包门禁 + 与 B v3 的来源核对。"""
    errors: list[str] = []
    if payload.get("pipeline_mode") != "direct_round_v1":
        errors.append("pipeline_mode must be direct_round_v1, got %r" % payload.get("pipeline_mode"))
    source = payload.get("source")
    if not isinstance(source, dict):
        errors.append("source must be an object")
    else:
        if source.get("fact_contract") != "p2_round_facts_v2":
            errors.append(
                "source.fact_contract must be p2_round_facts_v2, got %r" % (source.get("fact_contract"),)
            )
        if not isinstance(source.get("rule_basis"), dict) or not source.get("rule_basis"):
            errors.append("source.rule_basis is required")
    b_rounds: dict[str, dict] = {}
    if draft_package_path is not None:
        validate_llmb_draft_package_v5(draft_package_path)
        draft = _read_manifest(draft_package_path, "phase3c")
        b_rounds = {rd.get("round_id"): rd for rd in draft.get("rounds", []) if isinstance(rd, dict) and rd.get("round_id")}
    rounds_iter = payload.get("rounds") if isinstance(payload.get("rounds"), list) else []
    for round_data in rounds_iter:
        if not isinstance(round_data, dict):
            errors.append("rounds entries must be objects")
            continue
        round_id = round_data.get("round_id")
        units = round_data.get("render_units") if isinstance(round_data.get("render_units"), list) else []
        b_status = None
        b_candidate_ids: set[str] = set()
        b_fact_ids: set[str] = set()
        if round_id in b_rounds:
            b_status = b_rounds[round_id].get("status")
            b_round = b_rounds[round_id]
            b_candidate_ids = {str(c.get("candidate_id")) for c in b_round.get("candidates", []) if isinstance(c, dict)}
            b_fact_ids = {str(f.get("fact_id")) for f in b_round.get("facts", []) if isinstance(f, dict) and f.get("fact_id")}
        if b_status in {"silent", "blocked", "failed"} and units:
            errors.append("round %s: B status=%s must not carry render_units" % (round_id, b_status))
            if round_data.get("status") != b_status:
                errors.append("round %s: status must match B status %s" % (round_id, b_status))
        # B ready 但渲染单元为空不拒发布——部分发布模式，ready 回合先出片，
        # blocked/空回合静默无解说。该回合状态由 C 侧如实标记（blocked），
        # 此处不要求非空。
        timed_units: list[tuple[float, float, dict]] = []
        for unit in units:
            if not isinstance(unit, dict):
                errors.append("round %s: render_units entries must be objects" % round_id)
                continue
            for key in (
                "unit_id", "sequence", "source_candidate_ids", "final_text", "fact_ids",
                "established_at_sec", "latest_start_sec", "valid_until_sec", "render_slot",
                "emotion", "text_source", "required_speed_factor", "max_speed_factor",
                "sizing_source", "measured_duration_sec", "audio_asset", "cache_fingerprint",
                "nominal_duration_sec", "emotion_band",
            ):
                if key not in unit:
                    errors.append("round %s: render unit missing %s" % (round_id, key))
            # M7 整改 R4：render v3 回到冻结的播放合同形状——source_edit_id/
            # requires_edit_ids 不再是 P4 必需输入（edit→unit 对应、承接声明与
            # 最终顺序核对保留在 C 回合级 expression_dependency_check 验收记录，
            # 由 C 在签发前闭合，P4 只执行定稿文本、绑定资产和槽位）。
            # 正式可播放包不接受估时槽位。estimate 只是内部拟排参考；
            # 每个有声单元必须由实测时长支撑并绑定 C 定稿资产（路径+缓存身份）。
            sizing_source = unit.get("sizing_source")
            if sizing_source != "measured":
                errors.append(
                    "round %s: publishable render unit must be sized measured "
                    "(estimate is internal-only), got %r" % (round_id, sizing_source)
                )
            else:
                if not isinstance(unit.get("measured_duration_sec"), (int, float)) or isinstance(unit.get("measured_duration_sec"), bool):
                    errors.append(
                        "round %s: measured sizing requires numeric measured_duration_sec" % round_id
                    )
                if not isinstance(unit.get("cache_fingerprint"), str) or not unit.get("cache_fingerprint"):
                    errors.append(
                        "round %s: measured unit %s requires cache_fingerprint" % (round_id, unit.get("unit_id"))
                    )
                audio_asset = unit.get("audio_asset")
                if not isinstance(audio_asset, str) or not audio_asset.strip():
                    errors.append(
                        "round %s: measured unit %s requires bound audio_asset "
                        "(measured_duration_sec alone is not a playable plan)" % (round_id, unit.get("unit_id"))
                    )
                elif not Path(audio_asset).is_file():
                    errors.append(
                        "round %s: audio_asset %s not found on disk" % (round_id, audio_asset)
                    )
            # 名义与情绪带必带——带接受与有界重叠核验的依据。
            nominal_value = unit.get("nominal_duration_sec")
            if isinstance(nominal_value, bool) or not isinstance(nominal_value, (int, float)) or float(nominal_value) <= 0:
                errors.append("round %s: nominal_duration_sec must be positive (band scheduling)" % round_id)
            band_value = unit.get("emotion_band")
            if isinstance(band_value, bool) or not isinstance(band_value, (int, float)) or float(band_value) <= 1.0:
                errors.append("round %s: emotion_band must be > 1.0 (band scheduling)" % round_id)
            slot = unit.get("render_slot") if isinstance(unit.get("render_slot"), dict) else {}
            start = slot.get("start_sec")
            end = slot.get("end_sec")
            if isinstance(start, bool) or isinstance(end, bool) or not isinstance(start, (int, float)) or not isinstance(end, (int, float)) or float(end) <= float(start):
                errors.append("round %s: render_slot requires start_sec < end_sec" % round_id)
                continue
            timed_units.append((float(start), float(end), unit))
            # 实测占位正确：最终槽位必须容纳得下实测音频（不允许「测了但不按实测排」）
            measured_sec_value = unit.get("measured_duration_sec")
            if sizing_source == "measured" and isinstance(measured_sec_value, (int, float)) and not isinstance(measured_sec_value, bool):
                if float(end) - float(start) + 1e-6 < float(measured_sec_value):
                    errors.append(
                        "round %s: render_slot %.3fs cannot hold measured audio %.3fs"
                        % (round_id, float(end) - float(start), float(measured_sec_value))
                    )
            start_tick, end_tick = slot.get("start_tick"), slot.get("end_tick")
            if isinstance(start_tick, bool) or isinstance(end_tick, bool) or not isinstance(start_tick, int) or not isinstance(end_tick, int) or start_tick >= end_tick:
                errors.append("round %s: render_slot start_tick/end_tick must be int with start < end" % round_id)
            if not isinstance(unit.get("final_text"), str) or not unit["final_text"].strip():
                errors.append("round %s: final_text must be non-empty" % round_id)
            # 空列表=纯气氛单元（v12 合同允许，与 B 出口同口径）。
            if not isinstance(unit.get("fact_ids"), list):
                errors.append("round %s: fact_ids must be a list" % round_id)
            elif b_fact_ids and any(str(fid) not in b_fact_ids for fid in unit["fact_ids"]):
                errors.append("round %s: fact_ids must be present in B facts" % round_id)
            sources_iter = unit.get("source_candidate_ids") if isinstance(unit.get("source_candidate_ids"), list) else []
            for sid in sources_iter:
                if b_candidate_ids and str(sid) not in b_candidate_ids:
                    errors.append("round %s: source_candidate %s not in B package candidates" % (round_id, sid))
        # 实排语义：按 start 排序后允许有界重叠（按头跑——前一条音频尾可
        # 压入后一条名义头区），重叠量 ≤ 前一条 nominal×(band−1)；零重叠
        # 仍是最常见形态，超带封顶判错。
        prev_item: tuple[float, float, dict] | None = None
        for start, end, unit_item in sorted(timed_units, key=lambda item: (item[0], item[1])):
            if prev_item is not None and start < prev_item[1] - 1e-6:
                p_unit = prev_item[2]
                p_nominal = float(p_unit.get("nominal_duration_sec") or 0.0)
                p_band = float(p_unit.get("emotion_band") or 0.0)
                overlap = prev_item[1] - start
                cap = p_nominal * (p_band - 1.0)
                if overlap > cap + 1e-6:
                    errors.append(
                        "round %s: render_slot overlap %.3fs at %s exceeds band cap %.3fs"
                        % (round_id, overlap, start, cap)
                    )
            prev_item = (start, end, unit_item)
    _raise_contract_errors("phase3c", errors)


def _render_source_round_pairs(render: dict, source: dict, errors: list[str]) -> list[tuple[dict, dict]]:
    maps: list[dict[str, dict]] = []
    for label, package in (("render", render), ("source", source)):
        records = package.get("rounds")
        indexed: dict[str, dict] = {}
        if not isinstance(records, list):
            errors.append(f"{label}.rounds must be a list")
            records = []
        for record in records:
            rid = record.get("round_id") if isinstance(record, dict) else None
            if not isinstance(rid, str) or not rid or rid in indexed:
                errors.append(f"{label} round identities must be non-empty and unique")
            else:
                indexed[rid] = record
        maps.append(indexed)
    rendered, originals = maps
    if rendered.keys() != originals.keys():
        errors.append("render round identities do not match source package")
    if render.get("timeline") != source.get("timebase"):
        errors.append("render timeline does not match source timebase")
    pairs = []
    for rid, original in originals.items():
        if rid not in rendered:
            continue
        record = rendered[rid]
        bounds_keys = ["round_no", "video_range", "playback_range", "playback_basis"]
        if (render.get("contract") == "commentary_render_package_v5" and "playback_range" not in record
                and "degradation" not in record and record.get("presentation_status") not in _DEGRADED_RENDER_STATUSES):
            # 旧 v5 未透传借尾字段，仍按自身原 video_range 消费；新增降级包须完整绑定。
            bounds_keys = ["round_no", "video_range"]
        if any(record.get(key) != original.get(key) for key in bounds_keys):
            errors.append(f"round {rid}: source round bounds or number mismatch")
        pairs.append((record, original))
    return pairs


def _validate_presentation_binding(record: dict, original: dict, errors: list[str], *, final_script: bool) -> None:
    from sbmachine.media.synthesize import (
        _group_conflict_violation, _presentation_dependency_gaps,
        _presentation_responsibilities, _presentation_view,
    )

    rid = record.get("round_id")
    state = record.get("presentation_status" if final_script else "round_status")
    blocked = state in ({"incomplete", "failed"} if final_script else _RENDER_V4_BLOCKED_STATUSES)
    units = record.get("render_units")
    if not isinstance(units, list) or any(not isinstance(u, dict) for u in units):
        errors.append(f"round {rid}: render_units must be an object list")
        return
    audit = record.get("degradation")
    if isinstance(audit, dict) and audit.get("policy_id") == _B_CONTENT_UNPARSEABLE_POLICY:
        _validate_b_content_unparseable_degradation(
            record, errors, final_script=final_script, original=original,
        )
        return
    _validate_independent_degradation(record, units, errors)
    if blocked and not units and audit is None:
        return  # 原身份/时基故障本就可能无法解析，不能为放行它而捏造消费视图。
    if state in {"silent", "legal_silent"}:
        if units or original.get("segments" if final_script else "variants"):
            errors.append(f"round {rid}: source content cannot be relabeled as legal silence")
        return
    try:
        view = _presentation_view(original, final_script=final_script)
    except ValueError as exc:
        errors.append(f"round {rid}: source presentation binding failed: {exc}")
        return
    ids = [u.get("segment_id") or u.get("unit_id") for u in units]
    if (any(not isinstance(uid, str) for uid in ids) or len(ids) != len(set(ids))
            or not set(ids) <= view["originals_by_id"].keys()):
        errors.append(f"round {rid}: selected units are not uniquely bound to source")
        return
    selected = set(ids)
    previous_sequence = 0
    previous_end = None
    for unit, uid in zip(units, ids):
        original_unit = view["originals_by_id"][uid]
        if uid in view["issues"]:
            errors.append(f"round {rid}: selected unit {uid} retains an invalid local input")
        if unit.get("final_text") != original_unit.get("text"):
            errors.append(f"round {rid}: selected text differs from source: {uid}")
        sequence = view["sequence_by_id"][uid]
        if unit.get("sequence") != sequence or sequence <= previous_sequence:
            errors.append(f"round {rid}: narrative sequence differs from source: {uid}")
        previous_sequence = sequence
        if (unit.get("source_candidate_ids") != view["source_ids_by_id"][uid]
                or unit.get("fact_ids") != view["fact_ids_by_id"][uid]):
            errors.append(f"round {rid}: selected provenance differs from source: {uid}")
        slot = unit.get("render_slot") if isinstance(unit.get("render_slot"), dict) else {}
        start, end = slot.get("start_sec"), slot.get("end_sec")
        if (not _phase4_v2_number(start) or not _phase4_v2_number(end)
                or start < view["release_by_id"][uid] - 1e-6
                or end <= start or end > view["round_end"] + 1e-6):
            errors.append(f"round {rid}: selected slot violates source release/playback bounds: {uid}")
        if final_script or state in _DEGRADED_RENDER_STATUSES:
            if _phase4_v2_number(start) and previous_end is not None and start < previous_end - 1e-6:
                errors.append(f"round {rid}: selected slots violate narrative non-overlap: {uid}")
            if _phase4_v2_number(end):
                previous_end = end
    conflict = _group_conflict_violation(selected, view)
    if conflict:
        errors.append(f"round {rid}: selected group/conflict constraint violated: {conflict}")
    dependency_gaps = _presentation_dependency_gaps(view, selected)
    if any(gap["unit_id"] in selected for gap in dependency_gaps):
        errors.append(f"round {rid}: selected dependency is absent or not earlier in narrative order")
    responsibilities = _presentation_responsibilities(view, selected)
    authorized = state in _DEGRADED_RENDER_STATUSES and isinstance(audit, dict) and audit.get("policy_id") == _INDEPENDENT_DROP_POLICY
    if not authorized and not blocked and (responsibilities["required_group_covered"] != responsibilities["required_group_total"]
            or responsibilities["mandatory_covered"] != responsibilities["mandatory_total"]):
        errors.append(f"round {rid}: original required selection/coverage is absent without independent-drop authorization")
    if isinstance(audit, dict):
        if (audit.get("source_unit_ids") != list(view["originals_by_id"])
                or audit.get("granularity") != view["granularity"]):
            errors.append(f"round {rid}: degradation source units/granularity differ from source")
        if audit.get("dependency_gaps") != dependency_gaps:
            errors.append(f"round {rid}: degradation dependency gaps differ from source")
        if any(audit.get(key) != value for key, value in responsibilities.items()):
            errors.append(f"round {rid}: degradation original responsibilities differ from source")


def validate_render_package_v4_against_content_options(
    render_path: str | Path, options_path: str | Path, *, stage: str = "phase4a"
) -> None:
    """冻结 C 与 v4 配对；仅授权删除豁免完整覆盖，不豁免正文、依赖、身份或真实边界。"""
    render = _read_manifest(Path(render_path), stage)
    options = _read_manifest(Path(options_path), "phase3c")
    errors: list[str] = []
    try:
        validate_options_identity(options)
    except ValueError as exc:
        errors.append(str(exc))
    if render.get("contract") != "commentary_render_package_v4":
        errors.append("render contract must be commentary_render_package_v4")
    source = render.get("source") if isinstance(render.get("source"), dict) else {}
    expected_source = {
        "options_contract": options.get("contract"),
        "approval_policy_id": options.get("approval_policy_id"),
    }
    if any(source.get(key) != value for key, value in expected_source.items()):
        errors.append("render source identity does not match frozen options")
    for record, original in _render_source_round_pairs(render, options, errors):
        _validate_presentation_binding(record, original, errors, final_script=False)
    _raise_contract_errors(stage, errors)


def validate_render_package_v5_against_final_script(
    render_path: str | Path, script_path: str | Path, *, stage: str = "phase4a"
) -> None:
    """兼容终稿与 v5 配对；所有保留段绑定原文/来源，pending 与独立剔除审计逐 ID 对齐。"""
    render = _read_manifest(Path(render_path), stage)
    script = _read_manifest(Path(script_path), "phase3c")
    errors: list[str] = []
    if render.get("contract") != "commentary_render_package_v5" or script.get("contract") != "commentary_final_script_v1":
        errors.append("v5 requires commentary_final_script_v1 source pairing")
    source = render.get("source") if isinstance(render.get("source"), dict) else {}
    expected_source = {"script_contract": script.get("contract")}
    if any(source.get(key) != value or not value for key, value in expected_source.items()):
        errors.append("render source identity does not match frozen final script")
    if "approval_policy_id" in source and source["approval_policy_id"] != script.get("approval_policy_id"):
        errors.append("render approval_policy_id does not match frozen final script")
    for record, original in _render_source_round_pairs(render, script, errors):
        _validate_presentation_binding(record, original, errors, final_script=True)
        rid = record.get("round_id")
        segments = original.get("segments") or []
        units = record.get("render_units") or []
        if (not isinstance(segments, list) or not isinstance(units, list)
                or any(not isinstance(s, dict) for s in segments)
                or any(not isinstance(u, dict) for u in units)):
            errors.append(f"round {rid}: source segments/render units must be object lists")
            continue
        source_ids = [s.get("segment_id") for s in segments if isinstance(s, dict)]
        unit_ids = [u.get("segment_id") or u.get("unit_id") for u in units if isinstance(u, dict)]
        pending = record.get("pending_segment_ids") or []
        if (not isinstance(pending, list) or any(not isinstance(uid, str) for uid in source_ids + unit_ids + pending)):
            errors.append(f"round {rid}: source/kept/pending segment identities must be strings")
            continue
        state = record.get("presentation_status")
        if state == "complete" and (set(unit_ids) != set(source_ids) or pending):
            errors.append(f"round {rid}: complete must preserve all source segments")
        if (set(unit_ids) & set(pending) or set(unit_ids) | set(pending) != set(source_ids)
                or len(source_ids) != len(set(source_ids))
                or len(unit_ids) != len(set(unit_ids)) or len(pending) != len(set(pending))):
            errors.append(f"round {rid}: kept and pending must account for source segments without overlap")
        audit = record.get("degradation")
        if isinstance(audit, dict) and audit.get("dropped_ids") != pending:
            errors.append(f"round {rid}: pending_segment_ids must match independent dropped_ids")
    _raise_contract_errors(stage, errors)
