"""事务化的全流水线总编排。唯一的 CLI 入口是 run.py。"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from core.config_loader import ConfigError
from sbmachine.common import load_config, require_path, resolve_backend, resolve_path
from sbmachine.runtime.locks import FileLock, FileLockUnavailable
from sbmachine.demo.preprocessing import run_preprocess_slice, write_auto_entry_rounds
from sbmachine.demo.preprocessing import build_rounds_from_rough
from sbmachine.perception.runner import run_phase2
from sbmachine.commentary.editing.llmc import run_phase3c
from sbmachine.pipeline.preflight import (
    enabled_phases,
    phase_enabled,
    preflight_config,
    require_outputs,
    validate_demo_publishable,
    validate_phase2_publishable,
    validate_render_package,
    PublishContractError,
    validate_content_options_package,
    validate_render_package_v4_against_content_options,
    validate_render_package_v5_against_final_script,
)
from sbmachine.pipeline.context import RunContext
from sbmachine.demo.jobs import _call_gpu_guard, _run_demo_parse


class PreflightFailure(RuntimeError):
    pass


def _cb(callbacks, key, *args):
    fn = (callbacks or {}).get(key)
    if fn:
        try:
            fn(*args)
        except Exception:
            pass


def _forward_progress_event(callbacks: dict | None, event) -> None:
    """把已校验的子进程瞬态事件映射为可选 UI 回调。

    子进程永远不能发送权威 done/canceled；work_complete 仅告知 UI 进入等待
    validator/checkpoint 的状态。
    """
    if event.event == "stage_start":
        _cb(callbacks, "on_stage_start", event.stage)
    elif event.event == "stage_progress":
        _cb(
            callbacks,
            "on_stage_progress",
            event.stage,
            event.completed,
            event.total,
            event.unit,
            event.detail,
        )
    elif event.event == "stage_work_complete":
        _cb(
            callbacks,
            "on_stage_progress",
            event.stage,
            event.completed,
            event.total,
            event.unit,
            event.detail or "处理完成，等待门禁",
        )
    elif event.event == "stage_error":
        _cb(callbacks, "on_error", event.stage, event.detail or "child stage error")


def _workbench_line(config: dict) -> bool:
    """显式选择人工选段合流线；未开启时完全保持自动线行为。"""
    runtime = config.get("runtime", {}) if isinstance(config.get("runtime", {}), dict) else {}
    return runtime.get("workbench_line") is True


def _p2_selection_path(config: dict, output_root: Path) -> Path | None:
    runtime = config.get("runtime", {}) if isinstance(config.get("runtime", {}), dict) else {}
    value = runtime.get("p2_selection_json")
    if value is None or str(value) == "":
        return None
    return require_path(value, "runtime.p2_selection_json", base=output_root)


def _workbench_p2_selection_path(config: dict, output_root: Path) -> Path:
    """合流线启用 P2 的清单路径：缺件直接报错，不回退自动模式。"""
    selection = _p2_selection_path(config, output_root)
    if selection is None:
        raise PublishContractError("preflight", "合流线启用 phase2 需要 runtime.p2_selection_json 指向已提交的人工清单")
    if not selection.is_file():
        raise PublishContractError("preflight", f"missing p2 selection: {selection}")
    return selection


def _workbench_p2_handoff_path(paths: dict) -> Path:
    """合流线 P2 的唯一出口路径；缺配置即报错。"""
    return require_path(paths.get("p2_handoff_json"), "paths.p2_handoff_json")


def _cb_paths(config: dict, *keys: str) -> list[Path]:
    """从 config['paths'] 读取产物路径，仅供回调展示使用（解析失败即跳过）。"""
    paths = config.get("paths", {})
    resolved: list[Path] = []
    for key in keys:
        path = resolve_path(paths.get(key))
        if path is not None:
            resolved.append(path)
    return resolved


def _pipeline_mode(config: dict) -> str:
    semantic = config.get("semantic") if isinstance(config.get("semantic"), dict) else {}
    return str(semantic.get("cloud_pipeline_mode") or "direct_round_v1")


def _phase_enabled(phases: dict, new_key: str, old_key: str, default: bool = True) -> bool:
    return phase_enabled(phases, new_key, old_key, default)


def _phase3_enabled(phases: dict) -> bool:
    """p3b_enabled。p3a 恒不启用——生产链无 LLM-A（恒 False 分支已删）。"""
    return _phase_enabled(phases, "phase3b_semantic", "phase3_semantic", True)


def _slicer_perf_args(
    slicer_config: dict,
    perf: dict | None,
    turbo: bool,
) -> dict:
    """按设备与 turbo 模式计算 slicer 的 workers/batch/节流参数。

    - GPU：单进程批推理最优（16 进程抢卡反而慢且显存碎片化），强制 workers=1。
    - CPU 非 turbo：workers 收敛到 min(配置, 4, cpu_count//4)，并启用节流。
    - turbo：完全放开（workers=配置值），关闭节流。
    """
    perf = perf or {}
    configured_workers = max(1, int(slicer_config.get("workers", 4)))
    device = str(slicer_config.get("device", "auto") or "auto")
    cpu_ceiling = float(perf.get("cpu_ceiling", 0.8))
    mem_ceiling = float(perf.get("mem_ceiling", 0.8))
    throttle_sec = float(perf.get("throttle_sec", 1.0))
    enabled = bool(perf.get("enabled", True))
    gpu = False
    if device != "cpu":
        try:
            import torch  # noqa: PLC0415

            gpu = torch.cuda.is_available() if device in ("auto", "") else str(device).startswith("cuda")
        except Exception:
            gpu = False
    if gpu:
        workers = 1
        batch_size = max(1, int(slicer_config.get("gpu_batch_size", 32)))
        throttle = enabled and not turbo
    else:
        batch_size = max(1, int(slicer_config.get("batch_size", 1)))
        if turbo:
            workers = configured_workers
        else:
            workers = min(configured_workers, max(1, min(4, os.cpu_count() // 4)))
        throttle = enabled and not turbo
    return {
        "workers": workers,
        "batch_size": batch_size,
        "throttle": throttle,
        "cpu_ceiling": cpu_ceiling,
        "mem_ceiling": mem_ceiling,
        "throttle_sec": throttle_sec,
        "device": device,
    }


def _run_video_marking(
    paths: dict,
    slicer_config: dict,
    use_gpu_guard: bool,
    log_path: Path | None = None,
    *,
    progress_events_path: Path | None = None,
    progress_run_id: str | None = None,
    callbacks: dict | None = None,
    perf: dict | None = None,
    turbo: bool = False,
) -> Path:
    """用事务托管的输出路径运行现有切片器，并尽力消费其独占进度文件。

    Preprocessing 只交 `p0_segments.json` 一份阶段产物（两线同路）；逐帧行
    只在 debug 模式下落到本次运行的诊断目录，不再有发布级 JSONL。
    """
    video = require_path(paths.get("video"), "paths.video")
    model = require_path(slicer_config.get("model", "models/qiepian/frame_type_classifier.pt"), "slicer.model")
    out_segments = require_path(paths.get("p0_segments_json"), "paths.p0_segments_json")

    script = PACKAGE_ROOT / "tools" / "slicing" / "run_frame_type_slicer.py"
    perf_args = _slicer_perf_args(slicer_config, perf, turbo)
    cmd = [
        sys.executable, str(script), "--video", str(video), "--model", str(model),
        "--segment-output", str(out_segments), "--segments-only",
        "--interval-sec", str(slicer_config.get("interval_sec", 1.0)),
        "--smooth-window", str(slicer_config.get("smooth_window", 5)),
        "--min-live-sec", str(slicer_config.get("min_live_sec", 20.0)),
        "--bridge-gap-sec", str(slicer_config.get("bridge_gap_sec", 3.0)),
        "--device", str(perf_args["device"]),
        "--workers", str(perf_args["workers"]),
        "--batch-size", str(perf_args["batch_size"]),
        "--worker-idle-timeout-sec", str(slicer_config.get("worker_idle_timeout_sec", 300.0)),
    ]
    if log_path is not None:
        # 逐帧行只在 debug 模式落到本次运行的诊断目录（debug 关闭时该目录随
        # staging 一起删除），不写发布域、不落仓库。
        cmd.extend(["--frame-output-debug", str(log_path.parent / "detector_rows.jsonl")])
    if perf_args["throttle"]:
        cmd.extend([
            "--throttle",
            "--throttle-cpu", str(perf_args["cpu_ceiling"]),
            "--throttle-mem", str(perf_args["mem_ceiling"]),
            "--throttle-sec", str(perf_args["throttle_sec"]),
        ])
    if progress_events_path is not None and progress_run_id:
        cmd.extend(["--progress-events", str(progress_events_path), "--progress-run-id", progress_run_id])
    replay_model = resolve_path(slicer_config.get("replay_model", ""))
    if replay_model is not None and replay_model.exists():
        cmd.extend(["--replay-model", str(replay_model)])
        if slicer_config.get("replay_roi"):
            cmd.extend(["--replay-roi", str(slicer_config["replay_roi"])])
        if slicer_config.get("replay_threshold") is not None:
            cmd.extend(["--replay-threshold", str(slicer_config["replay_threshold"])])

    reader = None
    if progress_events_path is not None and progress_run_id:
        from sbmachine.runtime.events import ProgressEventReader
        reader = ProgressEventReader(progress_events_path, run_id=progress_run_id)
    guard_log = log_path.parent / "gpu_guard.log" if log_path is not None else None
    _call_gpu_guard("release", use_gpu_guard, log_path=guard_log)
    log_file = None
    try:
        if log_path is not None:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_file = log_path.open("w", encoding="utf-8")
            process = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT)
        else:
            process = subprocess.Popen(cmd)
        while process.poll() is None:
            if reader is not None:
                for event in reader.read_available():
                    _forward_progress_event(callbacks, event)
            time.sleep(0.05)
        if reader is not None:
            for event in reader.read_available():
                _forward_progress_event(callbacks, event)
        if process.returncode != 0:
            raise RuntimeError(f"run_frame_type_slicer failed with code {process.returncode}")
    finally:
        if log_file is not None:
            log_file.close()
        _call_gpu_guard("resume", use_gpu_guard, log_path=guard_log)
    return out_segments


def _remove_file(path: Path | None) -> None:
    if path is not None and (path.is_file() or path.is_symlink()):
        path.unlink()


def _phase2_extra_args(
    context: RunContext,
    *,
    debug_mode: bool = False,
    p2_selection_path: Path | None = None,
    p2_handoff_path: Path | None = None,
    dem_data_rounds_path: Path | None = None,
) -> list[str]:
    """子进程 P2 的调试产物旁路、合流线清单与同批发布产物参数。"""
    args: list[str] = []
    if debug_mode:
        args.extend(["--p2-debug-dir", str(context.diagnostics_dir / "p2")])
    if p2_selection_path is not None and p2_handoff_path is not None:
        args.extend([
            "--p2-selection", str(p2_selection_path),
            "--p2-handoff-output", str(p2_handoff_path),
        ])
    if dem_data_rounds_path is not None:
        args.extend(["--dem-data-rounds-output", str(dem_data_rounds_path)])
    return args


def _load_match_for_mux(rounds_path: Path):
    """P4B 的回合集合输入：与旧 P4 相同口径（load_match）。"""
    from sbmachine.contracts.match import load_match

    return load_match(rounds_path)


def _validate_enabled_outputs(config: dict) -> None:
    """按启用阶段核对已发布出口。

    上游两阶段（Preprocessing / Coarse Slicing）两线同路，只核单文件交接
    （p0_segments / p1_rough_segments）；自动线出口四件套与合流线 p2_handoff 各自口径不变。
    """
    paths = config.get("paths", {})
    phases = config.get("phases", {})
    workbench_line = _workbench_line(config)
    if phases.get("demo_parse", False):
        validate_demo_publishable(require_path(paths.get("demo_output_dir"), "paths.demo_output_dir"))
    if phases.get("preprocess_slice", phases.get("phase1_slice", True)):
        require_outputs("phase1", [
            require_path(paths.get("p1_rough_segments_json"), "paths.p1_rough_segments_json"),
        ])
    if phases.get("phase2_yolo", True) and not workbench_line:
        validate_phase2_publishable(
            require_path(paths.get("rounds_with_yolo_json"), "paths.rounds_with_yolo_json"),
            semantic_path=require_path(paths.get("rounds_with_yolo_semantic_json"), "paths.rounds_with_yolo_semantic_json"),
        )
        require_outputs("phase2", [
            require_path(paths.get("rounds_json"), "paths.rounds_json"),
            require_path(paths.get("p2_rounds_list_json"), "paths.p2_rounds_list_json"),
        ])
    elif phases.get("phase2_yolo", True):
        require_outputs("phase2", [
            require_path(paths.get("p2_handoff_json"), "paths.p2_handoff_json"),
        ])
    if phases.get("phase3c_render", False) and not phases.get("phase4a_synthesize", False):
        # C-only 出口为内容选项包；windowed 旧链退役（run_phase3c 入口守卫
        # 显式失败）。P4A 启用时 phase3c 产物在其入口验收（windowed 链由
        # 退役守卫显式阻断）。
        if _pipeline_mode(config) == "direct_round_v1":
            validate_content_options_package(
                require_path(paths.get("commentary_content_options_json"), "paths.commentary_content_options_json"),
            )
        else:
            validate_render_package(
                require_path(paths.get("commentary_render_package_json"), "paths.commentary_render_package_json"),
                require_path(paths.get("llmb_draft_package_json"), "paths.llmb_draft_package_json"),
            )
    if phases.get("phase4a_synthesize", False):
        # P4A 消费内容选项包或兼容定稿包；阶段出口统一校验 v4/v5
        # 状态、真实资产及与各自来源包的配对关系。
        if _pipeline_mode(config) != "direct_round_v1":
            raise PublishContractError(
                "phase4a",
                "P4A content-options path requires direct_round_v1; windowed chain "
                "retired",
            )
    # phase4b：工程交接核对 = preflight 输入存在性 + P4B 入口自身的
    # load_render_package_for_mux 合同检查 + P4B 块内的返回值门禁；
    # 本函数只拿 config，不为其新增磁盘交付记录。


def _decide_delivery_status(config: dict, stage_summaries: dict) -> dict:
    """计算顶层 F5 交付状态（status, delivery_status, publishable）。

    依据整改计划书 T05 与 M3 授权书：
    1. status（所请求交付目标整体）：
       - P4B 开：按 P4B 交付计数（blocked/incomplete > 0 → incomplete）；
       - P4A 开、P4B 关：按 v4/v5 的 package_status 与逐回合状态；
       - C-only（phase3c 开、4a/4b 关）：按 options 回合可消费状态（B 降级可交付；script_status 单独保留模型失败）；
       - 其余上游阶段或未启用上述阶段：正常完成则 complete；
    2. delivery_status（媒体交付）：
       - P4B 关：not_requested（C-only/P4A-only 不宣称媒体完成）；
       - P4B 开：按真实视频/音频目标（make_video 语义），blocked/incomplete > 0 → incomplete，否则 complete；
    3. publishable = (status == "complete")，不表示全文满足；content_status/content_summary
       单独记录 partial、source_only 与剔除数。
    """
    phases = config.get("phases", {}) if isinstance(config.get("phases", {}), dict) else {}
    paths = config.get("paths", {}) if isinstance(config.get("paths", {}), dict) else {}

    phase4b_on = bool(phases.get("phase4b_mux", False))
    phase4a_on = bool(phases.get("phase4a_synthesize", False))
    phase3c_on = bool(phases.get("phase3c_render", False))

    content_source: dict = {}
    # 1. 媒体交付状态 delivery_status
    if not phase4b_on:
        delivery_status = "not_requested"
    else:
        p4b_summary = stage_summaries.get("phase4b", {}) if isinstance(stage_summaries.get("phase4b", {}), dict) else {}
        content_source = p4b_summary
        is_incomplete = (
            not p4b_summary
            or bool(p4b_summary.get("incomplete", False))
            or int(p4b_summary.get("blocked", 0) or 0) > 0
            or int(p4b_summary.get("failed", 0) or 0) > 0
        )
        delivery_status = "incomplete" if is_incomplete else "complete"

    # 2. 顶层交付目标整体状态 status
    if phase4b_on:
        status = delivery_status
    elif phase4a_on:
        status = "incomplete"
        render_path = paths.get("commentary_render_package_json")
        if render_path and Path(render_path).is_file():
            try:
                render_pkg = json.loads(Path(render_path).read_text(encoding="utf-8"))
            except Exception:
                render_pkg = {}
            if isinstance(render_pkg, dict):
                content_source = render_pkg
                status = "complete"
                pkg_status = render_pkg.get("package_status")
                rounds = render_pkg.get("rounds") or []
                if pkg_status not in {"ready", "complete"}:
                    status = "incomplete"
                elif any(
                    isinstance(r, dict) and (
                        r.get("presentation_status") in {"incomplete", "failed"}
                        or r.get("round_status") in {"core_unsatisfied", "input_asset_error"}
                        or r.get("status") in {"incomplete", "failed", "blocked"}
                    )
                    for r in rounds
                ):
                    status = "incomplete"
    elif phase3c_on:
        status = "complete"
        script_path = paths.get("commentary_content_options_json")
        if script_path and Path(script_path).is_file():
            try:
                script_pkg = json.loads(Path(script_path).read_text(encoding="utf-8"))
            except Exception:
                script_pkg = {}
            if isinstance(script_pkg, dict):
                pkg_status = script_pkg.get("package_status")
                rounds = script_pkg.get("rounds") or []
                if pkg_status not in {"ready", "complete"}:
                    status = "incomplete"
                elif any(
                    not isinstance(r, dict) or r.get("status") not in {"ready", "intentional_silent", "silent"}
                    for r in rounds
                ):
                    status = "incomplete"
    else:
        status = "complete"

    content_counts = content_source.get("totals") if isinstance(content_source.get("totals"), dict) else content_source
    content_summary = {key: int(content_counts.get(key, 0) or 0)
                       for key in ("partial", "source_only", "dropped_units")}
    if not (phase4a_on or phase4b_on):
        content_status = "not_requested"
    elif not content_source:
        content_status = "incomplete"
    else:
        content_blocked = (int(content_counts.get("blocked", 0) or 0) > 0
                           or (not phase4b_on and status == "incomplete"))
        content_status = ("incomplete" if content_blocked else
                          "degraded" if content_summary["partial"] or content_summary["source_only"] else "complete")
    # complete/publishable 描述请求的真实媒体交付，不再隐含“全文覆盖满足”。
    return {
        "status": status, "delivery_status": delivery_status, "publishable": status == "complete",
        "content_status": content_status, "content_summary": content_summary,
    }




def _verify_phase4b_delivery(result: dict, config: dict) -> None:
    """P4B 发布门禁：核对交付模式、逐回合状态与产物路径的真实性。

    不是只看 failed 计数——make_video 下的 audio_only、状态与产物路径的
    错配、计数与逐回合结果的不一致仍判失败；如实记录的局部失败允许发布。
    交付记录不真实则走 run_all 既有异常
    路径（不 checkpoint、不 done，前次正式成功结果保留）。
    """
    p4 = config.get("phase4", {}) if isinstance(config.get("phase4", {}), dict) else {}
    make_video = bool(p4.get("make_video", False))
    problems: list[str] = []
    results = result.get("results") if isinstance(result.get("results"), list) else []
    if any(not isinstance(item, dict) for item in results):
        raise RuntimeError("phase4b delivery check failed: results must contain objects")
    statuses = [str(item.get("status")) for item in results]
    if int(result.get("rounds", 0) or 0) != len(results):
        problems.append("rounds count does not match results length")
    # blocked（渲染包 v4/v5 阻断回合）计入核对——失败计数不从总数消失；
    # 阻断是显式不完整交付（成功回合照常保留），不判管线失败；顶层由
    # F5（_decide_delivery_status）把「容忍」记成可见的 incomplete。
    for key, status in (("muxed", "muxed"), ("silent", "silent"), ("failed", "failed"), ("blocked", "blocked")):
        if int(result.get(key, 0) or 0) != statuses.count(status):
            problems.append(f"{key} count does not match per-round results")
    if "audio_only" in result and int(result.get("audio_only", 0) or 0) != statuses.count("audio_only"):
        problems.append("audio_only count does not match per-round results")
    content_states = [item.get("presentation_status", item.get("round_status")) for item in results]
    has_degraded = any(state in {"partial", "source_only"} for state in content_states)
    for key in ("partial", "source_only"):
        if (has_degraded or key in result) and result.get(key) != content_states.count(key):
            problems.append(f"{key} count does not match per-round content states")
    dropped = 0
    for item in results:
        count = item.get("dropped_units", 0)
        if type(count) is not int or count < 0:
            problems.append(f"round {item.get('round_no')}: invalid dropped_units")
        else:
            dropped += count
    if (has_degraded or "dropped_units" in result) and result.get("dropped_units") != dropped:
        problems.append("dropped_units count does not match per-round content audit")
    for item in results:
        status = str(item.get("status"))
        round_no = item.get("round_no")
        if status in {"failed", "blocked"}:
            if not item.get("reason"):
                problems.append(f"round {round_no}: {status} round requires reason")
            continue
        content_state = item.get("presentation_status", item.get("round_status"))
        if content_state in {"partial", "source_only"}:
            policy_id = item.get("degradation_policy_id")
            b_content_source_only = (
                content_state == "source_only" and policy_id == "p4a_b_content_unparseable_v1"
                and type(item.get("units")) is int and item["units"] == 0
                and type(item.get("dropped_units")) is int and item["dropped_units"] == 0
            )
            if policy_id != "p4a_independent_unit_drop_v1" and not b_content_source_only:
                problems.append(f"round {round_no}: degraded delivery requires a matching independent-drop or B source-only policy")
            if status == "silent":
                problems.append(f"round {round_no}: degraded content must produce media, not silent skip")
            units = item.get("units")
            if type(units) is not int or (content_state == "partial" and units < 1) or (content_state == "source_only" and units != 0):
                problems.append(f"round {round_no}: content state disagrees with real unit count")
        if status not in {"muxed", "audio_only", "silent"}:
            problems.append(f"round {round_no}: unknown status {status!r}")
            continue
        if status == "audio_only" and make_video:
            problems.append(f"round {round_no}: audio_only under make_video=true")
        if status == "muxed" and not make_video:
            problems.append(f"round {round_no}: muxed under make_video=false")
        path_key = "video_path" if status == "muxed" else "audio_path"
        if status in {"muxed", "audio_only"}:
            path_value = item.get(path_key)
            if not path_value or not Path(path_value).is_file():
                problems.append(f"round {round_no}: {status} {path_key} is not a real file: {path_value!r}")
    if problems:
        raise RuntimeError("phase4b delivery check failed: " + "; ".join(problems))


def _finish_phase4b(
    context: RunContext,
    phase4b_result: dict,
    config: dict,
    callbacks: dict | None,
) -> dict:
    """P4B 成功收尾：核对交付 → checkpoint → done → manifest 摘要。

    诊断先落盘，真实逐回合结果随 manifest 保留；局部失败不阻断 checkpoint。
    只有计数、交付模式或资产路径不真实时才走整阶段失败路径。
    """
    context.write_diagnostic("phase4b.result.json", phase4b_result)
    _verify_phase4b_delivery(phase4b_result, config)
    context.checkpoint("phase4b")
    _cb(callbacks, "on_stage_done", "phase4b", _cb_paths(config, "commentary_render_package_json"))
    return {
        "results": phase4b_result.get("results", []),
        "rounds": int(phase4b_result.get("rounds", 0) or 0),
        "muxed": int(phase4b_result.get("muxed", 0) or 0),
        "audio_only": int(phase4b_result.get("audio_only", 0) or 0),
        "partial": int(phase4b_result.get("partial", 0) or 0),
        "source_only": int(phase4b_result.get("source_only", 0) or 0),
        "dropped_units": int(phase4b_result.get("dropped_units", 0) or 0),
        "content_status": phase4b_result.get("content_status"),
        "silent": int(phase4b_result.get("silent", 0) or 0),
        "failed": int(phase4b_result.get("failed", 0) or 0),
        # 阻断回合计数与批次不完整标记进最终运行记录（manifest 可追溯）
        "blocked": int(phase4b_result.get("blocked", 0) or 0),
        "incomplete": bool(phase4b_result.get("incomplete", False)),
    }


def run_all(
    config_path,
    *,
    dry_run: bool = False,
    callbacks: dict | None = None,
    debug_mode: bool = False,
    turbo: bool = False,
) -> dict:
    """运行流水线，返回如实反映状态的预检或最终状态对象。

    turbo=True 时放开性能锁（slicer workers 全量、关闭 CPU/内存节流），
    用于独占机器快速出片；默认模式保持资源安全阀。
    """
    previous_debug = os.environ.get("AI6657_DEBUG_PHASE3")
    os.environ["AI6657_DEBUG_PHASE3"] = "1" if debug_mode else "0"
    try:
        try:
            config = load_config(config_path)
        except (ConfigError, OSError) as exc:
            if dry_run:
                return {
                    "config_valid": False,
                    "enabled_phases": [],
                    "required_inputs": [],
                    "services_started": [],
                    "writes_performed": False,
                    "errors": [str(exc)],
                }
            return {
                "status": "failed",
                "publishable": False,
                "failed_stage": "config",
                "error": str(exc),
                "previous_success_preserved": True,
                "exit_code": 2,
            }
        output_root = require_path((config.get("paths") or {}).get("output_root", "output"), "paths.output_root")
        workbench_line = _workbench_line(config)
        report = preflight_config(config, root=PACKAGE_ROOT)
        if dry_run:
            selected = _p2_selection_path(config, output_root) if workbench_line else None
            report["runtime"] = {
                "workbench_line": workbench_line,
                "p2_selection_json": str(selected) if selected is not None else None,
            }
            return report

        p2_selection = _p2_selection_path(config, output_root) if workbench_line else None
        context = RunContext(output_root, pipeline_mode=_pipeline_mode(config), debug_mode=debug_mode)
        context.workbench_line = workbench_line
        try:
            with FileLock(output_root / ".run.lock"):
                try:
                    if workbench_line and "phase2" in enabled_phases(config):
                        # 合流线启用 P2 必须在取锁后、写入前确认清单在位：缺件直接失败，
                        # 不落任何上游覆盖，也不回退自动模式。
                        _workbench_p2_selection_path(config, output_root)
                    effective, effective_path = context.prepare(config)
                    context.current_stage = "preflight"
                    context.write_diagnostic("preflight.json", report)
                    if not report["config_valid"]:
                        raise PreflightFailure("; ".join(report["errors"]))
                    stage_summaries = _execute_pipeline(
                        effective_path, effective, context,
                        callbacks=callbacks, debug_mode=debug_mode, turbo=turbo,
                    ) or {}
                    _validate_enabled_outputs(effective)
                    delivery_meta = _decide_delivery_status(effective, stage_summaries)
                    manifest = {
                        "run_id": context.run_id,
                        "status": delivery_meta["status"],
                        "delivery_status": delivery_meta["delivery_status"],
                        "publishable": delivery_meta["publishable"],
                        "enabled_phases": enabled_phases(effective),
                        "checkpointed_stages": list(context.checkpointed_stages),
                        "runtime": {
                            "workbench_line": workbench_line,
                            "p2_selection_json": str(p2_selection) if p2_selection is not None else None,
                        },
                    }
                    # P4B 摘要进最终运行记录——diagnostics 随 staging 在
                    # complete() 后删除，manifest 是成功路径的可追溯载体。
                    manifest.update(stage_summaries)
                    manifest["status"] = delivery_meta["status"]
                    manifest["delivery_status"] = delivery_meta["delivery_status"]
                    manifest["publishable"] = delivery_meta["publishable"]
                    manifest["content_status"] = delivery_meta["content_status"]
                    manifest["content_summary"] = delivery_meta["content_summary"]
                    context.current_stage = "publish"
                    manifest = context.complete(manifest)
                    manifest["exit_code"] = 0
                    return manifest
                except BaseException as exc:
                    stage = getattr(exc, "stage", context.current_stage)
                    result = context.fail(
                        str(stage),
                        str(exc),
                        extra={
                            "exception_type": type(exc).__name__,
                            "traceback": traceback.format_exc(),
                        },
                    )
                    _cb(callbacks, "on_error", str(stage), str(exc))
                    try:
                        active_stages = enabled_phases(effective)
                        failed_at = active_stages.index(str(stage))
                    except (NameError, ValueError, TypeError):
                        active_stages = []
                        failed_at = -1
                    for canceled_stage in active_stages[failed_at + 1:]:
                        _cb(callbacks, "on_stage_canceled", canceled_stage, f"canceled by {stage} failure")
                    result["exit_code"] = 2 if isinstance(exc, PreflightFailure) else 1
                    return result
        except FileLockUnavailable as exc:
            return {
                "run_id": context.run_id,
                "status": "failed",
                "publishable": False,
                "failed_stage": "lock",
                "error": str(exc),
                "previous_success_preserved": True,
                "exit_code": 3,
            }
    finally:
        if previous_debug is None:
            os.environ.pop("AI6657_DEBUG_PHASE3", None)
        else:
            os.environ["AI6657_DEBUG_PHASE3"] = previous_debug



def _execute_pipeline(
    config_path: Path,
    config: dict,
    context: RunContext,
    callbacks: dict | None = None,
    debug_mode: bool = False,
    turbo: bool = False,
) -> dict:
    """执行各阶段并返回阶段摘要（如 P4B 交付计数），供最终 manifest 记录。"""
    paths = config.get("paths", {})
    phases = config.get("phases", {})
    runtime = config.get("runtime", {})
    single_container = bool(runtime.get("manage_services", False))
    use_gpu_guard = bool(runtime.get("use_gpu_guard", False))
    perf = runtime.get("perf", {}) if isinstance(runtime, dict) else {}

    workbench_line = _workbench_line(config)
    rounds_p2 = (
        require_path(paths.get("rounds_with_yolo_json"), "paths.rounds_with_yolo_json")
        if phases.get("phase2_yolo", True) and not workbench_line
        else None
    )
    if workbench_line and phases.get("phase2_yolo", True):
        # 合流线 P2 只消费已提交清单；正式产物同批发布 p2_handoff.json 与
        # dem_data_rounds_list.json（清单模式下二者同一写出与提升路径）。
        # 缺清单直接报件，不回退自动模式。
        p2_selection_path = _workbench_p2_selection_path(config, context.output_root)
        p2_handoff_path = _workbench_p2_handoff_path(paths)
    else:
        p2_selection_path = None
        p2_handoff_path = None

    if phases.get("demo_parse", False):
        context.current_stage = "demo_parse"
        _cb(callbacks, "on_stage_start", "demo_parse")
        demo_dir = require_path(paths.get("demo_output_dir"), "paths.demo_output_dir")
        if workbench_line and demo_dir.exists():
            # 合流线跨两次运行同场复用 DEM；只在缺失时解析，不重建既有 DEM。
            _cb(callbacks, "on_stage_done", "demo_parse", [demo_dir])
        else:
            if demo_dir.exists():
                shutil.rmtree(demo_dir)
            _run_demo_parse(paths, log_path=context.diagnostics_dir / "demo_parse.log")
        validate_demo_publishable(demo_dir)
        context.checkpoint("demo_parse")
        _cb(callbacks, "on_stage_done", "demo_parse", [demo_dir])

    if phases.get("video_marking", False):
        context.current_stage = "video_marking"
        _cb(callbacks, "on_stage_start", "video_marking")
        slicer_config = config.get("slicer", {})
        p0_segments_path = _run_video_marking(
            paths, slicer_config, use_gpu_guard,
            log_path=context.diagnostics_dir / "video_marking.log",
            progress_events_path=context.diagnostics_dir / "progress" / "video_marking.jsonl",
            progress_run_id=context.run_id,
            callbacks=callbacks,
            perf=perf,
            turbo=turbo,
        )
        # 两线同路：Preprocessing 只交 p0_segments.json；逐帧行只在 debug
        # 模式的诊断目录里，不是发布产物。
        stage_outputs = [p0_segments_path]
        require_outputs("video_marking", stage_outputs)
        context.checkpoint("video_marking")
        _cb(callbacks, "on_stage_done", "video_marking", stage_outputs)

    if phases.get("preprocess_slice", phases.get("phase1_slice", True)):
        context.current_stage = "phase1"
        _cb(callbacks, "on_stage_start", "phase1")
        # 两线同路：P1 只读 P0 交接、只交 p1_rough_segments.json 一份阶段产物。
        # 旧 rounds/round_list/segments 不再生成，原有导出与历史产物不动。
        p0_path = require_path(paths.get("p0_segments_json"), "paths.p0_segments_json")
        rough_path = require_path(paths.get("p1_rough_segments_json"), "paths.p1_rough_segments_json")
        _remove_file(rough_path)
        run_preprocess_slice(
            video_path=require_path(paths.get("video"), "paths.video"),
            output_rough_segments_path=rough_path,
            segments_path=p0_path,
            map_name=str(paths.get("map_name", "Unknown")),
        )
        require_outputs("phase1", [rough_path])
        context.checkpoint("phase1")
        phase1_artifacts = [p0_path, rough_path]
        _cb(callbacks, "on_stage_done", "phase1", phase1_artifacts)

    if single_container:
        return _run_phases_subprocess(
            config_path, phases, config, context, use_gpu_guard,
            callbacks=callbacks, debug_mode=debug_mode,
            p2_selection_path=p2_selection_path,
            p2_handoff_path=p2_handoff_path,
        )
    return _run_phases_multi_container(
        config_path, phases, config, paths,
        rounds_p2,
        context, use_gpu_guard,
        callbacks=callbacks, debug_mode=debug_mode,
        p2_selection_path=p2_selection_path,
        p2_handoff_path=p2_handoff_path,
    )


def _spawn(
    module: str,
    config_path: Path,
    log_path: Path,
    debug_mode: bool = False,
    *,
    progress_events_path: Path | None = None,
    progress_run_id: str | None = None,
    callbacks: dict | None = None,
    extra_args: list[str] | None = None,
) -> dict | None:
    """执行受管子进程，同时尽力消费其独占 JSONL 进度通道。"""
    cmd = [sys.executable, "-m", module, "--config", str(config_path)]
    cmd.extend(extra_args or [])
    reader = None
    if progress_events_path is not None and progress_run_id:
        from sbmachine.runtime.events import ProgressEventReader

        cmd.extend(["--progress-events", str(progress_events_path), "--progress-run-id", progress_run_id])
        reader = ProgressEventReader(progress_events_path, run_id=progress_run_id)
    log_file = None
    try:
        if debug_mode:
            print(f"[run_all] spawn {module}")
            process = subprocess.Popen(cmd)
        else:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_file = log_path.open("w", encoding="utf-8")
            process = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT)
        while process.poll() is None:
            if reader is not None:
                for event in reader.read_available():
                    _forward_progress_event(callbacks, event)
            time.sleep(0.05)
        if reader is not None:
            for event in reader.read_available():
                _forward_progress_event(callbacks, event)
        if process.returncode != 0:
            detail = ""
            if log_file is not None:
                log_file.flush()
                try:
                    with log_path.open("rb") as failure_log:
                        failure_log.seek(0, 2)
                        failure_log.seek(max(0, failure_log.tell() - 16384))
                        detail = failure_log.read().decode("utf-8", errors="replace").strip()
                except OSError as exc:
                    detail = f"cannot read subprocess log tail: {exc}"
            suffix = f"\n{detail}" if detail else ""
            raise RuntimeError(f"{module} exited with code {process.returncode}{suffix}")
        return reader.summary if reader is not None else None
    finally:
        if log_file is not None:
            log_file.close()


def _run_phases_subprocess(
    config_path: Path,
    phases: dict,
    config: dict,
    context: RunContext,
    use_gpu_guard: bool,
    callbacks: dict | None = None,
    debug_mode: bool = False,
    p2_selection_path: Path | None = None,
    p2_handoff_path: Path | None = None,
) -> dict:
    from sbmachine.runtime.services import ServiceManager

    one_at_a_time = bool(config.get("runtime", {}).get("one_model_at_a_time", True))
    mgr = ServiceManager(config)
    guard_log = context.diagnostics_dir / "gpu_guard.log"
    stage_summaries: dict = {}
    try:
        if not one_at_a_time:
            # P3 无本地服务；TTS 只被 P4A 消费（旧 P4 已移除）。
            if phases.get("phase4a_synthesize", False):
                mgr.start("sovits")

        if phases.get("phase2_yolo", True):
            context.current_stage = "phase2"
            _cb(callbacks, "on_stage_start", "phase2")
            _call_gpu_guard("release", use_gpu_guard, log_path=guard_log)
            try:
                paths_now = config.get("paths", {})
                dem_data_rounds_path = None
                handoff_out = None
                if _workbench_line(config):
                    dem_data_rounds_path = require_path(
                        paths_now.get("dem_data_rounds_list_json"),
                        "paths.dem_data_rounds_list_json",
                    )
                    handoff_out = p2_handoff_path or require_path(
                        paths_now.get("p2_handoff_json"), "paths.p2_handoff_json"
                    )
                phase2_summary = _spawn(
                    "sbmachine.phase_yolo",
                    config_path,
                    context.diagnostics_dir / "phase2.log",
                    debug_mode=debug_mode,
                    progress_events_path=context.diagnostics_dir / "progress" / "phase2.jsonl",
                    progress_run_id=context.run_id,
                    callbacks=callbacks,
                    extra_args=_phase2_extra_args(
                        context,
                        debug_mode=debug_mode,
                        p2_selection_path=p2_selection_path,
                        p2_handoff_path=handoff_out,
                        dem_data_rounds_path=dem_data_rounds_path,
                    ),
                )
                if phase2_summary is not None:
                    context.write_diagnostic("progress/phase2.summary.json", phase2_summary)
                if _workbench_line(config):
                    # 合流线 P2 出口同批发布 p2_handoff.json 与 dem_data_rounds_list.json；
                    # 主线为空但区间账完整同样有效。
                    phase2_artifacts = [handoff_out, dem_data_rounds_path]
                else:
                    # 自动线出口四件套（含作为出口文件的 rounds.json），再跑 P2 语义校验。
                    phase2_artifacts = [
                        require_path(paths_now.get("rounds_json"), "paths.rounds_json"),
                        require_path(paths_now.get("rounds_with_yolo_json"), "paths.rounds_with_yolo_json"),
                        require_path(paths_now.get("rounds_with_yolo_semantic_json"), "paths.rounds_with_yolo_semantic_json"),
                        require_path(paths_now.get("p2_rounds_list_json"), "paths.p2_rounds_list_json"),
                    ]
                    validate_phase2_publishable(
                        phase2_artifacts[1], semantic_path=phase2_artifacts[2]
                    )
                require_outputs("phase2", phase2_artifacts)
                context.checkpoint("phase2")
                _cb(callbacks, "on_stage_done", "phase2", phase2_artifacts)
            finally:
                _call_gpu_guard("resume", use_gpu_guard, log_path=guard_log)

        p3b = _phase3_enabled(phases)
        # direct 模式下 phase3a=规则 A——A/B 任一开启即调度 phase_semantic
        # （windowed 链无 A）。
        p3a_direct = (
            _pipeline_mode(config) == "direct_round_v1"
            and _phase_enabled(phases, "phase3a_semantic", "phase3_semantic", True)
        )
        if p3b or p3a_direct:
            # windowed 链无 LLM-A；生产 P3 只有云端 direct/windowed 语义链，无本地服务。
            context.current_stage = "phase3b"
            _cb(callbacks, "on_stage_start", "phase3b")
            _call_gpu_guard("release", use_gpu_guard, log_path=guard_log)
            try:
                try:
                    phase3_summary = _spawn(
                        "sbmachine.phase_semantic",
                        config_path,
                        context.diagnostics_dir / "phase3.log",
                        debug_mode=debug_mode,
                        progress_events_path=context.diagnostics_dir / "progress" / "phase3.jsonl",
                        progress_run_id=context.run_id,
                        callbacks=callbacks,
                    )
                    if phase3_summary is not None:
                        context.write_diagnostic("progress/phase3.summary.json", phase3_summary)
                    if _pipeline_mode(config) == "direct_round_v1":
                        if p3a_direct:
                            # 规则 A 产物存在性核对 + 按新工件集合 checkpoint
                            require_path(
                                (config.get("paths") or {}).get("rounds_with_rule_facts_json"),
                                "paths.rounds_with_rule_facts_json",
                            )
                            context.checkpoint("phase3a")
                            _cb(
                                callbacks,
                                "on_stage_done",
                                "phase3a",
                                _cb_paths(config, "rounds_with_rule_facts_json"),
                            )
                        if p3b:
                            # direct_round_v1：B 只产 llmb_draft_package_v5（无 neutral/commentary）
                            draft_package = require_path(
                                (config.get("paths") or {}).get("llmb_draft_package_json"),
                                "paths.llmb_draft_package_json",
                            )
                            try:
                                from sbmachine.pipeline.preflight import validate_llmb_draft_package_v5
                                validate_llmb_draft_package_v5(draft_package)
                            except ImportError:
                                payload = json.loads(draft_package.read_text(encoding="utf-8"))
                                if payload.get("contract") != "llmb_draft_package_v5" or payload.get("pipeline_mode") != "direct_round_v1":
                                    raise RuntimeError("phase3b produced a non-direct_round_v1 draft package")
                            context.checkpoint("phase3b")
                            _cb(
                                callbacks,
                                "on_stage_done",
                                "phase3b",
                                _cb_paths(config, "llmb_draft_package_json"),
                            )
                except BaseException:
                    context.current_stage = "phase3b"
                    raise
            finally:
                _call_gpu_guard("resume", use_gpu_guard, log_path=guard_log)

        if phases.get("phase3c_render", False):
            # Phase3c / LLM-C 独立阶段：direct 零合成排程（schedule v1，不启
            # sovits）；windowed 保留旧链（实测 measure hook + render 包）。
            context.current_stage = "phase3c"
            _cb(callbacks, "on_stage_start", "phase3c")
            _call_gpu_guard("release", use_gpu_guard, log_path=guard_log)
            direct_c = _pipeline_mode(config) == "direct_round_v1"
            try:
                phase3c_summary = _spawn(
                    "sbmachine.phase3c_cli",
                    config_path,
                    context.diagnostics_dir / "phase3c.log",
                    debug_mode=debug_mode,
                    progress_events_path=context.diagnostics_dir / "progress" / "phase3c.jsonl",
                    progress_run_id=context.run_id,
                    callbacks=callbacks,
                )
                if phase3c_summary is not None:
                    context.write_diagnostic("progress/phase3c.summary.json", phase3c_summary)
                if direct_c:
                    # C 出口为内容选项包（commentary_content_options_v1），
                    # 旧 schedule 包校验退役（preflight 守卫显式拒绝混跑）。
                    options_pkg = require_path(
                        (config.get("paths") or {}).get("commentary_content_options_json"),
                        "paths.commentary_content_options_json",
                    )
                    validate_content_options_package(options_pkg)
                    context.checkpoint("phase3c")
                    _cb(callbacks, "on_stage_done", "phase3c", [options_pkg])
                else:
                    # 退役守卫：windowed 旧链（C 直出 render 包）显式失败。
                    raise PublishContractError(
                        "phase3c",
                        "windowed pipeline retired (content options contract is "
                        "direct_round_v1 only)",
                    )
            finally:
                _call_gpu_guard("resume", use_gpu_guard, log_path=guard_log)

        if phases.get("phase4a_synthesize", False):
            # P4A R 层入口——内容选项包 → 联合选择（缓存优先、预算受控）
            # → 合成/变速 → 渲染包 v4（完整、partial/source_only 与技术失败分开记账）。
            context.current_stage = "phase4a"
            _cb(callbacks, "on_stage_start", "phase4a")
            options_pkg = require_path(
                (config.get("paths") or {}).get("commentary_content_options_json"),
                "paths.commentary_content_options_json",
            )
            render_pkg = require_path(
                (config.get("paths") or {}).get("commentary_render_package_json"),
                "paths.commentary_render_package_json",
            )
            from sbmachine.media.synthesize import synthesize_content_options as run_phase4a

            _remove_file(render_pkg)
            _call_gpu_guard("release", use_gpu_guard, log_path=guard_log)
            try:
                if one_at_a_time:
                    mgr.start("sovits")
                try:
                    # P4A 入口合同核对（内容选项 v1；覆盖 A-only 读取磁盘包）
                    validate_content_options_package(options_pkg, stage="phase4a")
                    stage_summaries["phase4a"] = run_phase4a(
                        options_path=options_pkg,
                        output_render_path=render_pkg,
                        config=config,
                        progress_sink=lambda completed, total, unit, detail: _cb(
                            callbacks, "on_stage_progress", "phase4a", completed, total, unit, detail,
                        ),
                    )
                    # 出口核对 v4/v5：原状态保留，partial/source_only 须真实单元与独立审计
                    validate_render_package(render_pkg)
                    if Path(render_pkg).is_file():
                        try:
                            _pkg_data = json.loads(Path(render_pkg).read_text(encoding="utf-8"))
                        except Exception:
                            _pkg_data = {}
                        if isinstance(_pkg_data, dict) and _pkg_data.get("contract") == "commentary_render_package_v4":

                            validate_render_package_v4_against_content_options(render_pkg, options_pkg, stage="phase4a")

                        elif isinstance(_pkg_data, dict) and _pkg_data.get("contract") == "commentary_render_package_v5":
                            validate_render_package_v5_against_final_script(render_pkg, options_pkg, stage="phase4a")
                    context.checkpoint("phase4a")
                    _cb(callbacks, "on_stage_done", "phase4a", [render_pkg])
                finally:
                    if one_at_a_time:
                        mgr.stop("sovits")
            finally:
                _call_gpu_guard("resume", use_gpu_guard, log_path=guard_log)

        if phases.get("phase4b_mux", False):
            # p4r W4：P4B 混流（发布包→round_XXX.mp4）。纯 ffmpeg，无 TTS。
            context.current_stage = "phase4b"
            _cb(callbacks, "on_stage_start", "phase4b")
            render_pkg = require_path(
                (config.get("paths") or {}).get("commentary_render_package_json"),
                "paths.commentary_render_package_json",
            )
            from sbmachine.media.mux import mux_rounds as run_phase4b

            # P4 回合集合与 P3 同源：P2 交付记录（spec v2 §8.3）——继续传 P1
            # rounds.json 会用同号 P1 边界约束 P2 新编号，触发范围检查失败。
            match = _load_match_for_mux(
                require_path(
                    (config.get("paths") or {}).get("rounds_with_yolo_json"),
                    "paths.rounds_with_yolo_json",
                )
            )
            _call_gpu_guard("release", use_gpu_guard, log_path=guard_log)
            try:
                phase4b_result = run_phase4b(
                    render_path=render_pkg,
                    match=match,
                    config=config,
                    progress_sink=lambda completed, total, unit, detail: _cb(
                        callbacks, "on_stage_progress", "phase4b", completed, total, unit, detail,
                    ),
                )
                stage_summaries["phase4b"] = _finish_phase4b(context, phase4b_result, config, callbacks)
            finally:
                _call_gpu_guard("resume", use_gpu_guard, log_path=guard_log)

        return stage_summaries
    finally:
        mgr.stop_all()


def _run_phases_multi_container(
    config_path: Path,
    phases: dict,
    config: dict,
    paths: dict,
    rounds_p2: Path,
    context: RunContext,
    use_gpu_guard: bool,
    callbacks: dict | None = None,
    debug_mode: bool = False,
    *,
    p2_selection_path: Path | None = None,
    p2_handoff_path: Path | None = None,
) -> dict:
    from sbmachine.runtime.services_compose import ComposeManager

    compose_file = str(config.get("runtime", {}).get("compose_file", "docker-compose.yml"))
    mgr = ComposeManager(config, compose_file=compose_file)
    guard_log = context.diagnostics_dir / "gpu_guard.log"
    stage_summaries: dict = {}
    try:
        if phases.get("phase2_yolo", True):
            context.current_stage = "phase2"
            _cb(callbacks, "on_stage_start", "phase2")
            handoff_mode = p2_handoff_path is not None
            semantic_p2 = require_path(
                paths.get("rounds_with_yolo_semantic_json"),
                "paths.rounds_with_yolo_semantic_json",
            )
            # P2 Reload 新增产物（spec §9.3/§9.4）；旧配置缺路径时沿输出目录默认。
            p2_list = resolve_path(
                paths.get("p2_rounds_list_json") or (rounds_p2.parent / "p2_rounds_list.json")
            )
            # 正式清单模式的 DEM 数据出口与 handoff 同批发布。路径取本次运行的
            # staging 注入值（RunContext._effective_config 改写为 publish 域），
            # 与 p2_handoff.json 同一条写出与 checkpoint 提升路径；不得直写发布路径。
            dem_data_rounds = None
            if handoff_mode:
                dem_data_rounds = require_path(
                    paths.get("dem_data_rounds_list_json"), "paths.dem_data_rounds_list_json")
            yolo_data_out = (
                context.diagnostics_dir / "p2" / "yolo_data.json"
                if debug_mode and bool((config.get("yolo") or {}).get("debug_yolo_data", False)) else None
            )
            _remove_file(rounds_p2)
            _remove_file(semantic_p2)
            _remove_file(p2_list)
            if handoff_mode:
                _remove_file(p2_handoff_path)
                _remove_file(dem_data_rounds)
            if yolo_data_out is not None:
                _remove_file(yolo_data_out)
            _call_gpu_guard("release", use_gpu_guard, log_path=guard_log)
            # P2 不设时长硬上限：粗片全部跑完为止，不做时长截断。
            try:
                p1_match = None if handoff_mode else build_rounds_from_rough(
                    require_path(paths.get("p1_rough_segments_json"), "paths.p1_rough_segments_json"),
                    str(paths.get("map_name", "Unknown")),
                )
                if p1_match is not None:
                    # 自动线出口文件 rounds.json 由入口从内存包写出，不再是
                    # Coarse Slicing 的阶段产物（spec 1.2 例外表）。
                    write_auto_entry_rounds(
                        p1_match,
                        rounds_path=require_path(paths.get("rounds_json"), "paths.rounds_json"),
                        clip_dir=resolve_path(paths.get("clip_dir")),
                    )
                run_phase2(
                    match=p1_match,
                    output_path=rounds_p2,
                    config_path=config_path,
                    semantic_output_path=semantic_p2,
                    progress_sink=lambda completed, total, unit, detail: _cb(
                        callbacks, "on_stage_progress", "phase2", completed, total, unit, detail,
                    ),
                    p2_list_output_path=p2_list,
                    evidence_dir=context.diagnostics_dir / "p2" if debug_mode else None,
                    yolo_data_output_path=yolo_data_out,
                    p2_selection_path=p2_selection_path,
                    p2_handoff_output_path=p2_handoff_path,
                    dem_data_rounds_output_path=dem_data_rounds,
                )
                if handoff_mode:
                    # 清单模式：主线为空但区间账完整也是有效交付；DEM 快照与 handoff 同批发布。
                    # 不再要求旧三份主产物，也不让 runner 补写它们。
                    p2_outputs = [p2_handoff_path, dem_data_rounds]
                    require_outputs("phase2", p2_outputs)
                else:
                    p2_outputs = [
                        require_path(paths.get("rounds_json"), "paths.rounds_json"),
                        rounds_p2, semantic_p2, p2_list,
                    ]
                    require_outputs("phase2", p2_outputs)
                    validate_phase2_publishable(rounds_p2, semantic_path=semantic_p2)
                context.checkpoint("phase2")
                _cb(
                    callbacks,
                    "on_stage_done",
                    "phase2",
                    p2_outputs,
                )
            finally:
                _call_gpu_guard("resume", use_gpu_guard, log_path=guard_log)

        p3b = _phase3_enabled(phases)
        # direct 链规则 A→B
        # 进程内直调，与子进程编排同规则；windowed 兜底链沿用 neutral 输入
        # （P3 无本地服务）。
        p3a_direct = (
            _pipeline_mode(config) == "direct_round_v1"
            and _phase_enabled(phases, "phase3a_semantic", "phase3_semantic", True)
        )
        if p3b or p3a_direct:
            context.current_stage = "phase3b"
            _cb(callbacks, "on_stage_start", "phase3b")
            _call_gpu_guard("release", use_gpu_guard, log_path=guard_log)
            try:
                if _pipeline_mode(config) == "direct_round_v1":
                    if p3a_direct:
                        from sbmachine.commentary.facts.rule_facts import run_phase3a_rule_facts

                        rule_facts_path = require_path(
                            paths.get("rounds_with_rule_facts_json"), "paths.rounds_with_rule_facts_json"
                        )
                        _remove_file(rule_facts_path)
                        handoff_path = _workbench_p2_handoff_path(paths)
                        run_phase3a_rule_facts(
                            handoff_path=handoff_path,
                            output_path=rule_facts_path,
                            config_path=config_path,
                            progress_sink=lambda completed, total, unit, detail: _cb(
                                callbacks, "on_stage_progress", "phase3a", completed, total, unit, detail,
                            ),
                        )
                        context.checkpoint("phase3a")
                        _cb(callbacks, "on_stage_done", "phase3a", [rule_facts_path])
                    if p3b:
                        from sbmachine.commentary.style.style import run_phase3b_direct

                        rule_facts_input = require_path(
                            paths.get("rounds_with_rule_facts_json"), "paths.rounds_with_rule_facts_json"
                        )
                        draft = require_path(paths.get("llmb_draft_package_json"), "paths.llmb_draft_package_json")
                        _remove_file(draft)
                        run_phase3b_direct(
                            rounds_p2_path=rule_facts_input,
                            output_draft_path=draft,
                            config_path=config_path,
                            progress_sink=lambda completed, total, unit, detail: _cb(
                                callbacks, "on_stage_progress", "phase3b", completed, total, unit, detail,
                            ),
                        )
                        try:
                            from sbmachine.pipeline.preflight import validate_llmb_draft_package_v5
                            validate_llmb_draft_package_v5(draft)
                        except ImportError:
                            payload = json.loads(draft.read_text(encoding="utf-8"))
                            if payload.get("contract") != "llmb_draft_package_v5" or payload.get("pipeline_mode") != "direct_round_v1":
                                raise RuntimeError("phase3b produced a non-direct_round_v1 draft package")
                        context.checkpoint("phase3b")
                        _cb(callbacks, "on_stage_done", "phase3b", [draft])
            finally:
                _call_gpu_guard("resume", use_gpu_guard, log_path=guard_log)

        if phases.get("phase3c_render", False):
            # C 出口为内容选项包（commentary_content_options_v1）——
            # 编排/估时/槽位整体后移 P4A，旧计划包退役。
            context.current_stage = "phase3c"
            _cb(callbacks, "on_stage_start", "phase3c")
            draft_pkg = require_path(paths.get("llmb_draft_package_json"), "paths.llmb_draft_package_json")
            options_pkg = require_path(paths.get("commentary_content_options_json"), "paths.commentary_content_options_json")
            _remove_file(options_pkg)
            try:
                run_phase3c(
                    draft_package_path=draft_pkg,
                    output_render_path=options_pkg,
                    config_path=config_path,
                    progress_sink=lambda completed, total, unit, detail: _cb(
                        callbacks, "on_stage_progress", "phase3c", completed, total, unit, detail,
                    ),
                )
                # C 出口合同核对（内容选项 v1）
                validate_content_options_package(options_pkg)
                context.checkpoint("phase3c")
                _cb(callbacks, "on_stage_done", "phase3c", [options_pkg])
            finally:
                _call_gpu_guard("resume", use_gpu_guard, log_path=guard_log)

        if phases.get("phase4a_synthesize", False):
            # P4A R 层入口（多容器模式同接线）——内容选项包 → 渲染包 v4。
            context.current_stage = "phase4a"
            _cb(callbacks, "on_stage_start", "phase4a")
            options_pkg = require_path(paths.get("commentary_content_options_json"), "paths.commentary_content_options_json")
            render_pkg = require_path(paths.get("commentary_render_package_json"), "paths.commentary_render_package_json")
            _remove_file(render_pkg)
            from sbmachine.media.synthesize import synthesize_content_options as run_phase4a

            # P4A 入口合同核对（内容选项 v1；覆盖 A-only 读取磁盘包）
            validate_content_options_package(options_pkg, stage="phase4a")

            try:
                mgr.up_one("audio_service")
                with FileLock(PACKAGE_ROOT / "output" / ".sovits.lock"):
                    stage_summaries["phase4a"] = run_phase4a(
                        options_path=options_pkg,
                        output_render_path=render_pkg,
                        config=config,
                        progress_sink=lambda completed, total, unit, detail: _cb(
                            callbacks, "on_stage_progress", "phase4a", completed, total, unit, detail,
                        ),
                    )
                # 出口核对 v4/v5：原状态保留，partial/source_only 须真实单元与独立审计
                validate_render_package(render_pkg)
                if Path(render_pkg).is_file():
                    try:
                        _pkg_data = json.loads(Path(render_pkg).read_text(encoding="utf-8"))
                    except Exception:
                        _pkg_data = {}
                    if isinstance(_pkg_data, dict) and _pkg_data.get("contract") == "commentary_render_package_v4":

                        validate_render_package_v4_against_content_options(render_pkg, options_pkg, stage="phase4a")

                    elif isinstance(_pkg_data, dict) and _pkg_data.get("contract") == "commentary_render_package_v5":
                        validate_render_package_v5_against_final_script(render_pkg, options_pkg, stage="phase4a")
                context.checkpoint("phase4a")
                _cb(callbacks, "on_stage_done", "phase4a", [render_pkg])
            finally:
                mgr.down_one("audio_service")
                _call_gpu_guard("resume", use_gpu_guard, log_path=guard_log)

        if phases.get("phase4b_mux", False):
            # p4r W4：P4B 混流（发布包→round_XXX.mp4）。纯 ffmpeg，无 TTS。
            context.current_stage = "phase4b"
            _cb(callbacks, "on_stage_start", "phase4b")
            render_pkg = require_path(paths.get("commentary_render_package_json"), "paths.commentary_render_package_json")
            from sbmachine.media.mux import mux_rounds as run_phase4b

            # 与子进程路径同源：P4 消费 P2 交付记录（spec v2 §8.3）。
            match = _load_match_for_mux(rounds_p2)
            try:
                phase4b_result = run_phase4b(
                    render_path=render_pkg,
                    match=match,
                    config=config,
                    progress_sink=lambda completed, total, unit, detail: _cb(
                        callbacks, "on_stage_progress", "phase4b", completed, total, unit, detail,
                    ),
                )
                stage_summaries["phase4b"] = _finish_phase4b(context, phase4b_result, config, callbacks)
            finally:
                _call_gpu_guard("resume", use_gpu_guard, log_path=guard_log)

        return stage_summaries
    finally:
        mgr.down_all()


# 多容器模式 → _run_phases_multi_container。
# 单容器模式 → _run_phases_subprocess。
