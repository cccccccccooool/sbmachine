"""Phase 2：基于 P1 粗切片的识别、纠正与对齐（P2 Reload）。

spec：docs/plan/p2-reload-v4-implementation-spec-20261026.md。

P1 粗片按原视频顺序进入共享观测流（每秒一个观测点，一次解码一次 YOLO，OCR
按通道调度）；局部纠正与时钟在 segment_alignment/clock 中边读边判断，把每个
粗片拆分为互不重叠的细分区间；assembly 只向保留实况区间注入 DEM 事实并导出
三个正式产物。无 hint 的粗片不会被跳过识别；一个片段识别困难时继续其他片段。
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import json
import sys
import time
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

import yaml
from tqdm import tqdm

from sbmachine.common import load_config, resolve_path
from sbmachine.contracts.match import KeyFrame, MatchPackage, YoloData, load_match, save_match
from sbmachine.demo.query import DemoQuery
from sbmachine.perception.assembly import (
    FactProjector,
    ProjectionConfig,
    build_delivery_records,
    build_dem_data_rounds_list,
    build_p2_rounds_list,
    build_semantic_frames,
)
from sbmachine.perception.detection import YoloUiDetector
from sbmachine.perception.p2_exit import evaluate_exit, write_exit_diagnostics
from sbmachine.perception.p2_handoff import build_p2_handoff, write_p2_handoff
from sbmachine.perception.p2_selection import load_p2_selection, validate_selection_context
from sbmachine.perception.observation_sampling import (
    ChannelStats,
    ObservationConfig,
    SegmentObserver,
)
from sbmachine.perception.manual_alignment import ManualAligner
from sbmachine.perception.ocr_core import set_rec_model_path
from sbmachine.perception.roster import RosterOcrBudget
from sbmachine.perception.segment_alignment import (
    AlignmentConfig,
    AlignmentContext,
    finalize_pending_segment,
    seed_round_candidates,
)
from tools.debug.phase2 import DebugWriter


def _load_auto_driver():
    """自动线的唯一惰性分发点：只在自动线被选中时导入 `perception.auto_line`。

    spec 1.1 第 1 条：包外除这一处不 import 本包，故导入写在函数体内，且只在
    自动分支（`selection is None`）里调用；手工线（`runtime.workbench_line: true`）
    的调用路径到不了这里。删掉本函数与 `run_phase2` 里调用它的四处分支，手工线
    照常运行，`p2_handoff.json` 逐字节不变。
    """
    from sbmachine.perception.auto_line import driver as auto_driver

    return auto_driver


def _apply_ocr_rec_config(yolo_root: dict) -> None:
    """按运行配置装配识别（rec）权重与字典；两条线共用，键缺失则不动引擎。

    配置键 ``yolo.ocr_rec_model_path`` / ``yolo.ocr_rec_keys_path`` 与其它
    HUD/OCR 开关同层。只转发给 ocr 模块的 setter，不猜默认值、不静默回退：
    路径不存在、或引擎已构造后再切换，都由 setter 直接报错。
    """
    value = yolo_root.get("ocr_rec_model_path")
    if value is None or (isinstance(value, str) and not value.strip()):
        return
    keys_value = yolo_root.get("ocr_rec_keys_path")
    keys = None if keys_value is None or (isinstance(keys_value, str) and not keys_value.strip()) else str(keys_value)
    set_rec_model_path(str(value), keys_path=keys)


def _load_competition_rules(path_value) -> dict:
    """读取显式引用的赛制规则；任何缺失或非法输入均留作待核。"""
    result = {
        "status": "unresolved",
        "regular_half_rounds": None,
        "overtime_half_rounds": None,
        "source": None,
        "reason": None,
        "config_path": None,
    }
    if path_value is None or (isinstance(path_value, str) and not path_value.strip()):
        result["reason"] = "missing_config_path"
        return result
    if not isinstance(path_value, str):
        result["reason"] = "invalid_config_path"
        return result
    try:
        rules_path = resolve_path(path_value)
        result["config_path"] = str(rules_path)
        with rules_path.open(encoding="utf-8") as stream:
            rules = yaml.safe_load(stream)
    except FileNotFoundError:
        result["reason"] = "rules_file_not_found"
        return result
    except (OSError, UnicodeError, ValueError):
        result["reason"] = "rules_file_unreadable"
        return result
    except (yaml.YAMLError, RecursionError):
        result["reason"] = "rules_file_invalid_yaml"
        return result
    if not isinstance(rules, dict):
        result["reason"] = "rules_content_not_mapping"
        return result

    errors = []
    source = rules.get("source")
    if source is None or (isinstance(source, str) and not source.strip()):
        errors.append("source_missing")
    elif not isinstance(source, str):
        errors.append("source_invalid")
    else:
        result["source"] = source.strip()
    for key in ("regular_half_rounds", "overtime_half_rounds"):
        value = rules.get(key)
        if value is None:
            errors.append(f"{key}_missing")
        elif isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            errors.append(f"{key}_invalid")
        else:
            result[key] = value
    if errors:
        result["reason"] = ";".join(errors)
    else:
        result["status"] = "ready"
    return result


def should_sample_alignment_ocr(
    time_sec: float,
    start_sec: float,
    end_sec: float,
    *,
    initial_sec: float,
    period_sec: float,
    window_sec: float,
) -> bool:
    """先采样初始窗口，之后每隔一个周期采样一个完整窗口（旧采样规划，保留给
    tools/diagnose_hud_ocr.py 等既有消费者；新 P2 调度见 observations.TimerCadence）。"""
    elapsed = float(time_sec) - float(start_sec)
    if elapsed < 0 or time_sec > end_sec:
        return False
    if elapsed < initial_sec:
        return True
    if period_sec <= 0 or window_sec <= 0:
        return False
    offset = elapsed - initial_sec - period_sec
    if offset < 0:
        return False
    window_offset = offset % period_sec
    return window_offset < window_sec and time_sec + (window_sec - window_offset) <= end_sec + 1e-6


def _device_summary(yolo_config: dict) -> str:
    device = str(yolo_config.get("device", "auto") or "auto")
    if device in ("auto", ""):
        try:
            import torch

            if torch.cuda.is_available():
                name = torch.cuda.get_device_name(0)
                return f"cuda:{name}"
        except Exception:
            pass
        return "cpu"
    return device


def _build_observation_config(yolo_root: dict, sampling_config: dict, p2_config: dict) -> ObservationConfig:
    interval_sec = float(sampling_config.get("phase2_interval_sec", 1.0))
    score_ocr_config = dict(yolo_root.get("score_ocr", {}))
    # p2_local.score_max_calls_per_side 是有界读数的每侧上限（spec v2 §4.3）；
    # _detect_score_ocr 从 score_ocr 配置读取该键，故在此合并生效。
    score_ocr_config["max_calls_per_side"] = int(
        p2_config.get("score_max_calls_per_side", score_ocr_config.get("max_calls_per_side", 4))
    )
    return ObservationConfig(
        interval_sec=interval_sec,
        crop_padding=int(yolo_root.get("crop_padding_px", 4)),
        memory_window_sec=float(p2_config.get("memory_window_sec", 8.0)),
        timer_dense_sec=float(p2_config.get("timer_dense_sec", sampling_config.get("alignment_initial_sec", 10.0))),
        timer_stable_ladder=tuple(p2_config.get("timer_stable_ladder", (2.0, 2.0, 2.0))),
        timer_noregion_ladder=tuple(p2_config.get("timer_noregion_ladder", (5.0, 10.0))),
        score_recheck_sec=float(p2_config.get("score_recheck_sec", 10.0)),
        pov_recheck_sec=float(p2_config.get("pov_recheck_sec", 5.0)),
        score_fail_backoff_sec=tuple(p2_config.get("score_fail_backoff_sec", (1.0, 2.0, 5.0, 10.0))),
        roster_fail_backoff_sec=tuple(p2_config.get("roster_fail_backoff_sec", (2.0, 5.0, 10.0))),
        score_window=int(p2_config.get("score_window", 5)),
        score_min_votes=int(p2_config.get("score_min_votes", 2)),
        score_max_calls_per_side=int(p2_config.get("score_max_calls_per_side", 4)),
        tracked_roi_max_sec=float(p2_config.get("tracked_roi_max_sec", 3.0)),
        compare_height_px=int(p2_config.get("compare_height_px", 32)),
        compare_shift_px=int(p2_config.get("compare_shift_px", 2)),
        compare_diff_threshold=int(p2_config.get("compare_diff_threshold", 24)),
        compare_change_ratio=float(p2_config.get("compare_change_ratio", 0.03)),
        compare_confirm_samples=int(p2_config.get("compare_confirm_samples", 2)),
        timer_ocr_config=dict(yolo_root.get("timer_ocr", {})),
        score_ocr_config=score_ocr_config,
        pov_ocr_config=dict(yolo_root.get("pov_ocr", {})),
        c4_config=dict(yolo_root.get("c4_visual", {})),
        # 补充 Round 来源：缺键时保持空字典，observer 不构造读取器、不检测。
        cluster_round_config=dict(yolo_root.get("cluster_round_text") or {}),
    )


def _build_alignment_config(timer_ocr_config: dict, p2_config: dict, interval_sec: float) -> AlignmentConfig:
    return AlignmentConfig(
        interval_sec=interval_sec,
        residual_tolerance_sec=float(timer_ocr_config.get("residual_tolerance_sec", 2.0)),
        lock_min_samples=int(timer_ocr_config.get("lock_min_samples", 3)),
        jump_backward_sec=float(p2_config.get("jump_backward_sec", 5.0)),
        jump_forward_sec=float(p2_config.get("jump_forward_sec", 8.0)),
        raw_backward_tolerance_sec=float(p2_config.get("raw_backward_tolerance_sec", 3.0)),
        raw_increase_tolerance_sec=float(p2_config.get("raw_increase_tolerance_sec", 3.0)),
        reset_low_sec=float(timer_ocr_config.get("reset_low_sec", 10.0)),
        reset_high_sec=float(timer_ocr_config.get("reset_high_sec", 100.0)),
        reset_confirm_samples=int(timer_ocr_config.get("reset_confirm_samples", 3)),
        freeze_countdown_max_sec=float(p2_config.get("freeze_countdown_max_sec", 25.0)),
        late_round_reset_min_elapsed_sec=float(p2_config.get("late_round_reset_min_elapsed_sec", 50.0)),
        boundary_confirm_samples=int(p2_config.get("boundary_confirm_samples", 2)),
        boundary_window_sec=float(p2_config.get("boundary_window_sec", 4.0)),
        gap_open_after_sec=float(p2_config.get("gap_open_after_sec", 3.0)),
        foreign_recheck_interval_sec=float(p2_config.get("foreign_recheck_interval_sec", 15.0)),
        max_candidate_rounds=int(p2_config.get("max_candidate_rounds", 8)),
        max_rereads_per_suspicion=int(p2_config.get("max_rereads_per_suspicion", 4)),
        relocate_after_conflicts=int(p2_config.get("relocate_after_conflicts", 4)),
        finalize_max_rereads=int(p2_config.get("finalize_max_rereads", 8)),
    )


def _raw_parse_availability(state: dict) -> int:
    """统计本片有多少观测没有原解析快照；恢复动作统一由 finalize 入口执行。"""
    return sum(1 for obs in state["observations"]
               if not isinstance(obs.raw_parse_snapshot, dict) or not obs.raw_parse_snapshot)


def _recompute_segment(state: dict, *, entry_context, demo, config, interval_id_counter,
                       allow_rereads: bool, score_jump_support=(), review_generation=0,
                       segment_finish_secs=(), aligner_cls=None, aligner_kwargs=None,
                       demand_plan=None, cluster_rereads=None) -> None:
    # 原始读数来源按可恢复情况计一版；纯重放不改 revision。
    unavailable = _raw_parse_availability(state)
    state["input_revision"] = int(state.get("input_revision", 0)) + (
        1 if state.get("last_raw_parse_unavailable") not in (None, unavailable) else 0)
    state["last_raw_parse_unavailable"] = unavailable
    state["review_generation"] = int(review_generation)
    state["entry_context"] = entry_context.snapshot()
    aligner_cls = aligner_cls or ManualAligner
    finalize_kwargs = dict(aligner_kwargs or {})
    prepare_sealed = getattr(aligner_cls, "finalize_kwargs", None)
    if prepare_sealed is not None:
        finalize_kwargs.update(prepare_sealed(
            intervals=state["intervals"], score_jump_support=score_jump_support,
            review_generation=int(review_generation), input_revision=int(state["input_revision"]),
            segment_finish_secs=segment_finish_secs,
        ))
    state["intervals"], state["exit_context"] = finalize_pending_segment(
        source_segment_no=state["source_segment_no"], start_sec=state["start_sec"], end_sec=state["end_sec"],
        observations=state["observations"], seed_candidates=state["seed"].candidates,
        seed_sources=state["seed"].sources, legacy_offset=state["seed"].legacy_offset,
        demo=demo, config=config, interval_id_counter=interval_id_counter,
        entry_context=entry_context, intervals=state["intervals"], observer=state["observer"],
        allow_rereads=allow_rereads, aligner_cls=aligner_cls,
        aligner_kwargs=finalize_kwargs, demand_plan=demand_plan, cluster_rereads=cluster_rereads,
    )
    diagnostics = state["intervals"][0].diagnostics or {}
    state["ui_gaps"] = diagnostics.get("ui_gaps", [])
    state["alignment_notes"] = diagnostics.get("alignment_notes", {})


def run_phase2(
    *,
    rounds_path: Path | None = None,
    match: MatchPackage | None = None,
    output_path: Path,
    config_path: Path,
    video_path: Path | None = None,
    dry_run: bool = False,
    debug_dir: Path | None = None,
    semantic_output_path: Path | None = None,
    progress_sink=None,
    p2_list_output_path: Path | None = None,
    evidence_dir: Path | None = None,
    yolo_data_output_path: Path | None = None,
    p2_selection_path: Path | None = None,
    p2_handoff_output_path: Path | None = None,
    dem_data_rounds_output_path: Path | None = None,
) -> None:
    total_started = time.perf_counter()
    # 看门狗已按用户指令剥离：测试性机制不嵌入生产代码，P2 无内部硬杀期限，
    # 卡慢由识别层自行收束。
    config = load_config(config_path)
    competition_rules = _load_competition_rules(config.get("demo", {}).get("competition_rules_path"))
    print(f"[phase2] competition_rules {json.dumps(competition_rules, ensure_ascii=True)}", flush=True)
    selection = load_p2_selection(p2_selection_path) if p2_selection_path is not None else None
    if match is None:
        match = load_match(rounds_path) if rounds_path is not None else MatchPackage(video_path=str(selection.source_video))
    if selection is not None:
        match.rounds = selection.to_match_rounds()
    actual_video = video_path or resolve_path(match.video_path)
    if actual_video is None and not dry_run:
        raise ValueError("video path is required")
    # 旧配置缺新增路径时，沿本次输出目录生成默认路径（spec §9.6）。
    if p2_list_output_path is None:
        p2_list_output_path = output_path.parent / "p2_rounds_list.json"
    if dem_data_rounds_output_path is None:
        dem_data_rounds_output_path = output_path.parent / "dem_data_rounds_list.json"

    yolo_root = config.get("yolo", {})
    auto_driver = None
    if selection is None:
        # 自动线（实验性、不稳定）的分发点之一：本行只在此分支打印，手工线无此行。
        auto_driver = _load_auto_driver()
        print("[phase2] 自动线为实验性、不稳定。", flush=True)
    # 识别权重/字典必须在任何 OCR 使用之前定下来（引擎首次构造即锁定）；
    # 两条线共用同一份装配，配置缺失时 setter 什么也不做。
    _apply_ocr_rec_config(yolo_root)
    yolo_config = yolo_root.get("yolo", {})
    demo_config = config.get("demo", {})
    sampling_config = yolo_root.get("sampling", {})
    p2_config = yolo_root.get("p2_local", {}) or {}
    timer_ocr_config = yolo_root.get("timer_ocr", {})
    pov_ocr_config = yolo_root.get("pov_ocr", {})
    yolo_enabled = bool(yolo_config.get("enabled", True))
    interval_sec = float(sampling_config.get("phase2_interval_sec", 1.0))
    align_config = yolo_root.get("align", {})

    dbg = DebugWriter(debug_dir)
    dbg.open()
    try:
        if dry_run:
            _run_dry(match, output_path, semantic_output_path, yolo_config, yolo_enabled, interval_sec, progress_sink)
            return

        demo = DemoQuery.load(resolve_path(demo_config.get("parsed_dir", "output/demo")) or Path("output/demo"))
        round_meta_by_round: dict[int, dict] = {}
        for round_meta in demo.rounds:
            try:
                key = int(round_meta.get("round_no", 0))
            except (TypeError, ValueError):
                continue
            round_meta_by_round.setdefault(key, round_meta)
        demo_round_numbers = list(round_meta_by_round.keys())
        if selection is not None:
            validate_selection_context(
                selection, config_video=resolve_path(config.get("paths", {}).get("video")), demo=demo)

        if selection is None:
            # seed_round_candidates 的时长匹配输入：正常素材的初始建议（spec §2/§5.1）。
            alignment_results = auto_driver.seed_alignment_results(match, demo, align_config)
        else:
            alignment_results = []

        stats = ChannelStats()
        observation_config = _build_observation_config(yolo_root, sampling_config, p2_config)
        alignment_tuning = _build_alignment_config(timer_ocr_config, p2_config, interval_sec)
        roster_memory: dict = {"verified": False, "diagnostic": None}  # 本场名单全场核验一次
        roster_budget = RosterOcrBudget(baseline_roi_calls=0, normal_ratio=1.0, degraded_extra_ratio=0.2)
        detector = None
        model_init_sec = 0.0
        if yolo_enabled:
            started = time.perf_counter()
            detector = YoloUiDetector(yolo_config)
            model_init_sec = time.perf_counter() - started

        context = AlignmentContext(competition_rules=competition_rules.copy())
        progress = context.confirmed_progress
        interval_id_counter = [1]
        segment_states: list[dict] = []
        roster_diagnostics: dict[int, dict] = {}
        source_records = sorted(match.rounds, key=lambda record: float(record.start_sec))
        # 正向连续性证据：P1 粗片硬边界（相邻粗片交接秒）用于核实外推连续性。
        segment_finish_secs = [float(record.end_sec) for record in source_records[:-1]]
        seeds_by_source = {id(record): result for record, result in zip(match.rounds, alignment_results)}
        for completed, record in enumerate(
            tqdm(source_records, desc="Phase2 segments", unit="seg", file=sys.stdout), start=1
        ):
            result = seeds_by_source.get(id(record))
            entry_context = context.snapshot()
            seed = seed_round_candidates(
                source_segment_no=record.round_no,
                duration_hint=result.demo_round_hint if result is not None else None,
                duration_offset=result.align_offset if result is not None else None,
                demo_rounds=demo_round_numbers,
                confirmed_round=progress.round_no,
            )
            observer = SegmentObserver(
                video_path=actual_video,
                start_sec=float(record.start_sec),
                end_sec=float(record.end_sec),
                detector=detector,
                yolo_enabled=yolo_enabled,
                config=observation_config,
                stats=stats,
                score_channel=(
                    None if selection is not None else auto_driver.make_score_channel(
                        config=observation_config, stats=stats, start_sec=float(record.start_sec))
                ),
                roster_budget=roster_budget,
                roster_min_confidence=float(pov_ocr_config.get("min_confidence", 0.35)),
                debug=dbg,
                roster_memory=roster_memory,
            )
            aligner_kwargs = {
                "source_segment_no": record.round_no,
                "start_sec": float(record.start_sec),
                "end_sec": float(record.end_sec),
                "seed": seed,
                "demo": demo,
                "entry_context": entry_context,
                "observer": observer,
                "config": alignment_tuning,
                "interval_id_counter": interval_id_counter,
            }
            if selection is not None:
                aligner = ManualAligner(forced_round_no=record.demo_round_hint, **aligner_kwargs)
            else:
                aligner_kwargs["segment_finish_secs"] = segment_finish_secs
                aligner = auto_driver.AutoAligner(**aligner_kwargs)
            seg_read_start = len(stats.ocr_reads)
            seg_observations = []
            for observation in observer.iterate():
                aligner.observe(observation)
                seg_observations.append(observation)
            intervals = aligner.finish()
            context = aligner.exit_context
            progress = context.confirmed_progress
            seg_observations = aligner.observations()
            segment_states.append({
                "source_segment_no": int(record.round_no),
                "start_sec": float(record.start_sec),
                "end_sec": float(record.end_sec),
                "seed": seed,
                "observer": observer,
                "observations": seg_observations,
                "intervals": intervals,
                "aligner": aligner,
                "entry_context": entry_context,
                "exit_context": context.snapshot(),
                "ui_gaps": aligner.gap_diagnostics(),
                "alignment_notes": aligner.alignment_notes(),
                "ocr_reads": stats.ocr_reads[seg_read_start:],
                "aligner_cls": type(aligner),
                "aligner_kwargs": ({"forced_round_no": record.demo_round_hint}
                                   if selection is not None else None),
                "demand_plan": None if selection is not None else auto_driver._finalize_demands,
                "cluster_rereads": None if selection is not None else auto_driver.cluster_rereads,
            })
            roster_diagnostics[int(record.round_no)] = observer.roster_diagnostic()
            observer.memory.clear()
            if progress_sink is not None:
                try:
                    progress_sink(completed, len(match.rounds), "segment", None)
                except Exception:
                    pass

        # 从最早入口依次收束；前片修订立即传给后片，正常回看不重复开启 OCR。
        # 遍次编号只用于留痕区分"同一片第几次可信重解"，不参与任何资格判断。
        context = AlignmentContext(competition_rules=competition_rules.copy())
        for state in segment_states:
            _recompute_segment(state, entry_context=context, demo=demo, config=alignment_tuning,
                               interval_id_counter=interval_id_counter, allow_rereads=True,
                               review_generation=1, segment_finish_secs=segment_finish_secs,
                               aligner_cls=state["aligner_cls"],
                               aligner_kwargs=state["aligner_kwargs"],
                               demand_plan=state["demand_plan"],
                               cluster_rereads=state["cluster_rereads"])
            context = state["exit_context"].snapshot()
        if selection is None:
            # 自动线的分发点之二：邻钟回填、复核第 2/3 遍、段号重排与实钟复判。
            all_intervals, live_clock_rechecks, context = auto_driver.run_auto_passes(
                segment_states=segment_states, demo=demo, config=alignment_tuning,
                interval_id_counter=interval_id_counter,
                segment_finish_secs=segment_finish_secs, context=context,
                recompute_segment=_recompute_segment)
        else:
            all_intervals = [item for state in segment_states for item in state["intervals"]]
            live_clock_rechecks = []
        progress = context.confirmed_progress
        stats_summary = stats.summary()
        # 诊断（spec v2 §8.2）：按来源粗片附加真实读数、缺框区间与选择原因。
        for state in segment_states:
            diagnostics = {
                "ocr_reads": [read for read in stats.ocr_reads
                              if state["start_sec"] - 1e-5 <= float(read.get("video_time", -1)) < state["end_sec"]],
                "ui_gaps": state["ui_gaps"],
                "alignment_notes": state["alignment_notes"],
                "competition_rules": competition_rules,
                "live_clock_rechecks": [item for item in live_clock_rechecks
                                         if any(int(r["source_segment_no"]) == int(state["source_segment_no"])
                                                for r in item["reviews"])],
                # 补充 Round 来源的触发/检测/读取统计（与 OCR actual_calls 分开记）。
                "cluster_round_stats": {
                    key: value for key, value in stats_summary.items()
                    if key.startswith("cluster_round_") or key in {
                        "cluster_round_yolo_sec", "ocr_cluster_round_text_sec"}
                },
            }
            for item in state["intervals"]:
                item.diagnostics = diagnostics

        # DEM 注入与产物写出（spec §8-9）。
        # P2 出口（核＋补）：接在投影及装配前，只生成副本与诊断；不改
        # segment_states、原钟或进度。P1 粗片边界沿原匹配记录顺序给出。
        p1_ranges = [(float(record.start_sec), float(record.end_sec)) for record in match.rounds]
        demo_rounds_payload = [dict(round_meta) for round_meta in demo.rounds]
        exit_report = evaluate_exit(all_intervals, demo_rounds_payload, p1_ranges)
        # 清单模式出口只诊断矛盾，不撤段、不改交付口径。
        if selection is not None:
            exit_report["mode"] = "manual_selection_diagnostic_only"
            exit_report["withdrawals_applied"] = []
            exit_report["selection"] = {
                "path": str(selection.path),
                "source_video": str(selection.source_video),
                "segments": [
                    {
                        "segment_id": segment.selection_index,
                        "round_no": segment.round_no,
                        "selection_origin": segment.origin,
                        "start_sec": segment.start_sec,
                        "end_sec": segment.end_sec,
                    }
                    for segment in selection.segments
                ],
            }
        inject_started = time.perf_counter()
        projector = FactProjector(demo, ProjectionConfig(
            spectator_min_frames=int(pov_ocr_config.get("spectator_min_frames", 3)),
            pov_match_min_score=float(pov_ocr_config.get("min_match_score", 0.6)),
            interval_sec=interval_sec,
        ))
        frames_by_interval: dict[int, list[dict]] = {}
        for interval in all_intervals:
            if interval.playback == "mainline" and interval.clock is not None and interval.demo_round_no is not None:
                frames_by_interval[interval.segment_id] = projector.project(interval)
        records, yolo_data = build_delivery_records(
            intervals=all_intervals,
            frames_by_interval=frames_by_interval,
            round_meta_by_round=round_meta_by_round,
            yolo_model=str(yolo_config.get("model_path", "")),
            yolo_enabled=yolo_enabled,
            sample_interval_sec=interval_sec,
            stats_summary=stats_summary,
            roster_diagnostics=roster_diagnostics,
            max_gap_sec=1.25,
            # 清单模式按人工清单的分组号产出主线记录：同一回合的多段合成一条；
            # 自动模式传 None，保持逐段顺序编号。
            delivery_groups=(selection.delivery_group_by_source_round()
                             if selection is not None else None),
        )
        semantic_rounds = build_semantic_frames(
            records=records,
            intervals=all_intervals,
            frames_by_interval=frames_by_interval,
            demo=demo,
            round_meta_by_round=round_meta_by_round,
        )
        # 投影帧按投影时的 segment_id 登记；清单重编号会覆盖它，DEM payload
        # 必须在重编号前基于同一组区间和投影计算，否则按新段号查键全部落空。
        dem_data_rounds_list = build_dem_data_rounds_list(
            video_path=match.video_path,
            intervals=all_intervals,
            frames_by_interval=frames_by_interval,
            demo=demo,
            round_meta_by_round=round_meta_by_round,
        )
        if selection is not None:
            # 清单模式的段号、源段号按清单全局段序钉死，便于回溯 (局号, 段序)。
            if len(all_intervals) != len(selection.segments):
                raise ValueError(
                    f"p2-selection: 清单模式区间数异常，期望 {len(selection.segments)}，实际 {len(all_intervals)}")
            origins = selection.origin_by_source_round()
            for segment, interval in zip(selection.segments, all_intervals):
                interval.segment_id = segment.selection_index
                interval.source_segment_no = segment.selection_index
                manual = interval.evidence.setdefault("manual_selection", {})
                manual["selection_origin"] = origins[segment.selection_index]
                manual["round_no"] = segment.round_no
                interval.evidence["p2_exit"] = {
                    "mode": "diagnostic_only", "withdrawals_detected": len(exit_report.get("withdrawals") or []),
                }
                interval.diagnostics = {
                    **(interval.diagnostics or {}),
                    "selection_origin": origins[segment.selection_index],
                    "p2_exit_mode": "diagnostic_only",
                }
        p2_rounds_list = build_p2_rounds_list(all_intervals)
        yolo_payload = {"rounds": [{"round_no": record.round_no,
                             "_phase2_yolo": yolo_data.get(record.round_no, {})}
                            for record in records]}
        out_match = MatchPackage(video_path=match.video_path, map_name=match.map_name, rounds=records)
        if selection is not None and p2_handoff_output_path is not None:
            write_p2_handoff(p2_handoff_output_path, build_p2_handoff(
                selection=selection,
                video_path=str(actual_video),
                p2_list=p2_rounds_list,
                yolo_payload=yolo_payload,
                semantic_rounds=semantic_rounds,
                demo_rounds=demo_rounds_payload,
                exit_report=exit_report,
            ))
            _write_json(dem_data_rounds_output_path, dem_data_rounds_list)
        if selection is None:
            # 自动线的分发点之三：自动线出口四件套的写出（按用户裁决维持原状）。
            auto_driver.write_auto_exit_outputs(
                write_json=_write_json,
                output_path=output_path,
                semantic_output_path=semantic_output_path,
                p2_list_output_path=p2_list_output_path,
                out_match=out_match,
                semantic_rounds=semantic_rounds,
                p2_rounds_list=p2_rounds_list,
            )
        elif p2_handoff_output_path is None:
            # 清单模式且未给 handoff 输出路径：旧行为逐字保留在共享侧。
            save_match(output_path, out_match)
            if semantic_output_path is not None:
                _write_json(semantic_output_path, semantic_rounds)
            _write_json(p2_list_output_path, p2_rounds_list)
        if evidence_dir is not None:
            _write_json(evidence_dir / "p2_rounds_list.debug.json",
                        [interval.to_list_json(debug=selection is None) for interval in all_intervals])
            write_exit_diagnostics(exit_report, evidence_dir / "p2_exit_diagnostics.json")
        if yolo_data_output_path is not None:
            _write_json(
                yolo_data_output_path,
                yolo_payload,
            )
        inject_write_sec = time.perf_counter() - inject_started
        total_sec = time.perf_counter() - total_started

        # P2 汇总（spec §7.3）：视频时长、P1 保留总时长、硬件设备、总耗时、各环节
        # 耗时与各 OCR 通道调用次数；耗时超过目标时交付结果和原因，不停止产出。
        p1_kept_sec = sum(float(r.end_sec) - float(r.start_sec) for r in match.rounds)
        mainline_count = sum(1 for item in all_intervals if item.playback == "mainline")
        # 伪局过滤：解析器可能把赛后残留记成一局（start/end tick 全 0、
        # 无 winner），不进覆盖统计也不进候选（本素材实测第 23 局即此类）。
        real_round_numbers = [
            number for number in demo_round_numbers
            if int((round_meta_by_round.get(number) or {}).get("end_tick") or 0) > 0
        ]
        round_coverage = [{
            "demo_round_no": round_no,
            "mainline_ranges": [[item.start_sec, item.end_sec] for item in all_intervals
                                if item.demo_round_no == round_no and item.playback == "mainline"],
            "undelivered_ranges": [{"start_sec": item.start_sec, "end_sec": item.end_sec, "reason": item.reason,
                                    "playback": item.playback} for item in all_intervals
                                   if item.demo_round_no == round_no and item.playback != "mainline"],
        } for round_no in sorted(real_round_numbers)]
        for coverage in round_coverage:
            if not coverage["mainline_ranges"]:
                coverage["reason"] = "no_usable_mainline_mapping"
        summary = {
            "video_duration_sec": stats.video_duration_sec,
            "p1_kept_total_sec": round(p1_kept_sec, 3),
            "device": _device_summary(yolo_config),
            "total_sec": round(total_sec, 3),
            "model_init_sec": round(model_init_sec, 3),
            "inject_write_sec": round(inject_write_sec, 3),
            "segments_total": len(all_intervals),
            "segments_mainline": mainline_count,
            "delivery_records": len(records),
            "delivery_status": "incomplete" if not records or any(item.playback == "uncertain" for item in all_intervals) else "available",
            "performance_target_sec": 900,
            "round_coverage": round_coverage,
            "confirmed_progress": {"round_no": progress.round_no, "tick": progress.tick, "source": progress.source},
            "live_clock_rechecks": live_clock_rechecks,
            "competition_rules": competition_rules,
            "channels": stats_summary,
        }
        print(f"[phase2] summary {json.dumps(summary, ensure_ascii=False)}", flush=True)
    finally:
        dbg.close()


def _run_dry(match, output_path, semantic_output_path, yolo_config, yolo_enabled, interval_sec, progress_sink) -> None:
    """dry-run：只走 JSON 链路自检，不调任何模型（与旧口径一致）。"""
    import json

    for completed, round_record in enumerate(match.rounds, start=1):
        round_record.phase2_yolo = YoloData(
            key_frames=[KeyFrame(
                time_sec=round(round_record.start_sec, 3),
                gate_reason="dry_run",
                yolo_tags=["dry_run"],
                has_frame=False,
            )],
            yolo_required=yolo_enabled,
            yolo_model=str(yolo_config.get("model_path", "")),
            sample_interval_sec=interval_sec,
        )
        if progress_sink is not None:
            try:
                progress_sink(completed, len(match.rounds), "round", None)
            except Exception:
                pass
    save_match(output_path, match)
    if semantic_output_path is not None:
        _write_json(semantic_output_path, [
            {"round_no": record.round_no, "frames": []} for record in match.rounds
        ])


def _write_json(path: Path, payload) -> None:
    import json

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
