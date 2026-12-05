"""第二阶段（YOLO / 时间线处理）子进程入口。"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from sbmachine.common import load_config, require_debug_output, require_path, resolve_path
from sbmachine.demo.preprocessing import write_auto_entry_rounds
from sbmachine.demo.preprocessing import build_rounds_from_rough
from sbmachine.perception.runner import run_phase2
from sbmachine.runtime.events import ProgressEventWriter
from sbmachine.pipeline.preflight import preflight_config, require_outputs


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--p2-debug-dir", type=Path)
    parser.add_argument("--p2-selection", type=Path)
    parser.add_argument("--p2-handoff-output", type=Path)
    parser.add_argument("--dem-data-rounds-output", type=Path)
    parser.add_argument("--progress-events")
    parser.add_argument("--progress-run-id")
    args = parser.parse_args()
    config_path = require_path(args.config, "--config")
    config = load_config(config_path)
    paths = config.get("paths", {})
    if args.dry_run:
        report = preflight_config(config, root=PACKAGE_ROOT, only={"phase2"})
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0 if report["config_valid"] else 2
    if args.p2_handoff_output is not None and args.p2_selection is None:
        raise SystemExit("--p2-handoff-output requires --p2-selection")
    handoff_mode = args.p2_selection is not None and args.p2_handoff_output is not None
    dem_data_rounds_out = None
    if handoff_mode:
        dem_data_rounds_out = (
            args.dem_data_rounds_output
            or (args.p2_handoff_output.parent / "dem_data_rounds_list.json")
        )
    # 自动线入口读 P1 单文件交接，用同一 builder 在内存里组 match 包；
    # `paths.rounds.json` 只作为自动线出口保留，不再是输入。
    p1_match = None if handoff_mode else build_rounds_from_rough(
        require_path(paths.get("p1_rough_segments_json"), "paths.p1_rough_segments_json"),
        str(paths.get("map_name", "Unknown")),
    )
    rounds_p2 = require_path(paths.get("rounds_with_yolo_json", "output/sbmachine/rounds_with_yolo.json"), "paths.rounds_with_yolo_json")
    semantic_p2 = require_path(
        paths.get("rounds_with_yolo_semantic_json", "output/sbmachine/rounds_with_yolo_semantic.json"),
        "paths.rounds_with_yolo_semantic_json",
    )
    p2_list = require_path(
        paths.get("p2_rounds_list_json") or (rounds_p2.parent / "p2_rounds_list.json"),
        "paths.p2_rounds_list_json",
    )
    # 自动线出口文件 rounds.json：由入口从内存包写出（spec 1.2 例外表），
    # 不再是 Coarse Slicing 的阶段产物；可选粗片导出随这份出口一起走。
    entry_rounds = None if handoff_mode else require_path(
        paths.get("rounds_json"), "paths.rounds_json")
    yolo_data_out = args.p2_debug_dir / "yolo_data.json" if args.p2_debug_dir and bool((config.get("yolo") or {}).get("debug_yolo_data", False)) else None
    writer = (
        ProgressEventWriter(Path(args.progress_events), run_id=args.progress_run_id)
        if args.progress_events and args.progress_run_id else None
    )
    def progress_sink(completed, total, unit, detail):
        if writer is not None:
            writer.emit(event="stage_progress", stage="phase2", completed=completed, total=total, unit=unit, detail=detail)
    require_debug_output(rounds_p2, "paths.rounds_with_yolo_json")
    if rounds_p2.exists() and not handoff_mode:
        rounds_p2.unlink()
    if semantic_p2.exists() and not handoff_mode:
        semantic_p2.unlink()
    if p2_list.exists() and not handoff_mode:
        p2_list.unlink()
    if args.p2_handoff_output is not None and args.p2_handoff_output.exists():
        args.p2_handoff_output.unlink()
    if dem_data_rounds_out is not None and dem_data_rounds_out.exists():
        dem_data_rounds_out.unlink()
    if yolo_data_out is not None and yolo_data_out.exists():
        yolo_data_out.unlink()
    if entry_rounds is not None:
        write_auto_entry_rounds(
            p1_match,
            rounds_path=entry_rounds,
            clip_dir=resolve_path(paths.get("clip_dir")),
        )
    run_phase2(
        match=p1_match,
        output_path=rounds_p2,
        config_path=config_path,
        semantic_output_path=semantic_p2,
        progress_sink=progress_sink,
        p2_list_output_path=p2_list,
        evidence_dir=args.p2_debug_dir,
        yolo_data_output_path=yolo_data_out,
        p2_selection_path=args.p2_selection,
        p2_handoff_output_path=args.p2_handoff_output,
        dem_data_rounds_output_path=dem_data_rounds_out,
    )
    if writer is not None:
        writer.emit(event="stage_work_complete", stage="phase2")
    if handoff_mode:
        require_outputs("phase2", [args.p2_handoff_output, dem_data_rounds_out])
    else:
        require_outputs("phase2", [entry_rounds, rounds_p2, semantic_p2, p2_list])
    print("[phase_yolo] done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
