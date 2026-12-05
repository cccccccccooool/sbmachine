"""Phase3c（LLM-C 独立阶段）子进程入口：加载 → 运行 → 退出。

用法：python -m sbmachine.phase3c_cli --config config/ [--dry-run]
对齐 sbmachine/phase_tts.py 的子进程模式；产物按输入合同版本输出 v1 或 v2。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from sbmachine.common import load_config, require_debug_output, require_path
from sbmachine.commentary.editing.llmc import run_phase3c
from sbmachine.pipeline.preflight import preflight_config, require_outputs
from sbmachine.runtime.events import ProgressEventWriter


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--editor", choices=("off", "round", "match"))
    parser.add_argument("--progress-events")
    parser.add_argument("--progress-run-id")
    args = parser.parse_args()

    config_path = require_path(args.config, "--config")
    config = load_config(config_path)
    if args.editor is not None:
        config.setdefault("semantic", {}).setdefault("phase3c", {})["editor"] = args.editor
    paths = config.get("paths", {})

    if args.dry_run:
        report = preflight_config(config, root=PACKAGE_ROOT, only={"phase3c"})
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0 if report["config_valid"] else 2

    writer = (
        ProgressEventWriter(Path(args.progress_events), run_id=args.progress_run_id)
        if args.progress_events and args.progress_run_id else None
    )
    def progress_sink(completed, total, unit, detail):
        if writer is not None:
            writer.emit(event="stage_progress", stage="phase3c", completed=completed, total=total, unit=unit, detail=detail)

    draft = require_path(paths.get("llmb_draft_package_json", "output/sbmachine/llmb_draft_package.json"), "paths.llmb_draft_package_json")
    # 内容选项合同只走 direct_round_v1；windowed 旧链退役（run_phase3c
    # 入口守卫显式失败）。measure hook 链路随 windowed 旧链保留（守卫后
    # 不可达，死代码清理移交退役清单）。
    output = require_path(paths.get("commentary_content_options_json", "output/sbmachine/commentary_content_options.json"), "paths.commentary_content_options_json")
    require_debug_output(output, "paths.commentary_content_options_json")
    if output.exists():
        output.unlink()
    result = run_phase3c(
        draft_package_path=draft,
        output_render_path=output,
        config_path=config_path,
        progress_sink=progress_sink,
        tts_measure=None,
        editor_override=args.editor,
    )
    if writer is not None:
        writer.emit(event="stage_work_complete", stage="phase3c")
    require_outputs("phase3c", [output])
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print("[phase3c_cli] done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
