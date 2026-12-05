"""Phase3b 成稿定向修订子进程入口：既有 B 包 → 定向修订 → 修订后 B 包。

用法：python -B -m sbmachine.phase3b_revise_cli --config config.yaml
        [--draft B.json] [--output B.revised.json] [--report revision-report.json]

只做「按 legal 空档的定向修订」，不重生成整场：原候选、事实与请求都从既有 B 包读回。
修订后仍走现有 P3C（editor=off）出 C，再由 P3C 写正式 legal 覆盖账。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from sbmachine.common import load_config, require_path
from sbmachine.commentary.style.draft_revision import revise_draft_package


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--draft", help="B 包路径；缺省取 config paths.llmb_draft_package_json")
    parser.add_argument("--output", help="修订后 B 包路径；缺省取 paths.llmb_draft_package_json 的 .revised.json")
    parser.add_argument("--report", help="修订账输出路径")
    args = parser.parse_args()

    config_path = require_path(args.config, "--config")
    config = load_config(config_path)
    paths = config.get("paths", {})
    draft = Path(args.draft) if args.draft else require_path(
        paths.get("llmb_draft_package_json", "output/sbmachine/llmb_draft_package.json"),
        "paths.llmb_draft_package_json",
    )
    output = Path(args.output) if args.output else draft.with_suffix(".revised.json")
    report_path = Path(args.report) if args.report else None
    report = revise_draft_package(
        draft_package_path=draft, output_draft_path=output,
        config_path=config_path, report_path=report_path,
    )
    print(json.dumps({
        "initial": report["initial"], "final": report["final"],
        "stop_reason": report["stop_reason"], "calls": report["calls"],
        "nominal_speech_sec": report["nominal_speech_sec"],
        "output": str(output),
    }, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
