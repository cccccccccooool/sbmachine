"""阶段产物契约校验器 + CLI 体检入口。

只保留与当前链对得上的两条：demo 解析产物、P2 看画面语义产物。
phase3b/phase4 的默认体检文件名与当前链（llmb_draft_package /
commentary_content_options / commentary_render_package）不符，已随退役链删除。

用法：
    python -m tests.contracts demo --file output/demo/rounds.json
    python -m tests.contracts phase2 --file output/sbmachine/rounds_with_yolo.json
    python -m tests.contracts all --output-dir output/sbmachine/
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable

from sbmachine.pipeline.stage_contracts import validate_demo_artifacts, validate_vision_timeline

Validator = Callable[[Any], list[str]]

STAGE_VALIDATORS: dict[str, Validator] = {
    "demo": validate_demo_artifacts,
    "phase2": validate_vision_timeline,
}

DEFAULT_STAGE_FILES = {
    "phase2": "rounds_with_yolo.json",
}


def load_json(path: Path) -> Any:
    if path.suffix == ".jsonl":
        return [
            json.loads(line)
            for line in path.read_text(encoding="utf-8-sig").splitlines()
            if line.strip()
        ]
    return json.loads(path.read_text(encoding="utf-8-sig"))


def validate_stage(stage: str, payload: Any, **kwargs) -> list[str]:
    return STAGE_VALIDATORS[stage](payload, **kwargs)


def validate_output_dir(output_dir: Path) -> dict[str, list[str]]:
    report: dict[str, list[str]] = {}
    demo_dir = output_dir / "demo"
    if demo_dir.exists():
        report["demo"] = validate_demo_artifacts(_load_demo_dir(demo_dir))
    for stage, filename in DEFAULT_STAGE_FILES.items():
        path = output_dir / filename
        if path.exists():
            payload = load_json(path)
            if stage == "phase2":
                semantic_path = output_dir / "rounds_with_yolo_semantic.json"
                semantic = load_json(semantic_path) if semantic_path.exists() else None
                report[stage] = validate_stage(stage, payload, semantic=semantic)
            else:
                report[stage] = validate_stage(stage, payload)
        else:
            report[stage] = [f"missing {filename}"]
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate sbmachine stage JSON contracts.")
    parser.add_argument("stage", choices=[*STAGE_VALIDATORS.keys(), "all"])
    parser.add_argument("--file", type=Path, help="single artifact JSON/JSONL file")
    parser.add_argument("--output-dir", type=Path, help="pipeline output directory")
    args = parser.parse_args(argv)

    if args.stage == "all":
        if not args.output_dir:
            parser.error("all requires --output-dir")
        report = validate_output_dir(args.output_dir)
    else:
        if args.file:
            report = {args.stage: validate_stage(args.stage, load_json(args.file))}
        elif args.output_dir and args.stage == "demo":
            report = {"demo": validate_demo_artifacts(_load_demo_dir(args.output_dir))}
        else:
            parser.error("stage validation requires --file")

    has_errors = False
    for stage, errors in report.items():
        if errors:
            has_errors = True
            print(f"[FAIL] {stage}")
            for error in errors:
                print(f"  - {error}")
        else:
            print(f"[OK] {stage}")
    return 1 if has_errors else 0


def _load_demo_dir(path: Path) -> dict[str, Any]:
    return {
        "rounds": load_json(path / "rounds.json") if (path / "rounds.json").exists() else [],
        "kills": load_json(path / "kills.json") if (path / "kills.json").exists() else [],
        "grenades": load_json(path / "grenades.json") if (path / "grenades.json").exists() else [],
        "roster": load_json(path / "roster.json") if (path / "roster.json").exists() else [],
    }


if __name__ == "__main__":
    raise SystemExit(main())
