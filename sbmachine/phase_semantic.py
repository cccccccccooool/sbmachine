"""phase3a + phase3b 子进程入口。两者在同一进程运行（a→b 共享模型加载），然后退出。

用法：python -m sbmachine.phase_semantic --config config/ [--dry-run]

direct_round_v1 模式（semantic.cloud_pipeline_mode）：规则 A（P3A 确定性事实
构建，phase3a_rule_facts）先产出 rounds_with_rule_facts.json，B 再消费它产出
llmb_draft_package_v5（无 LLM-A、无 neutral、无 commentary）。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from sbmachine.common import load_config, require_debug_output, require_path, resolve_path
from sbmachine.commentary.style.style import run_phase3b_direct
from sbmachine.runtime.events import ProgressEventWriter
from sbmachine.pipeline.preflight import phase_enabled, preflight_config


def _pipeline_mode(config: dict) -> str:
    semantic = config.get("semantic") if isinstance(config.get("semantic"), dict) else {}
    return str(semantic.get("cloud_pipeline_mode") or "direct_round_v1")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--progress-events")
    parser.add_argument("--progress-run-id")
    args = parser.parse_args()

    config_path = require_path(args.config, "--config")
    config = load_config(config_path)
    paths = config.get("paths", {})
    pipeline_mode = _pipeline_mode(config)

    import sbmachine.commentary.editing.speech_measure as speech_measure
    speech_measure.configure_profile_root_from_config(config)

    phases = config.get("phases", {})
    p3b = bool(phases.get("phase3b_semantic", phases.get("phase3_semantic", True)))
    # A3（p3a-rule-fact-layer 大纲）：direct 模式下 phase3a_semantic=规则 A
    # （确定性事实构建）；windowed 下旧 LLM-A 已死（无分支，无静默回退）。
    p3a = phase_enabled(phases, "phase3a_semantic", "phase3_semantic", True)

    if args.dry_run:
        active = set()
        if p3b or pipeline_mode != "direct_round_v1":
            active.add("phase3b")
        if pipeline_mode == "direct_round_v1" and p3a:
            active.add("phase3a")
        report = preflight_config(config, root=PACKAGE_ROOT, only=active)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0 if report["config_valid"] else 2

    writer = (
        ProgressEventWriter(Path(args.progress_events), run_id=args.progress_run_id)
        if args.progress_events and args.progress_run_id else None
    )
    def progress_sink(stage):
        def emit(completed, total, unit, detail):
            if writer is not None:
                writer.emit(event="stage_progress", stage=stage, completed=completed, total=total, unit=unit, detail=detail)
        return emit

    if pipeline_mode == "direct_round_v1":
        # ── direct 链：规则 A（P3A 事实构建）→ B 候选 → llmb_draft_package_v5 ──
        # A3（p3a-rule-fact-layer 大纲）：phase3a_semantic 在 direct 模式=规则 A
        # （从已落盘 P2 产物确定性构建事实流），不再是旧 LLM-A；A/B 至少一个开启。
        if not p3a and not p3b:
            print("[phase_semantic] direct_round_v1 requires phase3a_semantic or phase3b_semantic enabled", file=sys.stderr)
            return 2
        rule_facts_path = require_path(
            paths.get("rounds_with_rule_facts_json", "output/sbmachine/rounds_with_rule_facts.json"),
            "paths.rounds_with_rule_facts_json",
        )
        if p3a:
            if rule_facts_path.exists():
                rule_facts_path.unlink()
            if writer is not None:
                writer.emit(event="stage_start", stage="phase3a")
            from sbmachine.commentary.facts.rule_facts import run_phase3a_rule_facts

            handoff_path = require_path(paths.get("p2_handoff_json"), "paths.p2_handoff_json")
            rule_facts_summary = run_phase3a_rule_facts(
                handoff_path=handoff_path,
                output_path=rule_facts_path,
                config_path=config_path,
                progress_sink=progress_sink("phase3a"),
            )
            if writer is not None:
                writer.emit(event="stage_work_complete", stage="phase3a")
            print(f"[phase_semantic] phase3a rule facts done: {json.dumps(rule_facts_summary, ensure_ascii=False)}")
            if not p3b:
                return 0
        else:
            # B-only：消费已完成的 A 产物；缺失时明确要求运行 A（不隐式回退旧链）。
            if not rule_facts_path.exists():
                print(
                    f"[phase_semantic] missing Phase3A rule facts for phase3b: {rule_facts_path}; "
                    "run with phases.phase3a_semantic=true to produce it",
                    file=sys.stderr,
                )
                return 2

        draft = require_path(paths.get("llmb_draft_package_json", "output/sbmachine/llmb_draft_package.json"), "paths.llmb_draft_package_json")
        require_debug_output(draft, "paths.llmb_draft_package_json")
        if draft.exists():
            draft.unlink()

        # 云端连通性探测只针对真正会调用的 B 模型（§9.1：不为残留的 analyst_model 探测/计费）
        from sbmachine.inference.shim import probe_api_connectivity
        probe_cfg = dict(config.get("llm", {}) if isinstance(config.get("llm", {}), dict) else {})
        try:
            probe_api_connectivity(probe_cfg, attempts=3, timeout_sec=30)
        except RuntimeError as exc:
            print(f"[phase_semantic] LLM API connectivity probe failed: {exc}", file=sys.stderr)
            return 2

        if writer is not None:
            writer.emit(event="stage_start", stage="phase3b")
        summary = run_phase3b_direct(
            rounds_p2_path=rule_facts_path,
            output_draft_path=draft,
            config_path=config_path,
            progress_sink=progress_sink("phase3b"),
        )
        if writer is not None:
            writer.emit(event="stage_work_complete", stage="phase3b")
        diagnostics_dir = draft.parent / "diagnostics"
        diagnostics_dir.mkdir(parents=True, exist_ok=True)
        # 视觉供给已并入规则 A 单次构建（视觉事实在 P3A 内直接进统一事件流）；
        # 采用账仍由 B 侧收尾，仅当视觉开关开启时把三段计数落到量测产物字段。
        # C/legal 尚未在本阶段生成，相关字段留 pending，由 --adoption-account 离线补齐。
        from sbmachine.commentary.facts.visual_desc import VisualDescConfig, write_adoption_account
        if VisualDescConfig.from_config(config).enabled:
            write_adoption_account(draft_path=draft, diagnostics_dir=diagnostics_dir)
        counts_path = diagnostics_dir / "cloud_phase3_stage_counts.json"
        counts_path.write_text(
            json.dumps({"pipeline_mode": "direct_round_v1", **summary}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"[phase_semantic] direct_round done: {json.dumps(summary, ensure_ascii=False)}")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())