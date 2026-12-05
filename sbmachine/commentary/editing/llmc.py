"""C编辑：消费冻结B，按回合编辑或程序组包，封存内容选项供P4实排。

估时与事实引用只服务编排，不裁决LLM创作质量；本模块不生成TTS或最终音频槽位。
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Callable

from sbmachine.commentary.editing.expression_contract import _decide_unit_expression
from sbmachine.commentary.editing.local_rearrange import run_local_repair
from sbmachine.commentary.editing.local_time_budget import build_local_time_budget
from sbmachine.commentary.editing.match_editor import (
    _apply_match_patches,
    _build_match_request,
    _call_match_editor,
)
from sbmachine.commentary.editing.options_contract import resolve_speed_eligibility
from sbmachine.commentary.editing.passthrough import _package_b_candidates
from sbmachine.commentary.editing.round_editor import (
    _OPTIONS_RESPONSE_CONTRACT,
    _call_round_arranger,
    _merge_salvaged_with_b_draft,
    _options_system_for_request,
    _salvage_truncated_arrange,
    _structural_feedback,
    build_round_arrange_request,
    validate_arrange_response,
)
from sbmachine.common import load_config, resolve_p3_concurrency

try:
    from sbmachine.pipeline.preflight import PublishContractError
except ImportError:  # pragma: no cover - preflight 不可用时降级为 ValueError
    PublishContractError = ValueError

# ── 主流程 ──

def run_phase3c(
    *,
    draft_package_path: Path,
    output_render_path: Path,
    config_path: Path,
    dry_run: bool = False,
    progress_sink=None,
    tts_measure: Callable | None = None,
    editor_override: str | None = None,
):
    """Phase3c 主入口：读取 B 封存包，封存内容选项包。

    dry_run 时不调用云端、不写产物；tts_measure 仅为调用方签名兼容而保留。
    """
    config = load_config(config_path)
    backend = str(config.get("llm", {}).get("backend", "api"))
    if backend != "api":
        raise ValueError(f"phase3c requires llm.backend=api, got {backend!r}")
    semantic_cfg = config.get("semantic", {}) if isinstance(config.get("semantic", {}), dict) else {}
    phase3c_cfg = semantic_cfg.get("phase3c", {}) if isinstance(semantic_cfg.get("phase3c", {}), dict) else {}
    mode = str(phase3c_cfg.get("mode", "required"))
    # 编辑器开关独立于 mode：mode 仍是内容选项合同的管线门禁。
    # 编辑器必须由 CLI 覆盖或配置显式指定；缺键/非法值不得隐式回退到会调模型的 round。
    raw_editor = editor_override if editor_override is not None else phase3c_cfg.get("editor")
    if not isinstance(raw_editor, str) or raw_editor not in {"off", "round", "match"}:
        raise PublishContractError(
            "phase3c",
            f"semantic.phase3c.editor must be one of off/round/match, got {raw_editor!r}",
        )
    editor = raw_editor
    max_retries = max(0, min(3, int(phase3c_cfg.get("max_retries", 2))))
    # direct_round_v1：C 编辑编排路径（消费 B v3，产出 C v3），与窗口链完全分流
    if str(semantic_cfg.get("cloud_pipeline_mode", "direct_round_v1")) == "direct_round_v1":
        package_v5 = load_llmb_draft_package_v5(draft_package_path)
        return _run_phase3c_direct(
            package=package_v5,
            config=config,
            semantic_cfg=semantic_cfg,
            phase3c_cfg=phase3c_cfg,
            mode=mode,
            editor=editor,
            max_retries=max_retries,
            output_render_path=output_render_path,
            dry_run=dry_run,
            progress_sink=progress_sink,
        )
    # 退役守卫：windowed 旧链（估时/实测混合排程）显式失败——内容选项
    # 合同只走 direct_round_v1。
    raise PublishContractError(
        "phase3c",
        "windowed pipeline retired (content options contract is direct_round_v1 only)",
    )


def _report_progress(progress_sink, completed: int, total: int, round_id: str) -> None:
    if progress_sink is None:
        return
    try:
        progress_sink(completed, total, "round", None)
    except Exception:
        pass


# ── direct_round_v1：C 编辑与编排（计划 §7）──


# 退役守卫（内容选项合同替代 schedule v1）：生产/消费路径全部切换，
# preflight.validate_schedule_package 已改退役守卫，任何旧合同出现=显式失败。
# edit 核心五键（必须齐）+ 可选 expression；其余键拒绝（白名单口径）。
# v3 起每条 edit 必须带 placement（位置声明），缺失/未知窗口/未知锚打回。

# C 交付内容选项；历史 final_script 文件由 P4 的兼容读取路径处理。
_CONTENT_OPTIONS_CONTRACT = "commentary_content_options_v1"

def load_llmb_draft_package_v5(path: Path) -> dict:
    """载入并校验 llmb_draft_package_v5。

    M3 起入口要求单一新事实语义（计划 §3.4）：source.fact_contract 必须是
    p2_round_facts_v2 且 source.rule_basis 存在；旧 v1 事实流的包不补默认值、
    不升级，直接阻断。
    M7-C 起候选必须含 requires_candidate_ids（表达承接声明）：旧 v3 包（无该
    字段）明确拒绝，不补空数组冒充无依赖（计划 §6.2「不同时支持旧、新 direct
    合同」）。
    """
    package = json.loads(Path(path).read_text(encoding="utf-8"))
    if package.get("contract") != "llmb_draft_package_v5":
        raise PublishContractError(
            "phase3c",
            f"direct_round_v1 requires llmb_draft_package_v5, got {package.get('contract')!r}; "
            "regenerate with the density beat contract and current expression dependencies",
        )
    if package.get("pipeline_mode") != "direct_round_v1":
        raise PublishContractError("phase3c", "B package pipeline_mode must be direct_round_v1")
    source = package.get("source") or {}
    if source.get("fact_contract") != "p2_round_facts_v2":
        raise PublishContractError(
            "phase3c",
            "B package source.fact_contract must be p2_round_facts_v2, got "
            f"{source.get('fact_contract')!r}; v1 fact streams are not consumed by this chain",
        )
    if not isinstance(source.get("rule_basis"), dict) or not source.get("rule_basis"):
        raise PublishContractError("phase3c", "B package source.rule_basis is required")
    rounds = package.get("rounds")
    if not isinstance(rounds, list) or not rounds:
        raise PublishContractError("phase3c", "B package rounds must be non-empty")
    round_ids, round_numbers = set(), set()
    for record in rounds:
        if not isinstance(record, dict):
            raise PublishContractError("phase3c", "B package round must be an object")
        round_id, round_no = record.get("round_id"), record.get("round_no")
        if not isinstance(round_id, str) or not round_id.strip() or round_id in round_ids:
            raise PublishContractError("phase3c", "B package round_id must be non-empty and unique")
        if type(round_no) is not int or round_no < 1 or round_no in round_numbers:
            raise PublishContractError("phase3c", "B package round_no must be a positive unique integer")
        round_ids.add(round_id)
        round_numbers.add(round_no)
    return package


def _validate_direct_draft_round(round_data: dict) -> None:
    """回合输入错误在 worker 内隔离，不能提升为其他回合的加载失败。"""
    round_id = round_data.get("round_id")
    if not isinstance(round_data.get("video_range"), dict) or not round_data["video_range"]:
        raise PublishContractError("phase3c", f"round {round_id} video_range is required")
    video_range = round_data["video_range"]
    start, end = video_range.get("start_sec"), video_range.get("end_sec")
    if (any(isinstance(t, bool) or not isinstance(t, (int, float)) or not math.isfinite(t)
            for t in (start, end)) or not 0 <= start < end):
        raise PublishContractError("phase3c", f"round {round_id} requires finite video_range bounds")
    if not isinstance(round_data.get("gate_notes", []), list):
        raise PublishContractError("phase3c", f"round {round_id} gate_notes must be a list")
    facts = round_data.get("facts", [])
    if not isinstance(facts, list) or any(not isinstance(f, dict) for f in facts):
        raise PublishContractError("phase3c", f"round {round_id} facts must be objects")
    for fact in facts:
        for key in ("fact_id", "kind", "established_at_sec"):
            if key not in fact:
                raise PublishContractError("phase3c", f"round {round_id} fact missing {key}")
    candidates = round_data.get("candidates", [])
    if not isinstance(candidates, list) or any(not isinstance(c, dict) for c in candidates):
        raise PublishContractError("phase3c", f"round {round_id} candidates must be objects")
    dependencies: dict[str, list[str]] = {}
    for candidate in candidates:
        if "requires_candidate_ids" not in candidate:
            raise PublishContractError(
                "phase3c",
                f"round {round_id} candidate {candidate.get('candidate_id')} missing "
                "requires_candidate_ids (M7-C expression contract)",
            )
        candidate_id = candidate.get("candidate_id")
        if (not isinstance(candidate_id, str) or not candidate_id.strip()
                or candidate_id in dependencies):
            raise PublishContractError("phase3c", f"round {round_id} candidate_id must be unique")
        if not isinstance(candidate.get("text"), str) or not candidate["text"].strip():
            raise PublishContractError("phase3c", f"round {round_id} candidate text is required")
        for key in ("fact_ids", "requires_candidate_ids"):
            values = candidate.get(key)
            if not isinstance(values, list) or any(not isinstance(v, str) for v in values):
                raise PublishContractError("phase3c", f"round {round_id} {key} must be an id list")
        dependencies[candidate_id] = candidate["requires_candidate_ids"]
    if any(dep not in dependencies for deps in dependencies.values() for dep in deps):
        raise PublishContractError("phase3c", f"round {round_id} candidate dependency is unknown")
    from graphlib import CycleError, TopologicalSorter
    try:
        tuple(TopologicalSorter(dependencies).static_order())
    except CycleError as exc:
        raise PublishContractError("phase3c", f"round {round_id} candidate dependency cycle") from exc
    if round_data.get("status") not in {"ready", "silent", "blocked", "failed"}:
        raise PublishContractError("phase3c", f"round {round_id} has invalid status {round_data.get('status')!r}")

def _round_content_options(
    *,
    round_data: dict,
    options: dict,
    candidates: list[dict],
    speech_policy: dict,
    speech_profile: dict | None,
    facts_by_id: dict,
    video_range: dict,
) -> dict:
    """回合级内容选项装配（未知引用优雅降级）。

    - 每变体绑定 estimate_audit（供交付前估排，estimate_sec 秒口径与密度工具同一把尺子）；
      不产生 render_slot；
    - 程序派生时间画像：release_sec=开口引用、显式开口下界与回合起点的最大值、
      hard_end_sec=当前状态断言引用事实的最小有效期（整变体保守口径；
      无当前状态断言为 None）；
    - I2 降级：引用越出事实目录的条目忽略（可用定位保留、未知项诊断
      note——不清空整段定位；全部未知 → 回合边界 + timing_unanchored note）；
    - 表达定稿复用既有声明>继承>中性默认链（_decide_unit_expression）；
    """
    from sbmachine.commentary.style.density import estimate_sec
    from audio_service.gpt_sovits_client import tts_policy_fingerprint

    policy_profile_id = str((speech_profile or {}).get("profile_id") or "")
    policy_approval_id = str(options.get("_approval_policy_id") or "")

    facts = list(round_data.get("facts", []))

    start_sec = float(video_range["start_sec"])
    degradation_notes: list[dict] = []
    group_positions: dict[str, int] = {}
    assembled_variants: list[dict] = []
    omitted_variants: dict[str, str] = {}
    omission_ledger = [dict(u) for u in (options.get("uncovered_ledger") or [])]
    for variant in options.get("variants") or []:
        vid = str(variant["variant_id"])
        text = str(variant["text"])
        source_ids = {str(sid) for sid in (variant.get("source_candidate_ids") or [])}
        decision = _decide_unit_expression(
            edit_expression=variant.get("expression"),
            edit_text=text,
            source_candidates=[c for c in candidates if str(c.get("candidate_id")) in source_ids],
        )
        gid = str(variant["group_id"])
        group_positions.setdefault(gid, len(group_positions) + 1)
        estimated = estimate_sec(text, decision["label"], speech_policy=speech_policy)
        # I2：support 引用——已知项参与定位派生，未知项忽略并诊断。
        support_ids = [str(f) for f in (variant.get("support_fact_ids") or [])]
        if "support_fact_ids" not in variant:
            # 省略时继承；真正改写的独立表达仍允许显式[]。
            support_ids = list(dict.fromkeys(
                str(fid) for candidate in candidates
                if str(candidate.get("candidate_id")) in source_ids
                for fid in (candidate.get("fact_ids") or [])
            ))
        # 原话未改时不能仅靠删引用前移；不猜标点/子句映射，也不退稿。
        # 优先按声明来源识别；漏填来源的同文原稿保守保留引用并集，不猜是哪次动作。
        same_text = [candidate for candidate in candidates
                     if str(candidate.get("text") or "").strip() == text.strip()
                     and (not source_ids or str(candidate.get("candidate_id")) in source_ids)]
        retained_ids = list(dict.fromkeys(
            str(fid) for candidate in same_text for fid in (candidate.get("fact_ids") or [])
            if str(fid) not in support_ids
        ))
        if retained_ids:
            support_ids.extend(retained_ids)
            degradation_notes.append({
                "edit_id": vid, "kind": "unchanged_text_support_retained",
                "detail": f"{vid}: unchanged B text retains support refs: {','.join(retained_ids)}",
            })
        unknown_support = [f for f in support_ids if f not in facts_by_id]
        if unknown_support:
            degradation_notes.append({
                "edit_id": vid, "kind": "unsupported_fact_reference_degraded",
                "detail": f"{vid}: unknown support refs ignored for timing, text accepted: "
                          f"{','.join(unknown_support[:4])}",
            })
        known_support = [f for f in support_ids if f in facts_by_id]
        established = [
            float(facts_by_id[f]["established_at_sec"]) for f in known_support
            if facts_by_id[f].get("established_at_sec") is not None
        ]
        if support_ids and not known_support:
            # 全部引用未知 → 回合边界自由定位（timing_unanchored）。
            degradation_notes.append({
                "edit_id": vid, "kind": "timing_unanchored",
                "detail": f"{vid}: all support refs unknown; freed to round bounds",
            })
        # 同文沿用B开口窗口；改写只要仍以回望候选为来源，也不得解除回望窗口。
        window_sources = [candidate for candidate in candidates
                          if candidate in same_text or (
                              str(candidate.get("candidate_id")) in source_ids
                              and candidate.get("delivery_mode") == "lookback")]
        source_lower_bounds = [
            float(candidate[key]) for candidate in window_sources
            for key in ("release_sec", "opening_sec") if candidate.get(key) is not None
        ]
        source_upper_bounds = [
            float(candidate["latest_start_sec"]) for candidate in window_sources
            if candidate.get("latest_start_sec") is not None
        ]
        latest_start_sec = round(min(source_upper_bounds), 3) if source_upper_bounds else None
        exclusive_ends = [float(candidate["opening_window_end_sec"]) for candidate in window_sources
                          if candidate.get("opening_window_end_sec") is not None]
        opening_window_end_sec = min(exclusive_ends) if exclusive_ends else None
        not_before = max(float(variant.get("not_before_sec") or start_sec),
                         *source_lower_bounds) if source_lower_bounds else float(
                             variant.get("not_before_sec") or start_sec)
        release_sec = round(max(start_sec, not_before, *established), 3)
        # hard_end：当前状态断言引用事实的最小有效期——同样只认已知引用。
        state_untils: list[float] = []
        for assertion in variant.get("assertions") or []:
            if not isinstance(assertion, dict) or assertion.get("kind") != "current_state":
                continue
            for fid in [str(f) for f in (assertion.get("fact_ids") or [])]:
                fact = facts_by_id.get(fid)
                if fact is None:
                    degradation_notes.append({
                        "edit_id": vid, "kind": "unsupported_fact_reference_degraded",
                        "detail": f"{vid}: unknown assertion ref ignored: {fid}",
                    })
                    continue
                if fact.get("valid_until_sec") is not None:
                    state_untils.append(float(fact["valid_until_sec"]))
        hard_end_sec = round(min(state_untils), 3) if state_untils else None
        playback_end = float((round_data.get("playback_range") or video_range)["end_sec"])
        if window_sources and (
            (latest_start_sec is not None and release_sec > latest_start_sec)
            or release_sec >= playback_end
            or (opening_window_end_sec is not None and release_sec >= opening_window_end_sec)
            or (hard_end_sec is not None and release_sec >= hard_end_sec)
        ):
            omitted_variants[vid] = "source_opening_window_empty"
            continue
        assembled_variants.append({
            "variant_id": vid,
            "group_id": gid,
            "sequence": group_positions[gid],
            "text": text,
            # 资格只由正文与上游候选判定：不传模型自填的 variant，避免它用
            # 自填 speed_eligibility 绕过上游资格门槛（与 match 模式同一口径）。
            "speed_eligibility": resolve_speed_eligibility(
                {"text": text}, [c for c in candidates if str(c.get("candidate_id")) in source_ids]
                if len(source_ids) == 1 else []),
            "emotion": decision["label"],
            "expression": decision["expression"],
            "expression_source": decision["expression_source"],
            "source_candidate_ids": [str(sid) for sid in (variant.get("source_candidate_ids") or [])],
            "support_fact_ids": support_ids,
            "assertions": [dict(a) for a in (variant.get("assertions") or [])],
            "covers": [str(c) for c in (variant.get("covers") or [])],
            "requires": {
                "all_of": [str(v) for v in (variant.get("requires") or {}).get("all_of") or []],
                "any_of": [[str(v) for v in group]
                           for group in (variant.get("requires") or {}).get("any_of") or []],
            },
            "merge_of": [str(v) for v in (variant.get("merge_of") or [])],
            "text_source": str(variant.get("text_source") or "llmc_edited"),
            "release_sec": release_sec,
            "not_before_sec": round(not_before, 3) if source_lower_bounds else variant.get("not_before_sec"),
            "latest_start_sec": latest_start_sec,
            "opening_window_end_sec": opening_window_end_sec,
            "hard_end_sec": hard_end_sec,
            "estimate_audit": {
                "estimated_duration_sec": round(float(estimated), 3),
                "basis": "estimate_sec(pre_delivery_estimate_not_measurement)",
                # 估时/策略身份分离。
                "policy_fingerprint": tts_policy_fingerprint(
                    profile_id=policy_profile_id or None,
                    policy_payload={"approval_policy_id": policy_approval_id,
                                    "units_per_sec": speech_policy["units_per_sec"]},
                ),
            },
        })
    # 时间交集无效仅处置条目；依赖一并收敛，保留其余可交付变体。
    alive = {v["variant_id"]: v for v in assembled_variants}
    changed = True
    while changed:
        changed = False
        for vid, variant in list(alive.items()):
            requires = variant["requires"]
            any_of = [[ref for ref in group if ref in alive] for group in requires["any_of"]]
            if (any(ref not in alive for ref in requires["all_of"])
                    or any(not group for group in any_of)):
                omitted_variants[vid] = "source_window_dependency_omitted"
                alive.pop(vid)
                changed = True
            else:
                requires["any_of"] = any_of
    for variant in options.get("variants") or []:
        vid = str(variant["variant_id"])
        if vid in omitted_variants:
            entry = {
                "variant_id": vid, "group_id": str(variant["group_id"]),
                "source_candidate_ids": list(variant.get("source_candidate_ids") or []),
                "covers": list(variant.get("covers") or []),
                "reason": omitted_variants[vid],
            }
            omission_ledger.append(entry)
            degradation_notes.append({
                "edit_id": vid, "kind": omitted_variants[vid],
                "detail": f"{vid}: omitted locally; other variants retained",
            })
    assembled_variants = list(alive.values())
    assembled_groups = [
        {
            "group_id": str(g["group_id"]),
            "variant_ids": [str(v) for v in g["variant_ids"] if str(v) in alive],
            "selection_mode": str(g["selection_mode"]),
            "drop_authorized": bool(g["drop_authorized"]),
        }
        for g in (options.get("groups") or [])
        if any(str(v) in alive for v in g["variant_ids"])
    ]
    conflict_sets = []
    for conflict in options.get("conflict_sets") or []:
        conflict = dict(conflict)
        if isinstance(conflict.get("variant_ids"), list):
            conflict["variant_ids"] = [v for v in conflict["variant_ids"] if str(v) in alive]
            if len(conflict["variant_ids"]) < 2:
                continue
        conflict_sets.append(conflict)
    return {
        "coverage_obligations": [dict(o) for o in (options.get("coverage_obligations") or [])],
        "groups": assembled_groups,
        "variants": assembled_variants,
        "conflict_sets": conflict_sets,
        "uncovered_ledger": omission_ledger,
        "_degradation_notes": degradation_notes,
    }

def _build_content_options_package(
    *,
    package: dict,
    rounds_out: list[dict],
    approval_policy_id: str,
    fps: float,
) -> dict:
    """包级内容选项装配：commentary_content_options_v1。"""
    source = package.get("source", {}) or {}
    return {
        "contract": _CONTENT_OPTIONS_CONTRACT,
        "schema_version": 1,
        "pipeline_mode": "direct_round_v1",
        "producer": "phase3c",
        "package_status": "ready",
        "approval_policy_id": approval_policy_id,
        "timebase": {"axis": "video", "unit": "seconds", "render_timebase_fps": fps},
        "rounds": rounds_out,
    }


def _merge_gate_notes(base: list[dict] | None, extra: list[dict]) -> list[dict]:
    """合并去重 gate_notes（kind+detail 为身份），供 B/C 剔除门禁后的留痕审计。"""
    merged = list(base or [])
    seen = {(str(n.get("kind")), str(n.get("detail"))) for n in merged}
    for note in extra:
        key = (str(note.get("kind")), str(note.get("detail")))
        if key in seen:
            continue
        seen.add(key)
        merged.append(note)
    return merged


def _run_phase3c_direct(
    *,
    package: dict,
    config: dict,
    semantic_cfg: dict,
    phase3c_cfg: dict,
    mode: str,
    editor: str,
    max_retries: int,
    output_render_path: Path,
    dry_run: bool,
    progress_sink=None,
) -> dict:
    """逐回合编辑并封存内容选项，真实音频选择留给 P4。"""
    from sbmachine.commentary.editing.speech_measure import resolve_speech_profile

    if mode != "required":
        raise PublishContractError(
            "phase3c",
            f"direct_round_v1 requires semantic.phase3c.mode=required (no slot-less B passthrough), got {mode!r}",
        )
    if editor not in {"off", "round", "match"}:
        raise PublishContractError(
            "phase3c",
            f"semantic.phase3c.editor must be one of off/round/match, got {editor!r}",
        )
    fps = float(phase3c_cfg.get("render_timebase_fps", 30))
    approval_policy_id = str(phase3c_cfg.get("approval_policy_id") or "m3_adjudication_20261005")

    speech_cfg = semantic_cfg.get("speech_rate", {}) if isinstance(semantic_cfg.get("speech_rate"), dict) else {}
    units_per_sec = speech_cfg.get("base_char_per_sec")
    if units_per_sec is None or float(units_per_sec) <= 0:
        raise PublishContractError(
            "phase3c",
            "semantic.speech_rate.base_char_per_sec is required by the speech policy "
            "(no fallback to phase3c.base_char_per_sec)",
        )
    speech_profile = resolve_speech_profile(config)
    from sbmachine.runtime.voice_task import get_voice_task
    voice_task_cfg = get_voice_task(config)
    # R2 单一尺子：C 侧估时与 B、密度工具、P4A 同源读取 semantic.voice_task（兼容回退 phase3c）。
    speech_policy = {
        "units_per_sec": float(units_per_sec),
        "max_speed_factor": float(voice_task_cfg.get("max_speed_factor") or phase3c_cfg.get("max_speed_factor", 1.5)),
        "emotion_bands": dict(voice_task_cfg.get("emotion_bands") or phase3c_cfg.get("emotion_bands") or {}),
        "feature_unit_weights": dict(speech_cfg.get("feature_unit_weights") or {}),
        "profile": speech_profile,
    }
    import sbmachine.inference.memory as cloud_memory
    from sbmachine.inference.llmb import style_runtime_config
    llm_cfg, _ = style_runtime_config(config)
    llm_cfg["temperature"] = float(phase3c_cfg.get("temperature", 0.6))
    # 主编排与局部 R 分别建立请求副本，避免思考配置相互影响。
    arranger_llm_cfg = dict(llm_cfg)
    arrangement_cfg = phase3c_cfg.get("arrangement") or {}
    if arrangement_cfg.get("thinking") is not None:
        arranger_llm_cfg["thinking"] = dict(arrangement_cfg["thinking"])
    gen_fn = cloud_memory.make_generate("llmc", semantic_cfg=semantic_cfg)

    match_patches: dict[str, dict] = {}
    match_audit: dict = {}
    if editor == "match":
        match_request = _build_match_request(package)
        match_patches, match_audit = _call_match_editor(
            gen_fn, arranger_llm_cfg, match_request, max_retries=max_retries,
        )

    totals = {"ready": 0, "silent": 0, "failed": 0, "unresolved": 0, "variants": 0,
              "repair_attempts": 0, "degraded_delivery": 0, "truncated_salvaged": 0}
    rounds_out: list[dict] = []
    total_rounds = len(package.get("rounds", []))
    from concurrent.futures import ThreadPoolExecutor

    from sbmachine.demo.playback import build_playback_ranges
    playback_by_id = build_playback_ranges(config, package.get("rounds", []))

    direct_concurrency = resolve_p3_concurrency(semantic_cfg)

    def _process_round_inner(round_data: dict, index: int) -> tuple[dict, dict]:
        delta: dict = {"ready": 0, "silent": 0, "failed": 0, "unresolved": 0, "variants": 0,
                       "repair_attempts": 0, "degraded_delivery": 0, "truncated_salvaged": 0}
        try:
            _validate_direct_draft_round(round_data)
        except PublishContractError as exc:
            round_id = str(round_data["round_id"])
            record = {
                "round_id": round_id, "round_no": round_data.get("round_no"),
                "video_range": round_data.get("video_range") or {},
                "facts": round_data.get("facts") or [],
                "status": "failed", "script_status": "failed",
                "status_reason": f"invalid_b_round:{exc}",
                "original_response": None, "variants": [], "groups": [],
                "c_attempts": 0, "gate_notes": (round_data.get("gate_notes")
                    if isinstance(round_data.get("gate_notes"), list) else []),
            }
            delta["failed"] += 1
            _report_progress(progress_sink, index, total_rounds, round_id)
            return record, delta
        round_id = str(round_data["round_id"])
        status = str(round_data.get("status"))
        facts = list(round_data.get("facts", []))
        facts_by_id = {str(f["fact_id"]): f for f in facts}
        video_range = dict(round_data["video_range"])
        candidates = list(round_data.get("candidates", []))
        record = {
            "round_id": round_id,
            "round_no": round_data.get("round_no"),
            "video_range": video_range,
            "facts": facts,
            "status": status,
            "status_reason": round_data.get("status_reason"),
            "script_status": None,
            "original_response": None,
            "variants": [],
            "b_attempts": round_data.get("attempts"),
            "c_attempts": 0,
            "gate_notes": list(round_data.get("gate_notes") or []),
        }
        if "b_response_diagnostics" in round_data:
            record["b_response_diagnostics"] = round_data["b_response_diagnostics"]
        if status != "ready":
            # 上游非 ready：如实透传（blocked/failed 归 failed 计数，不冒充静默）。
            record["script_status"] = "failed" if status in {"blocked", "failed"} else status
            record["status_reason"] = f"upstream_{status}:{round_data.get('status_reason') or ''}"
            delta[record["script_status"]] = delta.get(record["script_status"], 0) + 1
            _report_progress(progress_sink, index, total_rounds, round_id)
            return record, delta

        playback = (playback_by_id.get(round_id, {}) if not round_data.get("playback_range") else {
            "playback_range": dict(round_data["playback_range"]),
            "playback_basis": round_data.get("playback_basis", {}),
        })
        record.update(playback)
        round_data = {**round_data, **playback}
        # density 时间提示是合同必需，不受旧 local_time_budget_enabled 试验开关控制。
        timing_guidance = build_local_time_budget(
            round_data, speech_policy=speech_policy, speech_profile=speech_profile,
            density=semantic_cfg.get("density") or {},
        )
        for key in ("timeline", "density_config", "speech_cost", "b_beat_load"):
            record[key] = timing_guidance[key]
        from sbmachine.commentary.style.density import measure_beat_load

        record["beat_load"] = measure_beat_load(
            [], record["timeline"], speech_policy=speech_policy,
        )
        options_request_metrics: list[dict] = []
        options: dict | None = None
        patch_options: dict | None = None
        if editor == "match" and not dry_run:
            patch_options = _apply_match_patches(round_data, facts_by_id, match_patches)
            if patch_options is not None:
                patched_ids = patch_options.pop("_match_patch_ids")
                record["match_patch_ids"] = patched_ids
        fail_reason: str | None = "dry_run" if dry_run else None
        raw_response: str | None = None
        if editor == "off":
            fail_reason = None
        elif editor == "match":
            if match_audit.get("outcome") == "unavailable":
                fail_reason = f"match_response_unavailable:{match_audit.get('failure_reason') or 'unknown'}"
            else:
                fail_reason = None
        elif editor == "round":
            request = build_round_arrange_request(
                round_data, facts_by_id, None, [], timing_guidance=timing_guidance,
            )
            for attempt in range(0 if dry_run else max_retries + 1):
                record["c_attempts"] = attempt + 1
                if attempt > 0:
                    delta["repair_attempts"] += 1
                req = dict(request)
                if attempt > 0 and fail_reason is not None:
                    # 结构性/传输失败反馈（重试只针对技术缺陷，不针对内容）。
                    # 2b 首跑教训：只报错误码时模型会反问字段名；这里把必需键
                    # 一并给出，让重试有可执行目标。
                    req["retry_feedback"] = {
                        "plan_version": attempt + 1,
                        "previous_error": fail_reason,
                        "required_top_level_keys": ["contract", "round_id", "groups", "variants"],
                        "contract": _OPTIONS_RESPONSE_CONTRACT,
                        **_structural_feedback(fail_reason),
                        "note": "technical/structural retry: respond with one JSON object holding "
                                "contract/round_id/groups/variants only (no selected_candidate_ids, "
                                "candidate_notes, verdict, lines or options; no code fences), "
                                "then resend the complete response",
                    }
                user_payload = json.dumps(req, ensure_ascii=False, separators=(",", ":"))
                options_request_metrics.append({
                    "attempt": attempt,
                    "system_bytes": len(_options_system_for_request(req).encode("utf-8")),
                    "user_bytes": len(user_payload.encode("utf-8")),
                    "total_request_bytes": len(_options_system_for_request(req).encode("utf-8")) + len(user_payload.encode("utf-8")),
                })
                parsed, reason, raw_content = _call_round_arranger(
                    gen_fn, arranger_llm_cfg, req, round_id, attempt=attempt)
                if raw_content is not None:
                    # F2：封存实际收到的原串（与解析结果分开；截断态=截断原串，
                    # 非重建 JSON）。重试时覆盖为最近一次实际收到的响应。
                    raw_response = raw_content
                if parsed is None:
                    fail_reason = reason
                    # 截断也走重试：输出不设上限，重试不再卡在预算顶上，
                    # 一律重交，由模型这次写完整。
                    continue
                options, error, gate_notes = validate_arrange_response(parsed, round_data)
                if error is not None:
                    fail_reason = error
                    options = None
                    continue
                if gate_notes:
                    record["gate_notes"] = _merge_gate_notes(record.get("gate_notes"), gate_notes)
                fail_reason = None
                break
        if options is None and fail_reason == "truncated_response" and raw_response:
            # 截断抢救（Q3 裁决）：先做一次本地前缀抢救，再把 B 稿兜底作为最后
            # 一层。抢救只保留可完整解析且依赖闭合的部分，走与正常响应同一条
            # 结构门禁；抢救结果记入本回合诊断（attempts + gate_notes）。
            salvaged, salvage_notes = _salvage_truncated_arrange(
                raw_response, round_id=round_id,
            )
            salvage_entry: dict = {
                "attempt": len(options_request_metrics),
                "outcome": "truncated_salvage" if salvaged is not None else "truncated_salvage_unavailable",
                "reason": "truncated_response",
                "salvage": list(salvage_notes),
            }
            salvaged_options = None
            if salvaged is not None:
                salvaged_options, salvage_error, _salvage_gate_notes = validate_arrange_response(
                    salvaged, round_data,
                )
                salvage_entry["validation_error"] = salvage_error
                if _salvage_gate_notes:
                    salvage_entry["gate_notes"] = list(_salvage_gate_notes)
            options_request_metrics.append(salvage_entry)
            if salvaged_options is not None:
                # 抢救结果与 B 稿兜底合并：保留可完整解析且依赖闭合的部分，
                # 其余部分按现有 B 稿兜底（简报改动二口径）。
                options, merge_notes = _merge_salvaged_with_b_draft(
                    salvaged_options, round_data, facts_by_id,
                )
                if merge_notes:
                    salvage_entry["merge"] = list(merge_notes)
                record["truncated_salvage"] = {
                    "policy": "local_prefix_salvage_v1",
                    "kept": list(salvage_notes),
                    "merge": list(merge_notes),
                    "variants": len(options.get("variants") or []),
                }
                record["gate_notes"] = _merge_gate_notes(
                    record.get("gate_notes"),
                    [{"kind": "truncated_salvage_kept",
                      "detail": ";".join([*salvage_notes, *merge_notes]),
                      "edit_id": None}],
                )
                # script_status 仍留 None：抢救结果与正常响应走同一条下游
                # （局部 R 修补、装配、ready 记账），只在诊断里标出抢救发生。
                record["status_reason"] = "c_truncated_salvaged"
                fail_reason = None
        if options is None:
            if editor in {"off", "match"} and not dry_run and match_audit.get("outcome") != "unavailable":
                options = patch_options if editor == "match" else _package_b_candidates(round_data, facts_by_id)
                if options is None:
                    record["status"] = "failed"
                    record["script_status"] = "failed"
                    record["status_reason"] = "b_package_empty"
                    delta["failed"] += 1
                    _report_progress(progress_sink, index, total_rounds, round_id)
                    return record, delta
                record["script_status"] = "ready"
                record["status_reason"] = f"editor_{editor}_program_packaging"
            else:
                if editor == "match" and match_audit.get("outcome") == "unavailable":
                    record["script_status"] = "failed"
                else:
                    record["script_status"] = "unresolved" if fail_reason == "truncated_response" else "failed"
                record["status_reason"] = f"c_failed:{fail_reason}"
                delta[record["script_status"]] += 1
                record["original_response"] = raw_response
                record["options_request_metrics"] = options_request_metrics
                options = _package_b_candidates(round_data, facts_by_id)
                if options is None:
                    record["status"] = "failed"
                    _report_progress(progress_sink, index, total_rounds, round_id)
                    return record, delta
                # 编辑器被问过但响应不可用，B 稿兜底才是降级交付。
                fallback_variants = [
                    {"variant_id": str(v.get("variant_id")),
                     "group_id": str(v.get("group_id")),
                     "text_source": str(v.get("text_source")),
                     "source_candidate_ids": list(v.get("source_candidate_ids") or [])}
                    for v in options.get("variants") or []
                ]
                record["degraded_delivery"] = {
                    "policy_id": "c_b_draft_fallback_v1",
                    "delivery_status": "degraded",
                    "script_status": record["script_status"],
                    "status_reason": record["status_reason"],
                    "variants": len(fallback_variants),
                    "variant_sources": fallback_variants,
                    "text_source": "llmb_passthrough",
                    "note": "全部正文来自 B 稿兜底，未经 C 模型编辑",
                    "failure_reason": fail_reason,
                }
                record["delivery_status"] = "degraded"
                delta["degraded_delivery"] += 1
        # 合法空稿：模型明确返回空 segments = 编辑选择不说（与 failed 分开）。
        if not options.get("variants"):
            record["status"] = "silent"
            record["script_status"] = "silent"
            record["status_reason"] = "model_declared_empty"
            record["original_response"] = raw_response
            record["options_request_metrics"] = options_request_metrics
            delta["silent"] += 1
            _report_progress(progress_sink, index, total_rounds, round_id)
            return record, delta

        local_r_cfg = phase3c_cfg.get("local_r") or {}
        # 只有正常编排响应才做局部 R 修补；截断抢救 / B 稿兜底的结果不再修补
        # （抢救已是本地前缀收卷，兜底是原稿直转，都不是模型完整编排稿）。
        if (not dry_run and local_r_cfg.get("enabled", False)
                and record["script_status"] is None and record.get("truncated_salvage") is None):
            local_r_llm_cfg = dict(llm_cfg)
            if local_r_cfg.get("thinking") is not None:
                local_r_llm_cfg["thinking"] = dict(local_r_cfg["thinking"])

            def assemble_for_review(current_options):
                return {
                    **record,
                    **_round_content_options(
                        round_data=round_data, options=current_options, candidates=candidates,
                        speech_policy=speech_policy, speech_profile=speech_profile,
                        facts_by_id=facts_by_id, video_range=video_range,
                    ),
                }

            options, local_r_audit = run_local_repair(
                options=options, base_request=request, assemble=assemble_for_review,
                call=lambda req: _call_round_arranger(gen_fn, local_r_llm_cfg, req, round_id),
                validate=lambda response: validate_arrange_response(response, round_data),
                policy=speech_policy, profile=speech_profile, config=local_r_cfg,
            )
            record["local_r_audit"] = local_r_audit
            local_attempts = len(local_r_audit["attempts"])
            record["c_attempts"] += local_attempts
            delta["repair_attempts"] += local_attempts

        # 原完整响应不被局部补丁冒充；正文按现有结构装配。
        assembled = _round_content_options(
            round_data=round_data, options=options, candidates=candidates,
            speech_policy=speech_policy, speech_profile=speech_profile,
            facts_by_id=facts_by_id, video_range=video_range,
        )
        degradation_notes = assembled.pop("_degradation_notes")
        if degradation_notes:
            record["gate_notes"] = _merge_gate_notes(record.get("gate_notes"), degradation_notes)
        record.update(assembled)
        by_id = {v["variant_id"]: v for v in record["variants"]}
        primary_variants = [by_id[g["variant_ids"][0]] for g in record["groups"] if g["variant_ids"]]
        record["beat_load"] = measure_beat_load(
            primary_variants, record["timeline"], speech_policy=speech_policy,
        )
        record["script_status"] = record["script_status"] or "ready"
        if not record["variants"] and record["uncovered_ledger"]:
            record["status"] = "silent"
            record["script_status"] = "silent"
            record["status_reason"] = "source_opening_windows_omitted"
            delta["silent"] += 1
        if record.get("truncated_salvage") is not None:
            # 抢救成功：编辑稿可用，交付状态记 ready；script_status 与交付状态
            # 分开，抢救发生与保留范围见 truncated_salvage / gate_notes。
            merge_notes = record.get("truncated_salvage", {}).get("merge") or []
            has_b_fallback = any(str(note).startswith("b_draft_fallback_added")
                                 for note in merge_notes)
            record["delivery_status"] = "degraded" if has_b_fallback else "ready"
            delta["truncated_salvaged"] += 1
        record["original_response"] = raw_response
        record["options_request_metrics"] = options_request_metrics
        if record["script_status"] == "ready":
            delta["ready"] += 1
        delta["variants"] += len(record["variants"])
        _report_progress(progress_sink, index, total_rounds, round_id)
        return record, delta

    def _failed_round_record(round_data: dict, exc: BaseException) -> tuple[dict, dict]:
        """单回合异常兜底记录：回合级失败，如实记异常类型，不连坐其他回合。"""
        round_id = str(round_data.get("round_id") or "")
        video_range = round_data.get("video_range")
        record = {
            "round_id": round_id,
            "round_no": round_data.get("round_no"),
            "video_range": dict(video_range) if isinstance(video_range, dict) else {},
            "facts": round_data.get("facts") or [],
            "status": "failed",
            "script_status": "failed",
            "status_reason": f"round_exception:{type(exc).__name__}",
            "exception_type": type(exc).__name__,
            "exception_message": str(exc)[:500],
            "original_response": None, "variants": [], "groups": [],
            "c_attempts": 0,
            "gate_notes": (round_data.get("gate_notes")
                if isinstance(round_data.get("gate_notes"), list) else []),
        }
        delta = {"ready": 0, "silent": 0, "failed": 1, "unresolved": 0,
                 "variants": 0, "repair_attempts": 0,
                 "degraded_delivery": 0, "truncated_salvaged": 0}
        return record, delta

    def _record_is_expressible(record: dict) -> bool:
        """回合记录能否如实表达成内容选项包的回合条目。

        P4A 入场（_presentation_view / _parse_options_record）与渲染包 v4
        门禁都要求 video_range 有有限数值且 start < end。兜底记录表达不成
        这个形状时，异常根因是输入合同不符而不是单回合处理失败，重抛走
        段级失败，不把坏输入包装成可交付回合。
        """
        video_range = record.get("video_range")
        if not isinstance(video_range, dict):
            return False
        start, end = video_range.get("start_sec"), video_range.get("end_sec")
        if any(isinstance(t, bool) or not isinstance(t, (int, float)) or not math.isfinite(float(t))
               for t in (start, end)):
            return False
        return float(start) < float(end)

    def _process_round(round_data: dict, index: int) -> tuple[dict, dict]:
        """回合级异常边界。

        边界划法：入口级硬失败（llm.backend、phase3c.mode、approval_policy_id、
        B 包合同 load_llmb_draft_package_v5、playback 配置）在 run_phase3c /
        _run_phase3c_direct 的函数体里，失败仍整段非零退出；本边界只覆盖
        「单回合处理内」的未捕获异常——该回合记 failed（status_reason 带异常
        类型），其余回合结果照常汇总、内容选项包照常写出。

        例外：兜底记录表达不成合法包内回合（video_range 不合形状）时重抛，
        走段级失败（见 _record_is_expressible）。
        """
        try:
            return _process_round_inner(round_data, index)
        except Exception as exc:  # 单回合异常：记为该回合失败，不连坐
            record, delta = _failed_round_record(round_data, exc)
            if not _record_is_expressible(record):
                raise
            _report_progress(progress_sink, index, total_rounds, record["round_id"])
            return record, delta

    if direct_concurrency == 1:
        for index, round_data in enumerate(package.get("rounds", []), start=1):
            record, delta = _process_round(round_data, index)
            for key, value in delta.items():
                totals[key] = totals.get(key, 0) + value
            rounds_out.append(record)
    else:
        results: list = [None] * total_rounds
        with ThreadPoolExecutor(max_workers=direct_concurrency, thread_name_prefix="phase3c-direct") as executor:
            futures = {executor.submit(_process_round, round_data, index): index
                       for index, round_data in enumerate(package.get("rounds", []), start=1)}
            for future, index in futures.items():
                results[index - 1] = future.result()
        for item in results:
            record, delta = item
            for key, value in delta.items():
                totals[key] = totals.get(key, 0) + value
            rounds_out.append(record)
    payload = _build_content_options_package(
        package=package, rounds_out=rounds_out,
        approval_policy_id=approval_policy_id, fps=fps,
    )
    payload["editor"] = editor
    if editor == "match":
        payload["match_editor_audit"] = match_audit
        if match_audit.get("outcome") == "unavailable":
            payload["delivery_status"] = "degraded"
            payload["degradation_reason"] = (
                f"match_response_unavailable:{match_audit.get('failure_reason') or 'unknown'}"
            )
    # 正式覆盖账：C 出稿后按 legal 口径（完整句合法串行拟播并集）记账；
    # release-union 只作同一份账里的诊断字段。记账失败不连坐 C 交付：
    # 记 unavailable 并继续写包，缺口由调用方按诊断处理。
    if not dry_run:
        try:
            from sbmachine.commentary.editing.legal_coverage import build_coverage_account, compact_account
            account = build_coverage_account(payload, config)
            payload["coverage_account"] = compact_account(account)
            totals["coverage_legal_sec"] = account["formal_account"]["total"]["covered_sec"]["value"]
            totals["coverage_blank_rate"] = account["formal_account"]["total"]["blank_ratio"]["value"]
        except Exception as exc:  # 记账缺陷不改写已交付内容
            payload["coverage_account"] = {
                "contract": "commentary_coverage_account_v1",
                "status": "unavailable",
                "error_type": type(exc).__name__,
                "error": str(exc)[:300],
            }
            print(f"[phase3c] coverage account unavailable: {type(exc).__name__}: {exc}", flush=True)
        output_render_path.parent.mkdir(parents=True, exist_ok=True)
        output_render_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    result = {"pipeline_mode": "direct_round_v1", **totals, "editor": editor}
    if editor == "match":
        result["match_editor_audit"] = match_audit
    return result
