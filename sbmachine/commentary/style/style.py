"""Phase 3b — 风格模型：P2 事实流 → 整回合 B 写稿（direct_round_v1）。"""
from __future__ import annotations

import json
import math
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from sbmachine.common import load_config, load_hype_rules, resolve_backend, resolve_p3_concurrency
from sbmachine.commentary.style.emotion_policy import EmotionPolicy
from sbmachine.inference.protocol import _is_retryable_request_error
from sbmachine.commentary.style.prompt import (
    _extract_json_obj,
    _load_player_aliases,
    _strip_tags,
    is_visual_desc_fact,
    render_facts_for_prompt,
    visible_visual_context,
)


def _followup_prompt(targets: list[dict]) -> str:
    """同局定向追问：只点名这些拍，要求给出完整替换句，空答不清拍。"""
    return json.dumps({
        "density_followup": targets,
        "instruction": (
            "只重写下列 beat 的句子：为每个 beat 给出完整替换句（含要保留的原句），"
            "每句填 beat_id 和 speed_eligibility（normal 或 short_reaction）。"
            "没有值得说的内容就不要为该 beat 输出任何句子；"
            "未点名的 beat 由程序保留，不要输出它们的句子。不要输出解释。"
        ),
    }, ensure_ascii=False)


def _known_latin_names(aliases: dict) -> list[str]:
    """别名表展开为英文名清单（key=标准名 + ASCII 绰号），供中文过滤豁免。

    本场选手可能不在本回合事实 payload 里（该回合无其事实）——只靠 payload
    收割会漏（JDC 在 r001 无事实但被台词提到）。别名表是全库名单，覆盖稳定。
    """
    names: list[str] = []
    for key, value in (aliases or {}).items():
        if str(key).startswith("_"):
            continue
        names.append(str(key))
        if isinstance(value, dict):
            names.extend(str(a) for a in (value.get("spoken_aliases") or value.get("aliases") or []))
    return names


def _filter_aliases_to_match(aliases: dict, payload: list[dict]) -> dict:
    """别名表过滤到本场出场选手（旧窗口链 _aliases_hint 同哲学，2026-09-14）。

    全库表含大量无关选手（donk/ZywOo 等 12 人不在本场）与 _comment/_usage
    元数据键（内部实现说明泄漏进提示），占请求约 8.8% 且可能诱导模型提及
    无关选手。出场名单从全部回合事实 payload 收割（attacker/victim/player/
    focus_player/thrower/actor/related_players），全场收割保证每回合共享同一份完整名单。
    视觉供给的独立画面事实再补 players 列表与 POV，同为本场出场身份。
    """
    roster: set[str] = set()
    for entry in payload:
        for fact in (entry.get("round_fact_stream") or {}).get("facts") or []:
            p = fact.get("payload") or {}
            for key in ("attacker", "victim", "player", "focus_player", "thrower", "actor"):
                value = p.get(key)
                if isinstance(value, str) and value:
                    roster.add(value)
            related_players = p.get("related_players")
            if isinstance(related_players, list):
                roster.update(player for player in related_players
                              if isinstance(player, str) and player)
            # 在线视觉供给的独立画面：players 列表与 POV 同样是本场出场身份。
            if is_visual_desc_fact(fact):
                for name in p.get("players") or []:
                    if isinstance(name, str) and name:
                        roster.add(name)
                pov = p.get("pov")
                if isinstance(pov, str) and pov:
                    roster.add(pov)
    return {k: v for k, v in (aliases or {}).items()
            if not str(k).startswith("_") and str(k) in roster}


def run_phase3b_direct(
    *,
    rounds_p2_path: Path,
    output_draft_path: Path,
    config_path: Path,
    progress_sink=None,
) -> dict:
    """P3A 事实 → beat 请求 v4/v5 → B 候选 → llmb_draft_package_v5。

    每局一次首发，按密度最多一次同局定向追问，传输错误沿用既有重发预算。
    对齐 blocked 的回合不调用、如实 blocked。
    """
    from sbmachine.commentary.style.cloud_prompts import (
        apply_visible_fact_guidance,
        build_cloud_round_script_system,
        build_cloud_round_script_system_entertainment,
        build_cloud_round_script_user,
    )
    from sbmachine.commentary.style.round_facts import (
        FACT_CONTRACT, PIPELINE_MODE, assign_emotions, build_draft_package_v5, build_script_request,
        has_playable_material, load_round_fact_streams, retry_feedback,
        validate_script_response,
    )

    config = load_config(config_path)
    semantic_cfg = config.get("semantic", {}) if isinstance(config.get("semantic"), dict) else {}
    backend = resolve_backend(config, "style")
    if backend != "api":
        raise ValueError(f"direct_round_v1 requires style backend=api, got {backend!r}")
    import sbmachine.inference.llmb as _llmb
    llm_cfg, style_cfg = _llmb.style_runtime_config(config)
    writer_cfg = semantic_cfg.get("p3b_writer") or {}
    if writer_cfg.get("thinking") is not None:
        llm_cfg["thinking"] = dict(writer_cfg["thinking"])
    writer_max_tokens = writer_cfg.get("max_tokens")
    if writer_max_tokens:
        max_tokens = max(1, int(writer_max_tokens))
    elif semantic_cfg.get("cloud_style_output_max_tokens"):
        max_tokens = max(1, int(semantic_cfg["cloud_style_output_max_tokens"]))
    else:
        # 用户亲令（2026-11-30）：输入上限256k、输出上限128k，全线统一。无需节省，不许自作主张再给加上限或调小；要动这两个数，先问用户。
        max_tokens = max(1, int(semantic_cfg.get("style_output_max_tokens", 131072)))
    import sbmachine.inference.memory as cloud_memory
    gen_fn = cloud_memory.make_generate("llmb", semantic_cfg=semantic_cfg)

    payload = load_round_fact_streams(rounds_p2_path)
    # load_round_fact_streams 已校验：全部回合为 v2 合同且带规则基线；
    # 逐局参数段按本回合实际材料登记，不要求全场一致。
    rule_basis = dict(payload[0].get("round_fact_stream", {}).get("source", {}).get("rule_basis") or {})
    if not rule_basis:
        raise ValueError("p2_round_facts_v2 requires source.rule_basis; run Phase3A rule facts (phase3a_semantic) to produce it")
    round_rule_bases = [
        {
            "round_id": str((entry.get("round_fact_stream") or {}).get("round_id") or ""),
            "round_rule_keys": list(
                ((entry.get("round_fact_stream") or {}).get("source") or {})
                .get("rule_basis", {}).get("round_rule_keys") or []
            ),
        }
        for entry in payload
    ]
    speech_rate_cfg = semantic_cfg.get("speech_rate", {}) if isinstance(semantic_cfg.get("speech_rate"), dict) else {}
    from sbmachine.commentary.editing.speech_measure import resolve_speech_profile
    from sbmachine.commentary.style.density import (
        followup_beats, legal_speed_cap, measure_beat_load, omission_summary, process_pool,
    )
    from sbmachine.demo.playback import build_playback_ranges
    density = dict(semantic_cfg["density"])
    max_speed_factor = legal_speed_cap(config)
    # R2 单一尺子：容量、负载、追问线与密度工具共用 planned_duration_sec 口径。
    # 语速基准只认 semantic.speech_rate.base_char_per_sec，不设默认值兜底：
    # 缺失或非法直接失败，避免第三套魔法默认把估时尺子悄悄改掉。
    units_per_sec = speech_rate_cfg.get("base_char_per_sec")
    if (isinstance(units_per_sec, bool) or not isinstance(units_per_sec, (int, float))
            or not math.isfinite(float(units_per_sec)) or float(units_per_sec) <= 0):
        raise ValueError(
            "semantic.speech_rate.base_char_per_sec must be a finite positive number "
            "(no fallback default)"
        )
    speech_policy = {
        "units_per_sec": float(units_per_sec),
        "feature_unit_weights": dict(speech_rate_cfg.get("feature_unit_weights") or {}),
        "profile": resolve_speech_profile(config),
    }
    playback_by_id = build_playback_ranges(config, [
        {**entry, **entry["round_fact_stream"]} for entry in payload
    ])
    max_retries = max(0, min(3, int(style_cfg.get("style_max_retries", 3))))
    policy = EmotionPolicy.from_rules(load_hype_rules())
    aliases = _filter_aliases_to_match(_load_player_aliases(), payload)

    rounds_out: list[dict] = []
    requests_by_round: dict[str, dict] = {}
    recent_phrases: list[str] = []
    stats = {"ready": 0, "silent": 0, "blocked": 0, "failed": 0, "calls": 0}
    total = len(payload)

    # M8 复跑提速（2026-09-12 用户指令）：direct 链回合级并发。
    # 默认 1 = 原串行语义（测试基线）；>1 时回合并行处理。跨回合残留
    # （recent_phrases 风格残句、EmotionPolicy 历史）加锁按完成序演进——
    # 并发模式下属可接受的语义漂移，契约形状与单回合语义不变。
    import threading
    from concurrent.futures import ThreadPoolExecutor

    direct_concurrency = resolve_p3_concurrency(semantic_cfg)
    # 娱乐模式（style_flavor: entertainment）：B system 换整活口径；输出合同/
    # 验收/C 排程/TTS/P4 全链不变，仅文风授权分叉。
    style_flavor = str(semantic_cfg.get("style_flavor") or "standard")
    stats_lock = threading.Lock()
    phrase_lock = threading.Lock()
    policy_lock = threading.Lock()
    progress_lock = threading.Lock()
    progress_done = {"n": 0}
    # 最小失败留存：只在解析失败/传输失败进入重试或丢弃前写盘，成功路径不触碰。
    failures_dir = output_draft_path.parent / "failures"
    failures_lock = threading.Lock()

    def _failure_request_messages(raw: object, fallback: list[dict]) -> tuple[list[dict], str]:
        """优先取真正发出的 payload.messages；无响应时退回调用方构造的消息并标注。"""
        payload = getattr(raw, "request_payload", None)
        messages = payload.get("messages") if isinstance(payload, dict) else None
        if isinstance(messages, list) and all(isinstance(m, dict) for m in messages):
            return [dict(m) for m in messages], "response_payload"
        return [dict(m) for m in fallback], "caller_construction"

    def _failure_response_meta(raw: object) -> dict:
        """只保留接口实际提供的元数据；未提供一律 null，不猜。"""
        meta = {
            "finish_reason": None, "stop_reason": None, "http_status": None,
            "request_id": None, "usage": None,
        }
        if raw is None:
            return meta
        raw_response = getattr(raw, "raw_response", None)
        stop = None
        if isinstance(raw_response, dict):
            stop = raw_response.get("stop_reason")
            choices = raw_response.get("choices")
            if stop is None and isinstance(choices, list) and choices and isinstance(choices[0], dict):
                stop = choices[0].get("stop_reason")
        finish = getattr(raw, "finish_reason", None)
        usage = getattr(raw, "usage", None)
        meta.update({
            "finish_reason": finish if isinstance(finish, str) and finish else None,
            "stop_reason": stop if isinstance(stop, str) and stop else None,
            "http_status": getattr(raw, "http_status", None),
            "request_id": getattr(raw, "request_id", None),
            "usage": usage if isinstance(usage, dict) else None,
        })
        return meta

    def _persist_generation_failure(
        *, stage: str, round_id: str, attempt: int,
        request_messages: list[dict], raw: object | None, content: str | None,
        reason: str, gate_notes: list[dict] | None = None,
        exception_type: str | None = None,
    ) -> None:
        """逐次留存失败尝试；文件名按局号+attempt（+stage）稳定可查。"""
        messages, messages_source = _failure_request_messages(raw, request_messages)
        raw_response = getattr(raw, "raw_response", None)
        original: str | None = None
        original_source = "none"
        if isinstance(raw_response, dict):
            choices = raw_response.get("choices")
            if isinstance(choices, list) and choices and isinstance(choices[0], dict):
                message = choices[0].get("message")
                if isinstance(message, dict) and isinstance(message.get("content"), str):
                    original, original_source = message["content"], "raw_response.message.content"
        if original is None and isinstance(content, str):
            original, original_source = content, "generate_return"
        record = {
            "contract": "b_generation_failure_v1",
            "stage": stage,
            "round_id": round_id,
            "attempt": attempt,
            "failure_reason": reason,
            "request_messages": messages,
            "request_messages_source": messages_source,
            "original_response": original,
            "original_response_source": original_source,
            "has_response": original is not None,
            "gate_notes": list(gate_notes or []),
            "exception_type": exception_type,
            **_failure_response_meta(raw),
        }
        safe_id = re.sub(r"[^A-Za-z0-9_.-]", "_", str(round_id)) or "unknown"
        suffix = "-followup" if stage == "density_followup" else ""
        filename = f"{safe_id}{suffix}-attempt{attempt}.json"
        try:
            with failures_lock:
                failures_dir.mkdir(parents=True, exist_ok=True)
                (failures_dir / filename).write_text(
                    json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        except OSError as exc:
            print(f"[phase3b] failure persistence unavailable: {exc}", file=sys.stderr)

    def _progress(round_id: str, detail: str) -> None:
        with progress_lock:
            progress_done["n"] += 1
            completed_now = progress_done["n"]
        _emit_direct_progress(progress_sink, completed_now, total, round_id, detail)


    def _process_round_inner(entry: dict, index: int) -> dict:
        completed = index + 1
        stream = entry.get("round_fact_stream") or {}
        round_id = str(stream.get("round_id") or f"r{entry.get('round_no'):03d}")
        base_record = {
            "round_id": round_id,
            "round_no": entry.get("round_no"),
            "video_range": dict(stream.get("video_range") or {}),
            "facts": list(stream.get("facts") or []),
            "alignment": dict(stream.get("alignment") or {}),
            "candidates": [],
            "omitted_facts": [],
            "status_reason": None,
        }
        if stream.get("alignment", {}).get("status") != "usable":
            base_record["status"] = "blocked"
            base_record["status_reason"] = str(stream.get("alignment", {}).get("reason") or "alignment_blocked")
            with stats_lock:
                stats["blocked"] += 1
            _progress(round_id, "blocked")
            return base_record
        with phrase_lock:
            phrases_snapshot = list(recent_phrases)
        request, facts_by_id, fact_numbering = build_script_request(
            stream, aliases=aliases, recent_style_phrases=phrases_snapshot,
            speech_policy=speech_policy, density=density,
            include_position_segments=bool(semantic_cfg.get("b_include_position_segments", False)),
            style_flavor=style_flavor,
            map_name=str((config.get("paths") or {}).get("map_name") or ""),
        )
        rendered_request, _ = render_facts_for_prompt(request)
        visual_context = visible_visual_context(rendered_request)
        request = rendered_request
        timeline = request["timeline"]
        base_record.update(playback_by_id.get(round_id, {}))
        base_record.update(timeline=timeline, density_config=density, fact_numbering=fact_numbering,
                           speech_policy={k: v for k, v in speech_policy.items() if k != "profile"},
                           beat_load=measure_beat_load([], timeline, speech_policy=speech_policy))
        if base_record.get("playback_range"):
            request["playback_range"] = base_record["playback_range"]
            request["playback_basis"] = base_record.get("playback_basis", {})
        with stats_lock:
            requests_by_round[round_id] = request
        if not has_playable_material(facts_by_id):
            base_record["status"] = "silent"
            if bool((stream.get("diagnostics") or {}).get("budget_exhausted")):
                base_record["status_reason"] = "budget_exhausted"
            else:
                base_record["status_reason"] = "no_playable_material"
            with stats_lock:
                stats["silent"] += 1
            _progress(round_id, "silent")
            return base_record

        system = (
            build_cloud_round_script_system_entertainment(config)
            if style_flavor == "entertainment"
            else build_cloud_round_script_system(config)
        )
        system = apply_visible_fact_guidance(system, request)
        candidates: list[dict] = []
        omitted: list[dict] = []
        error: str | None = None
        attempts = 0
        feedback: str | None = None
        request_bytes: list[dict] = []
        response_attempts: list[dict] = []
        gate_notes: list[dict] = []
        for attempt in range(max_retries + 1):
            attempts = attempt + 1
            gate_notes = []
            with stats_lock:
                stats["calls"] += 1
            user_prompt = build_cloud_round_script_user(request, phrases_snapshot, feedback, style_flavor=style_flavor, already_rendered=True)
            log_ctx = {"stage": "phase3b_direct", "round_id": round_id, "attempt": attempt}
            # R5：触达最终发送的 messages——system + user_prompt（含 facts/aliases/
            # recent_phrases/本次反馈）的真实序列化字节计量；token 以服务端 usage 为准，
            # 字节仅作本地附加指标，不冒充 token。
            request_bytes.append({
                "attempt": attempt,
                "system_bytes": len(system.encode("utf-8")),
                "user_bytes": len(user_prompt.encode("utf-8")),
                "total_request_bytes": len(system.encode("utf-8")) + len(user_prompt.encode("utf-8")),
            })
            try:
                # v13：不传 response_format=json_object——它强制顶层为 JSON 对象，
                # 与裸台词合同的顶层数组矛盾（deepseek 空壳/四不像输出的诱因之一）。
                # 防跑偏由提示要求 + v12 三级容错收卷承担。C 侧响应顶层本就是
                # 对象，其 json_object 保留不冲突。
                raw = gen_fn(user_prompt, llm_cfg, system, max_tokens=max_tokens,
                             log_ctx=log_ctx)
                content = raw if isinstance(raw, str) else (getattr(raw, "content", "") or str(raw))
            except Exception as exc:  # 基础设施错误：计入重试预算，反馈后重试
                error = f"transport_error:{type(exc).__name__}"
                response_attempts.append({
                    "attempt": attempt, "outcome": "transport_error", "reason": error,
                    "gate_notes": [], "exception_type": type(exc).__name__,
                })
                _persist_generation_failure(
                    stage="script", round_id=round_id, attempt=attempt,
                    request_messages=[{"role": "system", "content": system},
                                      {"role": "user", "content": user_prompt}],
                    raw=None, content=None, reason=error, exception_type=type(exc).__name__,
                )
                feedback = f"请求失败（{type(exc).__name__}），请重新输出完整 JSON。"
                continue
            # v12 裸台词合同顶层是数组：_extract_json_obj 只认 dict（旧对象合同），
            # 裸数组会被它拒收成 None。拒收时原样透传原文，交给
            # validate_script_response 的三级容错（裸数组/套壳 dict/正则抓数组）收卷。
            parsed = _extract_json_obj(content)
            if parsed is None:
                parsed = content
            candidates, omitted, error, gate_notes = validate_script_response(
                parsed,
                round_id=round_id,
                facts_by_id=facts_by_id,
                fact_numbering=fact_numbering,
                known_names=_known_latin_names(aliases), density=density,
            )
            if error is None:
                outcome = "accepted" if candidates else "accepted_empty"
            elif error == "unparseable":
                outcome = "content_unparseable"
            else:
                outcome = "response_error"
            response_attempts.append({
                "attempt": attempt, "outcome": outcome, "reason": error,
                "gate_notes": list(gate_notes),
            })
            if error is not None:
                _persist_generation_failure(
                    stage="script", round_id=round_id, attempt=attempt,
                    request_messages=[{"role": "system", "content": system},
                                      {"role": "user", "content": user_prompt}],
                    raw=raw, content=content, reason=error, gate_notes=gate_notes,
                )
            if error is None:
                break
            feedback = retry_feedback(error, facts_by_id, candidates, style_flavor=style_flavor)
        final_status = "failed" if error is not None else ("ready" if candidates else "silent")
        final_reason = error if error is not None else (None if candidates else "no_playable_content")
        # 所有实际调用都随正式 B 包封存；末次原因不能覆盖此前的技术失败。
        base_record.update({
            "status": final_status, "status_reason": final_reason,
            "attempts": attempts, "request_bytes": request_bytes, "gate_notes": list(gate_notes),
            "b_response_diagnostics": {
                "contract": "b_response_diagnostics_v1",
                "final_status": final_status, "final_reason": final_reason,
                "attempts": response_attempts,
            },
        })
        if error is None:
            base_record["request_messages"] = [{"role": "system", "content": system},
                                               {"role": "user", "content": user_prompt}]
        if error is not None:
            base_record["omitted_facts"] = omitted
            with stats_lock:
                stats["failed"] += 1
            _progress(round_id, f"failed:{error}")
            return base_record
        playback_end = float((base_record.get("playback_range") or stream["video_range"])["end_sec"])
        candidates, density_omissions = process_pool(
            candidates, facts_by_id, timeline, density=density, playback_end_sec=playback_end,
            visual_context=visual_context, speech_policy=speech_policy, max_speed_factor=max_speed_factor,
        )
        omitted.extend(density_omissions)
        initial_load = measure_beat_load(candidates, timeline, speech_policy=speech_policy)
        targets = followup_beats(initial_load, density=density)
        base_record["initial_beat_load"] = initial_load
        followup_record = {
            "targets": targets, "calls": 0, "sent": 0, "answered": 0,
            "answered_no_change": 0, "applied_beats": [], "attempts": [],
        }
        base_record["density_followup"] = followup_record
        if targets:
            # 点名拍集合是追问应用边界：只允许这些拍的改稿回到句池。
            target_ids = {row["beat_id"] for row in targets}
            followup_record["named_beat_share"] = round(
                len(targets) / max(1, len(timeline)), 3)
            followup_prompt = _followup_prompt(targets)
            messages = [{"role": "system", "content": system},
                        {"role": "user", "content": user_prompt},
                        {"role": "assistant", "content": content},
                        {"role": "user", "content": followup_prompt}]
            followup_record["messages"] = messages
            for attempt in range(max_retries + 1):
                with stats_lock:
                    stats["calls"] += 1
                followup_record["calls"] += 1
                followup_record["sent"] += 1
                attempt_row = {"attempt": attempt}
                try:
                    raw_followup = gen_fn("", llm_cfg, "", max_tokens=max_tokens, messages=messages,
                        log_ctx={"stage": "phase3b_density_followup", "round_id": round_id, "attempt": attempt})
                    followup_content = raw_followup if isinstance(raw_followup, str) else (getattr(raw_followup, "content", "") or str(raw_followup))
                except Exception as exc:
                    attempt_row.update(outcome="transport_error", reason=type(exc).__name__)
                    _persist_generation_failure(
                        stage="density_followup", round_id=round_id, attempt=attempt,
                        request_messages=messages, raw=None, content=None,
                        reason=f"transport_error:{type(exc).__name__}",
                        exception_type=type(exc).__name__,
                    )
                    followup_record["attempts"].append(attempt_row)
                    # 只有传输失败重试；其他异常记一次类型并沿用首稿。
                    if _is_retryable_request_error(exc) and attempt < max_retries:
                        continue
                    # 非传输错误或传输重试用尽：记一次类型，沿用首稿。
                    followup_record["error"] = type(exc).__name__
                    break
                attempt_row["outcome"] = "responded"
                followup_record["answered"] += 1
                followup_record["response"] = followup_content
                replacement, replacement_omitted, replacement_error, replacement_notes = validate_script_response(
                    followup_content, round_id=round_id, facts_by_id=facts_by_id, fact_numbering=fact_numbering,
                    known_names=_known_latin_names(aliases), density=density,
                )
                gate_notes.extend(replacement_notes)
                omitted.extend(replacement_omitted)
                if replacement_error is not None:
                    attempt_row.update(outcome="unusable_response", reason=replacement_error)
                    followup_record["attempts"].append(attempt_row)
                    _persist_generation_failure(
                        stage="density_followup", round_id=round_id, attempt=attempt,
                        request_messages=messages, raw=raw_followup,
                        content=followup_content, reason=replacement_error,
                        gate_notes=replacement_notes,
                    )
                    break
                replacement, replacement_ledger = process_pool(
                    replacement, facts_by_id, timeline, density=density, playback_end_sec=playback_end,
                    visual_context=visual_context, speech_policy=speech_policy, max_speed_factor=max_speed_factor,
                )
                omitted.extend(replacement_ledger)
                # 逐拍应用：只有该拍至少一条有效改稿才替换，空答不清拍。
                by_beat: dict[str, list[dict]] = {}
                for item in replacement:
                    if item["beat_id"] in target_ids:
                        by_beat.setdefault(item["beat_id"], []).append(item)
                    else:
                        omitted.append({"candidate_id": item["candidate_id"],
                                        "fact_id": (item["fact_ids"] or [None])[0],
                                        "fact_ids": item["fact_ids"],
                                        "reason": "followup_outside_named_beats"})
                applied = sorted(by_beat)
                if applied:
                    candidates = [c for c in candidates if c["beat_id"] not in by_beat]
                    candidates.extend(item for beat in applied for item in by_beat[beat])
                    followup_record["applied_beats"] = applied
                    attempt_row.update(outcome="applied", applied_beats=applied)
                else:
                    # 应答可解析但没给出任何有效改稿（例如只回 []）：如实记为
                    # 无改动，不算应答失败也不算应用，首稿继续有效。
                    followup_record["answered_no_change"] = (
                        followup_record.get("answered_no_change", 0) + 1)
                    attempt_row.update(outcome="answered_without_change")
                followup_record["attempts"].append(attempt_row)
                break
        if followup_record["targets"]:
            followup_record["applied_beat_share"] = round(
                len(followup_record["applied_beats"]) / len(followup_record["targets"]), 3)
        candidates, final_ledger = process_pool(
            candidates, facts_by_id, timeline, density=density, playback_end_sec=playback_end,
            visual_context=visual_context, speech_policy=speech_policy, max_speed_factor=max_speed_factor,
        )
        omitted.extend(final_ledger)
        candidates.sort(key=lambda c: c["opening_sec"])
        for number, c in enumerate(candidates, 1):
            c["candidate_id"] = f"{round_id}_c{number:03d}"
        base_record["beat_load"] = measure_beat_load(candidates, timeline, speech_policy=speech_policy)
        base_record["omitted_facts"] = omitted
        base_record["omission_summary"] = omission_summary(omitted, facts_by_id)
        if not candidates:
            base_record["status"] = "silent"
            base_record["status_reason"] = "empty_after_density_processing"
            with stats_lock:
                stats["silent"] += 1
            _progress(round_id, "silent")
            return base_record
        with policy_lock:
            candidates, emotion_gate_notes = assign_emotions(candidates, facts_by_id, policy)
        base_record["candidates"] = candidates
        base_record["beat_load"] = measure_beat_load(candidates, timeline, speech_policy=speech_policy)
        base_record["request_messages"] = [{"role": "system", "content": system},
                                           {"role": "user", "content": user_prompt}]
        base_record["omitted_facts"] = omitted
        # 密度修缮 R0：情绪融合剥离控制标签的留痕并入 B 层 gate_notes。
        base_record["gate_notes"] = list(gate_notes) + list(emotion_gate_notes)
        with stats_lock:
            stats["ready"] += 1
        with phrase_lock:
            for candidate in candidates:
                recent_phrases.append(_strip_tags(candidate["text"])[:40])
            del recent_phrases[:-6]
        _progress(round_id, "ready")
        return base_record

    def _failed_round_record(entry: dict, exc: BaseException) -> dict:
        """单回合异常兜底记录：回合级失败，如实记异常类型，不连坐其他回合。"""
        stream = entry.get("round_fact_stream") if isinstance(entry, dict) else None
        if not isinstance(stream, dict):
            stream = {}
        round_no = entry.get("round_no") if isinstance(entry, dict) else None
        round_id = str(stream.get("round_id") or "")
        if not round_id:
            round_id = f"r{round_no:03d}" if type(round_no) is int else "r_unknown"
        return {
            "round_id": round_id,
            "round_no": round_no,
            "video_range": dict(stream.get("video_range") or {}),
            "facts": list(stream.get("facts") or []),
            "alignment": dict(stream.get("alignment") or {}),
            "candidates": [],
            "omitted_facts": [],
            "status": "failed",
            "status_reason": f"round_exception:{type(exc).__name__}",
            "exception_type": type(exc).__name__,
            "exception_message": str(exc)[:500],
        }

    def _record_is_expressible(record: dict) -> bool:
        """回合记录能否如实表达成 llmb_draft_package_v5 的回合条目。

        入口合同（preflight.validate_llmb_draft_package_v5）要求每回合
        video_range 数值合法、facts 条目带 fact_id/kind/established_at_sec。
        表达不出来就不是「单回合处理失败」，而是输入合同不符——必须整段
        非零退出，不能靠回合级兜底把坏输入包装成可交付包。
        """
        video_range = record.get("video_range")
        if not isinstance(video_range, dict):
            return False
        start, end = video_range.get("start_sec"), video_range.get("end_sec")
        if any(isinstance(t, bool) or not isinstance(t, (int, float)) for t in (start, end)):
            return False
        if not float(start) < float(end):
            return False
        for fact in record.get("facts") or []:
            if not isinstance(fact, dict):
                return False
            if not fact.get("fact_id") or not fact.get("kind") or "established_at_sec" not in fact:
                return False
        return True

    def _process_round(entry: dict, index: int) -> dict:
        """回合级异常边界（审计 4.3 第 1 位）。

        边界划法：入口校验与全局资源（P2 事实流载入、配置、模型闭包）在
        run_phase3b_direct 函数体里，失败仍整段非零退出；本边界只覆盖
        「单回合处理内」的未捕获异常——该回合记 failed（status_reason 带
        异常类型），其余回合结果照常汇总、产物照常写出。

        例外：兜底记录本身表达不成合法包内回合（video_range/facts 不合
        合同）时，说明异常根因是输入合同不符，重抛走段级失败——不把坏输入
        包装成可交付产物。
        """
        try:
            return _process_round_inner(entry, index)
        except Exception as exc:  # 单回合异常：记为该回合失败，不连坐
            record = _failed_round_record(entry, exc)
            if not _record_is_expressible(record):
                raise
            with stats_lock:
                stats["failed"] += 1
            # 异常回合同样算「已处理」：进度计数照常推进，否则并发模式
            # completed 永远差一格。
            _progress(record["round_id"], f"failed:round_exception:{type(exc).__name__}")
            return record

    if direct_concurrency == 1:
        for index, entry in enumerate(payload):
            rounds_out.append(_process_round(entry, index))
    else:
        results: list[dict | None] = [None] * total
        with ThreadPoolExecutor(max_workers=direct_concurrency, thread_name_prefix="phase3b-direct") as executor:
            futures = {executor.submit(_process_round, entry, index): index
                       for index, entry in enumerate(payload)}
            for future, index in futures.items():
                results[index] = future.result()
        rounds_out = [record for record in results if record is not None]

    package = build_draft_package_v5(
        rounds=rounds_out,
        fact_contract=FACT_CONTRACT,
        rule_basis=rule_basis,
        round_rule_bases=round_rule_bases,
        style_flavor=style_flavor,
    )
    output_draft_path.parent.mkdir(parents=True, exist_ok=True)
    output_draft_path.write_text(json.dumps(package, ensure_ascii=False, indent=2), encoding="utf-8")
    # 成稿定向修订：按 legal 完整句安放账的空档补写/迁移；生产配置默认启用，未配置时不自动触发。
    revision_cfg = semantic_cfg.get("draft_revision") or {}
    if revision_cfg.get("enabled", False):
        from sbmachine.commentary.style.draft_revision import revise_rounds
        package["draft_revision"] = revise_rounds(
            rounds_out, config=config, gen_fn=gen_fn, requests_by_round=requests_by_round,
        )
        output_draft_path.write_text(json.dumps(package, ensure_ascii=False, indent=2), encoding="utf-8")
        stats["revision_stop_reason"] = package["draft_revision"]["stop_reason"]
        stats["revision_calls"] = package["draft_revision"]["calls"]
    return {"pipeline_mode": PIPELINE_MODE, "rounds": len(rounds_out), **stats}


def _emit_direct_progress(progress_sink, completed: int, total: int, round_id: str, detail: str) -> None:
    if progress_sink is None:
        return
    try:
        progress_sink(completed, total, "round", f"{round_id}:{detail}")
    except Exception:
        pass
