"""成稿定向修订：按 legal 完整句安放账的空档做定向补写与迁移。

窗口机会取自 legal 正式覆盖账（`sbmachine/commentary/editing/legal_coverage.py`）的空档；
补丁逐条核验成立时间、有效期、依赖、整句边界与名义预算，并保留当前最好稿。

守门口径：
- 事实成立时间与有效期：窗口内新增句只引用当时已成立且仍有效的原事实；
- 依赖：引用事实的 depends_on 必须在窗口内同样成立；
- 整句边界：新句必须整句落在窗口内（at + 估时 <= 窗口 end）；
- 名义预算：全场名义话量 <= 局跨度 x max_speech_ratio（默认 0.8 = 1179.2s）。

失败处理：模型不可用、响应不可解析、补丁不可安放时保留当前稿并留痕，
不因内容或覆盖不足报错退出。
"""
from __future__ import annotations

import json
from copy import deepcopy
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from typing import Any, Callable

from sbmachine.commentary.style.cloud_prompts import (
    apply_visible_fact_guidance,
    has_visible_engagement_delta,
    strip_engagement_delta_legend,
)
from sbmachine.commentary.style.density import (
    _ceil_ms,
    estimate_sec,
    legal_speed_cap,
    process_pool,
    visual_desc_window,
)
from sbmachine.commentary.style.prompt import (
    is_visual_desc_fact,
    render_facts_for_prompt,
    visible_visual_context,
)
from sbmachine.commentary.style.round_facts import (
    _script_fact_payload,
    compact_request_for_llm,
    validate_script_response,
)

REVISION_SYSTEM = (
    "你是CS2解说成稿的定向修订编辑，保留玩机器自然口语风格与推演节奏。"
    "核心任务是利用editorial_windows里的真实空档补写有价值的新句，填补画面与解说空白。"
    "editorial_windows是legal完整句安放账算出的空档（原片秒），只是编辑定位，不是新事实；"
    "facts和background_state只保留与本轮空档相关的原供给，编号沿用原请求。"
    "每个窗口的opportunities只列出当时已成立且足够讲完一句的材料，并标出该点剩余可用秒数max_speech_sec"
    "（若某条引用到期更早，会在tight_ref_max_sec标出其单条上限秒数，引用它时句长不得超过该上限）。"
    "只引用available_refs里的原编号及其已成立依赖；新增句至少包含一个unused_refs里的支撑事实。"
    "现有台词已用过的关键事件/交火差量/画面不要再单独写成新句（投递上限会整条丢弃）；"
    "普通站位/人数/道具余量等背景事实可以反复作支撑。"
    "优先补有局势价值的窗口：讲站位博弈、道具意图、残血压力、等待依据、经济压力或已成立的主线；"
    "保持口语自然，不念“画面：”前缀、X光轮廓/HUD词、站位缩写码（如一B二A二中）、弹跳次数或“我会理解成”这类书面套话。"
    "不要轻易用drop_candidate_ids删除现有正常台词——只在原句明显重复、有事实错误或match_budget.remaining_speech_sec确实不足时才删或替换。"
    "一个事实可以支撑不同角度的局势分析，但不要换句话重复播报同一事件，不靠报数或泛泛评价拖时长。"
    "未发生的事不能写成事实；推测须挂靠此刻依据（用自然口语或问句），不能预告晚结果。"
    "点位用事实里的中文名或分区，不自行翻译英文callout。"
    "每个新增或替换句指定window_id与not_before_sec（原片绝对秒），句长须在max_speech_sec与所引tight_ref_max_sec内讲完。"
    "每个新增或替换句必填speed_eligibility（normal或short_reaction）；short_reaction只用于本句自身就是短促、即时的事件反应，普通叙述、铺垫、分析、长复句、回望总结用normal。"
    "B只声明资格，不输出或决定数值速度，不改release、valid_until、playback_end、refs或正文。"
    "每个窗口最多一句，整轮新增不超过4句；确实无新增价值或空间不足的窗口写入unfilled_windows，保留最好稿。"
    "只输出JSON对象：{\"moves\":[{\"candidate_id\":\"原id\",\"window_id\":\"w001\",\"not_before_sec\":0}],"
    "\"replacements\":[{\"candidate_id\":\"原id\",\"window_id\":\"w001\",\"text\":\"新正文\",\"refs\":[1],"
    "\"expression\":\"从容叙述\",\"speed_eligibility\":\"normal\",\"not_before_sec\":0}],"
    "\"additions\":[{\"window_id\":\"w001\",\"text\":\"补写正文\",\"refs\":[1],\"expression\":\"从容叙述\","
    "\"speed_eligibility\":\"normal\",\"not_before_sec\":0,\"requires_candidate_ids\":[]}],\"drop_candidate_ids\":[],"
    "\"unfilled_windows\":[{\"window_id\":\"w002\",\"reason\":\"无新的合理内容\"}]}。"
    "没有修改的数组留空，不输出解释或Markdown。"
)


def _dependency_facts(refs: list[str], facts_by_id: dict) -> set[str]:
    result, pending = set(refs), list(refs)
    while pending:
        for dep in facts_by_id[pending.pop()].get("depends_on") or []:
            if dep in facts_by_id and dep not in result:
                result.add(dep)
                pending.append(dep)
    return result


def _facts_for_window(facts_by_id: dict, left: float, right: float, *, timeline=None,
                      lookback_delay_sec=None, window_end=None) -> list[str]:
    """窗口内可用事实：开口与完整句末分别按所属拍、t+D 与原窗口结尾判定。"""
    available = set()
    for fid, fact in facts_by_id.items():
        established = float(fact["established_at_sec"])
        if established > left + 1e-6:
            continue
        if is_visual_desc_fact(fact):
            if timeline is None or lookback_delay_sec is None:
                continue
            window = visual_desc_window(fact, timeline, lookback_delay_sec, range_end=window_end)
            if window is None:
                continue
            if (left + 1e-6 < window["lower"]
                    or left > min(window["latest_opening"], window["beat_end"]) + 1e-6
                    or left >= window["sentence_end"] - 1e-6
                    or right > window["sentence_end"] + 1e-6):
                continue
        else:
            valid = fact.get("valid_until_sec")
            if valid is not None and float(valid) < right:
                continue
        available.add(fid)
    changed = True
    while changed:
        changed = False
        for fid in list(available):
            if any(dep not in available for dep in facts_by_id[fid].get("depends_on") or []):
                available.remove(fid)
                changed = True
    return sorted(available)

def _fact_ceiling_sec(fact: dict, *, timeline=None, lookback_delay_sec=None, window_end: float | None = None) -> float | None:
    """返回单条事实在本空档内的句末最晚可用秒数（供窗口提示紧约束引用上限）。"""
    if is_visual_desc_fact(fact):
        if timeline is None or lookback_delay_sec is None:
            return None
        win = visual_desc_window(fact, timeline, lookback_delay_sec, range_end=window_end)
        return float(win["sentence_end"]) if win is not None else None
    valid = fact.get("valid_until_sec")
    if valid is None:
        return window_end
    val = float(valid)
    return min(val, window_end) if window_end is not None else val


def legal_windows(round_account: dict, facts_by_id: dict, numbering: dict[str, int],
                  minimum: float, used_key_refs: set[str] | None = None,
                  *, timeline=None, lookback_delay_sec=None, min_line_sec: float = 0.0) -> list[dict]:
    """把 legal 账的回合空档转成修订窗口；机会点只在窗口内事实成立且留够最短句长之后。

    used_key_refs 是现有台词已用掉的关键/计费事实：这些事实不能再作为新句的
    唯一支撑（投递上限会整条丢弃），因此单独标出，新增句优先用 unused_refs。
    min_line_sec 用最短可播句长预检 _facts_for_window(at, at + min_line_sec)，
    避免把临近 beat_end 或 valid_until_sec、写不出完整句的钓鱼引用塞进窗口。
    """
    from sbmachine.commentary.style.density import restricted_fact

    used = set(used_key_refs or ())
    floor = max(0.0, float(min_line_sec or 0.0))
    windows = []
    for index, gap in enumerate(round_account.get("blank_windows") or [], 1):
        left = float(gap["start_sec"]["value"])
        right = float(gap["end_sec"]["value"])
        if right - left < floor - 1e-6:
            continue
        moments = sorted({left, *[float(f["established_at_sec"]) for f in facts_by_id.values()
                                  if left < float(f["established_at_sec"]) < right]})
        opportunities = []
        for at in moments:
            remaining = right - at
            if remaining < floor - 1e-6:
                continue
            available = _facts_for_window(facts_by_id, at, at + floor,
                                          timeline=timeline, lookback_delay_sec=lookback_delay_sec,
                                          window_end=right)
            if available:
                refs = [numbering[fid] for fid in available if fid in numbering]
                unused = [numbering[fid] for fid in available if fid in numbering
                          and (fid not in used or (not is_visual_desc_fact(facts_by_id[fid])
                                                   and not restricted_fact(facts_by_id[fid])))]
                if not unused:
                    continue
                tight_max: dict[str, float] = {}
                for fid in available:
                    if fid not in numbering:
                        continue
                    ceil_sec = _fact_ceiling_sec(facts_by_id[fid], timeline=timeline,
                                                 lookback_delay_sec=lookback_delay_sec, window_end=right)
                    if ceil_sec is not None and ceil_sec < right - 0.15:
                        tight_max[str(numbering[fid])] = round(max(0.0, ceil_sec - at), 2)
                opp: dict[str, Any] = {
                    "not_before_sec": _ceil_ms(at),
                    "max_speech_sec": round(remaining, 2),
                    "available_refs": refs,
                    "unused_refs": unused,
                }
                if tight_max:
                    opp["tight_ref_max_sec"] = tight_max
                opportunities.append(opp)
        if opportunities:
            windows.append({"window_id": f"w{index:03d}", "start_sec": round(left, 3), "end_sec": round(right, 3),
                            "seconds": round(right - left, 3), "priority": right - left >= minimum,
                            "opportunities": opportunities})
    return sorted(windows, key=lambda row: (not row["priority"], -row["seconds"]))


def _apply_patch(record: dict, response: dict, request: dict, windows: list[dict], pass_no: int,
                 *, density: dict, speech_policy: dict, known_names: list[str],
                 max_speed_factor: float | None = None,
                 visual_context: dict | None = None, original_visual_context: dict | None = None) -> tuple[dict, list[dict]]:
    facts = {fact["fact_id"]: fact for fact in record["facts"]}
    numbering = {fact["fact_id"]: fact["n"] for fact in [*request["facts"], *request.get("background_state", [])]}
    timeline = record.get("timeline") or []
    delay = float(density["lookback_max_delay_sec"])
    visual_context = visual_context if visual_context is not None else visible_visual_context(request)
    original_context = (original_visual_context if original_visual_context is not None
                        else visible_visual_context(request))
    window_by_id = {window["window_id"]: window for window in windows}
    # 只深拷贝会被改写的候选与遗漏账；record 里还有请求/审计大字段，
    # 整包 deepcopy 会连模型响应对象一起复制（str 子类不可复制）。
    trial = dict(record)
    trial["candidates"] = deepcopy(record.get("candidates") or [])
    trial["omitted_facts"] = list(record.get("omitted_facts") or [])
    audit: list[dict] = []
    by_id = {c["candidate_id"]: c for c in trial["candidates"]}
    for move in response.get("moves") or []:
        if not isinstance(move, dict):
            continue
        cid, window = move.get("candidate_id"), window_by_id.get(move.get("window_id"))
        if cid not in by_id or not window:
            continue
        candidate = by_id[cid]
        requested = _as_float(move.get("not_before_sec"))
        at = max(requested if requested is not None else window["start_sec"], window["start_sec"])
        duration = estimate_sec(candidate["text"], candidate.get("emotion"), speech_policy=speech_policy)
        allowed = _facts_for_window(facts, at, at + duration,
                                    timeline=timeline, lookback_delay_sec=delay,
                                    window_end=window["end_sec"])
        # 独立画面合法性已由 _facts_for_window 的 is_visual_desc_fact 窗口校验覆盖；
        # moves 不再重复宿主 by_fact 补充循环。
        if (at + duration <= window["end_sec"]
                and set(candidate["fact_ids"]) <= set(allowed)):
            candidate["not_before_sec"] = at
            audit.append({"kind": "relocated", "candidate_id": cid, "after_sec": at,
                          "fact_ids": list(candidate["fact_ids"])})
    for action in ("replacements", "additions"):
        for index, item in enumerate(response.get(action) or [], 1):
            if not isinstance(item, dict):
                continue
            cid = item.get("candidate_id") if action == "replacements" else f"{record['round_id']}_fill_{pass_no}_{index:03d}"
            if action == "replacements" and cid not in by_id:
                continue
            parsed, _, error, notes = validate_script_response(
                [item], round_id=record["round_id"], facts_by_id=facts,
                fact_numbering=numbering, known_names=known_names, density=density,
            )
            if error or not parsed or any(note["kind"] == "refs_out_of_range" for note in notes):
                audit.append({"kind": "unusable_patch_item", "candidate_id": cid, "reason": error or "unknown_refs"})
                continue
            candidate = parsed[0]
            window = window_by_id.get(item.get("window_id"))
            # 压缩原句可留原位；新增内容必须有真实空档和原事实支撑。
            if window is None and action == "additions":
                audit.append({"kind": "unplaced_patch_item", "candidate_id": cid})
                continue
            original = by_id.get(cid)
            requested = _as_float(item.get("not_before_sec"))
            if requested is None:
                requested = window["start_sec"] if window else float(original["opening_sec"])
            at = requested
            if window:
                at = max(at, window["start_sec"])
            # 仅在合法成立下界与当前窗口内做毫秒对齐与微调，不早于任一引用事实成立时刻、不跨出原窗口。
            fact_ests = [float(facts[fid]["established_at_sec"]) for fid in candidate["fact_ids"] if fid in facts]
            earliest_legal = _ceil_ms(max([window["start_sec"] if window else 0.0, *fact_ests])) if fact_ests else _ceil_ms(at)
            at = _ceil_ms(max(at, earliest_legal))
            duration = estimate_sec(candidate["text"], candidate.get("emotion"), speech_policy=speech_policy)
            allowed = _facts_for_window(facts, at, at + duration,
                                        timeline=timeline, lookback_delay_sec=delay,
                                        window_end=window["end_sec"] if window else None)
            if (window and candidate["fact_ids"]
                    and (not set(candidate["fact_ids"]) <= set(allowed) or at + duration > window["end_sec"])
                    and earliest_legal < at - 1e-6):
                # 若模型给的 not_before_sec 偏晚（估算偏差），回退到同一空档内事实均已成立的最早合法起点再验一次。
                fallback_allowed = _facts_for_window(facts, earliest_legal, earliest_legal + duration,
                                                     timeline=timeline, lookback_delay_sec=delay,
                                                     window_end=window["end_sec"])
                if (earliest_legal + duration <= window["end_sec"]
                        and set(candidate["fact_ids"]) <= set(fallback_allowed)):
                    at = earliest_legal
                    allowed = fallback_allowed
            if (not candidate["fact_ids"] or not set(candidate["fact_ids"]) <= set(allowed)
                    or (window and at + duration > window["end_sec"])):
                audit.append({"kind": "unplaceable_patch_item", "candidate_id": cid,
                              "reason": "fact_time_or_window", "fact_ids": candidate["fact_ids"],
                              "text": candidate["text"]})
                continue
            candidate.update(candidate_id=cid, not_before_sec=at,
                             requires_candidate_ids=list(item.get("requires_candidate_ids")
                                                         or (original or {}).get("requires_candidate_ids") or []))
            if original:
                candidate["delivery_mode"] = original.get("delivery_mode", "live")
            by_id[cid] = candidate
            audit.append({"kind": "revised" if original else "added", "candidate_id": cid,
                          "before_text": (original or {}).get("text"), "text": candidate["text"],
                          "fact_ids": candidate["fact_ids"], "not_before_sec": at})
    drops = set(response.get("drop_candidate_ids") or [])
    dependent_ids = {cid for candidate in by_id.values() for cid in candidate.get("requires_candidate_ids") or []}
    for cid in drops - dependent_ids:
        if cid in by_id:
            audit.append({"kind": "dropped", "candidate_id": cid, "text": by_id[cid]["text"],
                          "fact_ids": by_id[cid]["fact_ids"]})
            del by_id[cid]
    new_ids = {str(a.get("candidate_id")) for a in audit
               if a.get("kind") in {"added", "revised"}}
    old_candidates = [c for c in by_id.values() if str(c["candidate_id"]) not in new_ids]
    new_candidates = [c for c in by_id.values() if str(c["candidate_id"]) in new_ids]
    by_candidate_context = {str(c["candidate_id"]): original_context for c in old_candidates}
    by_candidate_context.update({str(c["candidate_id"]): visual_context for c in new_candidates})
    merged_context = {"default": original_context, "by_candidate": by_candidate_context}
    candidates, omissions = process_pool(old_candidates + new_candidates, facts, record["timeline"], density=density,
                                         playback_end_sec=float((record.get("playback_range") or record["video_range"])["end_sec"]),
                                         visual_context=merged_context, speech_policy=speech_policy,
                                         max_speed_factor=max_speed_factor)
    kept_ids = {str(candidate.get("candidate_id")) for candidate in candidates}
    for row in audit:
        if row.get("kind") in {"added", "revised", "relocated"}:
            row["retained"] = str(row.get("candidate_id")) in kept_ids
    trial["candidates"] = candidates
    trial["omitted_facts"] = [*trial.get("omitted_facts", []), *omissions]
    return trial, audit


def _as_float(value) -> float | None:
    """模型给的秒值只接受有限数值；其余形态（对象/列表/字符串杂项）当缺省。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if value == value and abs(float(value)) != float("inf") else None


def _compact_windows(windows: list[dict]) -> list[dict]:
    """审计只留窗口定位与机会点数量；完整 available_refs 不进包，避免重复堆数据。"""
    return [{key: window[key] for key in ("window_id", "start_sec", "end_sec", "seconds", "priority")}
            | {"opportunity_count": len(window.get("opportunities") or [])}
            for window in windows]


def _frac_covered(total: dict) -> Fraction:
    return Fraction(str(total["covered_sec"]["exact"]))


def _nominal_sec(candidates: list[dict], speech_policy: dict) -> Fraction:
    return sum((Fraction(str(estimate_sec(c["text"], c.get("emotion"), speech_policy=speech_policy)))
                for c in candidates), Fraction())


def run_draft_revision(rounds: list[dict], requests: dict, *, config: dict, density: dict,
                       speech_policy: dict, gen_fn, llm_cfg: dict, max_tokens: int,
                       known_names: list[str], measure: Callable[[list[dict]], dict],
                       measure_round: Callable[[dict], dict], concurrency: int = 1,
                       max_speed_factor: float | None = None,
                       checkpoint: Callable[[dict], None] | None = None,
                       progress: Callable[[int, str, str, float], None] | None = None) -> dict:
    """最多两遍定向修订，始终保留可交付稿；超授权预算停止并交缺口账。

    同一遍内按局并发请求（不改变补丁接受顺序：仍按空白从大到小顺序落账），
    补丁接受是串行的，名义预算按全场累计检查，不会因并发超支。
    """
    from concurrent.futures import ThreadPoolExecutor

    maximum = Fraction(str(config.get("max_speech_ratio", 0.8)))
    minimum = float(config.get("min_window_sec", 8.0))
    max_windows = max(1, int(config.get("max_windows_per_round", 3)))
    max_passes = max(1, min(2, int(config.get("max_passes", 2))))
    report: dict[str, Any] = {"passes": [], "stop_reason": None, "calls": 0}
    for record in rounds:
        record["initial_candidates"] = deepcopy(record.get("candidates") or [])
        record["draft_revision_audit"] = []
    report["initial"] = measure(rounds)["total"]
    span = sum((Fraction(str((record.get("playback_range") or record["video_range"])["end_sec"]))
                - Fraction(str((record.get("playback_range") or record["video_range"])["start_sec"]))
                for record in rounds), Fraction())
    cap = span * maximum
    report["maximum_speech_sec"] = float(cap)
    for pass_no in range(1, max_passes + 1):
        current = measure(rounds)
        used = sum((_nominal_sec(r.get("candidates") or [], speech_policy) for r in rounds), Fraction())
        if used > cap:
            report.update(stop_reason="speech_budget_exceeded", proposed_speech_sec=float(used))
            break
        if pass_no > 1 and current["total"]["hard_target_met"]:
            break
        pass_audit = {"pass": pass_no, "before": current["total"], "rounds": []}
        coverage_missing = max(0.0, float(span * Fraction(7, 10) - _frac_covered(current["total"])))
        # 先处理空白最大的局，不把剩余话量机械均分。
        order = sorted(range(len(rounds)),
                       key=lambda i: measure_round(rounds[i])["blank_sec"]["value"], reverse=True)
        plans: list[dict] = []
        for index in order:
            record = rounds[index]
            if record.get("status") != "ready" or record["round_id"] not in requests:
                continue
            request = requests[record["round_id"]]
            numbering = {f["fact_id"]: f["n"] for f in [*request["facts"], *request.get("background_state", [])]}
            facts = {f["fact_id"]: f for f in record["facts"] if f["fact_id"] in numbering}
            before_round = measure_round(record)
            used_key_refs = {str(fid) for candidate in record["candidates"]
                             for fid in (candidate.get("fact_ids") or [])}
            windows = legal_windows(before_round, facts, numbering, minimum, used_key_refs,
                                    timeline=record.get("timeline") or [],
                                    lookback_delay_sec=float(density["lookback_max_delay_sec"]),
                                    min_line_sec=float(density.get("short_line_sec") or 1.5))[:max_windows]
            audit = {"pass": pass_no, "round_id": record["round_id"],
                     "before": before_round["covered_sec"], "windows": _compact_windows(windows)}
            pass_audit["rounds"].append(audit)
            record["draft_revision_audit"].append(audit)
            if not windows:
                audit["outcome"] = "no_window_with_material"
                continue
            used = sum((_nominal_sec(r.get("candidates") or [], speech_policy) for r in rounds), Fraction())
            # 请求只带与本轮空档相关的原供给（编号不变）：窗口机会点 + 现有候选引用。
            visible = {numbering[fid] for window in windows
                       for opportunity in window["opportunities"]
                       for n in opportunity["available_refs"]
                       if (fid := next((fid for fid, num in numbering.items() if num == n), None))}
            visible |= {numbering[fid] for candidate in record["candidates"]
                        for fid in (candidate.get("fact_ids") or []) if fid in numbering}
            payload = {**request,
                       "facts": [f for f in request["facts"] if f["n"] in visible],
                       "revision_pass": pass_no, "current_candidates": record["candidates"],
                       "editorial_windows": windows, "relocations_already_applied": [],
                       "revision_context": {"facts_scope": "只保留与本轮空档相关的原供给；编号沿用原请求",
                                            "max_windows": max_windows},
                       "match_budget": {"used_speech_sec": float(used), "maximum_speech_sec": float(cap),
                                        "remaining_speech_sec": float(cap - used),
                                        "coverage_missing_sec": coverage_missing}}
            if "background_state" in request:
                payload["background_state"] = [f for f in request["background_state"] if f["n"] in visible]
            rendered_payload, _ = render_facts_for_prompt(payload)
            if not has_visible_engagement_delta(rendered_payload):
                speech_hint = rendered_payload.get("speech_hint")
                if isinstance(speech_hint, dict):
                    hints = speech_hint.get("coverage_hint")
                    cleaned_hints = strip_engagement_delta_legend(hints)
                    if cleaned_hints is not hints:
                        rendered_payload["speech_hint"] = {**speech_hint, "coverage_hint": cleaned_hints}
            plan_visual_context = visible_visual_context(rendered_payload)
            original_visual_context = visible_visual_context(request)
            system = apply_visible_fact_guidance(
                REVISION_SYSTEM, rendered_payload, revision=True
            )
            audit["request_summary"] = {
                "revision_pass": pass_no, "window_count": len(windows),
                "candidate_count": len(record["candidates"]),
                "match_budget": payload["match_budget"],
            }
            plans.append({"record": record, "request": request, "windows": windows,
                          "audit": audit, "before_round": before_round, "payload": rendered_payload,
                          "system": system, "visual_context": plan_visual_context,
                          "original_visual_context": original_visual_context})

        def _call(plan: dict) -> tuple[dict, str | None, BaseException | None]:
            try:
                full_req = plan["request"]
                full_numbering = {
                    str(f["fact_id"]): int(f["n"])
                    for f in [*(full_req.get("facts") or []), *(full_req.get("background_state") or [])]
                    if isinstance(f, dict) and f.get("fact_id") and "n" in f
                }
                llm_body = json.dumps(
                    compact_request_for_llm(plan["payload"], fact_numbering=full_numbering),
                    ensure_ascii=False, separators=(",", ":"),
                )
                raw = gen_fn(llm_body,
                             llm_cfg, plan["system"], max_tokens=max_tokens,
                             log_ctx={"stage": "phase3b_draft_revision",
                                      "round_id": plan["record"]["round_id"], "attempt": pass_no},
                             response_format={"type": "json_object"})
                return plan, raw if isinstance(raw, str) else (getattr(raw, "content", "") or str(raw)), None
            except BaseException as exc:  # 传输/超时/后端异常都只影响本局
                return plan, None, exc

        report["calls"] += len(plans)
        if plans:
            if concurrency > 1:
                with ThreadPoolExecutor(max_workers=concurrency,
                                        thread_name_prefix="phase3b-revise") as executor:
                    results = list(executor.map(_call, plans))
            else:
                results = [_call(plan) for plan in plans]
        else:
            results = []
        for plan, raw, error in results:
            record, request, windows, audit = plan["record"], plan["request"], plan["windows"], plan["audit"]
            if error is not None:
                audit.update(outcome="revision_unavailable_kept_current",
                             error_type=type(error).__name__, error=str(error)[:200])
                continue
            audit["response"] = str(raw)
            try:
                from sbmachine.commentary.style.prompt import _extract_json_obj
                response = _extract_json_obj(raw or "")
                if not isinstance(response, dict):
                    audit["outcome"] = "unparseable_kept_current"
                    continue
                trial, changes = _apply_patch(record, response, plan["payload"], windows, pass_no,
                                              density=density, speech_policy=speech_policy,
                                              known_names=known_names, max_speed_factor=max_speed_factor,
                                              visual_context=plan["visual_context"],
                                              original_visual_context=plan["original_visual_context"])
                audit["changes"] = changes
                audit["unfilled_windows"] = response.get("unfilled_windows") or []
            except (ValueError, TypeError, KeyError, OSError, RuntimeError, AttributeError) as exc:
                audit.update(outcome="revision_unavailable_kept_current",
                             error_type=type(exc).__name__, error=str(exc)[:200])
                continue
            used = sum((_nominal_sec(r.get("candidates") or [], speech_policy) for r in rounds), Fraction())
            previous_used = _nominal_sec(record["candidates"], speech_policy)
            proposed_used = used - previous_used + _nominal_sec(trial["candidates"], speech_policy)
            if proposed_used > cap:
                audit.update(outcome="over_budget_kept_current", proposed_speech_sec=float(proposed_used))
                report["stop_reason"] = report["stop_reason"] or "speech_budget_exceeded"
                continue
            after_round = measure_round(trial)
            audit["after"] = after_round["covered_sec"]
            if Fraction(after_round["covered_sec"]["exact"]) >= Fraction(plan["before_round"]["covered_sec"]["exact"]):
                record.update(candidates=trial["candidates"], omitted_facts=trial["omitted_facts"])
                audit["outcome"] = "applied"
            else:
                audit["outcome"] = "kept_better_current"
            if progress:
                progress(pass_no, record["round_id"], audit["outcome"], after_round["covered_sec"]["value"])
            if checkpoint:
                checkpoint(report)
        pass_audit["after"] = measure(rounds)["total"]
        report["passes"].append(pass_audit)
        if checkpoint:
            checkpoint(report)
        if report["stop_reason"]:
            break
    final = measure(rounds)["total"]
    report["final"] = final
    used = sum((_nominal_sec(r.get("candidates") or [], speech_policy) for r in rounds), Fraction())
    report["nominal_speech_sec"] = float(used)
    if report["stop_reason"] is None:
        report["stop_reason"] = ("hard_target_met" if final["hard_target_met"]
                                 else "speech_budget_exceeded" if used >= cap
                                 else "remaining_coverage_gap")
    return report


# ── 对既有 B 包做定向修订（不重生成整场）────────────────────────────


def b_round_as_content(record: dict) -> dict:
    """B 回合记录 → C 形记录（editor=off 程序组包等价），供 legal 账测量。"""
    variants, groups = [], []
    for index, candidate in enumerate(record.get("candidates") or [], start=1):
        vid, gid = f"var_b_{index:03d}", f"grp_b_{index:03d}"
        text = str(candidate.get("text") or "")
        variants.append({
            "variant_id": vid, "group_id": gid, "text": text,
            "text_sha256": sha256(text.encode("utf-8")).hexdigest(),
            # 只承接合法显式资格；缺失/非法不补 normal，保留既有下游兜底。
            **({"speed_eligibility": candidate["speed_eligibility"]}
               if candidate.get("speed_eligibility") in ("normal", "short_reaction") else {}),
            "emotion": candidate.get("emotion") or "平述",
            "expression": candidate.get("expression"),
            "source_candidate_ids": [str(candidate["candidate_id"])],
            "support_fact_ids": list(candidate.get("fact_ids") or []),
            "assertions": [], "covers": [],
            "requires": {"all_of": [], "any_of": []}, "merge_of": [],
            "text_source": "llmb_passthrough",
            "release_sec": candidate.get("release_sec", candidate.get("opening_sec")),
            "not_before_sec": candidate.get("not_before_sec"),
            "latest_start_sec": candidate.get("latest_start_sec"),
            "opening_window_end_sec": candidate.get("opening_window_end_sec"),
            # 既有 legal 消费端读取 hard_end_sec 作为完整句截止；P3B 不新增下游字段。
            "hard_end_sec": candidate.get("opening_window_end_sec"),
        })
        groups.append({"group_id": gid, "variant_ids": [vid],
                       "selection_mode": "at_most_one", "drop_authorized": True})
    return {
        "round_id": record["round_id"], "round_no": record.get("round_no"),
        "video_range": record["video_range"], "playback_range": record.get("playback_range"),
        "facts": record.get("facts") or [], "variants": variants, "groups": groups,
        "coverage_obligations": [], "conflict_sets": [], "uncovered_ledger": [],
    }


def _request_from_package(record: dict) -> dict | None:
    """从 B 包取回完整程序侧请求对象（兼容旧未压缩 request_messages 与 MVP4 压缩包）。"""
    decoded: dict | None = None
    messages = record.get("request_messages") or []
    for message in reversed(messages):
        if not isinstance(message, dict) or message.get("role") != "user":
            continue
        content = str(message.get("content") or "")
        try:
            value, _ = json.JSONDecoder().raw_decode(content)
        except ValueError:
            continue
        if isinstance(value, dict) and value.get("round_id") == record.get("round_id"):
            decoded = value
            break
    # 旧未压缩包：facts 已带完整 fact_id 与 payload，直接返回
    if decoded is not None:
        raw_facts = decoded.get("facts") or []
        if raw_facts and all(isinstance(f, dict) and "fact_id" in f for f in raw_facts):
            return decoded
    # MVP4 压缩包：利用 record.facts + record.fact_numbering 重建完整程序侧 request
    numbering = record.get("fact_numbering")
    if not isinstance(numbering, dict) or not numbering:
        return decoded
    all_items: list[dict] = []
    for fact in record.get("facts") or []:
        fid = str(fact.get("fact_id") or "")
        if fid not in numbering:
            continue
        all_items.append({
            "n": int(numbering[fid]),
            "fact_id": fid,
            "kind": fact["kind"],
            "established_at_sec": fact["established_at_sec"],
            "valid_until_sec": fact.get("valid_until_sec"),
            "payload": _script_fact_payload(fact),
            "depends_on": list(fact.get("depends_on") or []),
        })
    all_items.sort(key=lambda item: item["n"])
    has_bg = isinstance(decoded, dict) and "background_state" in decoded
    rebuilt: dict[str, Any] = {
        "round_id": record["round_id"],
        "video_range": dict(record.get("video_range") or {}),
        "timeline": list(record.get("timeline") or []),
        "density_config": dict(record.get("density_config") or {}),
        "aliases": dict((decoded or {}).get("aliases") or {}),
    }
    if record.get("playback_range"):
        rebuilt["playback_range"] = dict(record["playback_range"])
    if isinstance(decoded, dict) and decoded.get("speech_hint"):
        rebuilt["speech_hint"] = decoded["speech_hint"]
    if has_bg:
        rebuilt["background_state"] = [f for f in all_items if f["kind"] == "state" and not is_visual_desc_fact(f)]
        rebuilt["facts"] = [f for f in all_items if f["kind"] != "state" or is_visual_desc_fact(f)]
    else:
        rebuilt["facts"] = all_items
    return rebuilt


def revise_rounds(rounds: list[dict], *, config: dict, gen_fn=None,
                  progress: Callable[[int, str, str, float], None] | None = None,
                  requests_by_round: dict[str, dict] | None = None) -> dict:
    """对内存中的 B 回合做定向修订（P3B 内联调用与独立 CLI 共用）。"""
    from sbmachine.commentary.editing.legal_coverage import legal_account
    from sbmachine.commentary.editing.speech_measure import resolve_speech_profile
    from sbmachine.commentary.style.density import measure_beat_load
    from sbmachine.commentary.style.emotion_policy import EmotionPolicy
    from sbmachine.commentary.style.round_facts import assign_emotions
    from sbmachine.common import load_hype_rules, resolve_p3_concurrency

    semantic_cfg = config.get("semantic", {}) if isinstance(config.get("semantic"), dict) else {}
    speech_rate_cfg = semantic_cfg.get("speech_rate", {}) if isinstance(semantic_cfg.get("speech_rate"), dict) else {}
    speech_policy = {
        "units_per_sec": float(speech_rate_cfg.get("base_char_per_sec") or 0),
        "feature_unit_weights": dict(speech_rate_cfg.get("feature_unit_weights") or {}),
        "profile": resolve_speech_profile(config),
    }
    if not speech_policy["units_per_sec"]:
        raise ValueError("semantic.speech_rate.base_char_per_sec is required for draft revision")
    density = dict(semantic_cfg.get("density") or {})
    max_speed_factor = legal_speed_cap(config)
    revision_cfg = semantic_cfg.get("draft_revision") or {}

    requests: dict[str, dict] = {}
    provided = requests_by_round or {}
    for record in rounds:
        if record.get("status") != "ready":
            continue
        rid = str(record["round_id"])
        request = provided.get(rid) or _request_from_package(record)
        if request is not None:
            requests[rid] = request
    missing = [r["round_id"] for r in rounds if r.get("status") == "ready" and str(r["round_id"]) not in requests]

    import sbmachine.inference.llmb as _llmb
    import sbmachine.inference.memory as cloud_memory
    llm_cfg, _style_cfg = _llmb.style_runtime_config(config)
    # 修订是结构化编辑（窗口与引用由程序给），默认关思考以免推理吃满输出上限。
    if revision_cfg.get("thinking") is not None:
        llm_cfg["thinking"] = dict(revision_cfg["thinking"])
    revision_max_tokens = revision_cfg.get("max_tokens")
    if revision_max_tokens:
        max_tokens = max(1, int(revision_max_tokens))
    else:
        # 输出上限 128k 全线统一，勿自行调小。
        max_tokens = max(1, int(semantic_cfg.get("cloud_style_output_max_tokens")
                            or semantic_cfg.get("style_output_max_tokens", 131072)))
    if gen_fn is None:
        gen_fn = cloud_memory.make_generate("llmb", semantic_cfg=semantic_cfg)
    known_names: set[str] = set()
    for request in requests.values():
        for name, info in (request.get("aliases") or {}).items():
            known_names.add(str(name))
            if isinstance(info, dict):
                known_names.update(str(alias) for alias in (info.get("aliases") or []))
            elif isinstance(info, list):
                known_names.update(str(alias) for alias in info)
    known_names_list = sorted(known_names)

    def _measure(records: list[dict]) -> dict:
        return legal_account({"rounds": [b_round_as_content(r) for r in records]}, config)

    def _measure_round(record: dict) -> dict:
        account = _measure([record])
        return account["rounds"][0]

    report = run_draft_revision(
        rounds, requests, config=revision_cfg, density=density, speech_policy=speech_policy,
        gen_fn=gen_fn, llm_cfg=llm_cfg, max_tokens=max_tokens, known_names=known_names_list,
        measure=_measure, measure_round=_measure_round,
        concurrency=resolve_p3_concurrency(semantic_cfg),
        max_speed_factor=max_speed_factor,
        progress=progress or (lambda pass_no, round_id, outcome, covered: print(
            f"[revise] pass {pass_no} {round_id} {outcome} legal_covered={covered}", flush=True)),
    )
    policy = EmotionPolicy.from_rules(load_hype_rules())
    for record in rounds:
        if record.get("status") != "ready":
            continue
        facts_by_id = {fact["fact_id"]: fact for fact in record["facts"]}
        record["candidates"], notes = assign_emotions(record["candidates"], facts_by_id, policy)
        record.setdefault("gate_notes", []).extend(notes)
        record["beat_load"] = measure_beat_load(record["candidates"], record.get("timeline") or [],
                                                speech_policy=speech_policy)
    if missing:
        # 缺请求的回合只跳过，不连坐整场修订（修订不是交付门禁）。
        report["missing_requests"] = missing
    if not requests:
        report["stop_reason"] = "no_revisable_rounds"
    report["config"] = {
        "max_speech_ratio": float(revision_cfg.get("max_speech_ratio", 0.8)),
        "max_passes": int(revision_cfg.get("max_passes", 2)),
        "min_window_sec": float(revision_cfg.get("min_window_sec", 8.0)),
    }
    return report


def revise_draft_package(*, draft_package_path: Path, output_draft_path: Path, config_path: Path,
                         report_path: Path | None = None, gen_fn=None) -> dict:
    """载入既有 B 包，按 legal 空档做最多两遍定向修订，写出修订后 B 包与修订账。"""
    from sbmachine.common import load_config

    config = load_config(config_path)
    package = json.loads(Path(draft_package_path).read_text(encoding="utf-8"))
    report = revise_rounds(package.get("rounds") or [], config=config, gen_fn=gen_fn)
    report["source_draft"] = str(draft_package_path)
    package["draft_revision"] = report
    output_draft_path.parent.mkdir(parents=True, exist_ok=True)
    output_draft_path.write_text(json.dumps(package, ensure_ascii=False, indent=2), encoding="utf-8")
    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report
