"""现行 match 稀疏补丁编辑器：整场一次请求、响应审计与逐句补丁套用。"""
from __future__ import annotations

import json
from typing import Callable

from sbmachine.commentary.editing.expression_contract import _EXPRESSIONS
from sbmachine.commentary.editing.options_contract import resolve_speed_eligibility
from sbmachine.commentary.style.prompt import _extract_json_obj

# 整场编辑器的合同与提示版本独立命名；两者共同进入云端缓存键。
_MATCH_REQUEST_CONTRACT = "llmc_match_patch_request_v2"
_MATCH_RESPONSE_CONTRACT = "llmc_match_patch_response_v2"
_MATCH_PROMPT_VERSION = "llmc_match_whole_match_v2"

_MATCH_SYSTEM = (
    "你是整场解说的一致性编辑。你收到的是整场比赛按播出顺序排列的解说句，"
    "任务是只修句子之间的一致性：同一位选手的称呼前后统一，重复的开场、收尾和玩笑去重，"
    "前文猜测而后文已经回答的说法前后不打架。"
    "有理由才改；无问题的句子不要交补丁。补丁正文不得长于原句。"
    "不要新增原句没有的人名、数字、地点或武器，也不要把后一句才成立的信息挪进前一句。"
    "引用事实、开口时间、句子顺序、句子数量都不属于你的职权。"
    "只输出一个严格 JSON 对象："
    '{"contract":"llmc_match_patch_response_v2","prompt_version":"llmc_match_whole_match_v2",'
    '"patches":[{"line_id":"<原句 id>","text":"<替换正文>"}]}。'
    "补丁只需 line_id 和非空 text；不要输出 expression。"
    "示例字符串里的 contract 与 prompt_version 固定为上面两个值；"
    "不要输出引用、时序、排序字段，也不要输出 Markdown 或解释。"
)

# 输出合同贴脸段（system 末位）：只讲外壳与对象形状，不谈选材策略。
# 与 _LLMC_OPTIONS_SYSTEM 里的示例同源；重试反馈只报错码时，这段就是模型
# 唯一可据以改正的字段清单。
#
# 只列字段名不够：模型会按"按拍分组的候选清单"回
# {"groups":[{"beat_id":..,"candidate_ids":[..]}],"variants":[{"variant_id":..,"lines":[..]}]}，
# 那种形状里 group 没有 group_id/variant_ids、variant 没有 text，无法无损映射
# 回合同。所以 system 末位给一个完整的最小对象示例（一个 group + 一个 variant）。


def _build_match_request(package: dict) -> dict:
    """整场一次请求：按播出顺序列出 B 句，只带表达档，不带事实载荷。"""
    lines: list[dict] = []
    known_expressions = set(_EXPRESSIONS)
    for round_data in package.get("rounds", []):
        if str(round_data.get("status")) != "ready":
            continue
        for candidate in round_data.get("candidates", []):
            expression = candidate.get("expression")
            lines.append({
                "line_id": str(candidate["candidate_id"]),
                "round_id": str(round_data["round_id"]),
                "round_no": int(round_data.get("round_no") or 0),
                "opening_sec": round(float(candidate.get("opening_sec")
                                           or candidate.get("release_sec") or 0.0), 3),
                "text": str(candidate["text"]),
                "expression": expression if expression in known_expressions else None,
            })
    return {
        "contract": _MATCH_REQUEST_CONTRACT,
        "prompt_version": _MATCH_PROMPT_VERSION,
        "line_count": len(lines),
        "lines": lines,
    }


def _call_match_editor(
    gen_fn: Callable, llm_cfg: dict, request: dict, *, max_retries: int,
) -> tuple[dict[str, dict], dict]:
    """整场编辑器：结构重试后仍不可用则返回空补丁，并如实记账。"""
    payload = json.dumps(request, ensure_ascii=False, separators=(",", ":"))
    audit: dict = {"contract": _MATCH_RESPONSE_CONTRACT, "prompt_version": _MATCH_PROMPT_VERSION,
                   "request_bytes": len(payload.encode("utf-8")), "attempts": [],
                   "failure_reason": None, "outcome": "pending", "applied_count": 0, "ignored": []}
    line_ids = {str(line["line_id"]) for line in request["lines"]}
    for attempt in range(max_retries + 1):
        retry_feedback: dict | None = None
        if attempt > 0:
            retry_feedback = {
                "failure_reason": audit["failure_reason"],
                "instruction": "重新提交符合合同的完整 JSON；patches 只含 line_id、text。",
            }
        llm_request = dict(request)
        if retry_feedback is not None:
            llm_request["retry_feedback"] = retry_feedback
        call_payload = json.dumps(llm_request, ensure_ascii=False, separators=(",", ":"))
        try:
            raw = gen_fn(
                call_payload, llm_cfg, _MATCH_SYSTEM,
                max_tokens=None,
                log_ctx={"round": "match", "scene": "llmc_match"},
                response_format={"type": "json_object"},
            )
        except Exception as exc:
            reason = f"transport_error:{type(exc).__name__}"
            audit["attempts"].append({"attempt": attempt, "outcome": "error", "reason": reason})
            audit["failure_reason"] = reason
            continue
        content = raw if isinstance(raw, str) else (getattr(raw, "content", "") or str(raw))
        data = _extract_json_obj(content)
        if data is None:
            reason = "unparseable_json"
            audit["attempts"].append({"attempt": attempt, "outcome": "error", "reason": reason,
                                      "response_raw": content})
            audit["failure_reason"] = reason
            continue
        if data.get("contract") != _MATCH_RESPONSE_CONTRACT:
            reason = "response_contract"
            audit["attempts"].append({"attempt": attempt, "outcome": "error", "reason": reason})
            audit["failure_reason"] = reason
            continue
        patches = data.get("patches")
        if not isinstance(patches, list):
            reason = "patches_not_list"
            audit["attempts"].append({"attempt": attempt, "outcome": "error", "reason": reason})
            audit["failure_reason"] = reason
            continue
        applied: dict[str, dict] = {}
        ignored: list[dict] = []
        for item in patches:
            if not isinstance(item, dict):
                ignored.append({"reason": "patch_not_object", "patch": item})
                continue
            line_id = str(item.get("line_id") or "")
            text = item.get("text")
            if line_id not in line_ids:
                ignored.append({"reason": "unknown_line_id", "line_id": line_id})
                continue
            if not isinstance(text, str) or not text.strip():
                ignored.append({"reason": "empty_text", "line_id": line_id})
                continue
            patch = {"text": text}
            applied[line_id] = patch
        audit["attempts"].append({
            "attempt": attempt, "outcome": "accepted",
            "applied": sorted(applied), "ignored": ignored,
            "ignored_patch_fields": sorted({
                key for item in patches if isinstance(item, dict)
                for key in item if key not in {"line_id", "text"}
            }),
            "ignored_extra_fields": sorted(set(data) - {"contract", "prompt_version", "patches"}),
        })
        audit["failure_reason"] = None
        audit["outcome"] = "accepted"
        audit["applied_count"] = len(applied)
        audit["ignored"] = ignored
        return applied, audit
    audit["outcome"] = "unavailable"
    return {}, audit


def _apply_match_patches(round_data: dict, facts_by_id: dict, patches: dict[str, dict]) -> dict | None:
    """把可用补丁套到一条一条 B 句上；结构照 B 搬，只替换正文。"""
    candidates = list(round_data.get("candidates") or [])
    if not candidates:
        return None
    variant_by_candidate: dict[str, str] = {}
    patched_ids: list[str] = []
    variants: list[dict] = []
    groups: list[dict] = []
    for index, candidate in enumerate(candidates, start=1):
        candidate_id = str(candidate["candidate_id"])
        variant_id = f"var_b_{index:03d}"
        group_id = f"grp_b_{index:03d}"
        variant_by_candidate[candidate_id] = variant_id
        fact_ids = [str(f) for f in (candidate.get("fact_ids") or [])]
        patch = patches.get(candidate_id) or {}
        text = str(patch["text"]) if patch else str(candidate["text"])
        if patch:
            patched_ids.append(candidate_id)
        variants.append({
            "variant_id": variant_id,
            "group_id": group_id,
            "text": text,
            "text_source": "llmc_edited" if patch else "llmb_passthrough",
            "speed_eligibility": resolve_speed_eligibility({"text": text}, [candidate]),
            "expression": candidate.get("expression"),
            "source_candidate_ids": [candidate_id],
            "support_fact_ids": fact_ids,
            "assertions": [],
            "covers": [],
            "requires": {
                "all_of": [variant_by_candidate[str(cid)]
                           for cid in candidate["requires_candidate_ids"] if str(cid) in variant_by_candidate],
                "any_of": [],
            },
            "merge_of": [],
        })
        groups.append({
            "group_id": group_id,
            "variant_ids": [variant_id],
            "selection_mode": "at_most_one",
            "drop_authorized": True,
        })
    options = {
        "coverage_obligations": [], "groups": groups, "variants": variants,
        "conflict_sets": [], "uncovered_ledger": [],
    }
    options["_match_patch_ids"] = patched_ids
    return options
