"""passthrough 组包：B 候选程序化封装为选项变体，不调用 LLM。"""
from __future__ import annotations

from sbmachine.commentary.editing.options_contract import resolve_speed_eligibility


def _package_b_candidates(round_data: dict, facts_by_id: dict) -> dict | None:
    """把 B 候选程序化组包；text_source 带来源，是否降级由调用方记账。"""
    candidates = list(round_data.get("candidates") or [])
    if not candidates:
        return None
    variant_by_candidate = {
        str(candidate["candidate_id"]): f"var_b_{index:03d}"
        for index, candidate in enumerate(candidates, start=1)
    }
    variants: list[dict] = []
    groups: list[dict] = []
    for index, candidate in enumerate(candidates, start=1):
        fact_ids = [str(f) for f in (candidate.get("fact_ids") or [])]
        variant_id = f"var_b_{index:03d}"
        group_id = f"grp_b_{index:03d}"
        variants.append({
            "variant_id": variant_id,
            "group_id": group_id,
            "text": candidate["text"],
            "text_source": "llmb_passthrough",
            "speed_eligibility": resolve_speed_eligibility(candidate),
            "expression": candidate.get("expression"),
            "source_candidate_ids": [str(candidate["candidate_id"])],
            "support_fact_ids": fact_ids,
            # B 的候选没有表达断言分类；程序组包不替 B 派生当前状态断言，
            # 否则同一句 B 稿会被硬有效期判成开口窗口为空。
            "assertions": [],
            "covers": [],
            "requires": {
                "all_of": [variant_by_candidate[str(cid)]
                           for cid in candidate["requires_candidate_ids"]],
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
    return {
        "coverage_obligations": [], "groups": groups, "variants": variants,
        "conflict_sets": [], "uncovered_ledger": [],
    }


# 兼容旧名：降级兜底与 off 组包共用同一程序化封装，是否记降级由调用方决定。
_degraded_b_options = _package_b_candidates
