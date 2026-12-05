"""C交付前的局部R：按预计口播秒数找冲突，只重编连续冲突区。

复用P4纯排程器，不调用TTS，也不把估排当实测证明。正文质量不在此裁决。
"""
from __future__ import annotations

from copy import deepcopy

from sbmachine.commentary.editing.speech_measure import estimated_duration_sec
from sbmachine.media.synthesize import joint_select_and_schedule


LOCAL_R_PROMPT = (
    "现在不是重写整局，而是C交付前的一次局部R。只返回local_repair内待替换的groups和variants，"
    "使用原响应合同和round_id，不要复述冻结段。程序只指出时间容量冲突，不评判创作质量。"
    "repair_window与front_idle_range使用原片绝对秒；前者包含冲突内容，后者是紧邻其前方的完整连续空位，"
    "不是散落空洞的总和，不能越过冻结的前后台词。estimated_*是原速估计而非实测，不是最终槽位。"
    "自行决定拆分、调序、缩短、舍弃次要信息，或把一部分改为铺垫、判断、预判放进前方空位；"
    "保留有内容的解说主线，不靠整局空稿或全设可删逃避编排。无须给每段增加备选版。"
    "source_candidate_ids是编辑来源，不要求继承来源的全部时间前提。每条新句明确填support_fact_ids："
    "只列这条表达开口需要等待的事实；独立分析或铺垫可显式填[]，并可用not_before_sec给开口下界。"
    "若把结论改为预判，正文及时间引用一起改，不只删除晚引用保留原结论。"
    "烟雾牵制、道具封路、走位意图等CS理解与娱乐发挥不需要额外实证审核。"
    "preserve_variant_ids中的ID被冻结内容或执行关系引用，保留这些ID；其正文仍可改。"
    "coverage_obligations和conflict_sets属于已登记执行关系，沿用其ID与覆盖，不在局部响应中重写总账。"
    "outside_context只读。程序会合回当前稿再估排；不要返回整回合。"
)


def _group_choices(record: dict, durations: dict, selected: set[str]) -> list[dict]:
    groups: dict[str, list[dict]] = {}
    for variant in record.get("variants") or []:
        groups.setdefault(variant["group_id"], []).append(variant)
    return [
        next((v for v in variants if v["variant_id"] in selected), None)
        or min(variants, key=lambda v: (
            float(v["release_sec"]) + durations[v["variant_id"]],
            durations[v["variant_id"]],
        ))
        for variants in groups.values()
    ]


def _project_rows(record: dict, durations: dict, selected: set[str]) -> list[dict]:
    cursor = float((record.get("playback_range") or record["video_range"])["start_sec"])
    rows = []
    for variant in _group_choices(record, durations, selected):
        release = float(variant["release_sec"])
        start = max(cursor, release)
        duration = durations[variant["variant_id"]]
        rows.append({
            "group_id": variant["group_id"], "variant_id": variant["variant_id"],
            "release_sec": release, "start_sec": round(start, 3),
            "end_sec": round(start + duration, 3),
            "estimated_speech_sec": round(duration, 3),
            "idle_before_sec": round(max(0.0, start - cursor), 3),
            "support_fact_ids": list(variant.get("support_fact_ids") or []),
        })
        cursor = start + duration
    return rows


def review_timing(record: dict, *, policy: dict, profile: dict | None, config: dict) -> dict:
    """同序、同release、同播放边界估排；只有可定位的时间拥塞才触发R。

    自然语速作规划，不预支P4加速。后段估长但尽早摆放。允许P4删组不等于
    这批内容没有时间冲突，所以也保留一组一版的全稿负载轨迹用于局部编辑。
    """
    bounds = record.get("playback_range") or record["video_range"]
    end = float(bounds["end_sec"])
    estimates = {
        v["variant_id"]: max(0.001, float(v["estimate_audit"]["estimated_duration_sec"]))
        for v in record.get("variants") or []
    }
    initial_rows = _project_rows(record, estimates, set())
    tail_guard = max(0.0, float(config.get("tail_guard_sec", 20.0)))
    tail_factor = max(1.0, float(config.get("tail_duration_factor", 1.35)))
    late_groups = {row["group_id"] for row in initial_rows if row["start_sec"] >= end - tail_guard}
    for variant in record.get("variants") or []:
        if variant["group_id"] not in late_groups and float(variant["release_sec"]) < end - tail_guard:
            continue
        vid = variant["variant_id"]
        conservative = estimates[vid] * tail_factor
        if profile is not None:
            upper, _ = estimated_duration_sec(
                variant["text"], variant["emotion"], profile,
                float(policy["units_per_sec"]), 1.0,
            )
            conservative = max(conservative, upper)
        estimates[vid] = round(conservative, 3)
    projected = {
        **record, "approved_speed_factors": [1.0], "max_speed_factor": 1.0,
        "tts_policy": {}, "speed_policy": {},
    }
    result = joint_select_and_schedule(projected, estimates, budget=0)
    rows = _project_rows(record, estimates, set(result["selected_ids"]))
    overflow_index = next((i for i, row in enumerate(rows) if row["end_sec"] > end + 0.001), None)
    review = {
        "basis": "tts_calibrated_estimate_not_measurement", "planning_speed_factor": 1.0,
        "tail_guard_sec": tail_guard, "tail_duration_factor": tail_factor,
        "profile_id": (profile or {}).get("profile_id"),
        "solver_outcome_on_estimates": result["outcome"],
        "solver_certificate_on_estimates": result.get("certificate"),
        "estimated_selected_ids": result["selected_ids"],
        "rows": rows, "conflict": None,
        "overrun_sec": round(max(0.0, (rows[-1]["end_sec"] if rows else end) - end), 3),
    }
    if overflow_index is None or result["outcome"] == "invalid_input_or_asset":
        return review
    # 前一处真实空隙是边界；不穿过另一条已占用语句收集更早的零碎空洞。
    first = overflow_index
    while first > 0 and rows[first]["idle_before_sec"] <= 0.001:
        first -= 1
    window_start = rows[first - 1]["end_sec"] if first else float(bounds["start_sec"])
    review["conflict"] = {
        "group_ids": [row["group_id"] for row in rows[first:]],
        "repair_window": {"start_sec": window_start, "end_sec": end},
        "front_idle_range": {"start_sec": window_start, "end_sec": min(end, rows[first]["start_sec"])},
        "estimated_overrun_sec": review["overrun_sec"],
        "rows": rows[first:],
    }
    return review


def build_repair_request(base_request: dict, options: dict, review: dict, attempt: int) -> dict:
    conflict = review["conflict"]
    local_groups = set(conflict["group_ids"])
    variants = [v for v in options["variants"] if v["group_id"] in local_groups]
    local_ids = {v["variant_id"] for v in variants}
    outside = [v for v in options["variants"] if v["group_id"] not in local_groups]
    preserved = set()
    for variant in outside:
        requires = variant.get("requires") or {}
        preserved.update(requires.get("all_of") or [])
        for subgroup in requires.get("any_of") or []:
            preserved.update(subgroup)
    for item in options.get("conflict_sets") or []:
        preserved.update(item.get("variant_ids") or [])
    sources = {sid for v in variants for sid in v.get("source_candidate_ids") or []}
    candidates = [c for c in base_request["candidates"] if c["candidate_id"] in sources]
    fact_ids = {fid for c in candidates for fid in c["fact_ids"]}
    fact_ids.update(fid for v in variants for fid in v.get("support_fact_ids") or [])
    start = conflict["repair_window"]["start_sec"]
    end = conflict["repair_window"]["end_sec"]
    facts = [f for f in base_request["facts"]
             if f["fact_id"] in fact_ids or start <= float(f["established_at_sec"]) <= end]
    # 只带紧邻冻结段供承接，不把所有正常段正文重新灌给局部R。
    outside_group_order = list(dict.fromkeys(v["group_id"] for v in outside))
    previous_group = outside_group_order[-1] if outside_group_order else None
    outside_context = [v for v in outside if v["group_id"] == previous_group]
    return {
        "contract": base_request["contract"], "round_id": base_request["round_id"],
        "video_range": base_request["video_range"],
        "playback_range": base_request.get("playback_range", base_request["video_range"]),
        "candidates": candidates, "facts": facts,
        "local_repair": {
            "attempt": attempt, **conflict,
            "groups": [g for g in options["groups"] if g["group_id"] in local_groups],
            "variants": variants,
            "preserve_variant_ids": sorted(preserved & local_ids),
            "outside_context": outside_context,
            "frozen_variant_ids": sorted(v["variant_id"] for v in outside),
            "coverage_obligations": options.get("coverage_obligations") or [],
            "conflict_sets": options.get("conflict_sets") or [],
            "estimated_capacity_sec": round(end - start, 3),
            "tail_duration_factor": review["tail_duration_factor"],
        },
    }


def merge_repair(options: dict, patch: dict, request: dict) -> tuple[dict | None, str | None]:
    """只换局部组；外部正文/授权/关系不由模型重复输出或顺手改动。"""
    if not isinstance(patch.get("groups"), list) or not isinstance(patch.get("variants"), list):
        return None, "patch_shape"
    for variant in patch["variants"]:
        if not isinstance(variant, dict) or not isinstance(variant.get("support_fact_ids"), list):
            return None, "patch_requires_explicit_timing_refs"
    local_groups = set(request["local_repair"]["group_ids"])
    outside = [v for v in options["variants"] if v["group_id"] not in local_groups]
    outside_ids = {v["variant_id"] for v in outside}
    outside_groups = {g["group_id"] for g in options["groups"] if g["group_id"] not in local_groups}
    patch_ids = [v.get("variant_id") for v in patch["variants"]]
    patch_groups = [g.get("group_id") if isinstance(g, dict) else None for g in patch["groups"]]
    if any(not isinstance(vid, str) for vid in patch_ids) or any(not isinstance(gid, str) for gid in patch_groups):
        return None, "patch_identity"
    if outside_ids & set(patch_ids) or outside_groups & set(patch_groups):
        return None, "patch_touches_frozen_content"
    if not set(request["local_repair"]["preserve_variant_ids"]) <= set(patch_ids):
        return None, "patch_removes_referenced_variant"
    if not outside and not patch["variants"]:
        return None, "patch_erases_entire_round"
    merged = deepcopy(options)
    # 此处局部为最后一段连续拥塞；仍按原插入位置合并，不依赖group_id排序。
    for key, replacements in (("variants", patch["variants"]), ("groups", patch["groups"])):
        rebuilt = []
        inserted = False
        for item in options[key]:
            if item["group_id"] in local_groups:
                if not inserted:
                    rebuilt.extend(deepcopy(replacements))
                    inserted = True
            else:
                rebuilt.append(deepcopy(item))
        merged[key] = rebuilt
    merged["contract"] = patch["contract"]
    merged["round_id"] = patch["round_id"]
    return merged, None


def run_local_repair(
    *, options: dict, base_request: dict, assemble, call, validate,
    policy: dict, profile: dict | None, config: dict,
) -> tuple[dict, dict]:
    """有限次局部编辑；结构坏/估排未改善只留痕，不据此让整回合退出。"""
    current = options
    review = review_timing(assemble(current), policy=policy, profile=profile, config=config)
    audit = {"enabled": True, "initial_review": review, "attempts": []}
    previous_error = None
    for attempt in range(1, max(0, int(config.get("max_attempts", 2))) + 1):
        if review["conflict"] is None:
            break
        request = build_repair_request(base_request, current, review, attempt)
        if previous_error:
            request["local_repair"]["previous_error"] = previous_error
        patch, error, raw = call(request)
        entry = {
            "attempt": attempt, "group_ids": request["local_repair"]["group_ids"],
            "repair_window": request["local_repair"]["repair_window"],
            "front_idle_range": request["local_repair"]["front_idle_range"],
            "before_overrun_sec": review["overrun_sec"],
            "raw_response": raw, "accepted": False, "error": error,
        }
        audit["attempts"].append(entry)
        if patch is None:
            previous_error = error
            continue
        merged, error = merge_repair(current, patch, request)
        if merged is not None:
            merged, error, notes = validate(merged)
            entry["structure_notes"] = notes
        if merged is None:
            entry["error"] = previous_error = error
            continue
        candidate_review = review_timing(assemble(merged), policy=policy, profile=profile, config=config)
        entry["after_overrun_sec"] = candidate_review["overrun_sec"]
        if candidate_review["solver_outcome_on_estimates"] == "invalid_input_or_asset":
            entry["error"] = previous_error = "patch_execution_structure"
            entry["structure_detail"] = candidate_review["solver_certificate_on_estimates"]
            continue
        improved = candidate_review["overrun_sec"] < review["overrun_sec"] - 0.001
        became_feasible = (
            candidate_review["solver_outcome_on_estimates"] == "feasible"
            and review["solver_outcome_on_estimates"] != "feasible"
        )
        if improved or became_feasible:
            current, review = merged, candidate_review
            entry["accepted"] = True
            previous_error = None
        else:
            entry["error"] = previous_error = "estimated_conflict_not_reduced"
    audit["final_review"] = review
    audit["status"] = "estimated_conflict_remaining" if review["conflict"] else "estimated_fit_or_no_timing_conflict"
    return current, audit
