"""Candidate fact timing and shared beat budgets; load never gates delivery."""
from __future__ import annotations

import math

LOCAL_TIME_BUDGET_PROMPT = (
    "编辑目标是保留观众值得知道的信息，而不是普遍少写信息。优先关键动作、局势转折、道具作用与战术解读。"
    "同一次短交火可概括；相隔很远的事件不要为了减少分组而用逗号串成长段。"
    "长段必须等最后一个支持事实成立才开口，早事实也会一起等；顺序交付后P4不会越过它。"
    "让较早成立、能独立表达的内容先说；合并只用于语义和开口时机相容的材料。"
    "人数是校对背景，不是固定开场；删除重复人数、重复结论和无信息感叹，不要把有价值动作一起删掉。"
    "local_time_budget与候选timing_guidance均使用原片绝对秒，与facts和video_range同一坐标。"
    "timeline沿用B的到达聚簇节拍，不设忙/静类型：每拍给出beat_id、起止start_sec/end_sec、时长seconds、"
    "容量capacity_sec（拍长乘fill_ratio的秒数）、arrivals（每次到达的时刻与其事实）、arrival_count、"
    "有效背景、room_after_last_arrival_sec与round_ends。"
    "开口归同一拍的各句共享该拍的capacity_sec秒容量，目标是各拍播报秒数负载至多1倍；"
    "crowded=true表示该拍每次到达分不到short_line_sec秒，先为重要到达写短直播句，最多安排一句回望。"
    "b_beat_load是B句池逐拍播报秒数与负载比，不是必播清单；先削减超容拍，拥挤拍写短直播句。"
    "speech_cost给出当前语速下每个汉字、名字、数字组与停顿的秒成本，estimated_speech_sec即同一口径的原速估时；"
    "两者与密度工具同一把尺子，TTS仍会波动。"
    "回望只在本拍末次到达之后的room_after_last_arrival_sec秒内开口，且不晚于末次到达加"
    "density_config.lookback_max_delay_sec；末拍可用已获准的局尾借片空间。"
    "回望以过去时讲一次；必须保留来源的release_sec与latest_start_sec窗口。"
    "opening_window_end_sec是开口窗口的排他右界，latest_start_sec是包含上界，两者同时约束。"
    "改写或删引用不能解除回望窗口，无法安放时舍弃该条并保留其他可用内容。"
    "拍容量与负载仅辅助取舍，不是最终音频槽位；P4a负责实际时槽。"
    "每条候选旁的timing_guidance按其当前引用计算，改写拆并后应重新考虑开口时机，不能机械照搬。"
    "next_distinct_release_sec是下一批已选动作或B候选成立的时刻（即使B把该动作合进了晚句）；"
    "lead_before_next_release_sec是当前材料可以先开口的时间。"
    "这不是该句必须说完的截止，同刻候选共享先说机会；没有下一批时为null，先说机会到播放终点为止。"
    "不要为了等后面的材料一起概括，白白放弃当前已成立且值得讲的材料。"
    "estimated_speech_sec是原速估计的秒数，TTS会波动。remaining_speech_budget_sec已按剩余时间的七成留出余量。"
    "tail_estimated_speech_sec是同刻及更晚才能开口的全部B候选合计，不是这一句独占的时间；"
    "tail_excess_sec表示这批候选相对七成余量的超载秒数，只是取舍参考，不是必须播放清单。"
    "lead_excess_sec是同刻候选总估时超出下一动作前七成空间的部分，只提醒局部拥挤，不是强制删稿或硬截止。"
    "先处理局部拥挤和尾部共享空间：有超载就抓主线、缩句或舍弃次要补报，不能每句各自花完remaining_sec。"
    "已经过时的过程不为了补齐目录而追加长复盘；人数配枪只有解释当前动作才保留。"
    "早期空白可用于铺垫、判断和预测，结论前移时表达与时间锚一起改；把早晚事件合句会主动丢掉早说机会。"
    "缩减组数不等于减负，不为凑一句而串联跨时事件。末尾击杀不附带复述人数和普通投掷，"
    "需要保留的独立道具交代单独成组，由你决定可删权限，不把它绑进关键击杀。"
    "playback_range 是真实原片的允许播放范围，video_range仍是事实范围；局后尾巴只用于收束已有事实，不能补造后续事件。"
    "确实时间不足时才压缩次要细节。可在本次编辑中取舍、拆并、缩短，不必照搬B的每句。"
    "修改支持事实时正文必须一起匹配，不能只删晚引用让原话提前。"
    "单版本合法，不要求时间槽位、额外解释或每句双稿；可舍弃的组明确给drop_authorized。"
    "保留关键叙事内容；P4只执行既有授权，不会替你判定哪句话重要。"
)



def speech_sec_costs(speech_policy: dict) -> dict:
    """把语义语速配置换算成秒成本，供 C 侧提示按秒估句长（R2：与 B 同一把尺子）。"""
    from sbmachine.commentary.style.round_facts import speech_cost_hint

    return speech_cost_hint(speech_policy)


def build_candidate_fact_timing(candidate: dict, facts_by_id: dict, start_sec: float) -> dict:
    """按原事实成立点列出混合引用；只供正文重写，不猜子句对应哪条事实。"""
    groups: dict[float, list[str]] = {}
    for fid in dict.fromkeys(candidate.get("fact_ids") or []):
        fact = facts_by_id.get(fid)
        if fact is not None:
            groups.setdefault(float(fact["established_at_sec"]), []).append(fid)
    release = max([start_sec, *groups, candidate.get("release_sec") or start_sec,
                   candidate.get("opening_sec") or start_sec])
    timing: dict = {"release_sec": round(release, 3),
                    "latest_start_sec": candidate.get("latest_start_sec"),
                    "opening_window_end_sec": candidate.get("opening_window_end_sec")}
    if len(groups) > 1:
        timing["support_groups"] = [
            {"established_at_sec": established, "fact_ids": groups[established]}
            for established in sorted(groups)
        ]
    return timing


def build_local_time_budget(
    round_data: dict, *, speech_policy: dict, speech_profile: dict | None = None,
    density: dict | None = None,
) -> dict:
    """沿用B节拍，按统一秒口径重算候选时间提示；旧包缺节拍时按同一配置重建。

    R2：容量、负载与候选估时一律秒，estimate_sec 与密度工具同一把尺子；
    不再出现字数或每秒单位口径。
    """
    from sbmachine.commentary.style.density import (
        beat_at, build_timeline, estimate_sec, measure_beat_load,
    )

    policy = dict(speech_policy)
    if speech_profile is not None:
        policy["profile"] = speech_profile
    density_config = dict(round_data.get("density_config") or density or {})
    timeline = round_data.get("timeline")
    if timeline is None:
        timeline = build_timeline(
            round_data.get("facts", []), round_data["video_range"],
            density=density_config, speech_policy=policy,
        )
    timeline_fact_ids = {
        str(fid) for beat in timeline or ()
        for fid in (beat.get("established_fact_ids") or ())
    }
    start = float(round_data["video_range"]["start_sec"])
    end = float((round_data.get("playback_range") or round_data["video_range"])["end_sec"])
    facts = {fact["fact_id"]: fact for fact in round_data.get("facts", [])}
    fact_times = {
        fid: float(fact["established_at_sec"])
        for fid, fact in facts.items()
        if isinstance(fact["established_at_sec"], (int, float))
        and not isinstance(fact["established_at_sec"], bool)
        and math.isfinite(fact["established_at_sec"])
    }
    candidates = []
    for candidate in round_data.get("candidates", []):
        times = [fact_times[fid] for fid in candidate["fact_ids"] if fid in fact_times]
        release = max([start, *times, candidate.get("release_sec") or start,
                       candidate.get("opening_sec") or start])
        estimate = estimate_sec(
            candidate["text"], str(candidate.get("emotion") or "平述"), speech_policy=policy,
        )
        beat = beat_at(timeline, release)
        candidates.append({
            "candidate_id": candidate["candidate_id"],
            "beat_id": beat["beat_id"] if beat else candidate.get("beat_id"),
            "delivery_mode": candidate.get("delivery_mode", "live"),
            "latest_start_sec": candidate.get("latest_start_sec"),
            "opening_window_end_sec": candidate.get("opening_window_end_sec"),
            "source_beat_id": candidate.get("source_beat_id"),
            "support_start_sec": round(max(start, min(times, default=start)), 3),
            "release_sec": round(release, 3),
            "remaining_sec": round(max(0.0, end - release), 3),
            "estimated_speech_sec": estimate,
        })
    # 动作即使被B合进晚句，仍占用其真实时刻之后的表达空间。
    from sbmachine.commentary.style.round_facts import _DIRECT_KEY_KINDS

    action_releases = {
        round(max(start, fact_times[fid]), 3) for fid, fact in facts.items() if fid in fact_times
        and (fact.get("kind") in _DIRECT_KEY_KINDS
             or fact.get("kind") in {"utility_throw", "utility_effect"}
             or (fact.get("kind") == "engagement" and str(fid) in timeline_fact_ids)
             or (fact.get("kind") == "rule_relation"
                 and str((fact.get("payload") or {}).get("rule_id") or "").startswith("process/")))
    }
    _annotate_start_opportunities(candidates, end, action_releases)
    _annotate_tail_load(candidates)
    return {
        "version": "local_time_budget_v7_density_beats_sec", "timebase": "source_video_seconds",
        "timeline": timeline, "density_config": density_config,
        # 秒成本按当前语义语速配置生成，writer 与密度工具同一把尺子（R2）。
        "speech_cost": speech_sec_costs(policy),
        "b_beat_load": (round_data["beat_load"] if "beat_load" in round_data else measure_beat_load(
            round_data.get("candidates", []), timeline, speech_policy=policy,
        )),
        "advisory_only": True, "candidates": candidates,
    }


def _annotate_start_opportunities(
    candidates: list[dict], playback_end_sec: float, action_releases: set[float],
) -> None:
    """同刻候选共享先说机会；下一动作也参与提示，但不是硬截止或合并边界。"""
    releases = sorted({candidate["release_sec"] for candidate in candidates} | action_releases)
    speech_by_release: dict[float, float] = {}
    for candidate in candidates:
        release = candidate["release_sec"]
        speech_by_release[release] = (
            speech_by_release.get(release, 0.0) + candidate["estimated_speech_sec"]
        )
    next_by_release = {
        release: releases[index + 1] if index + 1 < len(releases) else None
        for index, release in enumerate(releases)
    }
    for candidate in candidates:
        release = candidate["release_sec"]
        next_release = next_by_release[release]
        # 即使下一条在片外成立，也不能把片外时间算进本片可用的先说机会。
        lead_end = min(playback_end_sec, next_release) if next_release is not None else playback_end_sec
        lead = max(0.0, lead_end - release)
        candidate.update({
            "next_distinct_release_sec": next_release,
            "lead_before_next_release_sec": round(lead, 3),
            "lead_excess_sec": round(max(0.0, speech_by_release[release] - lead * 0.7), 3),
        })


def _annotate_tail_load(candidates: list[dict]) -> None:
    """将同刻及更晚候选的共享负担放在正文旁；不把估时变成删稿授权。"""
    speech_by_release: dict[float, float] = {}
    for candidate in candidates:
        release = candidate["release_sec"]
        speech_by_release[release] = (
            speech_by_release.get(release, 0.0) + candidate["estimated_speech_sec"]
        )
    tail_by_release: dict[float, float] = {}
    tail_speech_sec = 0.0
    for release in sorted(speech_by_release, reverse=True):
        tail_speech_sec += speech_by_release[release]
        tail_by_release[release] = tail_speech_sec
    for candidate in candidates:
        # 空闲只能发生在事实成立之后；同刻候选不能各自独占整段剩余空间。
        tail_speech_sec = tail_by_release[candidate["release_sec"]]
        speech_budget_sec = candidate["remaining_sec"] * 0.7
        candidate.update({
            "remaining_speech_budget_sec": round(speech_budget_sec, 3),
            "tail_estimated_speech_sec": round(tail_speech_sec, 3),
            "tail_excess_sec": round(max(0.0, tail_speech_sec - speech_budget_sec), 3),
        })
