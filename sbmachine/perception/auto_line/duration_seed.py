"""回合序列对齐器：全局对齐视频段与 DEM 回合，未绑定段不写入 P2 产物。
本文件属自动线（实验性、不稳定），手工线不经过这里。
"""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class AlignResult:
    demo_round_hint: int | None   # P2 全局对齐后的绝对回合号；None 表示不进入产物
    align_offset: float | None   # video_time * tick_rate + offset = tick
    align_method: str
    confidence: float = 0.0
    video_duration_sec: float | None = None
    demo_duration_sec: float | None = None
    duration_delta_sec: float | None = None
    duration_cost: float | None = None
    match_cost: float | None = None
    video_gap_cost: float | None = None
    demo_gap_cost: float | None = None


# ── L1: global monotonic sequence alignment ──

def _needleman_wunsch_align(
    seg_durs: list[float],
    demo_durs: list[float],
    *,
    video_gap_penalty: float = 15.0,
    demo_gap_penalty: float = 15.0,
    duration_tolerance_sec: float = 8.0,
) -> tuple[list[int | None], dict]:
    """在有序视频段与 DEM 回合上求最低代价路径；两个轴均可跳过。"""
    seg_count, demo_count = len(seg_durs), len(demo_durs)
    infinity = float("inf")
    duration_tolerance_sec = max(0.0, float(duration_tolerance_sec))
    video_gap_penalty = float(video_gap_penalty)
    demo_gap_penalty = float(demo_gap_penalty)
    # 末尾终点偏好：整段映射应尽量覆盖到 DEM 末尾，减少尾部整片漏绑。
    terminal_offset = demo_count

    dp = [[infinity] * (demo_count + 1) for _ in range(seg_count + 1)]
    back: list[list[str | None]] = [[None] * (demo_count + 1) for _ in range(seg_count + 1)]
    dp[0][0] = 0.0
    for i in range(1, seg_count + 1):
        dp[i][0] = dp[i - 1][0] + video_gap_penalty
        back[i][0] = "video"
    # DEM 两端可自由跳过，视频可能从中途开始或在中途结束。
    for j in range(1, demo_count + 1):
        dp[0][j] = 0.0
        back[0][j] = "demo"

    def pair_cost(i: int, j: int) -> tuple[float, float]:
        delta = abs(float(seg_durs[i - 1]) - float(demo_durs[j - 1]))
        return max(0.0, delta - duration_tolerance_sec), delta

    # 等价路径中优先匹配，其次优先让额外视频段落在段号差最大的位置。
    for i in range(1, seg_count + 1):
        for j in range(1, demo_count + 1):
            duration_cost, _ = pair_cost(i, j)
            candidates = (
                (dp[i - 1][j - 1] + duration_cost, "match"),
                (dp[i - 1][j] + video_gap_penalty, "video"),
                (dp[i][j - 1] + demo_gap_penalty, "demo"),
            )
            best_cost = min(cost for cost, _ in candidates)
            tied = [item for item in candidates if abs(item[0] - best_cost) <= 1e-9]
            if len(tied) > 1:
                tied = sorted(
                    tied,
                    key=lambda item: (
                        0 if item[1] == "match" else 1,
                        0 if item[1] == "demo" and j < demo_count else 1,
                    ),
                )
                if any(item[1] == "match" for item in tied):
                    tied = [item for item in tied if item[1] == "match"]
            cost, operation = min(tied, key=lambda item: item[1] != "match")
            back[i][j] = operation
            dp[i][j] = cost

    end_j = min(
        range(demo_count + 1),
        key=lambda value: (
            dp[seg_count][value],
            0 if seg_count >= terminal_offset and value == demo_count else
            0 if value >= terminal_offset else 1,
            value,
        ),
    )
    mapping: list[int | None] = [None] * seg_count
    records: dict[int, dict] = {}
    i, j = seg_count, end_j
    while i > 0:
        operation = back[i][j]
        if operation == "match":
            duration_cost, delta = pair_cost(i, j)
            mapping[i - 1] = j - 1
            records[i - 1] = {
                "video_duration_sec": round(float(seg_durs[i - 1]), 3),
                "demo_duration_sec": round(float(demo_durs[j - 1]), 3),
                "duration_delta_sec": round(delta, 3),
                "duration_cost": round(duration_cost, 3),
                "match_cost": round(duration_cost, 3),
            }
            i -= 1
            j -= 1
        elif operation == "video":
            records[i - 1] = {"video_gap_cost": round(video_gap_penalty, 3)}
            i -= 1
        elif operation == "demo":
            j -= 1
        else:
            break
    return mapping, {"cost": round(float(dp[seg_count][end_j]), 3), "segments": records}


def _align_sequence(
    segments: list[dict],
    demo_rounds: list[dict],
    tick_rate: float,
    *,
    video_gap_penalty: float,
    demo_gap_penalty: float,
    duration_tolerance_sec: float,
) -> tuple[list[int | None], dict]:
    seg_durs = [
        float(segment.get("duration_sec", float(segment.get("end_sec", 0)) - float(segment.get("start_sec", 0))))
        for segment in segments
    ]
    demo_durs = []
    for round_meta in demo_rounds:
        freeze = float(round_meta.get("freeze_end_tick", round_meta.get("start_tick", 0)))
        end = float(round_meta.get("end_tick", 0))
        demo_durs.append((end - freeze) / tick_rate)
    return _needleman_wunsch_align(
        seg_durs,
        demo_durs,
        video_gap_penalty=video_gap_penalty,
        demo_gap_penalty=demo_gap_penalty,
        duration_tolerance_sec=duration_tolerance_sec,
    )


# ── optional L2: onset 互相关(仅调用方提供证据时使用) ──

def _sparse_pulse(times: list[float], duration: float, fps: float = 10.0) -> list[float]:
    """把稀疏时刻列表转成等长脉冲序列(用于互相关)。"""
    n = max(1, int(duration * fps) + 1)
    arr = [0.0] * n
    for t in times:
        idx = int(round(t * fps))
        if 0 <= idx < n:
            arr[idx] = 1.0
    return arr


def _xcorr_offset(a: list[float], b: list[float]) -> float:
    """返回使 sum(a[i] * b[i+lag]) 最大的 lag(单位:脉冲帧)。"""
    if not a or not b:
        return 0.0
    best_lag, best_val = 0, -1.0
    max_lag = len(b)
    for lag in range(-max_lag, max_lag + 1):
        val = 0.0
        for i in range(len(a)):
            j = i + lag
            if 0 <= j < len(b):
                val += a[i] * b[j]
        if val > best_val:
            best_val = val
            best_lag = lag
    return float(best_lag)


def align_l2_onset(
    video_onsets: list[float],          # 视频段内 onset 的绝对时刻(秒,相对视频起点)
    demo_event_ticks: list[int],        # 该 demo 回合爆炸/拆弹/安放 tick 列表
    candidate_offset: float,            # 候选 tick offset(来自 L0/L1)
    tick_rate: float,
    seg_start_sec: float,
    seg_end_sec: float,
    tolerance_sec: float = 0.5,
    fps: float = 10.0,
) -> tuple[float | None, float]:
    """L2:onset 互相关校验。

    返回 (精修 offset 或 None, 匹配得分 0~1)。
    offset=None 表示 L2 否决当前候选(匹配得分过低)。
    """
    duration = seg_end_sec - seg_start_sec
    if not video_onsets or not demo_event_ticks:
        return candidate_offset, 0.5   # 无数据,不否决

    # 把 demo tick → 视频时刻(用候选 offset)
    demo_video_times = [
        (float(tk) - candidate_offset) / tick_rate - seg_start_sec
        for tk in demo_event_ticks
    ]
    # 过滤出在视频段范围内的
    demo_in_range = [t for t in demo_video_times if -tolerance_sec <= t <= duration + tolerance_sec]
    if not demo_in_range:
        return candidate_offset, 0.3   # demo 事件不在范围,置低分但不否决

    a = _sparse_pulse([t for t in video_onsets if 0 <= t <= duration], duration, fps)
    b = _sparse_pulse(demo_in_range, duration, fps)

    lag = _xcorr_offset(a, b)
    refined_offset = candidate_offset - lag / fps * tick_rate
    total_b = sum(b)
    if total_b == 0:
        return refined_offset, 0.5

    # 得分:落在 onset 容差范围内的 demo 事件比例
    score = 0.0
    for dt in demo_in_range:
        for ot in video_onsets:
            if abs(ot - dt) <= tolerance_sec:
                score += 1.0
                break
    score /= len(demo_in_range)
    return refined_offset, score


# ── 主函数 ──

def align_segments(
    segments: list[dict],
    demo_rounds: list[dict],
    tick_rate: float,
    *,
    onset_per_segment: list[list[float]] | None = None,
    video_gap_penalty: float = 15.0,
    demo_gap_penalty: float = 15.0,
    duration_tolerance_sec: float = 8.0,
    onset_tolerance_sec: float = 0.5,
    veto_threshold: float = 0.25,
) -> list[AlignResult]:
    """全局判定段与 DEM 回合；未匹配段不进入 P2 回合产物。"""
    l1_mapping, l1_diagnostics = _align_sequence(
        segments,
        demo_rounds,
        tick_rate,
        video_gap_penalty=video_gap_penalty,
        demo_gap_penalty=demo_gap_penalty,
        duration_tolerance_sec=duration_tolerance_sec,
    )
    results: list[AlignResult] = []
    for index, segment in enumerate(segments):
        demo_round_index = l1_mapping[index]
        if demo_round_index is None:
            results.append(AlignResult(
                demo_round_hint=None,
                align_offset=None,
                align_method="unbound",
                confidence=0.0,
                **l1_diagnostics["segments"].get(index, {}),
            ))
            continue
        round_meta = demo_rounds[demo_round_index]
        freeze_end = float(round_meta.get("freeze_end_tick", round_meta.get("start_tick", 0)))
        seg_start = float(segment.get("start_sec", 0))
        offset = freeze_end - seg_start * tick_rate
        confidence = 0.7
        method = "duration_dp"
        if onset_per_segment and index < len(onset_per_segment):
            event_ticks = [
                int(round_meta[key])
                for key in ("bomb_exploded_tick", "bomb_defused_tick", "bomb_planted_tick")
                if round_meta.get(key) is not None
            ]
            # P2 不自行产出视觉 onset；仅在调用方提供时精修偏移。
            if event_ticks and onset_per_segment[index]:
                refined, score = align_l2_onset(
                    video_onsets=onset_per_segment[index],
                    demo_event_ticks=event_ticks,
                    candidate_offset=offset,
                    tick_rate=tick_rate,
                    seg_start_sec=seg_start,
                    seg_end_sec=float(segment.get("end_sec", seg_start)),
                    tolerance_sec=onset_tolerance_sec,
                )
                if refined is not None and score >= veto_threshold:
                    offset = refined
                    confidence = min(1.0, confidence + score * 0.2)
                    method += "+onset_xcorr"
        results.append(AlignResult(
            demo_round_hint=int(round_meta.get("round_no", demo_round_index + 1)),
            align_offset=offset,
            align_method=method,
            confidence=confidence,
            **l1_diagnostics["segments"].get(index, {}),
        ))
    return results
