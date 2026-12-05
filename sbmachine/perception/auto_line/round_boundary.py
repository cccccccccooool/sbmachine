"""M3 局界与段内变点约束（回放污染控制波，裁决 R2-M3/R4）。
本文件属自动线（实验性、不稳定），手工线不经过这里。

机制：可信主线原子片不得跨 DEM 局界；DEM 局界 tick 经合格局部映射投影成
视频边界区间 ``B_r=[b−,b+]``（宽度由 tick 量化、显示取整、映射残差合成）；
边界可证时到界切分、各片独立重新过资格；边界不可定位而段内出现无解释钟
跳变时，按变点切分。切分不得继承原段 confirmed 资格：前片只保留"片内自身
锚＋片内身份证据或前驱连续性"重新取证后的资格，后片一律不继承钟线，落
uncertain 等待独立取证（不自动标回放）。

变点判据推导（R2-M3：与映射后的时间流逝比较，不写秒数表）：
同钟线下两个 in_round 读数相距 Δv 秒视频时间，真实剩余量至多减少
``Δv + 2·显示取整误差``（两端各一次整数秒量化；映射误差在同钟线差分中
抵消）。实际跌幅超过该界即与连续直播不相容——停走（跌幅≤0）是暂停候选
不在此列；冻局到局内、下包、新局重置等合法转换由显式状态转移解释，本检查
跳过跨越非 in_round 阶段的读数对。

触发后果（R4）：边界/变点之外左右片各自重新核对身份、钟型、锚与一致性；
跨界外推钟不得继承，后片不能借前片的 confirmed 资格。无法重建资格的片落
uncertain，原因码区分证据缺口，不得写成回放。
"""
from __future__ import annotations

from dataclasses import dataclass

from sbmachine.common import CS2_ROUND_DURATION_SEC
from sbmachine.perception.clock import classify_tick_phase, freeze_end_tick, round_end_tick

NORMAL_ROUND_TIMER_SEC = float(CS2_ROUND_DURATION_SEC)


@dataclass
class BoundaryConfig:
    """M3 参数（集中配置；推导来源见各注释）。"""

    m3_enabled: bool = True           # 检查总开关（B1/B2/B3 对照）
    m3_enforcement: bool = False      # 执法开关；默认影子（只记 evidence 不切分）
    m3_display_err_sec: float = 1.0   # 显示取整误差上限（与 M2 同源推导）
    m3_tick_err_ticks: float = 1.0    # DEM 边界 tick 量化误差
    # 变点判定额外松弛（秒）。推导：0——时间流逝界已含采样间隔与两端取整；
    # 仅当标定显示时间基抖动误伤时放宽并记录推导。
    m3_pair_slack_sec: float = 0.0



def boundary_band(round_meta: dict | None, tick_rate, *, residual_tolerance_sec: float,
                  display_err_sec: float = 1.0, tick_err_ticks: float = 1.0) -> dict:
    """候选局 r 的活动段终点视频边界区间 B_r=[b−,b+]。

    推导：显示至少剩 1 秒的最晚真实时刻为 freeze+(T−1)·h；合入取整误差后
    活动段最晚起点 b−=to_video(freeze+(T−1−display_err)·h)−映射残差；
    活动段最晚终点 b+=to_video(end_tick+tick_err)+映射残差。前提不成立
    （局终点缺失/非正、tick rate 非法）记 unavailable，不做局界判定。
    """
    if round_meta is None:
        return {"usable": False, "reason": "round_meta_missing"}
    try:
        rate = float(tick_rate)
    except (TypeError, ValueError):
        return {"usable": False, "reason": "tick_rate_invalid"}
    if rate <= 0:
        return {"usable": False, "reason": "tick_rate_invalid"}
    freeze = freeze_end_tick(round_meta)
    end = round_end_tick(round_meta)
    if not freeze or end is None:
        return {"usable": False, "reason": "dem_boundaries_missing",
                "freeze_end_tick": freeze, "end_tick": end}
    if end <= freeze:
        return {"usable": False, "reason": "nonpositive_live_window"}
    # 显示"≥1 秒"的最晚 tick（显示地平线）；取整误差向两侧放宽。
    horizon_tick = freeze + (NORMAL_ROUND_TIMER_SEC - 1.0 - float(display_err_sec)) * rate
    b_plus = (end + float(tick_err_ticks)) / rate + float(residual_tolerance_sec)
    if horizon_tick > end + float(tick_err_ticks):
        # 提前终局局（爆炸/拆除/歼灭等，活动窗 L_r < T−显示余量）：显示地平线
        # tick 超出局终点，b− 的推导前提（普通局内钟显示延续到 T−1 秒）不成立
        # ——局结束后画面已切结算/下一局，本局不再有更晚的显示时刻。此时
        # 「局界区间」退化为单边带（只有 b+ 有效）：判定消费方只用 b+（
        # 「段是否越过局终点」不依赖 b−），b− 显式置 None，不静默交换上下界。
        # 四场 b569484 实测 122 局中 79 局属此形态（E2 勘误来源）。
        return {"usable": True, "b_minus_sec": None, "b_plus_sec": round(b_plus, 4),
                "band_shape": "plus_only",
                "band_reason": "display_horizon_beyond_end_tick_early_round_end",
                "premises": {"tick_rate": rate, "freeze_end_tick": freeze, "end_tick": end,
                             "T_r_sec": NORMAL_ROUND_TIMER_SEC,
                             "residual_tolerance_sec": float(residual_tolerance_sec),
                             "display_err_sec": float(display_err_sec),
                             "tick_err_ticks": float(tick_err_ticks),
                             "horizon_tick": horizon_tick,
                             "derivation": "b+=局终点 tick+tick 量化误差+映射残差；b− 不可用（显示地平线超出局终点，提前终局局）",
                             "note": "单边带只支持『段是否越过局终点』判定；活动段内切点由变点/身份证据定位（R2-M3）"}}
    b_minus = horizon_tick / rate - float(residual_tolerance_sec)
    return {"usable": True, "b_minus_sec": round(b_minus, 4), "b_plus_sec": round(b_plus, 4),
            "band_shape": "two_sided",
            "premises": {"tick_rate": rate, "freeze_end_tick": freeze, "end_tick": end,
                         "T_r_sec": NORMAL_ROUND_TIMER_SEC,
                         "residual_tolerance_sec": float(residual_tolerance_sec),
                         "display_err_sec": float(display_err_sec),
                         "tick_err_ticks": float(tick_err_ticks),
                         "horizon_tick": horizon_tick,
                         "derivation": "b−=显示≥1s 最晚真实时刻−映射残差（钟走满局）；b+=局终点 tick+tick 量化误差+映射残差",
                         "note": "双边带仅当活动窗 ≥ T−显示余量（钟走满局）时成立；下包局的爆炸钟语义由 M2 postplant 豁免，不在此扩张边界"}}


def boundary_conflict(start_sec: float, end_sec: float, band: dict) -> dict:
    """段范围对边界区间的位置判定：inside / crosses_boundary / outside_round / unavailable。

    band 为单边带（b_minus_sec=None，提前终局局）时同样只用 b+ 判定——
    「段是否越过局终点」不依赖 b−。
    """
    result: dict = {"gate": "m3_boundary", "verdict": "unavailable", "band": band}
    if not band.get("usable"):
        result["unavailable_reason"] = band.get("reason")
        return result
    b_plus = float(band["b_plus_sec"])
    inside_start = start_sec
    if b_plus < float(start_sec) - 1e-6:
        # 边界区间整体在段前：整段映射在局终点之外，候选局归属不成立。
        result["verdict"] = "outside_round"
        result["cut_sec"] = float(start_sec)
    elif b_plus < float(end_sec) - 1e-6:
        # 边界区间严格落在段内：段跨越局界，到界切分（R4）。
        result["verdict"] = "crosses_boundary"
        result["cut_sec"] = b_plus
    else:
        result["verdict"] = "inside"
    result["inside_start_sec"] = inside_start
    return result


def detect_change_points(observations, *, mapped_tick_by_sec: dict, reading_sec_by_sec: dict,
                         round_meta: dict | None, config: BoundaryConfig) -> dict:
    """段内同型钟无解释跳变检测（只在普通 in_round 读数间比较）。

    ``observations`` 需提供 observation_time 兼容对象（用 ``video_sec``/``frame_video_sec``）
    以确定读数之间的阶段跨度；非 in_round 阶段跨越的读数对跳过（合法状态
    转换解释存在）。返回变点候选列表与跳过说明。
    """
    result: dict = {"gate": "m3_change_points", "candidates": [], "skipped": []}
    if round_meta is None:
        result["unavailable_reason"] = "round_meta_missing"
        return result
    secs = sorted(set(mapped_tick_by_sec) & set(reading_sec_by_sec))
    if len(secs) < 2:
        return result
    # 每个受检读数的阶段
    phases = {}
    for sec in secs:
        phases[sec] = classify_tick_phase(round_meta, mapped_tick_by_sec[sec])
    in_round = [sec for sec in secs if phases[sec] == "in_round"]
    for prev, cur in zip(in_round, in_round[1:]):
        span = [s for s in secs if prev < s < cur]
        if any(phases[s] != "in_round" for s in span):
            # 跨越非普通局内状态（冻局/下包/结算）：存在显式状态转移解释，
            # 不按变点处理，留痕说明。
            result["skipped"].append({"between": [prev, cur],
                                      "note": "state_transition_between_readings"})
            continue
        delta_v = cur - prev
        allowed = delta_v + 2.0 * float(config.m3_display_err_sec) + float(config.m3_pair_slack_sec)
        drop = float(reading_sec_by_sec[prev]) - float(reading_sec_by_sec[cur])
        if drop > allowed:
            result["candidates"].append({
                "between_sec": [prev, cur], "video_delta_sec": round(delta_v, 4),
                "drop_sec": round(drop, 4), "allowed_sec": round(allowed, 4),
                "readings": [reading_sec_by_sec[prev], reading_sec_by_sec[cur]],
                "cut_sec": round((prev + cur) / 2.0, 4),
                "derivation": "真实跌幅≤Δv+两端取整量化；超出即与连续直播不相容（R2-M3）",
            })
    return result


def identity_change_points(score_states: list, targets_provider) -> dict:
    """段内身份解释变化检测（R2-M3：先找独立支持的变点，再切分判定）。

    ``score_states`` 为收束 evidence 里的 score_states（video_sec/pair/targets/
    phase）；``targets_provider(pair, phase)`` 返回该比对的独立候选局集合
    （由 RoundTables 按局前/局后表现算，不依赖本局钟线）。同 phase 下
    targets 由单局集变为互斥的另一局集，构成身份变点候选：候选切换时刻
    即切分点，切分后各片按各自 targets 重新取证。targets 为空/多局不定
    时不构成变化（证据不足 ≠ 变点）。
    """
    result: dict = {"gate": "m3_identity_change", "candidates": [], "notes": []}
    settled_states = [item for item in score_states or []
                      if item.get("video_sec") is not None and item.get("pair")]
    for prev, cur in zip(settled_states, settled_states[1:]):
        prev_t = [int(t) for t in (prev.get("targets") or [])]
        cur_t = [int(t) for t in (cur.get("targets") or [])]
        if not prev_t or not cur_t:
            result["notes"].append({"between": [prev.get("video_sec"), cur.get("video_sec")],
                                     "note": "targets_empty_evidence_insufficient"})
            continue
        if set(prev_t) != set(cur_t) and not set(prev_t) & set(cur_t):
            # 比对解释指向互斥的两局：内容身份在此期间发生了变化。
            # 变点窗口为两次比对之间；边界按两次真实观测定位（R3：不猜段中点）——
            # 切点取后一观测时刻，前片截止到该时刻之前。
            result["candidates"].append({
                "between_sec": [prev.get("video_sec"), cur.get("video_sec")],
                "targets_from": prev_t, "targets_to": cur_t,
                "pairs": [prev.get("pair"), cur.get("pair")],
                "phase": cur.get("phase"),
                "cut_sec": float(cur.get("video_sec")),
                "derivation": "同阶段独立比对解释互斥切换＝内容身份变化（R2-M3）；切点=后一观测时刻",
            })
    return result


def first_cut(boundary: dict, changes: dict, identity: dict | None = None) -> tuple[float | None, str | None]:
    """按 R4 选最早可证切点：局界带、段内变点、身份变化，取最早。"""
    cuts: list[tuple[float, str]] = []
    if boundary.get("verdict") in {"crosses_boundary", "outside_round"}:
        cuts.append((float(boundary["cut_sec"]), f"m3_{boundary['verdict']}"))
    candidates = changes.get("candidates") or []
    if candidates:
        cuts.append((float(candidates[0]["cut_sec"]), "m3_change_point"))
    for item in (identity or {}).get("candidates") or []:
        cuts.append((float(item["cut_sec"]), "m3_identity_change"))
    if not cuts:
        return None, None
    cut, trigger = min(cuts, key=lambda item: item[0])
    return cut, trigger
