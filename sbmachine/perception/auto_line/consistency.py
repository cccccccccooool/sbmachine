"""M1 读数—交付钟一致性门（回放污染控制波，裁决 R2-M1/R3）。
本文件属自动线（实验性、不稳定），手工线不经过这里。

机制：对候选交付钟线（同身份、同钟型）的每条合格真实读数做区间化核对——
读数区间 O_i（整数秒显示取整，取整方向未验证前两侧各 1 秒）与预测区间
P_i（候选映射的预测剩余量；误差含 tick 量化、锚拟合残差、相对锚的外推
距离），区间差 D_i=O_i−P_i：0∈D_i 兼容；inf(D_i)>0 正向冲突（读数超前）；
sup(D_i)<0 负向冲突（读数落后）。复用/同帧变体合并后不重复计票。

系统性判据（R3，参数由标定冻结，不在裁决中虚构数字）：同帧变体先合并；
连续秒读数按相关长度合并成块——块才是独立统计证据。对候选稳定片计算
N（有效独立块数）、N+/N−（正/负向冲突块数）、D（冲突方向集中度；无冲突
不定义）、R（同向冲突块占有效观测比例）、W（同向冲突覆盖的有效时间比例
与最长连续跨度）及观测空洞。"系统性相悖"=满足全部冻结支持量；N 不足或
覆盖不足记"证据不足"，不是零星误读也不是通过。

锚独立性（R2-M1）：钟线的锚集合之外的合格兼容读数是独立旁证；对锚做
逐个剔除（留出）复检——剔除后残差仍在容差内才算该锚有独立支持。同批
读数拟出的钟线不凭残差小自证。

触发后果（R2-M1）：系统性冲突撤销该原子片主线资格，执法开启时落
uncertain（原因码区分冲突方向），原始读数不删改；影子模式只记 evidence。
冲突首先冻结依赖链，不默认永远以锚为真。
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ConsistencyConfig:
    """M1 参数（集中配置；默认值为标定占位，执法前必须先复核标定报告）。"""

    m1_enabled: bool = True           # 检查总开关（B1/B2/B3 对照）
    m1_enforcement: bool = False      # 执法开关；默认影子（只记 evidence 不拦截）
    m1_display_err_sec: float = 1.0   # 显示取整误差（两侧同宽；取整方向未验证）
    m1_tick_err_ticks: float = 1.0    # 映射 tick 量化误差
    # 计入系统性的冲突幅度下界（秒）。标定拟合（132 段合法 confirmed 主线集，
    # b569484 产物）：合法段持续同向偏移最大 4.0s（锚容差级抖动），单帧大偏移
    # （−10/−16/−85/−87）属零星相悖不计簇；污染样本持续偏移最小 7.0s。
    # θ = 4.0（合法持续包络）+ 1.0（显示量化）＝ 5.0；执法前须经复核冻结。
    m1_conflict_offset_sec: float = 5.0
    # 外推误差模型：超出已验证支持范围后按距离线性扩大不确定区间。
    # growth=0 表示支持范围内不放宽；growth/支持范围由标定拟合后写入。
    m1_extrapolation_growth_sec_per_sec: float = 0.0
    m1_supported_extrapolation_sec: float = 15.0
    # 超过支持范围的外推本身不可信：仍可记录，但独立支持计数不计入。
    m1_max_supported_extrapolation_sec: float = 60.0
    # ── R3 系统性判据（132 段合法集标定拟合，b569484 产物；执法前须复核）──
    m1_n_min: int = 1                 # 冲突块数下限：连续秒相关并块后病例簇均为 1 块
    m1_d_min: float = 0.8             # 方向集中度：污染与合法冲突段均同向（D=1.0）
    m1_r_min: float = 0.2             # 同向冲突占比（分母=全部有效观测块）
    m1_w_min: float = 0.3             # 冲突覆盖时间比例：合法误伤段最大 0.25（seg15 单帧），
                                      # 污染最小 0.4（乙后片）——0.3 取中间裕度
    m1_gap_sec: float = 8.0           # 观测空洞超过该值计入 holes，不当作有证据


def reading_interval(timer_sec: float, config: ConsistencyConfig) -> tuple[float, float]:
    """读数区间 O_i：整数秒显示，取整方向未验证前两侧各 display_err。"""
    err = float(config.m1_display_err_sec)
    return (float(timer_sec) - err, float(timer_sec) + err)


def predicted_interval(clock, video_sec: float, config: ConsistencyConfig,
                       *, normal_timer_sec: float) -> dict:
    """预测区间 P_i：候选钟线在 v 的普通局内钟剩余量及误差带。

    误差合成：tick 量化（±tick_err/rate）＋锚拟合残差（residual_median）＋
    外推距离项（超出支持范围后按 growth 线性扩大）。状态转换不确定性不在
    此展开——非 in_round 状态的读数由调用方先行豁免（M2/M3 同一口径）。
    """
    rate = float(clock.tick_rate)
    tick = float(clock.to_tick(video_sec))
    freeze = float(clock.round_meta.get("freeze_end_tick",
                                        clock.round_meta.get("start_tick", 0)) or 0)
    predicted = float(normal_timer_sec) - (tick - freeze) / rate
    last_anchor = max(float(sec) for sec in getattr(clock, "_anchor_offsets", {}) or {video_sec: 0})
    extrapolation = max(0.0, abs(float(video_sec) - last_anchor))
    err = (float(config.m1_tick_err_ticks) / rate
           + float(getattr(clock, "residual_median_sec", 0.0) or 0.0)
           + float(config.m1_extrapolation_growth_sec_per_sec)
           * max(0.0, extrapolation - float(config.m1_supported_extrapolation_sec)))
    return {"video_sec": float(video_sec), "predicted_sec": round(predicted, 4),
            "error_sec": round(err, 4), "extrapolation_sec": round(extrapolation, 4),
            "beyond_support": extrapolation > float(config.m1_max_supported_extrapolation_sec),
            "interval": (round(predicted - err, 4), round(predicted + err, 4))}


def classify_conflict(o_interval: tuple[float, float], p_interval: tuple[float, float]) -> str:
    """区间差 D_i=O_i−P_i 的方向判定。"""
    lo = o_interval[0] - p_interval[1]
    hi = o_interval[1] - p_interval[0]
    if lo > 0:
        return "positive_conflict"   # 读数超前于交付钟线
    if hi < 0:
        return "negative_conflict"   # 读数落后于交付钟线
    return "compatible"


def _merge_blocks(secs: list[float], gap_sec: float) -> list[list[float]]:
    """把相邻时刻合并成一个相关块（连续两秒读数不构成两条独立证据，R3）。"""
    blocks: list[list[float]] = []
    for sec in secs:
        if blocks and sec - blocks[-1][-1] <= float(gap_sec):
            blocks[-1].append(sec)
        else:
            blocks.append([sec])
    return blocks


def anchor_support_report(clock, reading_secs_by_sec: dict, config: ConsistencyConfig,
                          *, normal_timer_sec: float) -> dict:
    """锚拟合的独立证据（R2-M1：不许同批读数自证）。

    - 独立旁证：锚集合之外的合格兼容读数条数（同帧变体已合并）；
    - 逐锚剔除：每个锚剔除后用剩余锚重算中位偏移，检验该锚的隐含读数
      残差是否仍在容差内——留出核验；
    - 无独立旁证且锚数 < 2 时标 ``unverified``（缺证，不据此通过）。
    """
    anchors = dict(getattr(clock, "_anchor_offsets", {}) or {})
    compatible_outside = []
    conflicts_outside = []
    for sec, value in sorted(reading_secs_by_sec.items()):
        if any(abs(sec - float(a)) <= 1e-4 for a in anchors):
            continue  # 锚自身不构成对自己钟线的独立核验
        p = predicted_interval(clock, sec, config, normal_timer_sec=normal_timer_sec)
        verdict = classify_conflict(reading_interval(float(value), config),
                                    p["interval"])
        (compatible_outside if verdict == "compatible" else conflicts_outside).append(
            {"video_sec": sec, "verdict": verdict, "extrapolation_sec": p["extrapolation_sec"],
             "beyond_support": p["beyond_support"]})
    independent = [item for item in compatible_outside if not item["beyond_support"]]
    rate = float(clock.tick_rate)
    holdout = []
    for anchor_sec, offset in sorted(anchors.items()):
        rest = {sec: value for sec, value in anchors.items() if sec != anchor_sec}
        if not rest:
            holdout.append({"anchor_video_sec": anchor_sec, "holdout_residual_sec": None,
                            "verified": False, "note": "single_anchor_no_holdout"})
            continue
        center = sorted(rest.values())[len(rest.values()) // 2]
        residual = abs(float(offset) - float(center)) / rate
        holdout.append({"anchor_video_sec": anchor_sec,
                        "holdout_residual_sec": round(residual, 4),
                        "verified": residual <= float(getattr(clock, "residual_tolerance_sec", 2.0)
                                                       if hasattr(clock, "residual_tolerance_sec")
                                                       else 2.0)})
    return {"gate": "m1_anchor_support",
            "anchor_count": len(anchors),
            "independent_compatible": independent,
            "independent_conflicts": conflicts_outside,
            "independent_support_count": len(independent),
            "anchor_holdout": holdout,
            "unverified": len(anchors) < 2}


def segment_statistics(checks: list[dict], *, start_sec: float, end_sec: float,
                       config: ConsistencyConfig) -> dict:
    """R3 统计：N/N+/N−/D/R/W 与观测空洞（块级独立证据）。

    幅度不足 m1_conflict_offset_sec 的冲突不计入方向簇（合法集标定：锚容差级
    抖动不构成系统性偏移）；仍保留在逐读数 checks 里供对账。
    """
    threshold = float(getattr(config, "m1_conflict_offset_sec", 0.0))
    def _significant(item):
        if item["verdict"] == "positive_conflict":
            return float(item.get("offset", threshold + 1.0)) >= threshold
        if item["verdict"] == "negative_conflict":
            return -float(item.get("offset", threshold + 1.0)) >= threshold
        return False
    conflicts = [item for item in checks if _significant(item)]
    positives = [item for item in conflicts if item["verdict"] == "positive_conflict"]
    negatives = [item for item in conflicts if item["verdict"] == "negative_conflict"]
    pos_blocks = _merge_blocks([item["video_sec"] for item in positives], config.m1_gap_sec)
    neg_blocks = _merge_blocks([item["video_sec"] for item in negatives], config.m1_gap_sec)
    all_blocks = _merge_blocks([item["video_sec"] for item in checks], config.m1_gap_sec)
    n_plus, n_minus = len(pos_blocks), len(neg_blocks)
    n = len(all_blocks)
    direction = None
    if n_plus and n_minus:
        direction = "mixed"
        d_value = max(n_plus, n_minus) / (n_plus + n_minus)
    elif n_plus or n_minus:
        direction = "positive" if n_plus else "negative"
        d_value = 1.0
    else:
        d_value = None  # 无冲突时不定义，不伪报 100%
    observed = [item["video_sec"] for item in checks]
    observed_span = (max(observed) - min(observed)) if len(observed) >= 2 else 0.0
    # R 分母用全部有效观测块（R3：不把缺测排除以抬高同向占比）
    conflict_blocks = pos_blocks if direction == "positive" else neg_blocks if direction == "negative" else []
    covered = sum((blk[-1] - blk[0]) + 1.0 for blk in conflict_blocks)
    w_value = (covered / observed_span) if observed_span > 0 and direction else None
    longest = max(((blk[-1] - blk[0]) + 1.0 for blk in conflict_blocks), default=0.0)
    holes = []
    ordered = sorted(observed)
    for prev, cur in zip(ordered, ordered[1:]):
        if cur - prev > float(config.m1_gap_sec):
            holes.append([prev, cur])
    if ordered and min(ordered) - float(start_sec) > float(config.m1_gap_sec):
        holes.append([float(start_sec), min(ordered)])
    if ordered and float(end_sec) - max(ordered) > float(config.m1_gap_sec):
        holes.append([max(ordered), float(end_sec)])
    return {"gate": "m1_statistics", "N": n, "N_plus": n_plus, "N_minus": n_minus,
            "direction": direction,
            "D": round(d_value, 4) if d_value is not None else None,
            "R": round((max(n_plus, n_minus) / n), 4) if n and direction else None,
            "W": round(w_value, 4) if w_value is not None else None,
            "longest_conflict_span_sec": round(longest, 4),
            "conflict_blocks": [blk[0] for blk in conflict_blocks],
            "holes": holes,
            "insufficient_evidence": not conflicts or n < max(1, int(config.m1_n_min))}


def systematic_conflict(stats: dict, config: ConsistencyConfig) -> dict:
    """冻结参数组的触发判定；证据不足明确记 insufficient，不算通过。

    触发类别按相关块数区分（执法裁决 E1，2026-11-16）：
    - N+N− ≥ 2（多块满足联合判据）→ ``systematic_conflict``（多块系统性冲突，
      有多块独立统计支持）；
    - 恰 1 块（N=1，同一相关块内达门槛）→ ``strong_single_block_conflict``
      （强单块冲突）——连续相关读数不是多次独立试验，θ＋W 达标只说明
      "同一相关块内出现满足经验门槛的强冲突"，不得引 R3"结构不可能值"
      例外自称（该例外只属于 M2 前提核实型反证或另有独立证据确认的矛盾）；
    - 有冲突但未过门槛 → ``insufficient_evidence``；无冲突 → ``no_conflict``。
    字段 ``category`` 供产物按段读出实际 N 与类别；``systematic`` 仅在多块
    系统性时为 True（单块触发的执法语义相同——撤销当前候选映射、默认
    uncertain、不自动定回放——但记账口径不同）。
    """
    n_plus = int(stats["N_plus"]); n_minus = int(stats["N_minus"])
    conflicts = n_plus + n_minus
    if conflicts == 0:
        return {"verdict": "no_conflict", "category": "no_conflict",
                "systematic": False, "trigger_blocks": 0}
    direction = stats["direction"]
    d_value = stats["D"] if stats["D"] is not None else 0.0
    r_value = stats["R"] if stats["R"] is not None else 0.0
    w_value = stats["W"] if stats["W"] is not None else 0.0
    qualified = (max(n_plus, n_minus) >= int(config.m1_n_min)
                 and direction in {"positive", "negative"}
                 and d_value >= float(config.m1_d_min)
                 and r_value >= float(config.m1_r_min)
                 and w_value >= float(config.m1_w_min))
    if not qualified:
        return {"verdict": "insufficient_evidence", "category": "insufficient_evidence",
                "systematic": False, "trigger_blocks": 0, "direction": direction}
    trigger_blocks = max(n_plus, n_minus)
    if trigger_blocks >= 2:
        verdict, category, systematic = "systematic_conflict", "systematic_conflict", True
    else:
        verdict = category = "strong_single_block_conflict"
        systematic = False
    return {"verdict": verdict, "category": category, "systematic": systematic,
            "trigger_blocks": trigger_blocks, "direction": direction}
