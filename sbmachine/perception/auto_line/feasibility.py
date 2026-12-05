"""M2 DEM 钟值可行域排除性检查（回放污染控制波，裁决 R2-M2）。
本文件属自动线（实验性、不稳定），手工线不经过这里。

机制：对候选「局号＋钟型＋映射」组合，用 DEM 的 freeze_end_tick、局终点、
tick rate 与已核实初始钟时长推导普通局内钟的保守下界

    C_min(r) = max(0, T_r − q_max·L_r)，  L_r = (end_tick − freeze_end_tick) / tick_rate

即：普通局内钟相对 DEM 时间基准每秒至多消耗 q_max 秒（q_max=1 时退化为
max(0, T_r − L_r)），整段普通局内状态内读数不得低于该下界。判定合入显示
取整误差（显示为整数秒，取整方向未经素材验证前按最大 1 秒计）与 tick 边界
量化误差（±1 tick）。

这是一项有前提的排除性检查，不是通用回放分类器：
- 只对候选映射落到 in_round 阶段的读数执法；pre_round（冻局倒计时）、
  postplant（下包后爆炸钟）、post_round（结算保留画面）不属于普通局内钟
  适用状态，分别记 not_applicable，不参与下界检验。
- 前提不成立（DEM 字段缺失、语义不明、L_r 非正）时记 unavailable 并写明
  原因；缺证不等于通过，其他门继续。不从 E1 分母的退用规则制造下界。
- 触发后果：排除该组合（映射下的正常钟解释不成立）。按 R1 验收口径，
  排除只撤销当前交付解释，不凭相悖自动定回放——被排除段按执法开关落
  uncertain（原因码 feasibility_excluded）或仅在 evidence 留痕（影子模式）。
- 暂停安全性：暂停期间普通钟停走而 DEM 时间照常增加，只会使 L_r 变大、
  下界更宽松，不会据此误杀正常钟；独立暂停倒计时钟型未知，不属普通局内钟。

M3 资格结论产出侧（RG 第三轮，sol-rg2 Q2）：本模块同时提供不切分的
"身份/映射资格"结论——某一既有片的身份或锚定继承被独立原始证据实际
否定（negated），或触发存在但证据不足、只记资格缺口（unresolved）。
两者都只是结论＋作用范围，不改判回放；执法由合成层统一执行。
"""
from __future__ import annotations

from dataclasses import dataclass

from sbmachine.common import CS2_ROUND_DURATION_SEC
from sbmachine.perception.clock import classify_tick_phase, freeze_end_tick, round_end_tick

# 普通局内钟的初始时长来源：与本管线 timer_implied_tick 同一常量（已核实，
# 不得把病例值硬编码）。OT 局的局内初始钟同为该值，OT 只改变局数分母。
NORMAL_ROUND_TIMER_SEC = float(CS2_ROUND_DURATION_SEC)


@dataclass
class FeasibilityConfig:
    """M2 参数（集中配置；推导来源见各注释）。"""

    # 检查总开关；关闭时完全不产出（供 B1/B2/B3 对照，裁决 R4）。
    m2_enabled: bool = True
    # 执法开关：False=影子模式（只记 evidence，不拦截）；True=排除即落
    # uncertain。默认影子，执法参数须经标定复核后由配置开启。
    m2_enforcement: bool = False
    # 普通局内钟相对 DEM 时基的最大消耗速率。推导：显示为秒粒度倒计时，
    # 一秒显示至少对应一秒真实时间流逝，故 q_max=1；>1 只会放宽下界。
    m2_q_max: float = 1.0
    # 显示取整误差（秒）。显示为整数秒；取整方向（floor/ceil/round）未经
    # 素材验证前取最大量化误差 1 秒，避免默认四舍五入。
    m2_display_err_sec: float = 1.0
    # tick 边界量化误差（tick 个数）。freeze/end 边界为整数 tick，±1 tick。
    m2_tick_err_ticks: float = 1.0
    # 【旧语义废止，RG 修复波 F1】原"触发排除的冲突读数条数"（单条即可排除）
    # 由相邻独立采样复现判据取代（m2_min_conflict_reads 不再参与判定，仅保留
    # 字段兼容旧配置；判定见 m2_reproduction_check）。单条读数永不单独排除。
    m2_min_conflict_reads: int = 1
    # 相邻独立采样复现的间隔上限（秒）：两条冲突观测须来自不同实际采样时刻且
    # 在有效读数中相邻；推导——采样间隔为 1s（管线 interval_sec），相邻即
    # 时刻差不超过采样间隔的整数倍容差；超过该间隔视为中间有缺测，不算相邻。
    m2_adjacent_gap_sec: float = 2.5


def _usable_tick_rate(tick_rate) -> float | None:
    try:
        value = float(tick_rate)
    except (TypeError, ValueError):
        return None
    return value if value > 0 else None


def normal_clock_floor(round_meta: dict | None, tick_rate, q_max: float = 1.0) -> dict:
    """推导候选局的普通局内钟下界；前提不成立时返回 unavailable 与原因。"""
    if round_meta is None:
        return {"usable": False, "reason": "round_meta_missing"}
    rate = _usable_tick_rate(tick_rate)
    if rate is None:
        return {"usable": False, "reason": "tick_rate_invalid"}
    freeze = freeze_end_tick(round_meta)
    end = round_end_tick(round_meta)
    if not freeze or end is None:
        # freeze_end_tick 缺失或局终点缺失：不得制造物理下界（裁决 R2-M2 例外）。
        return {"usable": False, "reason": "dem_boundaries_missing",
                "freeze_end_tick": freeze, "end_tick": end}
    if end <= freeze:
        return {"usable": False, "reason": "nonpositive_live_window",
                "freeze_end_tick": freeze, "end_tick": end}
    live_sec = (end - freeze) / rate
    floor = max(0.0, NORMAL_ROUND_TIMER_SEC - float(q_max) * live_sec)
    return {
        "usable": True,
        "reason": None,
        "C_min_sec": round(floor, 4),
        "L_r_sec": round(live_sec, 4),
        "premises": {
            "T_r_sec": NORMAL_ROUND_TIMER_SEC,
            "T_r_source": "sbmachine.common.CS2_ROUND_DURATION_SEC（与 timer_implied_tick 同源）",
            "tick_rate": rate,
            "freeze_end_tick": freeze,
            "end_tick": end,
            "q_max": q_max,
            "q_max_derivation": "整数秒倒计时一秒显示至少对应一秒 DEM 时间；暂停使 L_r 变大只会放宽下界",
            "pause_safety": "普通钟停走时 DEM 时间照常增加，下界更宽松，不误杀；独立暂停倒计时钟型未知，不适用本下界",
        },
    }


def _reading_sec(timer_obs: dict) -> float | None:
    """一条合格 timer 读数的钟值（秒）；不合格返回 None。"""
    if not isinstance(timer_obs, dict):
        return None
    if timer_obs.get("parse_status") != "parsed":
        return None
    value = timer_obs.get("timer_sec")
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def m2_reproduction_check(conflicts: list[dict], *, all_checks: list[dict],
                          config: FeasibilityConfig) -> dict:
    """F1 相邻独立采样复现判据（RG 修复波；裁决 F1 候选 iii）。

    排除须满足：≥2 条来自不同实际采样时刻、独立采集的有效冲突观测，在该片
    按时间排序的有效读数中**相邻**、同属一个冲突解释（同一 judge_floor 下
    界反证）、同一候选片同一时钟语义区间（本检查在单局候选内运行，天然满足）。
    两条冲突之间出现有效兼容观测即不构成复现。重复记录/同帧重试/同结果派生
    只算一条（调用方以去重后的 mapped/reading 键集合传入，键即采样时刻）。
    该门槛是必要条件，不是充分条件——返回 reproduction 结构供调用方结合
    前提核实综合判定；单条读数永不单独排除。
    """
    ordered = sorted(all_checks or [], key=lambda item: float(item.get("video_sec", -1)))
    valid = [item for item in ordered if item.get("verdict") in {"conflict", "compatible"}]
    conflicts_sorted = sorted(conflicts or [], key=lambda item: float(item.get("video_sec", -1)))
    # 独立观测：时刻完全相同的冲突只算一条
    unique_conflicts: list = []
    for item in conflicts_sorted:
        sec = float(item.get("video_sec", -1))
        if not any(abs(sec - float(other.get("video_sec", -2))) <= 1e-6 for other in unique_conflicts):
            unique_conflicts.append(item)
    pairs = []
    for prev, cur in zip(unique_conflicts, unique_conflicts[1:]):
        gap = float(cur["video_sec"]) - float(prev["video_sec"])
        adjacent = gap <= float(config.m2_adjacent_gap_sec)
        # 两条冲突之间的有效读数里不得出现兼容观测
        between = [item for item in valid
                   if float(prev["video_sec"]) < float(item["video_sec"]) < float(cur["video_sec"])]
        compatible_between = [item for item in between if item.get("verdict") == "compatible"]
        pairs.append({
            "between_sec": [prev.get("video_sec"), cur.get("video_sec")],
            "gap_sec": round(gap, 4), "adjacent": adjacent,
            "compatible_between": len(compatible_between),
            "reproduces": bool(adjacent and not compatible_between),
        })
    reproduced = any(item["reproduces"] for item in pairs)
    return {"gate": "m2_reproduction", "reproduced": bool(reproduced),
            "unique_conflict_count": len(unique_conflicts),
            "pairs": pairs,
            "derivation": "相邻独立采样复现（F1）：不同采样时刻、有效读数中相邻、无兼容观测间隔；"
                          "必要条件非充分条件；单条读数永不单独排除"}


def m2_check_candidates(round_meta: dict | None, tick_rate, mapped_tick_by_sec: dict,
                        reading_sec_by_sec: dict, config: FeasibilityConfig) -> dict:
    """对候选「局号＋钟型＋映射」组合做可行域检验。

    ``mapped_tick_by_sec``：视频秒 → 候选映射下的 DEM tick；
    ``reading_sec_by_sec``：视频秒 → 该帧合格 timer 读数（秒）。
    两个字典键的交集才是受检读数；缺读帧不参与。
    """
    floor_info = normal_clock_floor(round_meta, tick_rate, q_max=float(config.m2_q_max))
    result: dict = {
        "gate": "m2_feasibility",
        "floor": floor_info,
        "checks": [], "conflicts": [], "not_applicable": [],
        "excluded": False, "unavailable_reason": None,
    }
    if not config.m2_enabled:
        result["disabled"] = True
        return result
    if not floor_info.get("usable"):
        result["unavailable_reason"] = floor_info.get("reason")
        return result
    rate = float(floor_info["premises"]["tick_rate"])
    # 判定下界：合入显示取整与 tick 边界误差后，读数低于该值即与普通局内钟
    # 不相容（读数上限 + 显示量化误差 < 下界 − tick 误差）。
    judge_floor = (float(floor_info["C_min_sec"])
                   - float(config.m2_tick_err_ticks) / rate)
    for sec in sorted(set(mapped_tick_by_sec) & set(reading_sec_by_sec)):
        value = float(reading_sec_by_sec[sec])
        tick = mapped_tick_by_sec[sec]
        phase = classify_tick_phase(round_meta, tick)
        check = {"video_sec": sec, "timer_sec": value, "mapped_tick": tick, "phase": phase}
        if phase != "in_round":
            # 冻局倒计时/下包爆炸钟/结算画面不是普通局内钟：不适用下界，
            # 也不据此通过——留痕说明跳过原因。
            check["verdict"] = "not_applicable"
            check["note"] = {"pre_round": "freeze_countdown_state",
                             "postplant": "bomb_timer_state",
                             "post_round": "settlement_display_state"}.get(phase, "non_in_round_state")
            result["not_applicable"].append(check)
            result["checks"].append(check)
            continue
        conflict = value + float(config.m2_display_err_sec) < judge_floor
        check["verdict"] = "conflict" if conflict else "compatible"
        if conflict:
            check["judge_floor_sec"] = round(judge_floor, 4)
            result["conflicts"].append(check)
        result["checks"].append(check)
    # F1：排除须相邻独立采样复现；单条读数永不单独排除。
    reproduction = m2_reproduction_check(result["conflicts"], all_checks=result["checks"],
                                         config=config)
    result["reproduction"] = reproduction
    result["excluded"] = bool(reproduction["reproduced"])
    result["enforcement"] = bool(config.m2_enforcement)
    return result


# ── M3 非切分资格结论（RG 第三轮拆分 A；裁决 sol-rg2 Q2）──────────────────
#
# 产出的是**结论＋作用范围**，不是切分动作：某一既有片的身份或锚定继承被
# 独立原始证据实际否定（negated），或触发存在但证据不足以自动撤销
# （unresolved，如实记资格缺口）。两种结论都不改判回放，隔离与消费阻断由
# 合成层按冻结 schema 执行；本模块不外扩作用范围、不派生切点。


@dataclass
class M3QualificationConfig:
    """M3 资格结论参数（推导来源见各注释；不引入新的证据阈值）。"""

    # 结论总开关；关闭时完全不产出（与 m3_enabled 同一对照口径）。
    m3q_enabled: bool = True
    # 否定所需的最小独立观测数。推导：与 F1「相邻独立采样复现」同一门槛——
    # 单条读数、单帧、单锚都不单独构成否定（Q2：不把单锚数量当作有罪证据）。
    m3q_min_independent: int = 2
    # 独立观测的相邻间隔上限（秒）：与 m2_adjacent_gap_sec 同源推导——采样间隔
    # 为管线 interval_sec，相邻即不超过采样间隔的整数倍容差；更远即中间缺测。
    m3q_adjacent_gap_sec: float = 2.5
    # 片端点余量（秒）：落在此余量内的证据属于边界的另一侧（切点落段终点即
    # 落在本余量内），只证明该点之后换了身份，不证明片内此前的资格无效。
    # 推导：显示量化为整数秒（与 m2_display_err_sec 同源），端点处一秒的归属
    # 不可判，须有内部余量才算「片内证据」。
    m3q_edge_margin_sec: float = 1.0


def _inside_scope(sec, scope_sec, margin: float) -> bool:
    """该时刻是否落在片内（离两端各留 margin）。"""
    lo, hi = float(scope_sec[0]), float(scope_sec[1])
    return lo + float(margin) - 1e-6 <= float(sec) <= hi - float(margin) + 1e-6


def _adjacent_independent(observation_secs, valid_checks, gap_sec: float) -> dict:
    """复用 F1 相邻独立采样复现判据（不新造阈值）。

    ``observation_secs``：待判的否定观测时刻；``valid_checks``：同片全部有效
    读数（时刻, verdict）。同一时刻只算一条，相邻且其间无兼容观测才算复现。
    """
    conflicts = sorted({round(float(sec), 6) for sec in observation_secs})
    checks = [{"video_sec": sec, "verdict": "conflict"} for sec in conflicts]
    all_checks = [{"video_sec": float(sec), "verdict": str(verdict)}
                  for sec, verdict in (valid_checks or [])]
    return m2_reproduction_check(checks, all_checks=all_checks,
                                 config=FeasibilityConfig(m2_adjacent_gap_sec=float(gap_sec)))


def m3_reading_verdicts(round_meta: dict | None, tick_rate, mapped_tick_by_sec: dict,
                        reading_sec_by_sec: dict, *, display_err_sec: float = 1.0,
                        tick_err_ticks: float = 1.0,
                        residual_median_sec: float = 0.0) -> dict:
    """M3 自读的逐读数相容判定（不消费 M1 结论，只用原始读数与候选映射）。

    区间比较：预测剩余量 P=(T_r−(tick−freeze)/rate)±(tick 量化＋显示取整＋锚拟合
    残差)，读数区间 O=读数±显示取整；0∈O−P 记 compatible，否则记 conflict（方向
    另记）。误差合成与 M1 同源，避免同一读数在两门里得出相反结论。
    非 in_round 阶段不判（留痕 not_applicable）。

    返回 ``{"checks": [...], "conflicts": [...], "compatibles": [...], ...}``，
    供资格结论在同快照上独立取证；本函数不执法。
    """
    result: dict = {"gate": "m3_reading_verdicts", "checks": [], "conflicts": [],
                    "compatibles": [], "not_applicable": [], "unavailable_reason": None}
    if round_meta is None:
        result["unavailable_reason"] = "round_meta_missing"
        return result
    rate = _usable_tick_rate(tick_rate)
    if rate is None:
        result["unavailable_reason"] = "tick_rate_invalid"
        return result
    freeze = freeze_end_tick(round_meta)
    if not freeze:
        result["unavailable_reason"] = "dem_boundaries_missing"
        return result
    err = (float(display_err_sec) + float(tick_err_ticks) / rate
           + abs(float(residual_median_sec or 0.0)))
    for sec in sorted(set(mapped_tick_by_sec) & set(reading_sec_by_sec)):
        tick = float(mapped_tick_by_sec[sec])
        value = float(reading_sec_by_sec[sec])
        phase = classify_tick_phase(round_meta, tick)
        check = {"video_sec": float(sec), "timer_sec": value, "mapped_tick": tick,
                 "phase": phase}
        if phase != "in_round":
            check["verdict"] = "not_applicable"
            result["not_applicable"].append(check)
            result["checks"].append(check)
            continue
        predicted = NORMAL_ROUND_TIMER_SEC - (tick - float(freeze)) / rate
        delta = value - predicted
        check["predicted_sec"] = round(predicted, 4)
        check["offset_sec"] = round(delta, 4)
        if abs(delta) <= err + 1e-9:
            check["verdict"] = "compatible"
            result["compatibles"].append(check)
        else:
            check["verdict"] = "conflict"
            check["direction"] = "positive" if delta > 0 else "negative"
            result["conflicts"].append(check)
        result["checks"].append(check)
    return result


def m3_qualification(scope_sec, *, identity_change=None, identity_states=None,
                     own_identity_secs=None, inherited_clock: bool = False,
                     conflicting_reads=None, compatible_reads=None,
                     anchor_count=None, anchor_secs=None, own_mapping: bool = True,
                     config: M3QualificationConfig | None = None) -> dict | None:
    """产出该候选片的 M3 资格结论（冻结 schema：verdict/scope_sec/target/basis/reason）。

    ``scope_sec``：该候选片自身范围 [lo, hi]，结论只作用于它，不外扩。
    ``identity_change``：M3 身份变化检测结果（candidates 含 cut_sec 与前后目标集）。
    ``identity_states``：段内比分解释状态（video_sec/targets，按时间排序）。
    ``own_identity_secs``：该片交付身份在段内被独立命中的时刻（片内自身支持）。
    ``inherited_clock``：该片的钟是否来自继承而非片内自锚。
    ``anchor_secs``：该片交付钟的锚时刻；用于核验「继承」与「片内自锚」是否
    属实——钟带着段外或端点外的锚才是继承。
    ``own_mapping``：该片是否有自己的映射（无映射的段不构成继承否定对象）。
    ``conflicting_reads``/``compatible_reads``：片内合格读数的冲突/兼容明细。

    判据（Q2 证据标准，通用表达，无病例特例）：
    1. 否定证据必须落在**片内**（离两端各留量化余量）；切点落在段终点、
       证据只属于边界另一侧的，不构成对该片的否定。
    2. 否定观测须满足 F1 相邻独立采样复现（≥2 条不同采样时刻、其间无兼容
       观测）；单条读数、单锚、单帧永不单独构成否定。
    3. 身份否定还要求：变化后的身份在片内复现，且片内不得再回切到原身份
       （回切即比分延迟可解释）；片内若已有该片身份自身的独立支持，则变化
       属于片内正常转换，不得据此否定整片。
    4. 锚定继承否定要求该片钟确为继承而来（片内没有自己的计时锚），且片内
       冲突读数在**同一方向**上复现。反向读数与混向读数说明证据不自洽（多半
       缺算法或混读），只记资格缺口，不冒充否定。片内身份支持不参与本项——
       比分确认的是局号身份，不证明继承钟的位置。
    5. 两类否定都要求片内**没有**兼容读数：片内兼容读数说明该解释在本片内部
       仍然成立，否定只能落到读数实际覆盖的那一段（门按证据范围出判的路径），
       不得扩成整片资格否定（Q1 不扩权）；此时的结论如实记为资格缺口。

    返回 None 表示无触发（evidence 中记 null）。
    """
    cfg = config or M3QualificationConfig()
    if not cfg.m3q_enabled:
        return None
    scope = (float(scope_sec[0]), float(scope_sec[1]))
    lo, hi = scope
    if hi - lo <= 1e-5:
        return None
    margin = float(cfg.m3q_edge_margin_sec)
    states = sorted((item for item in identity_states or []
                     if item.get("video_sec") is not None),
                    key=lambda item: float(item["video_sec"]))
    candidates = sorted(((identity_change or {}).get("candidates") or []),
                        key=lambda item: float(item.get("cut_sec", -1)))
    conflict_reads = [item for item in conflicting_reads or []
                      if item.get("video_sec") is not None]
    conflict_secs = sorted(float(item["video_sec"]) for item in conflict_reads)
    # 冲突按方向分组：同向才是同一解释下的反证；混向读数说明证据本身不自洽
    # （不同局钟值、不同票源），不构成对某一资格假设的否定。
    conflicts_by_direction: dict = {}
    for item in conflict_reads:
        conflicts_by_direction.setdefault(str(item.get("direction") or "unspecified"), []).append(
            float(item["video_sec"]))
    valid = [(float(item["video_sec"]), "conflict") for item in conflict_reads]
    valid += [(float(item["video_sec"]), "compatible") for item in compatible_reads or []
              if item.get("video_sec") is not None]
    # 片内兼容读数＝该片所用解释在本片内部仍成立的有效证据。有它在，否定就只能
    # 落到读数覆盖的那一段（属门按证据范围出判的路径），不能扩成整片的资格否定
    # （Q1：只相交不扩权；Q2：片内有效支持须显式处理）。
    compatible_in_scope = [float(item["video_sec"]) for item in compatible_reads or []
                           if item.get("video_sec") is not None
                           and _inside_scope(item["video_sec"], scope, margin)]
    basis: list[str] = []
    identity_failures: list[str] = []
    identity_trigger = bool(candidates)
    if identity_trigger:
        cand = candidates[0]
        cut = float(cand["cut_sec"])
        from_set = sorted({int(number) for number in (cand.get("targets_from") or [])})
        to_set = sorted({int(number) for number in (cand.get("targets_to") or [])})
        basis.append("identity_change_trigger:cut_sec=%s,from=%s,to=%s"
                     % (round(cut, 3), from_set, to_set))
        # 1. 否定证据须落在片内（切点落段终点不算片内证据）。
        if not _inside_scope(cut, scope, margin):
            identity_failures.append(
                "negating_evidence_at_scope_edge:cut_sec=%s,edge_margin_sec=%s"
                % (round(cut, 3), margin))
        # 2. 变化后身份在片内的独立观测须复现。
        after = [float(item["video_sec"]) for item in states
                 if float(item["video_sec"]) >= cut - 1e-5
                 and {int(number) for number in (item.get("targets") or [])} == set(to_set)
                 and _inside_scope(item["video_sec"], scope, margin)]
        reproduction = _adjacent_independent(after, valid, cfg.m3q_adjacent_gap_sec)
        basis.append("new_identity_independent_observations=%d,reproduced=%s"
                     % (len(after), reproduction["reproduced"]))
        if len(after) < int(cfg.m3q_min_independent) or not reproduction["reproduced"]:
            identity_failures.append("insufficient_independent_new_identity_evidence")
        # 3a. 片内不得回切原身份（回切＝比分延迟可解释）。
        rebound = [item for item in states if float(item["video_sec"]) > cut + 1e-5
                   and {int(number) for number in (item.get("targets") or [])} == set(from_set)]
        if rebound:
            identity_failures.append("identity_rebound_explained_by_score_lag:at=%s"
                                     % round(float(rebound[0]["video_sec"]), 3))
        # 3b. 片内已有该片身份自身的独立支持 → 变化属片内正常转换。
        own = [float(sec) for sec in own_identity_secs or []
               if _inside_scope(sec, scope, margin)]
        basis.append("piece_identity_own_support_in_scope=%d" % len(own))
        if own:
            identity_failures.append(
                "piece_has_own_identity_support_in_scope:observations=%d" % len(own))
        basis.append("compatible_reads_in_scope=%d" % len(compatible_in_scope))
        if compatible_in_scope:
            identity_failures.append(
                "piece_has_compatible_reading_in_scope:observations=%d"
                % len(compatible_in_scope))
    # 4. 锚定继承否定：钟确为继承（片内无自锚）＋片内冲突同向复现＋片内无该片
    #    身份自身支持。缺任一条都只能记资格缺口，不冒充否定。
    interior_conflicts = [sec for sec in conflict_secs
                          if _inside_scope(sec, scope, margin)]
    interior_by_direction = {direction: [sec for sec in secs
                                         if _inside_scope(sec, scope, margin)]
                             for direction, secs in conflicts_by_direction.items()}
    anchor_failures: list[str] = []
    anchor_ok = False
    # 「继承」核验：钟本身来自上段继承，或它的锚全部落在本片之外。片内自带锚
    # 的钟不是继承资格——对它的否定属 M1/M2 按证据范围出判的路径，不在这里
    # 冒充整片资格否定。锚归属用千分之一秒的贴边容差（映射取整级），不借判定
    # 用的显示量化余量。
    anchor_owned = any(float(scope[0]) - 1e-2 <= float(sec) <= float(scope[1]) + 1e-2
                       for sec in anchor_secs or [])
    anchors_outside = [float(sec) for sec in anchor_secs or []
                       if not (float(scope[0]) - 1e-2 <= float(sec) <= float(scope[1]) + 1e-2)]
    inheritance_inherited = bool(inherited_clock) or (bool(anchor_secs) and not anchor_owned)
    if inherited_clock or conflict_secs:
        qualifying = []
        for direction, secs in sorted(interior_by_direction.items()):
            reproduction = _adjacent_independent(secs, valid, cfg.m3q_adjacent_gap_sec)
            basis.append("interior_conflict_direction=%s,observations=%d,reproduced=%s"
                         % (direction, len(secs), reproduction["reproduced"]))
            if len(secs) < int(cfg.m3q_min_independent) or not reproduction["reproduced"]:
                continue
            qualifying.append(direction)
        basis.append("anchor_inheritance_trigger:inherited_clock=%s,anchor_count=%s,"
                     "anchors_outside_scope=%d,conflicts=%d,interior_conflicts=%d,directions=%d"
                     % (bool(inherited_clock), anchor_count, len(anchors_outside),
                        len(conflict_secs), len(interior_conflicts),
                        len(interior_by_direction)))
        if not inheritance_inherited:
            anchor_failures.append("clock_not_inherited:piece_has_own_anchor")
        elif not own_mapping:
            anchor_failures.append("piece_has_no_mapping:not_a_qualification_target")
        if not qualifying:
            anchor_failures.append("no_reproduced_interior_conflict_direction")
        if compatible_in_scope:
            anchor_failures.append(
                "piece_has_compatible_reading_in_scope:observations=%d"
                % len(compatible_in_scope))
        if len(interior_by_direction) > 1:
            # 片内冲突方向不唯一：偏移量在片内跳变，说明读数不自洽（缺算法/
            # 混读），不能据此否定任一资格假设（Q2：不能解释当前挂接即不成立）。
            anchor_failures.append("interior_conflicts_mixed_direction:evidence_not_coherent")
        anchor_ok = not anchor_failures
    if not identity_trigger and not (inherited_clock or conflict_secs):
        return None
    identity_ok = identity_trigger and not identity_failures
    if identity_ok:
        verdict, target = "negated", "identity"
        reason = "identity_negated_by_interior_change_without_scope_support"
    elif anchor_ok:
        verdict, target = "negated", "anchor_inheritance"
        reason = "anchor_inheritance_negated_by_reproduced_interior_conflicts"
    elif identity_trigger:
        verdict, target = "unresolved", "identity"
        reason = "identity_qualification_unresolved_insufficient_negation_evidence"
    else:
        verdict, target = "unresolved", "anchor_inheritance"
        reason = "anchor_inheritance_qualification_unresolved_insufficient_negation_evidence"
    # basis 只放证据指针（触发类型、关键计数/读数）与未成立的否定理由，稳定可复算：
    # 同一输入必得同一 basis 顺序（候选/方向/时刻均排序后拼接）。
    return {"verdict": verdict,
            "scope_sec": [float(lo), float(hi)],
            "target": target,
            "basis": (basis + identity_failures + anchor_failures)[:20],
            "reason": reason}
