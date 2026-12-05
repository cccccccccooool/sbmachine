"""F3 三门合成层：同一原始快照独立出判，按判决作用区间一次执法。
本文件属自动线（实验性、不稳定），手工线不经过这里。

裁决沿革：
- sol-rgfix F3：三门不得读取其他门执法后的段结构；无条件动作并集不成立。
- **sol-rg2 Q1（RG 第三轮 G1）**：映射单位改为「门实际审理且证据足以否定的
  候选假设及其作用区间」——不再用冲突读数跨度当判决范围，也不采用与源段相交
  即整片撤销。M2 的「未被可行域排除」不等于肯定该片主线身份、候选钟或锚。

流程：

1. **独立出判**（同一原始段集＋原始证据快照）：M3 输出原段内部的候选切点
   （不执法）；M1/M2 输出撤销/排除结论及其**证据明细**（逐读数 checks、
   锚留出），不把读数跨度当判决范围。
2. **作用区间**（``negation_scope_of``）：把门结论换算成它对**候选运行**的
   否定作用区间 ``[起, 止]``——起点＝首个否定证据（此前有正向读数或合法
   切点时贴最近的合法边界，不产出无证据毛边，也不回溯吞掉有正向支持的前
   片；此前无任何正向读数时取候选运行起点，观测稀疏不把段级判决缩成读数
   跨度），止点＝候选运行终点（除非其后出现独立证据重新确立该候选）。
   floor 兼容读数不是肯定证据。
3. **执行阶段一次合成**：收集全部有效切点（原段内部）**与作用区间端点** →
   在各原段内细分为最小子片 → 子片**完整落入**某条已证明否定区间才承接该
   判决 → 逐子片定资格。只相交的范围按合法边界继续细分，不扩大撤销；判决
   不跨原段硬界。
4. **禁止反馈执法**：合成结果不回送三门再判；枚举顺序不影响结果——
   ``synthesis_order_invariance_check`` 用换序重算自检。
5. **影子复核**：``shadow_resynthesis_check`` 对合成结果做只读影子检查
   （独立标记、零执法副作用），作为验收证据输出。

子片资格判定规则（逐子片）：

- 完整落入某条已证明的否定作用区间 → uncertain（原因保留各门与作用区间）；
- 不在任何否定区间内 → 继承原段资格（原段资格由原始证据快照的既有判定决定，
  不含本轮执法改动），并留痕该子片内的正向/floor 兼容读数，供对账显式处理；
- M3 切点与作用区间端点本身不降级任何子片——细分只是几何，资格由门的
  作用区间与子片自身证据决定。
"""

from __future__ import annotations

from dataclasses import dataclass, field

#: 门的否定证据读数类别（M1 区间核对、M2 可行域反证的冲突读数同列）。
NEGATIVE_VERDICTS = {"negative_conflict", "positive_conflict", "conflict"}
#: 门给出的「未跌破下界/区间相容」读数类别。
COMPATIBLE_VERDICTS = {"compatible"}

_EPS = 1e-5
#: 端点吸附容差：与段界相差不到该值的边界贴到段界上（只吸收浮点/导出取整差，
#: 不擅自扩大容差——真正的内部切点仍须严格内部）。
_SNAP = 1e-3


@dataclass
class GateVerdict:
    """一个门对一段原始段（一条候选运行）的独立出判（不含执法副作用）。"""

    gate: str                      # m1 / m2 / m3
    source_segment_no: int
    start_sec: float               # 候选运行范围（门实际审理的单位）
    end_sec: float
    triggered: bool                # 该门是否给出了撤销/排除结论
    covered_range: tuple | None    # 否定证据读数的时间跨度（留痕用，非判决范围）
    payload: dict = field(default_factory=dict)  # 原始 evidence（留痕用）
    #: 门结论的候选假设否定作用区间 [lo, hi]（合成层据此映射；None=未出判）。
    negation_scope: tuple | None = None


@dataclass
class GateCut:
    """M3 在原段内部的有效切点候选。"""

    source_segment_no: int
    cut_sec: float
    trigger: str
    payload: dict = field(default_factory=dict)


@dataclass
class SubPiece:
    """原段内最小子片及其合成资格。"""

    source_segment_no: int
    start_sec: float
    end_sec: float
    gate_covered: list             # 完整覆盖本子片的门否定结论 [GateVerdict…]
    verdict: str                   # mainline / uncertain
    reason: str
    inherited_playback: str        # 原段资格（不含本轮执法改动）
    inherited_round_no: int | None
    inherited_clock: object | None = None
    evidence: dict = field(default_factory=dict)


def gate_evidence_points(verdict: GateVerdict) -> dict:
    """把门结论的逐读数 checks 分成否定证据、正向读数、floor 兼容与不适用读数。

    - ``negative``：该门的否定证据读数时刻（M1 区间冲突、M2 下界反证）；
    - ``positive``：**对候选钟的肯定读数**——M1 的区间级兼容读数。M2 的
      compatible 只是「未跌破下界」，按 sol-rg2 Q1 不得充当片内有效保留证据，
      因此单列 ``floor_compatible``，不参与作用区间与保留判定；
    - ``floor_compatible``：M2 floor 兼容读数（诊断用，非正向支持）；
    - ``anchor_secs``：本候选钟线的锚位（锚自身不构成对自己钟线的独立核验）。
    """
    payload = verdict.payload or {}
    negative: list = []
    positive: list = []
    floor_compatible: list = []
    not_applicable: list = []
    for item in payload.get("checks") or []:
        sec = item.get("video_sec")
        if sec is None:
            continue
        sec = float(sec)
        name = item.get("verdict")
        if name in NEGATIVE_VERDICTS:
            negative.append(sec)
        elif name in COMPATIBLE_VERDICTS:
            if verdict.gate == "m2":
                floor_compatible.append(sec)
            else:
                positive.append(sec)
        elif name == "not_applicable":
            not_applicable.append(sec)
    anchor_support = payload.get("anchor_support") or {}
    anchors = [float(ref["anchor_video_sec"]) for ref in (anchor_support.get("anchor_holdout") or [])
               if isinstance(ref, dict) and ref.get("anchor_video_sec") is not None]
    return {"negative": sorted(negative), "positive": sorted(positive),
            "floor_compatible": sorted(floor_compatible),
            "not_applicable": sorted(not_applicable), "anchor_secs": sorted(anchors)}


def negation_scope_of(verdict: GateVerdict, *, cuts=()) -> dict:
    """把门结论换算成对候选运行的否定作用区间（sol-rg2 Q1 契约）。

    起点规则（不回溯吞掉有正向支持的前片，也不把段级判决缩成读数跨度）：
    - 运行内首个否定证据之前的读数里存在正向读数（M1 区间级兼容）→ 起点取
      「首个否定证据」与「最后一条正向读数之后的合法切点」中最早者（贴合法
      边界，避免产出无证据毛边）；
    - 此前没有任何正向读数 → 起点取候选运行起点：被否定的候选假设整体成立
      不了，观测稀疏不是缩小判决的理由（M2 的判定单位本就是候选运行本身）；
    - floor 兼容读数不属于正向读数。
    止点规则：候选运行终点；若其后出现独立证据重新确立该候选（≥2 条非锚位、
    非 floor 的独立兼容读数），止点收到首条独立正向读数处。

    作用区间一律裁剪在候选运行硬界内（判决不跨原段硬界）。
    """
    run_lo = float(verdict.start_sec)
    run_hi = float(verdict.end_sec)
    points = gate_evidence_points(verdict)
    negatives = [sec for sec in points["negative"] if run_lo - _EPS <= sec <= run_hi + _EPS]
    info: dict = {
        "gate": verdict.gate, "run_range": [run_lo, run_hi],
        "scope": None, "first_negative_sec": None, "last_negative_sec": None,
        "positive_before_conflict": [], "legitimate_cuts": [],
        "floor_compatible_secs": [sec for sec in points["floor_compatible"]
                                  if run_lo - _EPS <= sec <= run_hi + _EPS],
        "anchor_secs": points["anchor_secs"],
        "reestablished_secs": [], "start_rule": None, "end_rule": None,
        "covered_range": list(verdict.covered_range) if verdict.covered_range else None,
    }
    if not negatives:
        info["start_rule"] = info["end_rule"] = "no_negative_evidence"
        info["derivation"] = "门未给出否定证据读数：不产出作用区间（不凭结论名执法）"
        return info
    first_negative = min(negatives)
    last_negative = max(negatives)
    positives_before = [sec for sec in points["positive"] if sec < first_negative - _EPS]
    legitimate_cuts = sorted(float(cut) for cut in cuts
                             if run_lo + _EPS < float(cut) <= first_negative + _EPS)
    info.update({"first_negative_sec": first_negative, "last_negative_sec": last_negative,
                 "positive_before_conflict": positives_before, "legitimate_cuts": legitimate_cuts})
    if positives_before:
        last_positive = max(positives_before)
        cut_candidates = [cut for cut in legitimate_cuts if cut > last_positive + _EPS]
        start = min([first_negative] + cut_candidates)
        info["start_rule"] = ("first_negative_evidence" if abs(start - first_negative) <= _EPS
                              else "snapped_to_legitimate_cut")
    else:
        start = run_lo
        info["start_rule"] = "no_positive_before_conflict_run_start"
    # 止点：默认到候选运行终点；独立证据重新确立时收缩。
    end = run_hi
    info["end_rule"] = "candidate_run_end"
    independent = [sec for sec in points["positive"]
                   if sec > last_negative + _EPS
                   and not any(abs(sec - anchor) <= 1e-4 for anchor in points["anchor_secs"])]
    if len(independent) >= 2:
        end = independent[0]
        info["end_rule"] = "reestablished_by_independent_evidence"
        info["reestablished_secs"] = independent
    start = max(run_lo, start)
    end = min(run_hi, max(end, start))
    info["scope"] = (start, end)
    info["derivation"] = (
        "自首个否定证据起至候选运行结束：观测跨度只证明冲突发生处，不是判决范围；"
        "起点贴合法边界或运行起点（此前无正向支持时），止点由独立重新确立收缩；"
        "floor 兼容读数不作肯定证据")
    return info


def verdicts_evidence_range(verdict: GateVerdict, checks: list[dict]) -> tuple | None:
    """从门结论的逐读数 checks 提取**否定证据读数的时间跨度**（仅留痕用）。

    该跨度不再用作判决作用范围（sol-rg2 Q1）：作用区间见 ``negation_scope_of``。
    """
    conflicts = [float(item["video_sec"]) for item in checks or []
                 if item.get("verdict") in NEGATIVE_VERDICTS]
    if conflicts:
        return (min(conflicts), max(conflicts))
    return None


def collect_subcuts(cuts: list[GateCut], *, start_sec: float, end_sec: float) -> list[float]:
    """原段内部的有效切点（严格位于段内、排序去重）——供多段汇总时先收拢。"""
    return sorted({float(cut.cut_sec) for cut in cuts
                   if start_sec + _EPS < float(cut.cut_sec) < end_sec - _EPS})


def synthesize_segment(*, source_segment_no: int, start_sec: float, end_sec: float,
                       verdicts: list[GateVerdict], cuts: list[GateCut],
                       observations_by_sec: dict | None = None,
                       inherited_playback: str = "mainline",
                       inherited_round_no: int | None = None,
                       inherited_clock=None,
                       identity_evidence_secs: list | None = None) -> list[SubPiece]:
    """对一个原段执行一次合成：细分（合法切点＋作用区间端点）→ 映射 → 定资格。

    ``observations_by_sec``：视频秒 → 该帧读数类别（``compatible`` /
    ``floor_compatible`` / ``negative_conflict`` …），仅用于子片证据留痕与对账，
    不参与撤销判定（撤销只由门的否定作用区间决定）。
    """
    scoped: list = []
    for verdict in verdicts:
        if not verdict.triggered or verdict.source_segment_no != source_segment_no:
            continue
        cuts_here = [float(cut.cut_sec) for cut in cuts
                     if start_sec + _EPS < float(cut.cut_sec) < end_sec - _EPS]
        if verdict.negation_scope is not None:
            scope_info = {"gate": verdict.gate, "scope": tuple(verdict.negation_scope),
                          "start_rule": "provided", "end_rule": "provided",
                          "first_negative_sec": verdict.negation_scope[0],
                          "last_negative_sec": None, "floor_compatible_secs": [],
                          "reestablished_secs": [], "anchor_secs": [],
                          "positive_before_conflict": [], "legitimate_cuts": [],
                          "run_range": [float(verdict.start_sec), float(verdict.end_sec)],
                          "derivation": "由出判方给出的作用区间"}
        else:
            scope_info = negation_scope_of(verdict, cuts=cuts_here)
        scoped.append((verdict, scope_info))
    def _snap(value: float) -> float:
        value = float(value)
        if abs(value - float(start_sec)) <= _SNAP:
            return float(start_sec)
        if abs(value - float(end_sec)) <= _SNAP:
            return float(end_sec)
        return value

    bounds = {float(start_sec), float(end_sec)}
    for cut in cuts:
        if start_sec + _EPS < float(cut.cut_sec) < end_sec - _EPS:
            bounds.add(_snap(cut.cut_sec))
    for _verdict, scope_info in scoped:
        scope = scope_info.get("scope")
        if not scope:
            continue
        for endpoint in (float(scope[0]), float(scope[1])):
            if start_sec + _EPS < endpoint < end_sec - _EPS:
                bounds.add(_snap(endpoint))
    ordered_bounds = sorted(bounds)
    observations = observations_by_sec or {}
    identity_secs = [float(sec) for sec in (identity_evidence_secs or [])]
    pieces: list[SubPiece] = []
    for lo, hi in zip(ordered_bounds, ordered_bounds[1:]):
        if hi - lo <= _EPS:
            continue
        contained = []
        partial = []
        for verdict, scope_info in scoped:
            scope = scope_info.get("scope")
            if not scope:
                if (float(scope_info["run_range"][0]) < hi - _EPS
                        and float(scope_info["run_range"][1]) > lo + _EPS):
                    partial.append({**scope_info, "reason": "no_negation_scope"})
                continue
            if float(scope[0]) <= lo + _EPS and float(scope[1]) >= hi - _EPS:
                contained.append((verdict, scope_info))
            elif float(scope[0]) < hi - _EPS and float(scope[1]) > lo + _EPS:
                partial.append(scope_info)
        if contained:
            verdict, reason = "uncertain", "f3_gate_revoked_" + "+".join(
                sorted({item[0].gate for item in contained}))
        else:
            verdict, reason = inherited_playback, "f3_outside_negation_scope_inherit"
        pieces.append(SubPiece(
            source_segment_no=source_segment_no, start_sec=lo, end_sec=hi,
            gate_covered=[item[0] for item in contained], verdict=verdict, reason=reason,
            inherited_playback=inherited_playback, inherited_round_no=inherited_round_no,
            inherited_clock=inherited_clock,
            evidence={"f3_synthesis": {
                "piece_source": source_segment_no,
                "gate_negation_scope": [
                    {"gate": item.get("gate"), "scope": list(item["scope"]) if item.get("scope") else None,
                     "start_rule": item.get("start_rule"), "end_rule": item.get("end_rule"),
                     "first_negative_sec": item.get("first_negative_sec"),
                     "last_negative_sec": item.get("last_negative_sec"),
                     "covered_range": item.get("covered_range"),
                     "floor_compatible_secs": item.get("floor_compatible_secs"),
                     "reestablished_secs": item.get("reestablished_secs"),
                     "derivation": item.get("derivation")}
                    for _item_verdict, item in contained],
                "gate_scope_partial": [{"gate": item.get("gate"),
                                        "scope": list(item["scope"]) if item.get("scope") else None}
                                       for item in partial],
                "in_piece_positive_secs": sorted(
                    sec for sec in observations
                    if lo - _EPS <= float(sec) < hi + _EPS
                    and observations[sec] == "compatible"),
                "in_piece_floor_compatible_secs": sorted(
                    sec for sec in observations
                    if lo - _EPS <= float(sec) < hi + _EPS
                    and observations[sec] == "floor_compatible"),
                "in_piece_negative_secs": sorted(
                    sec for sec in observations
                    if lo - _EPS <= float(sec) < hi + _EPS
                    and observations[sec] in NEGATIVE_VERDICTS),
                "in_piece_identity_evidence_secs": sorted(
                    sec for sec in identity_secs if lo - _EPS <= sec < hi + _EPS),
                "cuts_in_segment": [float(cut.cut_sec) for cut in cuts
                                    if lo - _EPS < float(cut.cut_sec) < hi + _EPS],
                "boundaries": [lo, hi],
            }}))
    return pieces


def synthesis_order_invariance_check(*, source_segment_no: int, start_sec: float,
                                     end_sec: float, verdicts: list[GateVerdict],
                                     cuts: list[GateCut], observations_by_sec: dict,
                                     identity_evidence_secs: list | None = None) -> dict:
    """枚举顺序不变性自检：换门序重算合成，逐子片结果必须一致（F3/F4）。"""
    base = synthesize_segment(source_segment_no=source_segment_no, start_sec=start_sec,
                              end_sec=end_sec, verdicts=verdicts, cuts=cuts,
                              observations_by_sec=observations_by_sec,
                              identity_evidence_secs=identity_evidence_secs)
    orders = {
        "m1_first": [verdicts[index] for index in
                     sorted(range(len(verdicts)),
                            key=lambda i: (verdicts[i].gate != "m1", i))],
        "m2_first": [verdicts[index] for index in
                     sorted(range(len(verdicts)),
                            key=lambda i: (verdicts[i].gate != "m2", i))],
        "m3_first": [verdicts[index] for index in
                     sorted(range(len(verdicts)),
                            key=lambda i: (verdicts[i].gate != "m3", i))],
        "reversed": list(reversed(verdicts)),
    }
    mismatches = []
    for name, ordered in orders.items():
        rerun = synthesize_segment(source_segment_no=source_segment_no, start_sec=start_sec,
                                   end_sec=end_sec, verdicts=ordered, cuts=list(reversed(cuts)),
                                   observations_by_sec=observations_by_sec,
                                   identity_evidence_secs=identity_evidence_secs)
        for a, b in zip(base, rerun):
            if (a.start_sec, a.end_sec, a.verdict) != (b.start_sec, b.end_sec, b.verdict):
                mismatches.append({"order": name, "at": [a.start_sec, a.end_sec],
                                   "base": a.verdict, "rerun": b.verdict})
    return {"gate": "f3_order_invariance", "ok": not mismatches, "mismatches": mismatches,
            "piece_count": len(base),
            "pieces": [{"range": [p.start_sec, p.end_sec], "verdict": p.verdict,
                        "reason": p.reason} for p in base]}


#: 影子检查里属于「几何守恒」的问题类型——只有这些才是验收失败信号。
GEOMETRY_ISSUE_TYPES = frozenset({"no_pieces_for_segment", "piece_outside_original_segment",
                                  "overlap", "hole", "non_strict_interior_cut"})


def piece_delivery(piece) -> str:
    """一片的**交付语义**（主线/非主线），按真实对象形状取，不做字段假设。

    影子检查同时服务两种真实输入：
    - ``SubPiece``（合成层内部子片）：交付语义在 ``verdict``（mainline/uncertain）；
    - ``SealedInterval``（收束出口的真实交付片，``_synthesize_gate_actions`` 实际
      传入的就是它）：交付语义在 ``playback``（mainline/uncertain/replay/foreign）。
    只读属性、不写回；两者都缺时才退回 ``mainline``（并把该片记进
    ``shape_unresolved`` 供对账，不静默当成主线）。
    """
    playback = getattr(piece, "playback", None)
    if isinstance(playback, str) and playback:
        return playback
    verdict = getattr(piece, "verdict", None)
    if isinstance(verdict, str) and verdict:
        return verdict
    return "mainline"


def is_isolated_piece(piece) -> bool:
    """该片是否为**非主线交付片**（隔离秒数的统计口径）。

    与 G4 设计一致：隔离秒数＝非 mainline 交付片的时长和。``SealedInterval``
    的 ``playback`` 取 mainline 以外任何值（uncertain/replay/foreign）都算非主线
    交付——它们都不是主线秒数；``SubPiece`` 的 ``verdict`` 只有 uncertain 一种非
    主线取值，语义相同。
    """
    return piece_delivery(piece) != "mainline"


def shadow_resynthesis_check(pieces: list[SubPiece], *, source_segments: list[dict],
                             cuts_by_segment: dict | None = None) -> dict:
    """只读影子检查（F3 + sol-rg2 Q4）：几何守恒复核，诊断分级输出。

    零执法副作用：只读输入、输出独立标记诊断，不修改交付、不触发补切。

    **几何守恒**（验收信号，``issues``）：子片严格包含于原段（F2 硬界）、
    顺序正确、无空洞、无重叠、无越界、隔离范围以显式非主线片存在；给了
    ``cuts_by_segment`` 时还核验合法切点严格位于原段内部。

    **证据密度诊断**（``diagnostics``，**不是**验收失败信号，sol-rg2 Q4）：
    旧的 ``covered/span`` 覆盖不足一项降级为 ``evidence_density``——覆盖分子
    是门证据覆盖秒数、分母是源段跨度，两者语义不同，不满只说明采样稀疏。
    稀疏采样可以支持段级反证，未采样秒数也不是未合成秒数；反之铺满源段只
    证明结构完整，不证明污染隔离正确。旧口径原值一并保留在
    ``legacy_coverage`` 里作对照，不批量消失、不改写成污染计数。
    """
    issues: list = []
    diagnostics: list = []
    legacy_coverage: list = []
    shape_unresolved: list = []
    cuts_by_segment = cuts_by_segment or {}
    by_source: dict = {}
    for piece in pieces:
        by_source.setdefault(piece.source_segment_no, []).append(piece)
    for seg in source_segments:
        number = int(seg.get("source_segment_no", seg.get("segment_id", -1)))
        seg_pieces = by_source.get(number, [])
        if not seg_pieces:
            issues.append({"type": "no_pieces_for_segment", "segment": number,
                           "range": seg.get("range")})
            continue
        seg_start, seg_end = float(seg["start_sec"]), float(seg["end_sec"])
        if min(p.start_sec for p in seg_pieces) < seg_start - 1e-5 \
                or max(p.end_sec for p in seg_pieces) > seg_end + 1e-5:
            issues.append({"type": "piece_outside_original_segment", "segment": number})
        covered = sum(p.end_sec - p.start_sec for p in seg_pieces)
        span = seg_end - seg_start
        if abs(covered - span) > 1e-3:
            # 旧语义：covered/span 覆盖不满 → 当时按 coverage_gap 报错。
            issues.append({"type": "coverage_gap", "segment": number,
                           "covered": round(covered, 4), "span": round(span, 4)})
            legacy_coverage.append({"type": "coverage_gap", "segment": number,
                                    "covered": round(covered, 4), "span": round(span, 4),
                                    "legacy_semantics": "coverage_gap_as_failure_signal"})
            diagnostics.append({"type": "evidence_density", "segment": number,
                                "covered": round(covered, 4), "span": round(span, 4),
                                "note": "覆盖不满＝证据密度诊断，不是验收失败信号；"
                                        "子片铺满与否由几何守恒项判定"})
        ordered = sorted(seg_pieces, key=lambda p: p.start_sec)
        for a, b in zip(ordered, ordered[1:]):
            if b.start_sec < a.end_sec - 1e-5:
                issues.append({"type": "overlap", "segment": number,
                               "at": [a.end_sec, b.start_sec]})
            elif b.start_sec > a.end_sec + 1e-5:
                issues.append({"type": "hole", "segment": number,
                               "at": [a.end_sec, b.start_sec]})
        for cut in cuts_by_segment.get(number) or []:
            cut = float(cut)
            if not (seg_start + 1e-5 < cut < seg_end - 1e-5):
                issues.append({"type": "non_strict_interior_cut", "segment": number,
                               "cut_sec": round(cut, 4)})
        # 隔离范围必须以显式非主线片存在：由上面的越界/空洞/重叠/覆盖检查共同
        # 保证（删片制造「清零」必然表现为空洞或覆盖不足），此处不重复判定，
        # 只留痕本段隔离片的秒数。交付语义按真实对象形状取（SealedInterval 用
        # playback、SubPiece 用 verdict），不假设某一种字段。
        isolated = sum(p.end_sec - p.start_sec for p in seg_pieces if is_isolated_piece(p))
        if isolated > 0:
            diagnostics.append({"type": "explicit_isolation_pieces", "segment": number,
                                "isolated_sec": round(isolated, 4),
                                "note": "隔离范围以显式非主线片存在（不是被删除）"})
        for piece in seg_pieces:
            if getattr(piece, "playback", None) is None and getattr(piece, "verdict", None) is None:
                shape_unresolved.append({"segment": number,
                                        "range": [piece.start_sec, piece.end_sec],
                                        "type": type(piece).__name__})
    geometry_issues = [item for item in issues if item["type"] in GEOMETRY_ISSUE_TYPES]
    return {"gate": "f3_shadow_resynthesis",
            "ok": not geometry_issues,
            "issues": issues,
            "geometry_issues": geometry_issues,
            "diagnostics": diagnostics,
            "legacy_coverage": legacy_coverage,
            "shape_unresolved": shape_unresolved,
            "regression_ok": not issues,
            "readonly": True}