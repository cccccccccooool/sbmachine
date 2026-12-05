"""P2 出口程序（核＋补）：只读诊断，判定与执行共用同一套冻结规则。

接在 DEM 投影及装配前，读已封口区间、P1 粗片、DEM 真实回合、已有锚点与 OCR
读数；不读画面、不重跑流水线。核用多锚确认的直播线查细档映射，补在可信直播
线下列出 DEM 回合未被细档覆盖的空位。

规则表（冻结）：
- 核：候选为 mainline + 有钟 + 有 DEM 局号；直播线只由候选之外、不同回合的
  多锚确认实况支撑，前后证据一致才成立；整段映射同向偏离大于 2 秒才撤出
  细档（等于 2 秒不撤），局部冲突只报告、不猜切点；单锚可被查、不可作基准。
- 补：半开区间下 ``DEM 回合窗口 ∩ P1 保留范围 − 保留细档覆盖``，按真实局号
  与阶段边界分割；有双侧定位证据才报秒区间，否则只报局号与可核事实。
- 粗记录只给映射＋DEM 原始数据、不生成任何解读文字（解读归 P3A）；永不自动升细。
"""
from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass, field
import json
from pathlib import Path
import statistics
import sys
from typing import Any

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from sbmachine.common import CS2_ROUND_DURATION_SEC
from sbmachine.perception.clock import classify_tick_phase, freeze_end_tick
from sbmachine.runtime.io import read_json

NORMAL_ROUND_TIMER_SEC = float(CS2_ROUND_DURATION_SEC)
# 冻结容差：只复用 P2 现有 2 秒时钟容差，不新开判决阈值。
DEFAULT_TOLERANCE_SEC = 2.0
# 多锚确认＝两个及以上不同实际帧上的一致锚点；这是"多锚"的定义，不是新阈值。
MIN_LIVE_ANCHORS = 2


@dataclass
class IntervalView:
    """产物字典的最小读面；runner 的内存区间与 JSON 区间共用同一判定。"""

    raw: dict
    diagnostics: dict = field(default_factory=dict)

    @property
    def segment_id(self) -> int:
        return int(self.raw.get("segment_id") or 0)

    @property
    def start_sec(self) -> float:
        return float(self.raw.get("start_sec") or 0.0)

    @property
    def end_sec(self) -> float:
        return float(self.raw.get("end_sec") or 0.0)

    @property
    def playback(self) -> str:
        return str(self.raw.get("playback") or "")

    @property
    def round_status(self) -> str:
        return str(self.raw.get("round_status") or "")

    @property
    def alignment(self) -> str:
        return str(self.raw.get("alignment") or "")

    @property
    def demo_round_no(self) -> int | None:
        value = self.raw.get("demo_round_no")
        return int(value) if value is not None else None

    @property
    def evidence(self) -> dict:
        return self.raw.get("evidence") or {}

    @property
    def mapping(self) -> dict | None:
        return self.raw.get("mapping")

    @property
    def reason(self) -> str:
        return str(self.raw.get("reason") or "")

    def to_list_json(self) -> dict:
        return deepcopy(self.raw)


def as_interval_view(item: Any) -> IntervalView:
    if isinstance(item, IntervalView):
        return item
    if isinstance(item, dict):
        return IntervalView(item, item.get("diagnostics") or {})
    # runner 内存区间：SealedInterval 有 to_list_json 与 diagnostics 属性。
    payload = item.to_list_json()
    diagnostics = getattr(item, "diagnostics", None) or payload.get("diagnostics") or {}
    return IntervalView(payload, diagnostics)


def _mapping_offset_sec(interval: IntervalView) -> tuple[float, float] | None:
    mapping = interval.mapping
    if not isinstance(mapping, dict):
        return None
    try:
        rate = float(mapping.get("tick_rate") or 0.0)
        tick = float(mapping.get("anchor_tick") or 0.0)
        anchor_sec = float(mapping.get("anchor_video_sec") or 0.0)
    except (TypeError, ValueError):
        return None
    if rate <= 0.0:
        return None
    return rate, tick / rate - anchor_sec


def _anchor_secs(interval: IntervalView) -> list[float]:
    proof = interval.evidence.get("clock_proof") or {}
    return sorted(float(value) for value in (proof.get("anchor_secs") or []))


def _round_meta(entry: dict) -> dict:
    meta = dict(entry)
    nested = entry.get("round_result")
    if isinstance(nested, dict):
        meta.update(nested)
    return meta


def _real_round_numbers(demo_rounds: list[dict]) -> list[int]:
    numbers = []
    for entry in demo_rounds or []:
        meta = _round_meta(entry)
        number = meta.get("round_no", entry.get("round_no"))
        try:
            number = int(number)
        except (TypeError, ValueError):
            continue
        if number <= 0:
            continue
        try:
            end_tick = int(meta.get("end_tick") or 0)
        except (TypeError, ValueError):
            end_tick = 0
        if end_tick > 0:  # 排除解析器记成的赛后伪局
            numbers.append(number)
    return sorted(numbers)


def _support_entries(intervals: list[IntervalView]) -> list[dict]:
    """直播线基准：候选之外、多锚确认、非继承钟的 confirmed 主线区间。"""
    supports = []
    for interval in intervals:
        if interval.playback != "mainline" or interval.round_status != "confirmed":
            continue
        if interval.demo_round_no is None or interval.alignment != "anchored":
            continue
        proof = interval.evidence.get("clock_proof") or {}
        if not proof or len(_anchor_secs(interval)) < MIN_LIVE_ANCHORS:
            continue
        if (interval.evidence.get("delivery_basis") or {}).get("clock_from") is not None:
            continue
        pair = _mapping_offset_sec(interval)
        if pair is None:
            continue
        supports.append({
            "segment_id": interval.segment_id,
            "start_sec": interval.start_sec,
            "end_sec": interval.end_sec,
            "demo_round_no": interval.demo_round_no,
            "offset_sec": pair[1],
            "rate": pair[0],
            "source_segment_no": interval.raw.get("source_segment_no"),
            "anchor_secs": _anchor_secs(interval),
        })
    return supports


def _candidate_groups(candidates: list[IntervalView]) -> dict[int, tuple[frozenset[int], tuple[float, float]]]:
    """同回合内端点精确相等的候选连成组，取传递闭包；重叠与间隙不连边。"""
    starts: dict[tuple[int, float], list[int]] = defaultdict(list)
    by_id = {interval.segment_id: interval for interval in candidates}
    for interval in candidates:
        starts[(interval.demo_round_no, interval.start_sec)].append(interval.segment_id)
    parent = {interval.segment_id: interval.segment_id for interval in candidates}

    def find(segment_id: int) -> int:
        while parent[segment_id] != segment_id:
            parent[segment_id] = parent[parent[segment_id]]
            segment_id = parent[segment_id]
        return segment_id

    for interval in candidates:
        following = starts.get((interval.demo_round_no, interval.end_sec), ())
        for segment_id in following:
            left, right = find(interval.segment_id), find(segment_id)
            if left != right:
                parent[right] = left
    grouped: dict[int, set[int]] = defaultdict(set)
    for segment_id in parent:
        grouped[find(segment_id)].add(segment_id)
    return {
        segment_id: (frozenset(group),
                     (min(by_id[item].start_sec for item in group),
                      max(by_id[item].end_sec for item in group)))
        for group in grouped.values() if len(group) > 1 for segment_id in group
    }


def _live_line(interval: IntervalView, supports: list[dict], tolerance_sec: float,
               *, excluded_ids: frozenset[int] = frozenset(),
               excluded_span: tuple[float, float] | None = None) -> dict | None:
    """候选左右最近同域支撑的一致性逐段裁决；缺侧、跨剪切或竞争解释弃权。"""
    supports = [entry for entry in supports
                if entry["segment_id"] not in excluded_ids
                and (excluded_span is None
                     or entry["end_sec"] <= excluded_span[0] + 1e-6
                     or entry["start_sec"] >= excluded_span[1] - 1e-6)]
    before = [entry for entry in supports
              if entry["end_sec"] <= interval.start_sec + 1e-6]
    after = [entry for entry in supports
             if entry["start_sec"] >= interval.end_sec - 1e-6]
    if not before or not after:
        return None
    # 支撑沿用修复二号的左右最近一组；身份依据与钟标识不参与分组或过滤。
    left_start = max(entry["start_sec"] for entry in before)
    right_start = min(entry["start_sec"] for entry in after)
    before = [entry for entry in before
              if entry["start_sec"] >= left_start - 1e-6]
    after = [entry for entry in after
             if entry["start_sec"] <= right_start + 1e-6]
    left = statistics.median(entry["offset_sec"] for entry in before)
    right = statistics.median(entry["offset_sec"] for entry in after)
    if abs(left - right) > tolerance_sec:
        return None  # 前后证据不一致：跨剪切/竞争解释，弃权
    support_rounds = {entry["demo_round_no"] for entry in before + after}
    if len(support_rounds) < 2:
        return None  # 直播线须由不同回合的多锚支撑
    anchors = before + after
    rate = statistics.median(entry["rate"] for entry in anchors)
    anchor_secs = sorted({sec for entry in anchors for sec in entry["anchor_secs"]})
    return {
        "offset_sec": statistics.median([left, right]),
        "rate": float(rate),
        "support_segment_ids": [entry["segment_id"] for entry in anchors],
        "support_rounds": sorted(support_rounds),
        "before_segment_ids": [entry["segment_id"] for entry in before],
        "after_segment_ids": [entry["segment_id"] for entry in after],
        "anchor_secs": anchor_secs,
        "anchor_count": len(anchor_secs),
    }


def _timer_reads(interval: IntervalView) -> dict[float, float]:
    """已封口区间携带的既有 OCR 读数；不新读一帧。"""
    reads: dict[float, float] = {}
    for read in interval.diagnostics.get("ocr_reads") or []:
        if not isinstance(read, dict):
            continue
        timer = read.get("timer_obs") or {}
        second = read.get("video_time")
        if timer.get("parse_status") != "parsed" or timer.get("timer_sec") is None or second is None:
            continue
        second = float(second)
        if not interval.start_sec - 1e-5 <= second < interval.end_sec:
            continue
        value = float(timer["timer_sec"])
        if 0.0 < value < NORMAL_ROUND_TIMER_SEC:
            reads[round(second, 5)] = value
    return reads


def _residuals(interval: IntervalView, meta: dict, offset_sec: float, rate: float) -> list[float]:
    """局内钟读数相对给定直播线的残差；暂停/冻局/下包后显示不进局内钟。"""
    out = []
    freeze = float(freeze_end_tick(meta))
    for second, value in _timer_reads(interval).items():
        tick = offset_sec * rate + second * rate
        if classify_tick_phase(meta, tick) != "in_round":
            continue
        predicted = NORMAL_ROUND_TIMER_SEC - (tick - freeze) / rate
        out.append(value - predicted)
    return out


def _candidate_record(interval: IntervalView, meta: dict, line: dict, deviation_sec: float,
                      *, tolerance_sec: float) -> dict:
    own = _mapping_offset_sec(interval)
    rate, own_offset = own if own else (0.0, 0.0)
    own_residuals = _residuals(interval, meta, own_offset, rate)
    live_residuals = _residuals(interval, meta, line["offset_sec"], line["rate"])
    cand_med = statistics.median(own_residuals) if own_residuals else None
    live_med = statistics.median(live_residuals) if live_residuals else None
    # 整段映射同向偏离由「映射本身」判定：偏离 > 2 秒即为 D2 撤段。
    # 读数只作相容/相悖/不可判数量旁账；局部读数冲突不猜切点、不另设阈值。
    whole_segment = True
    # 既有读数相对直播线的相容/相悖/不可判数量（只用 2 秒容差），不据此裁段。
    compatible = sum(1 for value in live_residuals if abs(value) <= tolerance_sec)
    conflicting = sum(1 for value in live_residuals if abs(value) > tolerance_sec)
    undecidable = len(_timer_reads(interval)) - len(live_residuals)
    record = {
        "segment_id": interval.segment_id,
        "start_sec": round(interval.start_sec, 3),
        "end_sec": round(interval.end_sec, 3),
        "demo_round_no": interval.demo_round_no,
        "original_playback": interval.playback,
        "original_reason": interval.reason,
        "original_round_status": interval.round_status,
        "reference_anchors": {
            "candidate_anchor_count": len(_anchor_secs(interval)),
            "live_anchor_count": line["anchor_count"],
            "live_support_segment_ids": line["support_segment_ids"],
            "before_segment_ids": line["before_segment_ids"],
            "after_segment_ids": line["after_segment_ids"],
        },
        "deviation_sec": round(deviation_sec, 3),
        "in_round_reads": len(live_residuals),
        "reading_side_notes": {"compatible": compatible, "conflicting": conflicting, "undecidable": undecidable},
        "candidate_residual_median_sec": round(cand_med, 3) if cand_med is not None else None,
        "live_residual_median_sec": round(live_med, 3) if live_med is not None else None,
    }
    return record, whole_segment


def _phase_bounds(meta: dict) -> list[tuple[str, float]]:
    """DEM 局内阶段边界（tick → 视频秒由直播线换算前保留 tick）。"""
    bounds = [("in_round", float(freeze_end_tick(meta)))]
    plant = meta.get("bomb_planted_tick")
    if plant is not None:
        try:
            bounds.append(("postplant", float(plant)))
        except (TypeError, ValueError):
            pass
    end = meta.get("end_tick")
    if end is not None:
        try:
            bounds.append(("post_round", float(end) + 1.0))
        except (TypeError, ValueError):
            pass
    return bounds


def _coarse_gaps(intervals: list[IntervalView], demo_rounds: list[dict], p1_ranges: list[tuple[float, float]],
                 line: dict | None, withdrawn_ids: set[int]) -> list[dict]:
    if line is None:
        return []
    rate = float(line["rate"])
    offset_tick = float(line["offset_sec"]) * rate
    to_sec = lambda tick: (float(tick) - offset_tick) / rate
    covered = [(interval.start_sec, interval.end_sec) for interval in intervals
               if interval.playback == "mainline" and interval.mapping is not None
               and interval.segment_id not in withdrawn_ids]
    anchor_secs = line["anchor_secs"]

    def positioned(start_sec: float, end_sec: float) -> bool:
        before = any(sec <= start_sec + 1e-6 for sec in anchor_secs)
        after = any(sec >= end_sec - 1e-6 for sec in anchor_secs)
        return before and after

    gaps = []
    for round_no in _real_round_numbers(demo_rounds):
        entry = next((item for item in demo_rounds
                      if int(_round_meta(item).get("round_no", item.get("round_no") or 0) or 0) == round_no), {})
        meta = _round_meta(entry)
        lo_tick = float(meta.get("start_tick") or freeze_end_tick(meta))
        hi_tick = float(meta.get("end_tick") or 0)
        if not hi_tick or hi_tick <= lo_tick:
            continue
        segments = []
        for phase, tick in _phase_bounds(meta):
            phase_lo = max(lo_tick, tick)
            phase_hi = hi_tick + 1.0
            next_tick = next((value for _, value in _phase_bounds(meta) if value > tick), None)
            if next_tick is not None:
                phase_hi = min(phase_hi, next_tick)
            if phase_hi <= phase_lo:
                continue
            window = (max(to_sec(phase_lo), -float("inf")), to_sec(phase_hi))
            for kept_lo, kept_hi in p1_ranges:
                start = max(window[0], kept_lo)
                end = min(window[1], kept_hi)
                if end - start <= 1e-6:
                    continue
                holes = [(start, end)]
                for cover_lo, cover_hi in covered:
                    holes = [(a, b) for lo, hi in holes for a, b in (
                        (lo, min(cover_lo, hi)), (max(cover_hi, lo), hi)) if b - a > 1e-6]
                for hole_lo, hole_hi in holes:
                    if segments and segments[-1]["phase"] == phase and abs(segments[-1]["end_sec"] - hole_lo) <= 1e-6:
                        segments[-1]["end_sec"] = round(hole_hi, 3)
                    else:
                        segments.append({"phase": phase, "start_sec": round(hole_lo, 3),
                                         "end_sec": round(hole_hi, 3)})
        for segment in segments:
            both = positioned(segment["start_sec"], segment["end_sec"])
            result_keys = ("start_tick", "freeze_end_tick", "end_tick", "winner", "reason",
                           "ct_score", "t_score", "bomb_site", "ct_alive_end", "t_alive_end")
            gap = {
                "demo_round_no": round_no,
                "phase": segment["phase"],
                "position_evidence": "both_sides" if both else "none",
                "round_result": {key: meta.get(key) for key in result_keys},
            }
            if both:
                gap["start_sec"] = segment["start_sec"]
                gap["end_sec"] = segment["end_sec"]
            gaps.append(gap)
    return gaps


def evaluate_exit(intervals: list[Any], demo_rounds: list[dict],
                  p1_ranges: list[tuple[float, float]] | None = None,
                  *, tolerance_sec: float = DEFAULT_TOLERANCE_SEC) -> dict:
    """只报与执行共用的判定入口：返回诊断字典，不修改任何输入。"""
    views = [as_interval_view(item) for item in intervals]
    candidates = [interval for interval in views
                  if interval.playback == "mainline" and interval.demo_round_no is not None
                  and interval.mapping is not None and _mapping_offset_sec(interval) is not None]
    grouped_candidates = _candidate_groups(candidates)
    supports = _support_entries(views)
    line = statistics.median([entry["offset_sec"] for entry in supports]) if supports else None
    global_line = None
    if line is not None:
        rate = statistics.median(entry["rate"] for entry in supports)
        global_line = {
            "offset_sec": float(line),
            "rate": float(rate),
            "support_segment_ids": [entry["segment_id"] for entry in supports],
            "support_rounds": sorted({entry["demo_round_no"] for entry in supports}),
            "anchor_secs": sorted({sec for entry in supports for sec in entry["anchor_secs"]}),
        }
        global_line["anchor_count"] = len(global_line["anchor_secs"])

    meta_by_round = {number: _round_meta(entry) for number, entry in zip(
        _real_round_numbers(demo_rounds),
        [next((item for item in demo_rounds if int(_round_meta(item).get(
            "round_no", item.get("round_no") or 0) or 0) == number), {})
         for number in _real_round_numbers(demo_rounds)])}

    withdrawals, singles, locals_, abstentions = [], [], [], []
    for interval in views:
        if (interval.playback != "mainline" or interval.demo_round_no is None
                or interval.mapping is None):
            continue
        pair = _mapping_offset_sec(interval)
        if pair is None:
            continue
        own_rate, own_offset = pair
        anchors = _anchor_secs(interval)
        if len(anchors) == 1 or interval.reason == "single_anchor_inferred":
            singles.append({
                "segment_id": interval.segment_id,
                "start_sec": round(interval.start_sec, 3),
                "end_sec": round(interval.end_sec, 3),
                "demo_round_no": interval.demo_round_no,
                "anchor_count": len(anchors),
                "role": "check_only_not_baseline",
            })
        excluded_ids, excluded_span = grouped_candidates.get(
            interval.segment_id, (frozenset(), None))
        local_line = _live_line(interval, supports, tolerance_sec,
                                excluded_ids=excluded_ids, excluded_span=excluded_span)
        if local_line is None:
            abstentions.append({
                "segment_id": interval.segment_id,
                "start_sec": round(interval.start_sec, 3),
                "end_sec": round(interval.end_sec, 3),
                "reason": "no_consistent_multi_anchor_on_both_sides",
            })
            continue
        deviation_sec = own_offset - local_line["offset_sec"]
        meta = meta_by_round.get(interval.demo_round_no, {})
        record, whole_segment = _candidate_record(
            interval, meta, local_line, deviation_sec, tolerance_sec=tolerance_sec)
        if abs(deviation_sec) <= tolerance_sec:
            continue
        if not whole_segment:
            locals_.append(record)
            continue
        if deviation_sec > tolerance_sec:
            action = "withdraw_mainline"
            reason = "whole_segment_clock_ahead_of_live_line"
        else:
            action = "withdraw_mainline"
            reason = "whole_segment_clock_behind_live_line"
        withdrawals.append({**record, "action": action, "reason": reason})

    withdrawn_ids = {item["segment_id"] for item in withdrawals}
    gaps = _coarse_gaps(views, demo_rounds, p1_ranges or [], global_line, withdrawn_ids)
    report = {
        "schema_version": "p2_exit_diagnostics_v1",
        "tolerance_sec": float(tolerance_sec),
        "live_line": global_line,
        "withdrawals": sorted(withdrawals, key=lambda item: (item["start_sec"], item["segment_id"])),
        "single_anchor_candidates": sorted(singles, key=lambda item: item["segment_id"]),
        "local_conflicts": sorted(locals_, key=lambda item: item["segment_id"]),
        "abstentions": sorted(abstentions, key=lambda item: item["segment_id"]),
        "coarse_gaps": gaps,
        "summary": {
            "withdrawal_count": len(withdrawals),
            "withdrawal_sec": round(sum(item["end_sec"] - item["start_sec"] for item in withdrawals), 3),
            "single_anchor_count": len(singles),
            "coarse_gap_count": len(gaps),
            "abstention_count": len(abstentions),
        },
    }
    return report


def write_exit_diagnostics(report: dict, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def _load_run(run_dir: Path) -> dict:
    root = run_dir / "sbmachine" if (run_dir / "sbmachine").is_dir() else run_dir
    payload = {"root": root, "p1": None}
    for key, name in (("p2_list", "p2_rounds_list.json"),
                      ("yolo", "rounds_with_yolo.json"),
                      ("semantic", "rounds_with_yolo_semantic.json")):
        path = root / name
        payload[key] = read_json(path) if path.is_file() else None
    # P1 边界取 P0 单文件交接；旧跑根的历史 segments.json 只作读回旁证。
    for name in ("p0_segments.json", "segments.json"):
        path = root / name
        if not path.is_file():
            continue
        value = read_json(path)
        payload["p1"] = value.get("segments") if isinstance(value, dict) else value
        if payload["p1"] is not None:
            break
    demo_path = run_dir / "demo" / "rounds.json"
    payload["demo_rounds"] = (read_json(demo_path) if demo_path.is_file() else None)
    return payload


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(
        description="P2 出口程序（核＋补）：只读诊断，只产报告、不改写 P2 产物")
    parser.add_argument("--run-dir", type=Path, required=True,
                        help="现有产物目录（含 sbmachine/，可选 demo/rounds.json）")
    parser.add_argument("--evidence", type=Path, help="同次运行的 debug/p2_rounds_list.debug.json")
    parser.add_argument("--out", type=Path, help="诊断 JSON 路径（默认 <run-dir>/debug/p2_exit_diagnostics.json）")
    args = parser.parse_args(argv)

    payload = _load_run(args.run_dir)
    if payload.get("p2_list") is None:
        parser.error("缺少 sbmachine/p2_rounds_list.json")
    p1_ranges = []
    for record in payload.get("p1") or []:
        p1_ranges.append((float(record.get("start_sec") or 0.0), float(record.get("end_sec") or 0.0)))
    if payload["demo_rounds"] is None:
        parser.error("缺少同次解析的 demo/rounds.json")
    evidence = args.evidence or next(iter(sorted(args.run_dir.glob(
        "debug/*/diagnostics/p2/p2_rounds_list.debug.json"), reverse=True)), None)
    audit_intervals = read_json(evidence) if evidence else payload["p2_list"]
    if not evidence and not any(row.get("diagnostics") or row.get("evidence") for row in audit_intervals):
        parser.error("缺少同次运行的完整证据，请指定 --evidence")
    if evidence and [{key: row.get(key) for key in main} for row, main in
                     zip(audit_intervals, payload["p2_list"])] != payload["p2_list"]:
        parser.error("证据与主清单不匹配")
    if len(audit_intervals) != len(payload["p2_list"]):
        parser.error("证据与主清单段数不匹配")
    report = evaluate_exit(audit_intervals, payload["demo_rounds"], p1_ranges)
    report["mode"] = "report"
    out = args.out or (args.run_dir / "debug" / "p2_exit_diagnostics.json")
    write_exit_diagnostics(report, out)
    print(json.dumps({"diagnostics": str(out), "summary": report["summary"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
