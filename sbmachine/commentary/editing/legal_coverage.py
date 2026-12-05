"""P3 C 内容选项包的稿层正式覆盖账（legal 口径）。

正式口径（formal）：复用 P4A 正式 options_v1 的选择与完整句串行安放实现，
以冻结估时（semantic.speech_rate，8.28 尺）替代真实音频时长；只计「已选且
完整合法串行安放」的整句，不裁半句、不把半句算成覆盖。

诊断口径（diagnostic）：release-union（各变体发布区间并集）。它只回答「稿里
的句子按发布时刻铺开能盖多少秒」，不校验完整句安放与串行，故只作诊断字段，
不再充当正式账。

产出位置：P3C（sbmachine/commentary/editing/llmc.py::_run_phase3c_direct）
在写出 C 包时调用 build_coverage_account，把结果挂到 C 包的 coverage_account；
也可单独跑 `python -B -m sbmachine.commentary.editing.legal_coverage --content C.json --config config.yaml --output account.json`。

本模块只读产物、不合成音频、不写缓存；dry_run 的 _RoundAudio 不触达磁盘。
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable

COVERAGE_ACCOUNT_CONTRACT = "commentary_coverage_account_v1"
FORMAL_METHOD = "legal_complete_sentence_serial_placement"
DIAGNOSTIC_METHOD = "release_union"
HARD_TARGET = Fraction(7, 10)
WORKING_TARGET = Fraction(3, 4)

# dry_run 的 _RoundAudio 不读不写音频路径；这两个路径仅为满足构造签名，
# 不会被创建、不会落盘。
_NO_ASSET_ROOT = Path("/nonexistent/legal-coverage/no-assets")
_NO_CACHE_ROOT = Path("/nonexistent/legal-coverage/no-cache")


def _frac(value: Any) -> Fraction:
    return Fraction(str(value))


def _number(value: Fraction) -> dict[str, Any]:
    return {"value": float(value), "exact": str(value)}


def _union(intervals: list[tuple[Fraction, Fraction]]) -> list[tuple[Fraction, Fraction]]:
    result: list[tuple[Fraction, Fraction]] = []
    for left, right in sorted(intervals):
        if right <= left:
            continue
        if result and left <= result[-1][1]:
            result[-1] = (result[-1][0], max(result[-1][1], right))
        else:
            result.append((left, right))
    return result


def _metrics(start: Fraction, end: Fraction, intervals: list[tuple[Fraction, Fraction]]) -> dict[str, Any]:
    covered = sum((min(end, b) - max(start, a) for a, b in _union(intervals)
                   if min(end, b) > max(start, a)), Fraction())
    span = end - start
    return {
        "span_sec": _number(span),
        "covered_sec": _number(covered),
        "blank_sec": _number(span - covered),
        "coverage_ratio": _number(covered / span if span else Fraction()),
        "blank_ratio": _number((span - covered) / span if span else Fraction()),
        "hard_target_met": covered > span * HARD_TARGET,
        "working_target_met": covered >= span * WORKING_TARGET,
    }


def _bounds(record: dict) -> tuple[Fraction, Fraction]:
    bounds = record.get("playback_range") or record.get("video_range") or {}
    start = _frac(bounds.get("start_sec", 0))
    end = _frac(bounds.get("end_sec", 0))
    return start, end


def _speech_ruler(config: dict) -> dict[str, Any]:
    from sbmachine.commentary.editing.speech_measure import resolve_speech_profile

    semantic = config.get("semantic") if isinstance(config.get("semantic"), dict) else {}
    rate = semantic.get("speech_rate") if isinstance(semantic.get("speech_rate"), dict) else {}
    if "base_char_per_sec" not in rate:
        raise ValueError("semantic.speech_rate.base_char_per_sec is required for the legal coverage account")
    profile = resolve_speech_profile(config)
    return {
        "rate_source": "semantic.speech_rate.base_char_per_sec",
        "rate": float(rate["base_char_per_sec"]),
        "weights_source": "semantic.speech_rate.feature_unit_weights",
        "feature_unit_weights": dict(rate.get("feature_unit_weights") or {}),
        "profile_present": profile is not None,
        "planning_speed_factor": 1.0,
        "estimator": "planned_duration_sec",
        "duration_basis": "weighted draft estimate at the frozen speech ruler; no TTS or WAV measurements",
    }


def _record_round(record: dict, *, rate: float, weights: dict[str, float],
                  profile: dict | None, max_speed_factor: float) -> dict[str, Any]:
    """单回合 legal 安放：返回回合账（不含全局汇总）。"""
    from sbmachine.commentary.editing.speech_measure import planned_duration_sec
    from sbmachine.media.synthesize import (
        _RoundAudio, _finish_presentation, _presentation_order, _presentation_responsibilities,
        _presentation_view, _record_approved_speeds, _solve_options_with_audio,
    )

    view = _presentation_view(record)
    estimates: dict[str, float] = {}
    for uid, unit in view["variants_by_id"].items():
        estimate, _ = planned_duration_sec(
            unit["text"], unit.get("emotion") or "平述", profile, rate, 1.0,
            feature_unit_weights=weights,
        )
        estimates[uid] = float(estimate)
    totals = {"cache_hits": 0, "synthesized": 0, "synthesis_attempts": 0, "atempo_applied": 0}
    audio = _RoundAudio(
        view, tts_runtime={}, asset_root=_NO_ASSET_ROOT, cache_root=_NO_CACHE_ROOT,
        synthesis_fn=None, retries=0, budget=0, totals=totals, dry_run=True,
    )
    # 以冻结尺重读的正文估时替换既有估时；未创建音频或缓存目录。
    audio.known.update(estimates)
    original = _solve_options_with_audio(record, view, audio, max_speed_factor)
    speeds = [factor for factor in _record_approved_speeds({
        **record, "tts_policy": {"max_speed_factor": max_speed_factor}}) if factor <= max_speed_factor]
    plan, degradation, status = _finish_presentation(view, audio, speeds, original, final_script=False)
    selected = set(plan["selected_ids"])
    lines: list[dict[str, Any]] = []
    intervals: list[tuple[Fraction, Fraction]] = []
    gaps: list[dict[str, Any]] = []
    left = _frac(view["round_start"])
    for uid in _presentation_order(view, selected):
        unit = view["variants_by_id"][uid]
        begin, end = map(_frac, plan["placement"][uid])
        duration = _frac(plan["assets"][uid]["duration"])
        deadline = view["reference_by_id"][uid]
        # 整句超出任一合法边界或未占满完整估时，整个单元不计入覆盖。
        issues: list[str] = []
        if begin < _frac(view["release_by_id"][uid]):
            issues.append("before_release")
        if begin < _frac(view["round_start"]) or end > _frac(view["round_end"]):
            issues.append("outside_playback")
        if deadline is not None and end > _frac(deadline):
            issues.append("past_fact_deadline")
        if end - begin < duration:
            issues.append("incomplete_sentence")
        if begin < left:
            issues.append("serial_overlap")
        valid = not issues
        if valid:
            if begin > left:
                gaps.append({"start_sec": _number(left), "end_sec": _number(begin),
                             "seconds": _number(begin - left)})
            intervals.append((begin, end))
            left = end
        lines.append({
            "variant_id": uid,
            "sequence": view["sequence_by_id"][uid],
            "source_candidate_ids": view["source_ids_by_id"][uid],
            "support_fact_ids": view["fact_ids_by_id"][uid],
            "nominal_duration_sec": _number(_frac(estimates[uid])),
            "planned_duration_sec": _number(duration),
            "start_sec": _number(begin),
            "end_sec": _number(end),
            "release_sec": _number(_frac(view["release_by_id"][uid])),
            "speed_factor": plan["factors"][uid],
            "complete_legal_sentence": valid,
            "issues": issues,
        })
    if left < _frac(view["round_end"]):
        gaps.append({"start_sec": _number(left), "end_sec": _number(_frac(view["round_end"])),
                     "seconds": _number(_frac(view["round_end"]) - left)})
    selection = {row["variant_id"]: row for row in original.get("selection_ledger") or []}
    excluded: list[dict[str, Any]] = []
    for uid in _presentation_order(view, set(view["variants_by_id"]) - selected):
        unit = view["variants_by_id"][uid]
        excluded.append({
            "variant_id": uid,
            "sequence": view["sequence_by_id"][uid],
            "support_fact_ids": view["fact_ids_by_id"][uid],
            "nominal_duration_sec": _number(_frac(estimates[uid])),
            "release_sec": _number(_frac(view["release_by_id"][uid])),
            "selection_ledger": selection.get(uid),
            "degradation": next((row for row in (degradation or {}).get("dropped", [])
                                 if row.get("unit_id") == uid), None),
        })
    start, end = _frac(view["round_start"]), _frac(view["round_end"])
    return {
        "round_id": record["round_id"],
        "round_no": record.get("round_no"),
        "start_sec": _number(start),
        "end_sec": _number(end),
        **_metrics(start, end, intervals),
        "nominal_speech_sec": _number(sum(map(_frac, estimates.values()), Fraction())),
        "selected_nominal_speech_sec": _number(sum((_frac(estimates[uid]) for uid in selected), Fraction())),
        "source_units": len(view["variants_by_id"]),
        "selected_units": len(selected),
        "excluded_units": len(excluded),
        "round_state": status,
        "solver_outcome": original["outcome"],
        "solver_certificate": original.get("certificate"),
        "selected_ids": plan["selected_ids"],
        "lines": lines,
        "excluded": excluded,
        "responsibilities": _presentation_responsibilities(view, selected),
        "blank_windows": gaps,
        "thirds": [{"name": name, **_metrics(start + (end - start) * i / 3,
                                             start + (end - start) * (i + 1) / 3, intervals)}
                   for i, name in enumerate(("前段", "中段", "后段"))],
    }


def legal_account(product: dict, config: dict, *, progress: Callable[[dict], None] | None = None) -> dict:
    """按 legal 口径对 C 包逐回合记账；单回合异常不连坐其他回合。"""
    from sbmachine.commentary.editing.speech_measure import resolve_speech_profile
    from sbmachine.runtime.voice_task import get_voice_task

    ruler = _speech_ruler(config)
    profile = resolve_speech_profile(config)
    cap = float(get_voice_task(config).get("max_speed_factor") or 1.5)
    rounds: list[dict[str, Any]] = []
    all_intervals: list[tuple[Fraction, Fraction]] = []
    offset = Fraction()
    nominal_total = selected_nominal = Fraction()
    unavailable: list[dict[str, Any]] = []
    for record in product.get("rounds") or []:
        start, end = _bounds(record)
        span = end - start
        try:
            body = _record_round(record, rate=ruler["rate"],
                                 weights=ruler["feature_unit_weights"],
                                 profile=profile, max_speed_factor=cap)
        except Exception as exc:  # 单回合结构缺陷：记不可用，跨度仍进分母，不虚增覆盖
            body = None
            unavailable.append({"round_id": record.get("round_id"),
                                "error_type": type(exc).__name__, "error": str(exc)[:300]})
        if body is None:
            body = {
                "round_id": record.get("round_id"), "round_no": record.get("round_no"),
                "start_sec": _number(start), "end_sec": _number(end),
                **_metrics(start, end, []),
                "nominal_speech_sec": _number(Fraction()),
                "selected_nominal_speech_sec": _number(Fraction()),
                "source_units": len(record.get("variants") or []), "selected_units": 0,
                "excluded_units": 0, "round_state": "unavailable",
                "solver_outcome": "unavailable", "solver_certificate": None,
                "selected_ids": [], "lines": [], "excluded": [],
                "responsibilities": {}, "blank_windows": [
                    {"start_sec": _number(start), "end_sec": _number(end), "seconds": _number(span)}],
                "thirds": [], "unavailable_reason": unavailable[-1],
            }
        rounds.append(body)
        for row in body["lines"]:
            if row["complete_legal_sentence"]:
                all_intervals.append((offset + _frac(row["start_sec"]["exact"]) - start,
                                      offset + _frac(row["end_sec"]["exact"]) - start))
        nominal_total += _frac(body["nominal_speech_sec"]["exact"])
        selected_nominal += _frac(body["selected_nominal_speech_sec"]["exact"])
        offset += span
        if progress:
            progress(body)
    total = {
        **_metrics(Fraction(), offset, all_intervals),
        "nominal_speech_sec": _number(nominal_total),
        "selected_nominal_speech_sec": _number(selected_nominal),
        "initial_budget_sec": _number(offset * WORKING_TARGET),
        "maximum_budget_sec": _number(offset * Fraction(4, 5)),
        "budget_met": nominal_total <= offset * Fraction(4, 5),
        "source_units": sum(row["source_units"] for row in rounds),
        "selected_units": sum(row["selected_units"] for row in rounds),
        "excluded_units": sum(row["excluded_units"] for row in rounds),
        "unavailable_rounds": len(unavailable),
    }
    covered = _frac(total["covered_sec"]["exact"])
    total["hard_gap_to_boundary_sec"] = _number(max(Fraction(), offset * HARD_TARGET - covered))
    total["minimum_additional_ms_to_pass"] = (
        max(0, int((offset * HARD_TARGET - covered) * 1000) + 1) if not total["hard_target_met"] else 0)
    return {
        "contract": COVERAGE_ACCOUNT_CONTRACT,
        "method": FORMAL_METHOD,
        "ruler": ruler,
        "input_content_identity": product.get("content_identity"),
        "generated_at": datetime.now().astimezone().isoformat(),
        "audio_synthesis_run": False,
        "unavailable": unavailable,
        "total": total,
        "rounds": rounds,
        "thirds": [{"name": name, **_metrics(offset * i / 3, offset * (i + 1) / 3, all_intervals)}
                   for i, name in enumerate(("前段", "中段", "后段"))],
    }


def release_union_account(product: dict, config: dict) -> dict:
    """诊断口径：各变体 [release, release+估时] 的并集，逐回合单独计分母。"""
    from sbmachine.commentary.style.density import estimate_sec

    semantic = config.get("semantic") if isinstance(config.get("semantic"), dict) else {}
    rate = semantic.get("speech_rate") if isinstance(semantic.get("speech_rate"), dict) else {}
    speech_policy = {
        "units_per_sec": float(rate.get("base_char_per_sec") or 0),
        "feature_unit_weights": dict(rate.get("feature_unit_weights") or {}),
        "profile": None,
    }
    if not speech_policy["units_per_sec"]:
        raise ValueError("semantic.speech_rate.base_char_per_sec is required for the release-union account")
    rounds: list[dict[str, Any]] = []
    intervals_all: list[tuple[Fraction, Fraction]] = []
    offset = Fraction()
    line_count = 0
    for record in product.get("rounds") or []:
        start, end = _bounds(record)
        intervals: list[tuple[Fraction, Fraction]] = []
        for variant in record.get("variants") or []:
            text = str(variant.get("text") or "")
            if not text.strip():
                continue
            duration = _frac(estimate_sec(text, variant.get("emotion") or "平述",
                                          speech_policy=speech_policy))
            release = _frac(variant.get("release_sec", start))
            intervals.append((max(start, release), min(end, release + duration)))
            line_count += 1
        body = {"round_id": record.get("round_id"), "round_no": record.get("round_no"),
                **_metrics(start, end, intervals), "line_count": len(intervals)}
        rounds.append(body)
        intervals_all.extend((offset + max(start, a) - start, offset + min(end, b) - start)
                             for a, b in intervals if min(end, b) > max(start, a))
        offset += end - start
    return {
        "method": DIAGNOSTIC_METHOD,
        "note": "发布区间并集，不校验完整句安放与串行；只作诊断，不作正式账。",
        "total": {**_metrics(Fraction(), offset, intervals_all), "line_count": line_count},
        "rounds": rounds,
    }


def build_coverage_account(product: dict, config: dict,
                           *, progress: Callable[[dict], None] | None = None) -> dict:
    """正式 legal 账 + release-union 诊断字段。"""
    formal = legal_account(product, config, progress=progress)
    diagnostic = release_union_account(product, config)
    return {
        "contract": COVERAGE_ACCOUNT_CONTRACT,
        "formal": FORMAL_METHOD,
        "formal_account": formal,
        "diagnostic": {"release_union": diagnostic},
    }


def compact_account(account: dict) -> dict:
    """去掉正文重复项与逐句文本，保留可核对的安放/入选/空档信息。"""
    formal = json.loads(json.dumps(account["formal_account"], ensure_ascii=False))
    for record in formal["rounds"]:
        record["lines"] = [
            {key: row[key] for key in ("variant_id", "sequence", "source_candidate_ids",
                                       "support_fact_ids", "nominal_duration_sec",
                                       "planned_duration_sec", "start_sec", "end_sec",
                                       "release_sec", "speed_factor",
                                       "complete_legal_sentence", "issues")}
            for row in record.get("lines") or []
        ]
        record["excluded"] = [
            {key: row[key] for key in ("variant_id", "sequence", "support_fact_ids",
                                       "nominal_duration_sec", "release_sec")}
            for row in record.get("excluded") or []
        ]
    diagnostic = account["diagnostic"]["release_union"]
    return {
        "contract": account["contract"],
        "formal": account["formal"],
        "ruler": formal["ruler"],
        "input_content_identity": formal["input_content_identity"],
        "generated_at": formal["generated_at"],
        "audio_synthesis_run": False,
        "formal_account": formal,
        "diagnostic": {"release_union": diagnostic},
    }


def main(argv: list[str] | None = None) -> int:
    from sbmachine.common import load_config

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--content", type=Path, required=True, help="commentary_content_options_v1 JSON")
    parser.add_argument("--config", type=Path, required=True, help="pipeline config yaml")
    parser.add_argument("--output", type=Path, required=True, help="覆盖账输出 JSON")
    parser.add_argument("--compact", action="store_true", help="只写精简版（与 C 包内嵌口径一致）")
    args = parser.parse_args(argv)
    product = json.loads(args.content.read_text(encoding="utf-8"))
    account = build_coverage_account(product, load_config(args.config),
                                     progress=lambda row: print(row["round_id"], "covered",
                                                                row["covered_sec"]["exact"],
                                                                "blank", row["blank_sec"]["exact"], flush=True))
    payload = compact_account(account) if args.compact else account
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload["formal_account"]["total"], ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
