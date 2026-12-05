"""P2 质量统计：YOLO 缺口汇总、OCR 调用预算与 timer 读数状态计数。"""
from __future__ import annotations

from dataclasses import dataclass


def coalesce_yolo_gaps(times: list[float], *, max_gap_sec: float) -> list[dict]:
    """把连续无 YOLO 检测的采样帧合并成显式的时间区间。"""
    ordered = sorted({round(float(value), 3) for value in times})
    if not ordered:
        return []
    groups: list[list[float]] = [[ordered[0]]]
    for value in ordered[1:]:
        if value - groups[-1][-1] <= max(0.0, float(max_gap_sec)):
            groups[-1].append(value)
        else:
            groups.append([value])
    return [
        {
            "type": "yolo_no_detection",
            "start_sec": group[0],
            "end_sec": group[-1],
            "sample_count": len(group),
            "message": "YOLO 未检测到 UI；该时段继续输出 DEM 时间轴事实",
        }
        for group in groups
    ]


@dataclass
class OcrBudget:
    """按 ROI 统计 OCR 调用，增强变体单独计数。

    整批硬额度不再作为后续片段禁止识别的开关；默认 ``enforce=False`` 只保留
    实际调用计数，限制体现在调用方的疑点补读长度与无效重试放缓上。
    """

    baseline_roi_calls: int
    normal_ratio: float = 1.0
    degraded_extra_ratio: float = 0.2
    timer_roi_calls: int = 0
    score_left_roi_calls: int = 0
    score_right_roi_calls: int = 0
    variant_inference_calls: int = 0
    budget_exhausted: bool = False
    enforce: bool = False

    @property
    def actual_roi_calls(self) -> int:
        return self.timer_roi_calls + self.score_left_roi_calls + self.score_right_roi_calls

    @property
    def normal_limit(self) -> int:
        ratio = min(1.0, max(0.0, float(self.normal_ratio)))
        return max(0, int(self.baseline_roi_calls * ratio))

    @property
    def hard_limit(self) -> int:
        extra_ratio = min(0.2, max(0.0, float(self.degraded_extra_ratio)))
        return max(self.normal_limit, int(self.baseline_roi_calls * (1.0 + extra_ratio)))

    def can_consume(self, roi_calls: int, *, degraded: bool = False) -> bool:
        if not self.enforce:
            return True
        limit = self.hard_limit if degraded else self.normal_limit
        allowed = self.actual_roi_calls + int(roi_calls) <= limit
        if not allowed:
            self.budget_exhausted = True
        return allowed

    def consume(
        self,
        kind: str,
        roi_calls: int,
        *,
        variant_calls: int = 0,
        score_sides: tuple[str, ...] | None = None,
    ) -> None:
        if kind == "timer":
            self.timer_roi_calls += int(roi_calls)
        elif kind == "score":
            if score_sides is None:
                self.score_left_roi_calls += int(roi_calls > 0)
                self.score_right_roi_calls += int(roi_calls > 1)
            else:
                self.score_left_roi_calls += int("left" in score_sides)
                self.score_right_roi_calls += int("right" in score_sides)
        else:
            raise ValueError(f"unknown OCR budget kind: {kind}")
        self.variant_inference_calls += int(variant_calls)

    def summary(self) -> dict:
        change = (
            ((self.actual_roi_calls - self.baseline_roi_calls) / self.baseline_roi_calls) * 100.0
            if self.baseline_roi_calls else 0.0
        )
        return {
            "baseline_roi_calls": self.baseline_roi_calls,
            "actual_roi_calls": self.actual_roi_calls,
            "timer_roi_calls": self.timer_roi_calls,
            "score_left_roi_calls": self.score_left_roi_calls,
            "score_right_roi_calls": self.score_right_roi_calls,
            "variant_inference_calls": self.variant_inference_calls,
            "change_percent": round(change, 1),
            "normal_limit": self.normal_limit,
            "hard_limit": self.hard_limit,
            "budget_exhausted": self.budget_exhausted,
        }


def timer_status_counts(observations: list[dict]) -> dict:
    counts = {key: 0 for key in (
        "not_scheduled", "no_region", "ocr_empty", "parse_rejected",
        "state_rejected", "accepted", "budget_exhausted",
        "conflict", "parsed",
    )}
    for item in observations:
        alignment_status = str(item.get("alignment_status", ""))
        parse_status = str(item.get("parse_status", ""))
        status = alignment_status if alignment_status in {"state_rejected", "accepted", "budget_exhausted"} else parse_status
        if status in counts:
            counts[status] += 1
    return counts
