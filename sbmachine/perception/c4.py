"""C4 视觉观测辅助。"""
from __future__ import annotations

from collections import deque


class C4VisualTracker:
    """Reduce existing YOLO C4 boxes to a stable onset without creating C4 facts."""

    def __init__(self, window: int = 3, min_present: int = 2) -> None:
        self.window = max(1, int(window))
        self.min_present = max(1, min(int(min_present), self.window))
        self._recent: deque[bool] = deque(maxlen=self.window)
        self._stable_present = False

    def update(self, video_time: float, regions: list[dict] | None) -> dict:
        supported = regions is not None
        items = list(regions or [])
        present = bool(items)
        self._recent.append(present)
        stable = len(self._recent) == self.window and sum(self._recent) >= self.min_present
        transition = "candidate_onset" if stable and not self._stable_present else "none"
        if stable:
            self._stable_present = True
        elif len(self._recent) == self.window and not any(self._recent):
            self._stable_present = False
        return {
            "kind": "c4_visual",
            "video_time": round(float(video_time), 3),
            "state": "present" if present else "absent",
            "confidence": max((float(item.get("confidence", 0.0)) for item in items), default=0.0),
            "source": (
                "existing_yolo_c4_region" if items
                else "existing_yolo_c4_region_absent" if supported
                else "unsupported"
            ),
            "source_supported": supported,
            "transition": transition,
        }
