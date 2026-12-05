"""观测流共享基元：HUD 调用总账、读源引用工厂与源帧重取。

这四项由观察器与 timer/Round、POV/名册、比分通道共用；函数体不改，只改归属。
"""
from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from pathlib import Path

import cv2


class SharedObservationPrimitives:
    def reacquire_frame(self, video_sec: float):
        """仅重取选定源帧并重新检测（finalize 与缺内存补读用）。"""
        if self.video_path is None:
            return None, None
        cap = cv2.VideoCapture(str(self.video_path))
        try:
            cap.set(cv2.CAP_PROP_POS_MSEC, float(video_sec) * 1000.0)
            ok, frame = cap.read()
            if not ok or frame is None:
                raise RuntimeError(f"P2 无法解码补读帧：{video_sec:.3f}s")
            position = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0) / 1000.0
            self._last_reacquired_sec = position if position > 0 else float(video_sec)
            bg = None
            if self.yolo_enabled and self.detector is not None:
                decision = self.detector.decide(frame)
                bg = dict(decision.background) if decision.background else None
            return frame, bg
        finally:
            cap.release()

    def _make_read_ref(
        self, ts: float, channel: str, attempt: dict, region: dict | None, *,
        reader: str, record_channel: str, record_index: int, attempt_index: int,
        parsed: dict, semantic: str, selected: bool,
    ) -> dict:
        """只描述既有引擎尝试；索引供核验，稳定身份不依赖诊断列表位置。"""
        raw_ref = {
            "video_path": str(Path(self.video_path).expanduser().absolute()) if self.video_path is not None else None,
            "ocr_reads_index": record_index, "ocr_reads_channel": record_channel,
            "attempt_index": attempt_index, "region": deepcopy(region),
            "input_box": deepcopy(attempt.get("input_box")),
            "crop_box": deepcopy(attempt.get("crop_box")),
            "expanded_box": deepcopy(attempt.get("expanded_box")),
            "lines": deepcopy(attempt.get("lines") or []),
            "line_coordinates": deepcopy(attempt.get("coordinates")),
            "variant": attempt.get("variant", attempt.get("method")),
            "method": attempt.get("method"), "engine": attempt.get("engine"),
            "raw_text": str(attempt.get("raw_text", "")),
            "confidence": attempt.get("confidence"),
            "recognition_path": {
                "reader": reader,
                "ocr": "read_small_text/_select_score_line" if channel.startswith("score_") else "read_ocr_text/parse_hud_observation",
                "method": attempt.get("method", attempt.get("variant")),
                "engine": attempt.get("engine"),
            },
            "selected_for_value": bool(selected),
        }
        # 同一真实原文/几何/方法跨重放和诊断位置保持同 ID；不宣称路径已消歧。
        fingerprint = {key: value for key, value in raw_ref.items()
                       if key not in {"ocr_reads_index", "ocr_reads_channel", "attempt_index", "selected_for_value"}}
        fingerprint.update(frame_sec=float(ts), channel=channel)
        read_id = "read:" + hashlib.sha256(json.dumps(
            fingerprint, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str,
        ).encode("utf-8")).hexdigest()
        value_key = "value" if channel.startswith("score_") else "timer_sec" if channel == "timer" else "round_no"
        parsed_value = parsed.get(value_key)
        if channel == "round_text" and semantic == "local_ot":
            parsed_value = (parsed.get("round_ot") or {}).get("index")
        return {
            "read_id": read_id, "frame_sec": float(ts), "channel": channel,
            "raw_ref": raw_ref, "is_reused": False, "reused_from": None,
            "parsed_value": parsed_value,
            "parse_status": str(parsed.get("parse_status", "unavailable")), "semantic": semantic,
        }

    def _note_hud_spend(self, ts: float, calls: int) -> None:
        """把真实 HUD 引擎调用记到该实际帧的总账上；0 次也留痕（调用过但没出字）。"""
        key = round(float(ts), 5)
        self._hud_spent_by_sec[key] = self._hud_spent_by_sec.get(key, 0) + max(0, int(calls))

    def hud_calls_spent(self, ts: float) -> int:
        return int(self._hud_spent_by_sec.get(round(float(ts), 5), 0))
