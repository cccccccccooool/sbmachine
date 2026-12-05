"""timer 与 Round 文字通道：观察器通道组之一。

通道方法依赖 OCR 读取/解析职责模块；observation_sampling 的顶层助手在方法
入口处导入，以避开观察器装配的循环依赖。
"""
from __future__ import annotations

import time
from copy import deepcopy

from sbmachine.perception.hud_ocr import (
    parse_hud_observation,
    unsampled_timer_observation,
)
from sbmachine.perception.ocr_core import (
    _resolve_ocr_box,
    _score_regions,
    read_ocr_text,
)


class TimerChannelMixin:
    def request_timer_dense(self, video_sec: float) -> None:
        self.timer_cadence.on_reposition(video_sec)

    def request_round_text_read(self, video_sec: float) -> None:
        """局号冲突时立即重读 HUD 的 Round N 文字。"""
        self._round_text_forced = True
        self._round_text_next_due = min(self._round_text_next_due, float(video_sec))

    def mark_round_confirmed(self) -> None:
        """主 HUD 已给出明确 Round：正常身份不重复排程 Round 补框。"""
        self._round_text_entry_remaining = 0
        self._round_text_forced = False

    def _bind_hud_read_refs(self, ts: float, raw: dict, hud: dict, region: dict, *,
                            reader: str, record_channel: str) -> None:
        """联合 OCR 的 timer/Round 分通道挂接，每条解析只指向自己的实际尝试。"""
        timer, round_text = hud["timer_obs"], hud["round_text_obs"]
        timer["read_refs"], round_text["read_refs"] = [], []
        for index, attempt in enumerate(raw.get("attempts") or []):
            # 独立重放纯解析，不调引擎、不重选读数，避免把最终值写在无关变体上。
            payload = {
                "raw_text": attempt.get("raw_text", ""), "confidence": attempt.get("confidence", 0.0),
                "variant": attempt.get("variant", "none"), "lines": attempt.get("lines") or [],
                "region": region, "crop_box": attempt.get("crop_box"),
                "line_coordinates": attempt.get("coordinates"),
            }
            parsed = parse_hud_observation(
                payload, video_time=ts, roi_source=timer.get("roi_source", ""),
                min_confidence=float(timer.get("min_confidence", 0.35)),
            )
            for channel, target, reading in (("timer", timer, parsed["timer_obs"]),
                                               ("round_text", round_text, parsed["round_text_obs"])):
                if channel == "round_text":
                    # 联合原文只有 timer 或空白时，不造 Round 依据；First to 只留非局号来源。
                    if not (reading.get("round_no") is not None or reading.get("round_ot")
                            or reading.get("candidate_round_nos") or reading.get("first_to") is not None):
                        continue
                    semantic = ("unresolved" if reading.get("parse_status") == "conflict"
                                or reading.get("round_semantic") == "unresolved"
                                else "local_ot" if reading.get("round_semantic") == "ot_local"
                                else "global" if reading.get("round_no") is not None
                                else "unresolved" if reading.get("candidate_round_nos") else "not_round")
                    selected = (reading.get("round_no") is not None
                                and reading.get("round_no") == target.get("round_no")
                                and semantic == "global") or bool(
                                    reading.get("round_ot") and reading.get("round_ot") == target.get("round_ot")
                                    and reading.get("parse_status") == target.get("parse_status"))
                else:
                    semantic = "not_round"
                    selected = reading.get("timer_sec") is not None and reading.get("timer_sec") == target.get("timer_sec")
                target["read_refs"].append(self._make_read_ref(
                    ts, channel, attempt, region, reader=reader, record_channel=record_channel,
                    record_index=len(self.stats.ocr_reads), attempt_index=index,
                    parsed=reading, semantic=semantic, selected=selected,
                ))
        for reading in round_text.get("readings") or []:
            reading["read_refs"] = [deepcopy(ref) for ref in round_text["read_refs"]
                                    if ref["raw_ref"]["variant"] == reading.get("variant")
                                    and ref["raw_ref"]["raw_text"] == reading.get("raw_text")]

    def _read_timer(self, ts: float, frame, timer_region, yolo_bg: dict | None) -> dict:
        from sbmachine.perception.observation_sampling import (
            _global_round_reading_usable,
            _round_reading_usable,
            _timer_parse_ok,
        )

        timer_read = False
        if frame is None:
            return {**unsampled_timer_observation(ts, "no_region", source="decode_failed"), "read_refs": []}
        if not self.timer_cadence.due(ts) and not self._alignment_need_round:
            self.stats.count("no_box_skips" if timer_region is None else "reuse_count")
            return {**unsampled_timer_observation(ts, "not_scheduled"), "read_refs": []}
        region, source = _resolve_ocr_box(
            timer_region, self.config.timer_ocr_config, frame.shape, "yolo_timer_region",
        )
        if region is None:
            # 短时恢复：同布局其他 HUD 仍可见且目标区域 3 秒内曾定位 → tracked_roi。
            last_sec, last_box = self._last_timer_region or (None, None)
            others_visible = bool((yolo_bg or {}).get("regions"))
            if (
                last_box is not None and others_visible
                and 0.0 <= float(ts) - float(last_sec) <= self.config.tracked_roi_max_sec
            ):
                region = {**last_box, "roi_source": "tracked_roi", "label": "timer", "type": "timer", "confidence": 0.0}
                source = "tracked_roi"
            elif _score_regions(yolo_bg or {}):
                # 段首 YOLO 漏检 timer 框时的兜底（决胜局 3580-3662 实测因此
                # 全程零 timer 读数）：timer 位于左右比分框之间、Round 文字
                # 上方，由实际比分框推算区域；解析器只认 M:SS 格式，不受
                # 下方文字污染。
                boxes = [region.get("box", [0, 0, 0, 0]) for region in _score_regions(yolo_bg or {})[:2]]
                cx = (min(float(b[0]) for b in boxes) + max(float(b[2]) for b in boxes)) / 2.0
                cy = (min(float(b[1]) for b in boxes) + max(float(b[3]) for b in boxes)) / 2.0
                box_h = max(float(b[3]) - float(b[1]) for b in boxes)
                box_w = max(float(b[2]) - float(b[0]) for b in boxes)
                frame_height, frame_width = frame.shape[:2]
                region = {
                    "box": [
                        max(0, int(cx - 0.9 * box_w)), max(0, int(cy - 1.3 * box_h)),
                        min(frame_width, int(cx + 0.9 * box_w)), min(frame_height, int(cy + 0.5 * box_h)),
                    ],
                    "roi_source": "timer_from_score_pair",
                    "label": "timer", "type": "timer", "confidence": 0.0,
                }
                source = "timer_from_score_pair"
            else:
                self.timer_cadence.record_read(ts, parsed=False, had_region=False)
                self.stats.count("no_box_skips")
                return {**unsampled_timer_observation(ts, "no_region"), "read_refs": []}
        min_conf = float(self.config.timer_ocr_config.get("min_confidence", 0.35))
        started = time.perf_counter()
        raw = read_ocr_text(
            frame, region, padding=self.config.crop_padding,
            min_accept_confidence=min_conf,
            keep_line_boxes=True,
            early_accept_result=_timer_parse_ok(min_conf),
            max_calls=min(self._hud_calls_remaining, 3 if self._alignment_need_round else 4),
        )
        self.stats.add_seconds("ocr_timer", time.perf_counter() - started)
        self.stats.count("timer_reads")
        timer_read = True
        self.stats.count("actual_calls", int(raw.get("variant_inference_calls", 0)))
        self.stats.count("variant_inference_calls", int(raw.get("variant_inference_calls", 0)))
        hud = parse_hud_observation(
            raw, video_time=ts,
            roi_source=source,
            variant=str(raw.get("variant", "none")),
            min_confidence=min_conf,
        )
        timer_obs = hud["timer_obs"]
        self._hud_calls_remaining -= int(raw.get("variant_inference_calls", 0))
        self._note_hud_spend(ts, int(raw.get("variant_inference_calls", 0)))
        round_text_obs = hud["round_text_obs"]
        round_text_obs["variant_inference_calls"] = int(raw.get("variant_inference_calls", 0))
        round_text_obs["engine"] = raw.get("engine", "")
        timer_obs["variant_inference_calls"] = int(raw.get("variant_inference_calls", 0))
        timer_obs["engine"] = raw.get("engine", "")
        self._bind_hud_read_refs(ts, raw, hud, region, reader="_read_timer", record_channel="timer")
        timer_obs["_round_text_obs"] = round_text_obs
        self.stats.count("timer_successes", int(timer_obs.get("timer_sec") is not None))
        self.stats.count("round_text_successes", int(_round_reading_usable(round_text_obs)))
        self.stats.count(
            "hud_fields_parsed",
            int(timer_obs.get("timer_sec") is not None) + int(_round_reading_usable(round_text_obs)),
        )
        if _global_round_reading_usable(round_text_obs):
            self.mark_round_confirmed()
        elif _round_reading_usable(round_text_obs):
            self._round_text_entry_remaining = 0
            self._round_text_forced = False
            self._round_text_next_due = float(ts) + (2.0 if self._round_text_urgent
                                                     else float(self.config.round_text_slow_sec))
        elif round_text_obs is not None:
            self._round_text_entry_remaining = 0
        self.timer_cadence.record_read(ts, parsed=timer_obs.get("parse_status") == "parsed", had_region=True)
        self.stats.record_read(
            video_time=round(float(ts), 3), channel="timer", trigger="cadence",
            roi_source=source, yolo_confidence=float(region.get("confidence", 0.0)),
            raw_text=str(raw.get("raw_text", "")), ocr_confidence=float(raw.get("confidence", 0.0)),
            parse_status=str(timer_obs.get("parse_status", "")),
            round_text_obs=round_text_obs,
            timer_obs={key: value for key, value in timer_obs.items() if key != "_round_text_obs"},
            timer_read=timer_read,
            # 框框表：逐次引擎调用一行（空串与异常也成行），直接沿用入口留档。
            attempts=list(raw.get("attempts") or []),
            input_box=[float(v) for v in region.get("box", []) or []],
            crop_box=raw.get("crop_box"),
            line_coordinates=raw.get("line_coordinates"),
            reused=False,
            votes=False,
        )
        if timer_region is not None:
            self._watch_timer.commit(frame, timer_region.get("box", [0, 0, 0, 0]))
        return timer_obs

    def _read_round_text(self, ts: float, frame, timer_region, score_regions: list[dict], *, required: bool = False) -> dict | None:
        """主 HUD 缺局号时，从 YOLO 布局推算区域补读 Round 文字。

        入口只补读一次，之后仅由对齐器提出明确身份需求时强制读取。
        """
        from sbmachine.perception.observation_sampling import (
            _global_round_reading_usable,
            _round_reading_usable,
            _round_text_parse_ok,
        )


        if frame is None or self._hud_calls_remaining <= 0:
            return None
        entry = self._round_text_entry_remaining > 0
        forced = self._round_text_forced
        if not required and (ts + 1e-6 < self._round_text_next_due or not (entry or forced or self._alignment_need_round)):
            return None
        if timer_region is not None:
            self._alignment_need_round = False
        anchor = timer_region
        anchor_source = "timer"
        if anchor is None and score_regions:
            boxes = [region.get("box", [0, 0, 0, 0]) for region in score_regions[:2]]
            anchor = {
                "box": [
                    min(float(b[0]) for b in boxes), min(float(b[1]) for b in boxes),
                    max(float(b[2]) for b in boxes), max(float(b[3]) for b in boxes),
                ],
                "roi_source": "score_pair",
                "confidence": max(float(r.get("confidence", 0.0)) for r in score_regions[:2]),
            }
            anchor_source = "score_pair"
        if anchor is None:
            return None
        box = [float(v) for v in anchor.get("box", [0, 0, 0, 0])]
        height, width = frame.shape[:2]
        cx = (box[0] + box[2]) / 2.0
        box_w, box_h = max(1.0, box[2] - box[0]), max(1.0, box[3] - box[1])
        region = {
            "box": [
                max(0, int(cx - 1.25 * box_w)),
                max(0, int(box[3] - 0.4 * box_h)),
                min(width, int(cx + 1.25 * box_w)),
                min(height, int(box[3] + 1.6 * box_h)),
            ],
            "roi_source": f"round_text_from_{anchor_source}",
            "confidence": float(anchor.get("confidence", 0.0)),
        }
        min_conf = float(self.config.timer_ocr_config.get("min_confidence", 0.35))
        started = time.perf_counter()
        raw = read_ocr_text(
            frame, region, padding=self.config.crop_padding,
            min_accept_confidence=min_conf,
            keep_line_boxes=True,
            early_accept_result=_round_text_parse_ok(min_conf),
            max_calls=self._hud_calls_remaining,
        )
        self.stats.add_seconds("ocr_round_text", time.perf_counter() - started)
        self.stats.count("round_text_reads")
        self.stats.count("actual_calls", int(raw.get("variant_inference_calls", 0)))
        self.stats.count("variant_inference_calls", int(raw.get("variant_inference_calls", 0)))
        self._hud_calls_remaining -= int(raw.get("variant_inference_calls", 0))
        self._note_hud_spend(ts, int(raw.get("variant_inference_calls", 0)))
        hud = parse_hud_observation(
            raw, video_time=ts, roi_source=region["roi_source"],
            variant=str(raw.get("variant", "none")), min_confidence=min_conf,
        )
        parsed = hud["round_text_obs"]
        self._joint_timer = hud["timer_obs"]
        self._bind_hud_read_refs(ts, raw, hud, region, reader="_read_round_text", record_channel="round_text")
        self._round_text_next_due = float(ts) + (2.0 if self._round_text_urgent
                                                 else float(getattr(self.config, "round_text_slow_sec", 15.0)))
        self._round_text_entry_remaining = 0
        self._round_text_forced = False
        self.stats.count("round_text_successes", int(_round_reading_usable(parsed)))
        self.stats.count("hud_fields_parsed", int(_round_reading_usable(parsed))
                         + int(self._joint_timer.get("timer_sec") is not None))
        if _global_round_reading_usable(parsed):
            self.mark_round_confirmed()
        elif not _round_reading_usable(parsed):
            self._alignment_need_round = True
        self.stats.record_read(
            video_time=round(float(ts), 3), channel="round_text",
            trigger="forced" if forced else "entry",
            roi_source=region["roi_source"], yolo_confidence=region["confidence"],
            raw_text=str(raw.get("raw_text", "")), ocr_confidence=float(raw.get("confidence", 0.0)),
            parse_status=str(parsed.get("parse_status", "")),
            candidates=parsed.get("candidate_round_nos", []),
            round_text_obs=parsed, timer_obs=hud["timer_obs"],
            # 框框表：逐次引擎调用一行（空串与异常也成行）。
            attempts=list(raw.get("attempts") or []),
            input_box=[float(v) for v in region.get("box", []) or []],
            crop_box=raw.get("crop_box"),
            line_coordinates=raw.get("line_coordinates"),
            reused=False,
            votes=False,
        )
        parsed["variant_inference_calls"] = int(raw.get("variant_inference_calls", 0))
        parsed["engine"] = raw.get("engine", "")
        return parsed
