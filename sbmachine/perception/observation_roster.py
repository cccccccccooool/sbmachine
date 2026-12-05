"""POV 与名册通道：观察器通道组之一。

通道方法依赖 OCR 读取职责模块；observation_sampling 的顶层助手在方法入口处
导入，以避开观察器装配的循环依赖。
"""
from __future__ import annotations

import time

from sbmachine.perception.ocr_core import _detect_pov_ocr
from sbmachine.perception.roster import RoundRosterCheck


class RosterChannelMixin:
    def arm_roster(self, demo, *, video_round_no: int, demo_round_no: int | None) -> None:
        if demo is None:
            self._roster = None
            return
        self._roster_demo = demo
        self._roster = RoundRosterCheck(
            demo, video_round_no=int(video_round_no),
            demo_round_no=int(demo_round_no) if demo_round_no is not None else 0,
        )
        self._roster_variant_before = 0
        self._roster_last_read_sec = self.start_sec - 10.0
        self._roster_fail = (0.0, 0)
        for watcher in self._watch_roster.values():
            watcher.invalidate()

    def roster_rearm(self, *, video_round_no: int, demo_round_no: int | None, force: bool = False) -> None:
        """外场重臂等显式重核验：重建核验会话并可越过全场缓存。"""
        if self._roster_demo is None:
            return
        self._roster_force_recheck = bool(force)
        if force:
            self._roster_memory["verified"] = False
        self.arm_roster(
            self._roster_demo, video_round_no=int(video_round_no), demo_round_no=demo_round_no,
        )

    def roster_status(self) -> str:
        if self._roster is None:
            return "not_checked"
        return str(self._roster.diagnostic.get("status", "not_checked"))

    def roster_diagnostic(self) -> dict | None:
        return dict(self._roster.diagnostic) if self._roster is not None else None

    def _read_pov(self, ts: float, frame, yolo_bg: dict | None) -> tuple[dict, bool]:
        pov_region = None
        for region in (yolo_bg or {}).get("regions", []) or []:
            if str(region.get("label", "")).lower() in {
                "pov_name", "pov_name_area", "pov_player_bar", "pov_marker_bar",
            }:
                pov_region = region
                break
        if pov_region is None or frame is None:
            # 框消失：立即停止对旧名字的当前归属（spec §4.2），恢复后重读。
            stale = {
                "raw_text": "", "confidence": 0.0, "engine": "pov_box_absent",
                "region": None, "pov_stale": True,
            }
            self._pov_last_result = None
            self.stats.count("no_box_skips")
            return stale, True
        changed = self._watch_pov.observe(frame, pov_region.get("box", [0, 0, 0, 0]))
        due = ts + 1e-6 >= self._pov_next_due
        forced = self._pov_forced and ts + 1e-6 >= self._pov_last_read_floor()
        if not (changed or due or forced):
            if self._pov_last_result is not None:
                reused = dict(self._pov_last_result)
                reused["engine"] = str(reused.get("engine", "")) + ":reused_last_read"
                self.stats.count("reuse_count")
                return reused, True
            self.stats.count("reuse_count")
            return {"raw_text": "", "confidence": 0.0, "engine": "no_region:not_scheduled", "region": None}, True
        started = time.perf_counter()
        result, _source, _region = _detect_pov_ocr(
            frame, yolo_bg, self.config.pov_ocr_config, self.config.crop_padding,
        )
        self.stats.add_seconds("ocr_pov", time.perf_counter() - started)
        self.stats.count("pov_reads")
        self.stats.count("actual_calls", int(result.get("variant_inference_calls", 0)))
        self.stats.count("variant_inference_calls", int(result.get("variant_inference_calls", 0)))
        consensus = self._pov_consensus.update(result)
        consensus["pov_source_tag"] = str(_source)
        self._pov_last_result = dict(consensus)
        self._pov_forced = False
        self._pov_next_due = float(ts) + max(1.0, float(self.config.pov_recheck_sec))
        self._watch_pov.commit(frame, pov_region.get("box", [0, 0, 0, 0]))
        self.stats.record_read(
            video_time=round(float(ts), 3), channel="pov", trigger="changed" if changed else "recheck",
            roi_source=str(_source), yolo_confidence=float(pov_region.get("confidence", 0.0)),
            raw_text=str(result.get("raw_text", "")), ocr_confidence=float(result.get("confidence", 0.0)),
            parse_status="observed" if result.get("raw_text") else "ocr_empty",
            # 框框表：POV 原先无 attempts，补逐次留档（空串与异常也成行）。
            attempts=list(result.get("attempts") or []),
            input_box=[float(v) for v in pov_region.get("box", []) or []],
            crop_box=result.get("crop_box"),
            line_coordinates=result.get("line_coordinates"),
            reused=False,
            votes=False,
        )
        return consensus, False

    def _pov_last_read_floor(self) -> float:
        return 0.0

    def _poll_roster(self, ts: float, frame, yolo_bg: dict | None) -> dict | None:
        from sbmachine.perception.observation_sampling import _backoff_next

        roster = self._roster
        if roster is None or frame is None:
            return None
        if (
            self._roster_memory.get("verified")
            and not self._roster_force_recheck
                and not roster.checked
        ):
            # 本场名单已在其他粗片/重算中核验通过：需要时（外场重臂）才
            # 重新判断，重算不再重复整组 OCR。缓存的核验诊断回填本段实例，
            # 交付记录的 roster_check 仍携带真实十槽信息。
            cached = self._roster_memory.get("diagnostic")
            if cached:
                roster.diagnostic.update(dict(cached))
            self.stats.count("reuse_count")
            return None
        if roster.checked:
            # 姓名区内容比较（spec v2 §4.2）：以上次成功读数的姓名行子区为基准，
            # 连续两个采样点变化即重核验；血量/金钱/武器不在子区内。
            side_boxes = roster.diagnostic.get("side_region_boxes") or {}
            name_boxes = roster.diagnostic.get("name_region_boxes") or {}
            name_changed = False
            for side, watcher in self._watch_roster.items():
                box = side_boxes.get(side)
                if box:
                    watcher.set_text_box(name_boxes.get(side))
                    if watcher.observe(frame, box):
                        name_changed = True
            if name_changed:
                self.roster_rearm(
                    video_round_no=int(roster.diagnostic.get("video_round_no", 0)),
                    demo_round_no=roster.diagnostic.get("demo_round_no") or None,
                )
                return self._poll_roster(ts, frame, yolo_bg)
            self.stats.count("reuse_count")
            return None
        # 失败退避（spec §4.2 名单行）：2/5/10 秒；未到重试时间先跳过，
        # 避免整组名单 HUD 逐帧重跑 OCR。
        if not roster.checked and float(ts) + 1e-6 < self._roster_fail[0]:
            return None
        min_conf = float(self.config.pov_ocr_config.get("min_confidence", 0.35))
        since_read = float(ts) - self._roster_last_read_sec
        if not roster.checked and since_read < 0.5:
            return None
        started = time.perf_counter()
        before_roi = int(roster.diagnostic.get("roi_calls", 0))
        roster.observe_frame(
            frame, yolo_bg,
            video_time=ts,
            budget=self.roster_budget,
            padding=self.config.crop_padding,
            min_confidence=min_conf,
            active_alignment_reserve=0,
        )
        self.stats.add_seconds("ocr_roster", time.perf_counter() - started)
        self.stats.count("roster_frames")
        diagnostic = roster.diagnostic
        roi_delta = int(diagnostic.get("roi_calls", 0)) - before_roi
        self.stats.count("roster_roi_calls", roi_delta)
        self.stats.count(
            "variant_inference_calls",
            int(diagnostic.get("variant_inference_calls", 0)) - self._roster_variant_before,
        )
        call_delta = int(diagnostic.get("variant_inference_calls", 0)) - self._roster_variant_before
        self._roster_variant_before = int(diagnostic.get("variant_inference_calls", 0))
        self._roster_last_read_sec = float(ts)
        # 口径订正：actual_calls 只计真实引擎调用；ROI 兜底数单列在
        # roster_roi_calls（上面已计）。原先取 max(call_delta, roi_delta) 会把
        # “没真调引擎只走了 ROI”的情况也记成 actual_calls。
        self.stats.count("actual_calls", call_delta)
        frame_attempts = list(diagnostic.get("last_frame_attempts") or [])
        if frame_attempts:
            self.stats.record_read(
                video_time=round(float(ts), 3), channel="roster", trigger="roster_frame",
                roi_source="player_hud_pair",
                yolo_confidence=0.0,
                raw_text=f"slots={diagnostic.get('last_readable_slot_count', 0)}",
                # 名单通道没有单帧整体置信度；逐次置信度在 attempts 每行里。
                ocr_confidence=0.0,
                parse_status=str(diagnostic.get("last_frame_status", "not_checked")),
                attempts=frame_attempts,
                reused=False,
                votes=False,
            )
        self._last_roster_status = str(diagnostic.get("status", "not_checked"))
        if roster.checked:
            self._roster_fail = (0.0, 0)
            self._roster_force_recheck = False
            if str(diagnostic.get("status", "")) == "passed":
                self._roster_memory["verified"] = True
                self._roster_memory["diagnostic"] = dict(diagnostic)
            side_boxes = roster.diagnostic.get("side_region_boxes") or {}
            for side, watcher in self._watch_roster.items():
                box = side_boxes.get(side)
                if box:
                    watcher.commit(frame, box)
            self.stats.record_read(
                video_time=round(float(ts), 3), channel="roster", trigger="entry",
                roi_source="roster_hud", yolo_confidence=0.0,
                raw_text=f"slots={diagnostic.get('last_readable_slot_count', 0)}",
                ocr_confidence=0.0, parse_status=str(diagnostic.get("status", "")),
            )
        elif roi_delta > 0:
            # 本帧实际花过名单 OCR 仍未读齐：按阶梯推迟下一次。区域缺失的帧
            # 不退避，布局恢复后立即检查（spec §4.1/§4.2）。
            nxt, idx = _backoff_next(ts, list(self.config.roster_fail_backoff_sec), self._roster_fail[1])
            self._roster_fail = (nxt, idx)
        return dict(diagnostic)
