"""P2 共享观测流：逐秒解码、YOLO 决策、OCR 通道调度与观测装配。

timer/Round 与 POV/名册的通道方法分属 observation_timer.py /
observation_roster.py，跨通道共享基元在 observation_primitives.py。
"""

from __future__ import annotations

import time
from collections import deque
from copy import deepcopy
from dataclasses import dataclass, field

import cv2
import numpy as np

from sbmachine.perception.hud_ocr import (
    OcrConsensus,
    merge_round_readings,
    parse_hud_observation,
    parse_round_observation,
    unsampled_timer_observation,
)
from sbmachine.perception.ocr_core import _first_timer_region, _score_regions
from sbmachine.perception.observation_primitives import SharedObservationPrimitives
from sbmachine.perception.observation_roster import RosterChannelMixin
from sbmachine.perception.observation_timer import TimerChannelMixin
from sbmachine.perception.roster import RoundRosterCheck
from sbmachine.perception.timeline import build_timeline


def _round_text_parse_ok(min_confidence: float):
    def _check(result: object, confidence: float = 0.0) -> bool:
        parsed = parse_round_observation(result, video_time=0.0, confidence=confidence,
                                         min_confidence=min_confidence)
        return _round_reading_usable(parsed)
    return _check


def _timer_parse_ok(min_confidence: float):
    def _check(text: object, confidence: float = 0.0) -> bool:
        parsed = parse_hud_observation(
            text, video_time=0.0, confidence=confidence, min_confidence=min_confidence,
        )["timer_obs"]
        # spec v2 §4.3：完整时间格式、秒数范围与置信度均可用才早停——
        # parse_status=parsed 但低于最低置信度（state_rejected）不阻止后续变体。
        return (
            parsed.get("parse_status") == "parsed"
            and parsed.get("timer_sec") is not None
            and float(parsed.get("ocr_confidence", 0.0)) >= float(min_confidence)
        )
    return _check


def _merge_round_reading(primary: dict | None, supplement: dict) -> dict:
    if not primary:
        return supplement
    merged = merge_round_readings([primary, supplement])
    merged["read_refs"] = _merge_read_refs(primary.get("read_refs"), supplement.get("read_refs"))
    return merged


def _merge_read_refs(*groups) -> list[dict]:
    """合并引用不生成新读数；复用标记不能被较旧的实读副本洗掉。"""
    merged: dict[str, dict] = {}
    for refs in groups:
        for ref in refs or []:
            if not isinstance(ref, dict) or not ref.get("read_id"):
                continue
            key = str(ref["read_id"])
            previous = merged.get(key)
            merged[key] = deepcopy(ref)
            if previous and previous.get("is_reused"):
                merged[key]["is_reused"] = True
                merged[key]["reused_from"] = previous.get("reused_from") or key
    return list(merged.values())


def _merge_timer_reading(primary: dict, supplement: dict, *, adopt: bool = True) -> dict:
    """保留两次原文/引用；是否换当前值仍由既有 timer 采纳条件决定。"""
    merged = deepcopy(supplement if adopt else primary)
    previous = deepcopy(primary if adopt else supplement)
    if previous:
        history = previous.pop("readings", [])
        merged["readings"] = [*(merged.get("readings") or []), *history, previous]
    merged["read_refs"] = _merge_read_refs(primary.get("read_refs"), supplement.get("read_refs"))
    return merged


def _round_reading_usable(reading: dict | None) -> bool:
    """OCR 是否取得可用结构，仅供采集和早停，不代表全局身份。"""
    reading = reading or {}
    if reading.get("parse_status") == "conflict":
        return False
    ot = reading.get("round_ot")
    local = (reading.get("round_semantic") == "ot_local" and isinstance(ot, dict)
             and ot.get("index") is not None and ot.get("total") is not None
             and ot.get("overtime_no") is not None)
    direct = (reading.get("round_no") is not None and reading.get("round_semantic", "global") == "global"
              and not ot)
    return (direct or local) and float(reading.get("confidence", 0.0)) >= float(reading.get("min_confidence", 0.35))


def _global_round_reading_usable(reading: dict | None) -> bool:
    reading = reading or {}
    return (reading.get("round_semantic", "global") == "global" and not reading.get("round_ot")
            and reading.get("round_no") is not None and _round_reading_usable(reading))


@dataclass
class Observation:
    """一个采样秒的共享观测；OCR 与判断函数共用这一份结果。"""

    video_sec: float
    has_frame: bool
    gate_reason: str
    yolo_tags: list[str] = field(default_factory=list)
    yolo_confidence: float = 0.0
    yolo_bg: dict | None = None
    timer_obs: dict = field(default_factory=dict)
    timer_read: bool = False
    score_obs: dict | None = None
    pov_obs: dict = field(default_factory=dict)
    pov_reused: bool = False
    c4_obs: dict | None = None
    round_text_obs: dict | None = None
    roster_state: dict | None = None
    tick: int | None = None
    time_source: str = "inferred"
    in_gap: bool = False
    frame_video_sec: float | None = None
    raw_parse_snapshot: dict = field(default_factory=dict)
    # 补充来源（新 YOLO 大框 T 区）读到的 Round：与老路读数分开保存，
    # 不合并进 ``round_text_obs``——否则两条读取路径会被误当成同一条依据，
    # 也会把第一遍的拒绝读数洗成新来源的原读数。
    cluster_round_obs: dict | None = None
    # 本帧补充来源的完整留痕（几何、模型指纹、触发原因、调用预算）。
    cluster_round_trace: dict = field(default_factory=dict)

    @property
    def actual_video_sec(self) -> float:
        return float(self.video_sec if self.frame_video_sec is None else self.frame_video_sec)

    @property
    def timer_parsed(self) -> bool:
        timer = self.timer_obs or {}
        if timer.get("parse_status") != "parsed" or timer.get("timer_sec") is None:
            return False
        return float(timer.get("ocr_confidence", 1.0)) >= float(timer.get("min_confidence", 0.35))


def capture_raw_parse(observation: Observation) -> dict:
    """仅在 observer 原解析/补读合并后调用；不得从 alignment 的派生状态补造。"""
    observation.raw_parse_snapshot = {
        "timer_obs": deepcopy(observation.timer_obs),
        "round_text_obs": deepcopy(observation.round_text_obs),
        # 补充来源的原读数同样属于"原解析"：重放要还原到读取当时的形态。
        # 留痕随读数一起定格：还原方按它的存在与否判断该快照是否已经
        # 包含这条来源，不把快照时点之后才补上的读数洗回 None。
        "cluster_round_obs": deepcopy(observation.cluster_round_obs),
        "cluster_round_trace": deepcopy(observation.cluster_round_trace),
    }
    return deepcopy(observation.raw_parse_snapshot)


def restore_raw_parse(observation: Observation) -> bool:
    """恢复原解析（含原引用）；旧数据缺快照时不从已修订字段反推。"""
    snapshot = observation.raw_parse_snapshot
    if (not isinstance(snapshot, dict) or not isinstance(snapshot.get("timer_obs"), dict)
            or "round_text_obs" not in snapshot
            or snapshot["round_text_obs"] is not None and not isinstance(snapshot["round_text_obs"], dict)):
        return False
    observation.timer_obs = deepcopy(snapshot["timer_obs"])
    observation.round_text_obs = deepcopy(snapshot["round_text_obs"])
    # 快照早于本功能时没有该键：不覆盖现场值，避免把后来才补上的读数洗回 None。
    if "cluster_round_obs" in snapshot:
        observation.cluster_round_obs = deepcopy(snapshot.get("cluster_round_obs"))
        observation.cluster_round_trace = deepcopy(snapshot.get("cluster_round_trace")) or {}
    return True


class RegionWatcher:
    """文字区域变化比较（spec v2 §4.1）：基准是上次实际读取的图。

    处理顺序：文字子区（上次成功文本框，缺省用完整 ROI）→ 缩放到固定小图
    （高 32、宽度按通道固定）→ 灰度 → 容许 ±2 像素平移对齐 → 变化像素比例。
    超过阈值连续两个采样点触发实读；布局变化由调用方 ``invalidate()``。
    框几个像素的抖动经平移对齐吸收，不再单独触发 OCR。
    """

    def __init__(
        self,
        *,
        width: int,
        height: int = 32,
        shift_px: int = 2,
        diff_threshold: int = 24,
        change_ratio: float = 0.03,
        confirm_samples: int = 2,
    ) -> None:
        self.width = max(8, int(width))
        self.height = max(8, int(height))
        self.shift_px = int(shift_px)
        self.diff_threshold = int(diff_threshold)
        self.change_ratio = float(change_ratio)
        self.confirm_samples = max(1, int(confirm_samples))
        self.baseline: np.ndarray | None = None
        self._streak = 0
        self.text_box: list | None = None

    def invalidate(self) -> None:
        """布局变化后基准与文本框失效；下一次实读重建。"""
        self.baseline = None
        self.text_box = None
        self._streak = 0

    def set_text_box(self, box: list | None) -> None:
        self.text_box = list(box) if box else None

    def _small(self, frame, box) -> np.ndarray | None:
        try:
            height, width = frame.shape[:2]
            target = self.text_box if self.text_box else list(box)
            x0 = max(0, int(float(target[0])))
            y0 = max(0, int(float(target[1])))
            x1 = min(width, max(x0 + 1, int(float(target[2]))))
            y1 = min(height, max(y0 + 1, int(float(target[3]))))
            crop = frame[y0:y1, x0:x1]
            if crop.size == 0:
                return None
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
            scaled = cv2.resize(gray, (self.width, self.height), interpolation=cv2.INTER_AREA)
            return scaled
        except Exception:
            return None

    @staticmethod
    def _changed_ratio(current: np.ndarray, baseline: np.ndarray, shift_px: int) -> float:
        best = 1.0
        h, w = current.shape[:2]
        total = float(h * w)
        for dy in range(-shift_px, shift_px + 1):
            for dx in range(-shift_px, shift_px + 1):
                shifted = np.roll(np.roll(baseline, dy, axis=0), dx, axis=1)
                diff = np.abs(current.astype(np.int16) - shifted.astype(np.int16))
                ratio = float((diff > 24).sum()) / total
                best = min(best, ratio)
        return best

    def observe(self, frame, box) -> bool:
        """一个采样点：返回是否应实读。无基准时不触发（由入口调度实读）。"""
        current = self._small(frame, box)
        if current is None:
            return False
        if self.baseline is None or self.baseline.shape != current.shape:
            return False
        ratio = self._changed_ratio(current, self.baseline, self.shift_px)
        if ratio >= self.change_ratio:
            self._streak += 1
        else:
            self._streak = 0
        return self._streak >= self.confirm_samples

    def commit(self, frame, box) -> None:
        """实读之后以当前图重建基准（上次实际读取的图）。"""
        current = self._small(frame, box)
        if current is not None:
            self.baseline = current
            self._streak = 0


class FrameMemory:
    """最近 8 秒的内存帧 + 该帧 YOLO 结果；补读用真实框，不落盘（spec v2 §4.5）。"""

    def __init__(self, window_sec: float = 8.0) -> None:
        self.window_sec = float(window_sec)
        self._entries: deque[tuple[float, object, dict | None]] = deque()

    def push(self, video_sec: float, frame, yolo_bg: dict | None) -> None:
        if frame is None:
            return
        self._entries.append((float(video_sec), frame, yolo_bg))
        while self._entries and self._entries[0][0] < float(video_sec) - self.window_sec - 1e-6:
            self._entries.popleft()

    def find(self, video_sec: float, *, tolerance: float = 0.3):
        _sec, frame, bg = self.find_frame(video_sec, tolerance=tolerance)
        return frame, bg

    def find_frame(self, video_sec: float, *, tolerance: float = 0.3):
        target = float(video_sec)
        for sec, frame, bg in reversed(self._entries):
            if abs(sec - target) <= tolerance:
                return sec, frame, bg
        return None, None, None

    def clear(self) -> None:
        self._entries.clear()


class ChannelStats:
    """OCR 调用计数、耗时桶与真实读数诊断（spec v2 §8.2）。

    区分实际调用、内容复用、无框跳过、失败重试四类；``ocr_reads`` 只存实际
    调用（空串也照实保存），不写每秒重复的复用文本。
    """

    def __init__(self) -> None:
        self.counts = {
            "timer_reads": 0, "timer_rereads": 0,
            "score_reads": 0, "score_rereads": 0,
            "pov_reads": 0, "round_text_reads": 0,
            "timer_successes": 0, "round_text_successes": 0, "hud_fields_parsed": 0,
            "roster_frames": 0, "roster_roi_calls": 0,
            "actual_calls": 0, "reuse_count": 0, "no_box_skips": 0, "failure_retries": 0,
            "variant_inference_calls": 0,
            # 补充 Round 来源单独记账：检测次数/触发帧数不与 OCR 调用混算。
            "cluster_round_triggers": 0, "cluster_round_frames": 0,
            "cluster_round_detections": 0, "cluster_round_reads": 0,
            "cluster_round_successes": 0, "cluster_round_skipped": 0,
        }
        self.seconds = {
            "decode": 0.0, "yolo": 0.0,
            "ocr_timer": 0.0, "ocr_score": 0.0, "ocr_pov": 0.0,
            "ocr_round_text": 0.0, "ocr_roster": 0.0,
            "cluster_round_yolo": 0.0, "ocr_cluster_round_text": 0.0,
        }
        self.ocr_reads: list[dict] = []
        self.video_duration_sec: float | None = None

    def count(self, key: str, amount: int = 1) -> None:
        self.counts[key] = self.counts.get(key, 0) + int(amount)

    def add_seconds(self, bucket: str, seconds: float) -> None:
        self.seconds[bucket] = self.seconds.get(bucket, 0.0) + max(0.0, float(seconds))

    def record_read(self, **kwargs) -> None:
        self.ocr_reads.append(kwargs)

    def summary(self) -> dict:
        channels = dict(self.counts)
        channels.update({f"{key}_sec": round(value, 3) for key, value in self.seconds.items()})
        return channels


class TimerCadence:
    """timer 节流（spec v2 §4.2）：未建钟每秒尝试；建钟后 2→4→最多 5 秒实读
    校时；无区域重试 5/10 秒放缓。到实读时间即使文字没变也真实读取一次
    （识别暂停）；数字正常每秒变化不触发每秒 OCR。"""

    def __init__(self, *, interval_sec: float, dense_sec: float, stable_ladder: list[float], noregion_ladder: list[float]) -> None:
        self.interval_sec = max(0.2, float(interval_sec))
        self.dense_sec = float(dense_sec)
        self.stable_ladder = [min(self.interval_sec, max(0.5, float(v))) if float(v) < self.interval_sec else float(v) for v in (stable_ladder or [self.interval_sec])]
        self.noregion_ladder = [max(self.interval_sec, float(v)) for v in (noregion_ladder or [self.interval_sec])]
        self.reset(0.0)

    def reset(self, run_start_sec: float) -> None:
        self.mode = "dense"
        self.level = 0
        self.next_due = float(run_start_sec)
        self.dense_until = float(run_start_sec) + self.dense_sec

    def on_locked(self, video_sec: float) -> None:
        self.mode = "stable"
        self.level = 0
        self.next_due = float(video_sec) + self.stable_ladder[0]

    def on_reposition(self, video_sec: float) -> None:
        self.mode = "dense"
        self.level = 0
        self.dense_until = float(video_sec) + self.dense_sec
        self.next_due = float(video_sec)

    def on_no_region(self, video_sec: float) -> None:
        if self.mode == "noregion":
            self.level = min(self.level + 1, len(self.noregion_ladder) - 1)
        else:
            self.mode = "noregion"
            self.level = 0
        self.next_due = float(video_sec) + self.noregion_ladder[self.level]

    def interrupt(self, video_sec: float) -> None:
        self.next_due = min(self.next_due, float(video_sec))
        if self.mode == "noregion":
            self.mode = "stable"
            self.level = 0

    def due(self, video_sec: float) -> bool:
        return float(video_sec) + 1e-6 >= self.next_due

    def record_read(self, video_sec: float, *, parsed: bool, had_region: bool) -> None:
        if not had_region:
            self.on_no_region(video_sec)
            return
        if self.mode == "dense":
            self.next_due = float(video_sec) + self.interval_sec
            return
        if self.mode == "noregion":
            self.mode = "stable"
            self.level = 0
        self.next_due = float(video_sec) + self.stable_ladder[min(self.level, len(self.stable_ladder) - 1)]
        if parsed:
            self.level = min(self.level + 1, len(self.stable_ladder) - 1)


def _backoff_next(last_sec: float, ladder: list[float], index: int) -> tuple[float, int]:
    """失败退避（spec v2 §4.2/4.3）：按阶梯推迟下一次尝试。"""
    idx = min(max(0, int(index)), len(ladder) - 1)
    return float(last_sec) + float(ladder[idx]), min(idx + 1, len(ladder) - 1)


@dataclass
class ObservationConfig:
    interval_sec: float = 1.0
    crop_padding: int = 4
    memory_window_sec: float = 8.0
    round_text_slow_sec: float = 15.0
    timer_dense_sec: float = 10.0
    timer_stable_ladder: tuple[float, ...] = (2.0, 2.0, 2.0)
    timer_noregion_ladder: tuple[float, ...] = (5.0, 10.0)
    score_recheck_sec: float = 10.0
    pov_recheck_sec: float = 5.0
    score_fail_backoff_sec: tuple[float, ...] = (1.0, 2.0, 5.0, 10.0)
    roster_fail_backoff_sec: tuple[float, ...] = (2.0, 5.0, 10.0)
    score_window: int = 5
    score_min_votes: int = 2
    score_max_calls_per_side: int = 4
    tracked_roi_max_sec: float = 3.0
    compare_height_px: int = 32
    compare_shift_px: int = 2
    compare_diff_threshold: int = 24
    compare_change_ratio: float = 0.03
    compare_confirm_samples: int = 2
    timer_ocr_config: dict = field(default_factory=dict)
    score_ocr_config: dict = field(default_factory=dict)
    pov_ocr_config: dict = field(default_factory=dict)
    c4_config: dict = field(default_factory=dict)
    # 补充 Round 来源：缺键/enabled=false 时不构造读取器、不检测、不读数。
    cluster_round_config: dict = field(default_factory=dict)


class SegmentObserver(SharedObservationPrimitives, TimerChannelMixin, RosterChannelMixin):
    """一个 P1 粗片的顺序观测器：解码 → YOLO → 通道调度 OCR → 共享观测。"""

    def __init__(
        self,
        *,
        video_path,
        start_sec: float,
        end_sec: float,
        detector,
        yolo_enabled: bool,
        config: ObservationConfig,
        stats: ChannelStats,
        roster_budget,
        roster_min_confidence: float = 0.35,
        debug=None,
        roster_memory: dict | None = None,
        score_channel=None,
    ) -> None:
        self.video_path = video_path
        self.start_sec = float(start_sec)
        self.end_sec = float(end_sec)
        self.detector = detector
        self.yolo_enabled = bool(yolo_enabled)
        self.config = config
        self.stats = stats
        self.roster_budget = roster_budget
        self.roster_min_confidence = float(roster_min_confidence)
        # 跨粗片/跨重算的名单核验缓存（用户框定"需要时再判断"）：本场名单
        # 核验通过一次即全场复用，仅外场重臂（force）时重新核验。
        self._roster_memory = roster_memory if roster_memory is not None else {}
        self._roster_force_recheck = False
        self.debug = debug
        self.memory = FrameMemory(window_sec=config.memory_window_sec)
        self.timer_cadence = TimerCadence(
            interval_sec=config.interval_sec,
            dense_sec=config.timer_dense_sec,
            stable_ladder=list(config.timer_stable_ladder),
            noregion_ladder=list(config.timer_noregion_ladder),
        )
        cmp_cfg = dict(
            height=config.compare_height_px,
            shift_px=config.compare_shift_px,
            diff_threshold=config.compare_diff_threshold,
            change_ratio=config.compare_change_ratio,
            confirm_samples=config.compare_confirm_samples,
        )
        # 比分左右 watcher 与比分账本都在 score_channel 协作者里，这里不再持字段。
        self._watch_timer = RegionWatcher(width=64, **cmp_cfg)
        self._watch_pov = RegionWatcher(width=200, **cmp_cfg)
        self._watch_roster = {"left": RegionWatcher(width=220, **cmp_cfg), "right": RegionWatcher(width=220, **cmp_cfg)}
        self._round_text_entry_remaining = 1
        self._round_text_forced = False
        self._alignment_need_round = True
        self._alignment_need_timer = True
        self.reread_times: set[float] = set()
        # timer/Round 的 4 次 HUD 余额（独立，不与比分共享）。
        self._hud_calls_remaining = 4
        # 每个实际帧时刻真实花掉的 HUD 引擎调用数（跨入口累计）。这条总账
        # 才是"该时刻还剩几次"的唯一依据；局部计数器只是入口上限。
        self._hud_spent_by_sec: dict[float, int] = {}
        self._joint_timer = None
        self._round_text_next_due = float(start_sec)
        self._round_text_urgent = False
        self._last_reacquired_sec = None
        self._recent_observations = deque(maxlen=max(2, int(config.memory_window_sec / config.interval_sec) + 2))
        self._pov_next_due = float(start_sec)
        self._pov_forced = False
        self._pov_last_result: dict | None = None
        self._pov_consensus = OcrConsensus(
            window=int(config.pov_ocr_config.get("consensus_window", 3)),
            min_confidence=float(config.pov_ocr_config.get("min_confidence", 0.35)),
        )
        self._c4_tracker = None
        self._roster: RoundRosterCheck | None = None
        self._roster_demo = None
        self._roster_variant_before = 0
        self._roster_last_read_sec = float(start_sec)
        self._roster_fail: tuple[float, int] = (0.0, 0)  # (next_allowed_sec, ladder idx)
        self._last_roster_status: str = "not_checked"
        self._last_timer_region: tuple[float, dict] | None = None  # (video_sec, region)
        self._layout_signature: tuple | None = None
        self._duration_recorded = False
        # 比分通道是可选协作者：自动线传入 ScoreChannel，手工线传 None。
        # 为 None 时不读比分、不构造 cluster 读取器，score_obs 恒为 None。
        self.score_channel = score_channel
        if score_channel is not None:
            score_channel.bind(self)

    @property
    def cluster_round_reader(self):
        """cluster 读取器归 ScoreChannel；手工线为 None（补充来源不可用）。"""
        return self.score_channel.cluster_round_reader if self.score_channel is not None else None

    def read_cluster_round_at(self, ts: float, *, reason: str) -> dict | None:
        """补充来源的按需读取入口（对齐器与 finalize 用 getattr 守门探测）。

        读取本身归 ScoreChannel；协作者为 None 时与搬前同一行为——立即返回
        None，不检测、不开视频、不花 HUD 余额。
        """
        if self.score_channel is None:
            return None
        return self.score_channel.read_cluster_round_at(ts, reason=reason)

    # ── 通道打断（由局部判断触发）──
    def reset_channels_for_run(self, video_sec: float) -> None:
        """断点后新区间：timer 恢复密读，比分重开确认窗口，名单重核验。"""
        self.timer_cadence.reset(float(video_sec))
        if self.score_channel is not None:
            self.score_channel.reset_for_run(video_sec)
        self._round_text_entry_remaining = 1
        self._round_text_forced = False
        self._round_text_next_due = float(video_sec)
        self._alignment_need_round = True
        self._layout_signature = None
        self._pov_next_due = float(video_sec)
        self._pov_forced = False
        self._pov_last_result = None
        self._pov_consensus = OcrConsensus(
            window=int(self.config.pov_ocr_config.get("consensus_window", 3)),
            min_confidence=float(self.config.pov_ocr_config.get("min_confidence", 0.35)),
        )
        for watcher in (*self._watch_roster.values(),):
            watcher.invalidate()

    def request_score_read(self, video_sec: float) -> None:
        """局号冲突 / 回合重置 / timer 跳转 / First to 加时：打开比分确认窗口。

        比分通道是可选协作者：手工线传 None，本调用不排任何比分读取。
        """
        if self.score_channel is None:
            return
        self.score_channel.request_score_read(video_sec)

    def set_alignment_needs(self, *, timer: bool, round_text: bool, score: bool = False,
                            round_text_urgent: bool = False) -> None:
        """对齐器只说明缺少的字段；本轮采样按需补读，不周期性重开全部通道。

        T1.6：round_text_urgent=身份冲突/疑点在场的急奏（2s 节奏）；纯
        "未确认"常态走低频（15s），不能因为"仍不确定"无限密读。
        """
        self._alignment_need_timer = bool(timer)
        self._alignment_need_round = bool(round_text)
        self._round_text_urgent = bool(round_text_urgent)
        if self.score_channel is not None:
            self.score_channel.set_alignment_need(score)

    def _track_layout(self, ts: float, timer_region, score_regions, yolo_bg: dict | None) -> None:
        def box_key(region):
            if not region:
                return None
            return tuple(int(round(float(value) / 24.0)) for value in region.get("box", [])[:4])
        pov_region = next((region for region in (yolo_bg or {}).get("regions", [])
                           if str(region.get("label", "")).lower() in {
                               "pov_name", "pov_name_area", "pov_player_bar", "pov_marker_bar"}), None)
        signature = (box_key(timer_region), tuple(box_key(region) for region in score_regions), box_key(pov_region))
        previous = self._layout_signature
        if previous is not None:
            if previous[0] is not None and signature[0] is not None and previous[0] != signature[0]:
                self._last_timer_region = None
                self._watch_timer.invalidate()
                self.timer_cadence.interrupt(ts)
            if previous[1] != signature[1]:
                if self.score_channel is not None:
                    self.score_channel.on_layout_change(ts, score_boxes_present=bool(signature[1]))
                if signature[0] is None and previous[1] and signature[1]:
                    self._last_timer_region = None
            if previous[2] != signature[2]:
                self._watch_pov.invalidate()
                self._pov_next_due = min(self._pov_next_due, ts)
                self._pov_forced = True
        if not (yolo_bg or {}).get("regions"):
            self._last_timer_region = None
        self._layout_signature = signature

    # ── 补读：用内存帧的真实区域；不在内存时重取源帧重新检测（spec §4.5）──
    def reread_timer(self, video_sec: float) -> dict | None:
        observation = self.reread_observation(video_sec)
        if observation is None:
            return None
        # 有计数器无递增接线的补齐：本入口真的重读了一次 timer 帧。
        self.stats.count("timer_rereads")
        return {**observation.timer_obs, "round_text_obs": observation.round_text_obs,
                "frame_video_sec": observation.actual_video_sec}

    def reread_observation(self, video_sec: float, original: Observation | None = None,
                           *, match_identity: bool = False,
                           channels: tuple[str, ...] | None = None,
                           reason: str | None = None,
                           recheck: bool = False) -> Observation | None:
        """修订原时刻的字段，保留该帧区域和身份；与边界定位共享八帧预算。

        channels=None 保持旧行为（按原观测缺项补 timer/Round）；给出
        channels 时只补点名通道（可含 "score"），比分补读经 score_channel
        与常规采样共用逐侧调度、共识与同一时刻调用总账。reason 只作需求
        来源标记（score_conflict 时同步打开比分冲突窗），不接收目标局号。
        recheck=True 表示换法重读：比分走强制完整计划（多裁剪/多方法），
        同图同法的既有结果由协作者的 method_cache 挡住、不重复执行。
        """
        if self.score_channel is None and "score" in (channels or ()):
            return None
        # 成本顺序（步骤 3）：先查预算，再取图。find_frame 只是内存查、
        # 便宜；reacquire 要开视频重检测，余额不足时不许先花这笔钱。
        if len(self.reread_times) >= 8:
            return None
        actual_sec, frame, bg = self.memory.find_frame(video_sec)
        if frame is None:
            frame, bg = self.reacquire_frame(video_sec)
            actual_sec = self._last_reacquired_sec
        if frame is None or actual_sec is None:
            return None
        key = round(float(actual_sec), 5)
        if key in self.reread_times:
            return None
        same_frame = original is not None and abs(original.actual_video_sec - float(actual_sec)) <= 1e-5
        if original is not None and not same_frame:
            # 用新帧自己的时刻和区域独立补读，不能伪装成原帧修订。
            original = None
        observation = deepcopy(original) if same_frame else Observation(
            video_sec=float(actual_sec), has_frame=True, gate_reason="boundary_reread")
        # 调度仍按既有视图判断；恢复原解析只改变待合并材料，不扩大调用面。
        scheduled_round_text = deepcopy(observation.round_text_obs)
        if same_frame and not restore_raw_parse(observation):
            # 无旧原解析时只保留其他通道；不能把对齐纠字当补读前的原读数。
            observation.timer_obs = unsampled_timer_observation(
                actual_sec, "not_scheduled", source="raw_parse_unavailable")
            observation.round_text_obs = None
        if not same_frame and self._recent_observations:
            nearest = min(self._recent_observations, key=lambda obs: abs(obs.actual_video_sec - actual_sec))
            observation.roster_state = deepcopy(nearest.roster_state)
        observation.frame_video_sec = float(actual_sec)
        observation.has_frame, observation.yolo_bg = True, bg
        # 这里的计数器只表示"本次补读入口的局部上限"，不是"该时刻仍有 4 次"。
        # 每个通道真正可花的是它自己随后查扣的余额；补充来源也只花剩余额度。
        self._hud_calls_remaining, self._joint_timer = 4, None
        # 补读与常规采样共用同一时刻的比分总账：补读不重置余额。
        if self.score_channel is not None:
            self.score_channel.reset_call_budget(actual_sec)
        timer_region = _first_timer_region(bg or {})
        need_timer = not same_frame or not original.timer_parsed or original.timer_obs.get("alignment_status") == "state_rejected"
        need_round = not same_frame or not _round_reading_usable(original.round_text_obs)
        want_cluster = False
        if channels is None:
            want_timer, want_round, want_score = need_timer, need_round, False
        else:
            want_timer = "timer" in channels
            want_round = "round" in channels
            want_score = "score" in channels
            want_cluster = "cluster_round" in channels
        if (not want_timer and not want_round and not want_score
                and not want_cluster and not match_identity):
            return None
        self.reread_times.add(key)
        self._alignment_need_round = need_round
        if want_timer:
            self.timer_cadence.interrupt(actual_sec)
            timer = self._read_timer(actual_sec, frame, timer_region, bg)
            round_text = timer.pop("_round_text_obs", None)
            if timer.get("parse_status") not in {"no_region", "not_scheduled"}:
                observation.timer_obs = _merge_timer_reading(observation.timer_obs, timer)
            if round_text:
                observation.round_text_obs = _merge_round_reading(observation.round_text_obs, round_text)
                scheduled_round_text = _merge_round_reading(scheduled_round_text, round_text)
        if want_round and not _round_reading_usable(scheduled_round_text):
            supplement = self._read_round_text(actual_sec, frame, timer_region, _score_regions(bg or {}), required=True)
            if supplement is not None:
                observation.round_text_obs = _merge_round_reading(observation.round_text_obs, supplement)
        if want_score and self.score_channel is not None:
            # 比分补读整段归 ScoreChannel：强制窗、逐侧调度、共识与读源引用都在那里。
            self.score_channel.open_reread_window(reason=reason, recheck=recheck)
            self.score_channel.reread(
                actual_sec, frame, observation, bg=bg, timer_region=timer_region,
                reason=reason, recheck=recheck, same_frame=same_frame,
            )
        if want_cluster and self.score_channel is not None:
            # 补充来源与老路共用同一份 HUD 余额：先前真实调用已扣过，这里只花剩余。
            outcome = self.score_channel.read_cluster_round(
                actual_sec, frame, reason=str(reason or "reread_demand"))
            if outcome is not None:
                observation.cluster_round_obs = outcome.get("round_text_obs")
                observation.cluster_round_trace = {
                    key: deepcopy(value) for key, value in outcome.items()
                    if key not in {"raw", "timer_obs", "round_text_obs"}
                }
                if outcome.get("timer_obs"):
                    # 同次 T 区若还读出 timer：保留原文与来源，各字段独立解析；
                    # 只按现有同帧合并规则并入，不与 Round 绑定成败。
                    observation.timer_obs = _merge_timer_reading(
                        observation.timer_obs, outcome["timer_obs"],
                        adopt=not observation.timer_parsed
                        and outcome["timer_obs"].get("timer_sec") is not None,
                    )
        if self._joint_timer:
            observation.timer_obs = _merge_timer_reading(
                observation.timer_obs, self._joint_timer,
                adopt=self._joint_timer.get("timer_sec") is not None and not observation.timer_parsed,
            )
        observation.timer_read = self._hud_calls_remaining < 4
        if match_identity and self._roster_demo is not None:
            roster = RoundRosterCheck(self._roster_demo, video_round_no=0, demo_round_no=0)
            started = time.perf_counter()
            roster.observe_frame(frame, bg, video_time=actual_sec, budget=self.roster_budget,
                                 padding=self.config.crop_padding, min_confidence=self.roster_min_confidence,
                                 active_alignment_reserve=0)
            diagnostic = roster.diagnostic
            observation.roster_state = deepcopy(diagnostic)
            self.stats.add_seconds("ocr_roster", time.perf_counter() - started)
            self.stats.count("roster_frames")
            self.stats.count("roster_roi_calls", int(diagnostic.get("roi_calls", 0)))
            calls = int(diagnostic.get("variant_inference_calls", 0))
            self.stats.count("actual_calls", calls)
            self.stats.count("variant_inference_calls", calls)
            self.stats.record_read(video_time=actual_sec, channel="roster", trigger="boundary_reread",
                                   roi_source="roster_hud", raw_text=f"slots={diagnostic.get('last_readable_slot_count', 0)}",
                                   parse_status=diagnostic.get("status", "not_checked"),
                                   # 框框表：名单逐次引擎调用（空串与异常也成行）。
                                   attempts=list(diagnostic.get("last_frame_attempts") or []),
                                   reused=False,
                                   votes=False)
        capture_raw_parse(observation)
        return observation

    # ── 主循环 ──
    def iterate(self):
        cap = cv2.VideoCapture(str(self.video_path))
        try:
            cap.set(cv2.CAP_PROP_POS_MSEC, self.start_sec * 1000.0)
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            frame_step_sec = 1.0 / fps if fps > 0 else 0.0
            if not self._duration_recorded and fps > 0:
                frames = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
                if frames > 0:
                    self.stats.video_duration_sec = round(frames / fps, 3)
                self._duration_recorded = True
            decoded_time = self.start_sec - frame_step_sec if fps > 0 else self.start_sec - 0.04
            from sbmachine.perception.c4 import C4VisualTracker
            self._c4_tracker = C4VisualTracker(
                window=int(self.config.c4_config.get("window_frames", 3)),
                min_present=int(self.config.c4_config.get("min_present_frames", 2)),
            )
            timeline = build_timeline(self.start_sec, self.end_sec, interval_sec=self.config.interval_sec)
            for ts, _requires in timeline:
                if ts >= self.end_sec - 1e-5:
                    continue
                observation, decoded_time = self._sample(cap, ts, decoded_time, frame_step_sec)
                yield observation
        finally:
            cap.release()

    # ── 单秒采样 ──
    def _sample(self, cap, ts: float, decoded_time: float, frame_step_sec: float):
        stats = self.stats
        started = time.perf_counter()
        frame = None
        decoded = False
        while decoded_time + 1e-6 < ts:
            decoded = cap.grab()
            if not decoded:
                break
            position_msec = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
            decoded_time = position_msec / 1000.0 if position_msec > 0 else decoded_time + max(frame_step_sec, 0.001)
        if decoded:
            decoded, frame = cap.retrieve()
        if not decoded or frame is None:
            raise RuntimeError(f"P2 无法解码视频帧：{ts:.3f}s")
        stats.add_seconds("decode", time.perf_counter() - started)

        gate_reason = "decode_failed"
        yolo_tags: list[str] = []
        yolo_confidence = 0.0
        yolo_bg: dict | None = None
        timer_region = None
        score_regions: list[dict] = []

        if decoded and frame is not None:
            if self.yolo_enabled and self.detector is not None:
                started = time.perf_counter()
                decision = self.detector.decide(frame)
                stats.add_seconds("yolo", time.perf_counter() - started)
                gate_reason = decision.reason
                yolo_tags = list(decision.tags)
                yolo_confidence = float(decision.confidence)
                yolo_bg = dict(decision.background) if decision.background else None
                if yolo_bg:
                    yolo_bg["time_sec"] = round(ts, 3)
            else:
                gate_reason = "fixed_roi_only"
            timer_region = _first_timer_region(yolo_bg or {})
            score_regions = _score_regions(yolo_bg or {})

        observation = Observation(
            video_sec=float(ts),
            has_frame=bool(decoded and frame is not None),
            gate_reason=gate_reason,
            yolo_tags=yolo_tags,
            yolo_confidence=yolo_confidence,
            yolo_bg=yolo_bg,
            frame_video_sec=float(decoded_time),
        )
        if decoded and frame is not None:
            self._track_layout(ts, timer_region, score_regions, yolo_bg)

        actual_sec = observation.actual_video_sec
        if timer_region is not None:
            self._last_timer_region = (actual_sec, timer_region)
        self._hud_calls_remaining, self._joint_timer = 4, None
        if self.score_channel is not None:
            self.score_channel.reset_call_budget(actual_sec)
        observation.timer_obs = self._read_timer(actual_sec, frame, timer_region, yolo_bg)
        observation.round_text_obs = observation.timer_obs.pop("_round_text_obs", None)
        if not _round_reading_usable(observation.round_text_obs):
            supplement = self._read_round_text(actual_sec, frame, timer_region, score_regions)
            if supplement is not None:
                observation.round_text_obs = _merge_round_reading(observation.round_text_obs, supplement)
        if self._joint_timer:
            observation.timer_obs = _merge_timer_reading(
                observation.timer_obs, self._joint_timer,
                adopt=not observation.timer_parsed and self._joint_timer.get("timer_sec") is not None,
            )
        observation.timer_read = self._hud_calls_remaining < 4
        # 当帧邻框一并传入：timer 框与另一侧比分框用来现算扩边与选行界线。
        # 只传当帧检出（timer_region 来自本帧 YOLO），历史 tracked 框不在此列。
        observation.score_obs = self.score_channel.read(
            actual_sec, frame, score_regions, observation.round_text_obs,
            timer_region=timer_region,
        ) if self.score_channel is not None else None
        observation.pov_obs, observation.pov_reused = self._read_pov(ts, frame, yolo_bg)
        c4_regions = yolo_bg.get("c4_regions") if isinstance(yolo_bg, dict) else None
        observation.c4_obs = self._c4_tracker.update(ts, c4_regions) if self._c4_tracker is not None else None
        observation.roster_state = self._poll_roster(ts, frame, yolo_bg)

        capture_raw_parse(observation)
        if decoded and frame is not None:
            self.memory.push(actual_sec, frame, yolo_bg)
            self._recent_observations.append(observation)
        return observation, decoded_time
