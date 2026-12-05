"""P2 局部固定速率时钟：连续区间内 video↔tick 映射、锚点聚簇与缺读回填。

spec：docs/plan/p2-reload-spec-20261025.md 第 6 节。

实现读取当前 DEM 的有效 tick rate，不做任意斜率拟合；多个候选锚点固定速率
比较偏移一致性，用可信观测的中位偏移抑制整数秒 OCR 误差；冻结、正常回合、
下包后与结算显示分开解释，下包后的读数不参与普通回合锚点，也不因此否定
该局下包前的正常候选。
"""
from __future__ import annotations

from dataclasses import dataclass, field
import statistics

from sbmachine.common import CS2_ROUND_DURATION_SEC


def freeze_end_tick(round_meta: dict) -> int:
    try:
        return int(round_meta.get("freeze_end_tick", round_meta.get("start_tick", 0)))
    except (TypeError, ValueError):
        return int(round_meta.get("start_tick", 0) or 0)


def round_end_tick(round_meta: dict) -> int | None:
    value = round_meta.get("end_tick")
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def bomb_plant_tick(round_meta: dict) -> int | None:
    value = round_meta.get("bomb_planted_tick")
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def timer_implied_tick(round_meta: dict, tick_rate: float, timer_sec: float) -> float:
    """活动回合 timer 读数换算候选锚点 tick（spec §6 公式）。"""
    return float(freeze_end_tick(round_meta)) + (CS2_ROUND_DURATION_SEC - float(timer_sec)) * float(tick_rate)


def classify_tick_phase(round_meta: dict, tick: float) -> str:
    """把一个 tick 对照 DEM 回合阶段：pre_round / in_round / postplant / post_round。

    回合结束优先于下包判断：结算后位置无论是否发生过下包都按 post_round 解释。
    """
    freeze = float(freeze_end_tick(round_meta))
    end = round_end_tick(round_meta)
    plant = bomb_plant_tick(round_meta)
    if tick < freeze:
        return "pre_round"
    if end is not None and tick > end:
        return "post_round"
    if plant is not None and tick >= plant:
        return "postplant"
    return "in_round"


@dataclass
class TimerAnchor:
    video_sec: float
    timer_sec: float
    implied_tick: float
    offset_tick: float  # implied_tick - video_sec × tick_rate


class LocalClock:
    """一条连续区间的固定速率映射；兼容 build_background_info 消费的旧对齐面。

    spec v2 §6.3：``offset_tick`` 是一致锚点的中位偏移，``to_tick``、逆变换与
    导出 mapping 必须表达同一条直线；每次真实读数可经 ``absorb`` 更新锚点
    数量、残差与映射。
    """

    def __init__(
        self,
        *,
        demo_round_no: int,
        round_meta: dict,
        tick_rate: float,
        alignment: str,
        anchor_video_sec: float,
        anchor_tick: float,
        offset_tick: float,
        anchor_count: int,
        residual_median_sec: float,
        round_evidence: str = "timer",
        anchor_offsets: dict[float, float] | None = None,
    ) -> None:
        self.demo_round_no = int(demo_round_no)
        self.round_meta = round_meta
        self.tick_rate = float(tick_rate)
        self.alignment = str(alignment)  # anchored / inferred
        self.anchor_video_sec = float(anchor_video_sec)
        self.anchor_tick = float(anchor_tick)
        self.offset_tick = float(offset_tick)
        self.anchor_count = int(anchor_count)
        self.residual_median_sec = float(residual_median_sec)
        self.round_evidence = str(round_evidence)
        self._anchor_offsets = dict(anchor_offsets or {round(self.anchor_video_sec, 5): float(offset_tick)})
        self.anchor_count = len(self._anchor_offsets)

    def absorb(self, video_sec: float, timer_sec: float) -> None:
        """一次已判明阶段的真实 timer 读数并入锚点集合，重算中位偏移。"""
        implied = timer_implied_tick(self.round_meta, self.tick_rate, timer_sec)
        self._anchor_offsets[round(float(video_sec), 5)] = implied - float(video_sec) * self.tick_rate
        ordered = sorted(self._anchor_offsets.values())
        center = float(statistics.median(ordered))
        residuals = [abs(value - center) / self.tick_rate for value in ordered]
        self.offset_tick = center
        self.anchor_tick = self.anchor_video_sec * self.tick_rate + center
        self.anchor_count = len(ordered)
        self.residual_median_sec = float(statistics.median(residuals))
        if self.anchor_count >= 2:
            self.alignment = "anchored"

    # ── 旧 RoundTimeAlign 兼容面（build_background_info 依赖）──
    @property
    def last_anchor_video_sec(self) -> float:
        return max(self._anchor_offsets)

    @property
    def is_locked(self) -> bool:
        return True

    @property
    def is_frozen(self) -> bool:
        return True

    @property
    def slope_tick_per_sec(self) -> float:
        return self.tick_rate

    def to_tick(self, video_time: float) -> int:
        return int(round(self.anchor_tick + (float(video_time) - self.anchor_video_sec) * self.tick_rate))

    def to_video_time(self, tick: int) -> float:
        return self.anchor_video_sec + (float(tick) - self.anchor_tick) / self.tick_rate

    def relative_sec_for_tick(self, tick: int) -> float:
        return (int(tick) - freeze_end_tick(self.round_meta)) / self.tick_rate

    # ── P2 自有表达 ──
    def delivery_offset(self) -> float:
        """交付视图旧 align_offset 语义：offset = anchor_tick - anchor_video_sec × r。"""
        return self.anchor_tick - self.anchor_video_sec * self.tick_rate

    def as_mapping(self) -> dict:
        return {
            "anchor_video_sec": round(self.anchor_video_sec, 3),
            "anchor_tick": round(self.anchor_tick, 1),
            "tick_rate": round(self.tick_rate, 6),
        }

    def phase_at(self, video_sec: float) -> str:
        return classify_tick_phase(self.round_meta, float(self.to_tick(video_sec)))


class ClockBuilder:
    """为一个候选真实回合收集正常回合 timer 锚点，聚簇尝试固定速率锁定。

    锁定顺序对应 spec §6 表：默认至少 3 个一致观测；放宽到 2 个；局号有可靠
    依据且连续性正常时可接受 1 个建立推断映射（alignment=inferred）。
    """

    def __init__(self, demo_round_no: int, round_meta: dict, tick_rate: float, *, residual_tolerance_sec: float = 2.0) -> None:
        self.demo_round_no = int(demo_round_no)
        self.round_meta = round_meta
        self.tick_rate = float(tick_rate)
        self.residual_tolerance_sec = float(residual_tolerance_sec)
        self.anchors: list[TimerAnchor] = []
        self.dropped: list[TimerAnchor] = []

    def submit(self, video_sec: float, timer_sec: float) -> TimerAnchor:
        implied = timer_implied_tick(self.round_meta, self.tick_rate, timer_sec)
        anchor = TimerAnchor(
            video_sec=float(video_sec),
            timer_sec=float(timer_sec),
            implied_tick=implied,
            offset_tick=implied - float(video_sec) * self.tick_rate,
        )
        self.anchors = [item for item in self.anchors if abs(item.video_sec - anchor.video_sec) > 1e-5]
        self.anchors.append(anchor)
        return anchor

    def drop_before(self, video_sec: float) -> None:
        """冻结倒计时等阶段显示读数不作锚点（spec：冻结/结算分开解释）。"""
        kept: list[TimerAnchor] = []
        for anchor in self.anchors:
            if anchor.video_sec < float(video_sec) - 1e-6:
                self.dropped.append(anchor)
            else:
                kept.append(anchor)
        self.anchors = kept

    def best_cluster(self) -> tuple[list[TimerAnchor], float]:
        """最大一致簇：偏移排序后固定容差窗口内最多锚点的一簇，中心取中位偏移。"""
        if not self.anchors:
            return [], 0.0
        ordered = sorted(self.anchors, key=lambda item: item.offset_tick)
        tolerance = self.residual_tolerance_sec * self.tick_rate
        best: list[TimerAnchor] = []
        best_center = 0.0
        left = 0
        for right in range(len(ordered)):
            while ordered[right].offset_tick - ordered[left].offset_tick > 2.0 * tolerance:
                left += 1
            window = ordered[left:right + 1]
            center = float(statistics.median(item.offset_tick for item in window))
            window = [item for item in window if abs(item.offset_tick - center) <= tolerance]
            if len(window) > len(best):
                best = window
                best_center = float(statistics.median(item.offset_tick for item in window))
        return best, best_center

    def cluster_size(self) -> int:
        return len(self.best_cluster()[0])

    def try_lock(self, min_anchors: int, *, alignment: str, round_evidence: str) -> LocalClock | None:
        cluster, center = self.best_cluster()
        if len(cluster) < max(1, int(min_anchors)):
            return None
        representative = min(cluster, key=lambda item: abs(item.offset_tick - center))
        residuals = [abs(item.offset_tick - center) / self.tick_rate for item in cluster]
        # spec v2 §6.3：实际映射使用中位偏移——anchor_tick 由中位偏移反推，
        # 保证 to_tick / align_offset / mapping 是同一条直线。
        return LocalClock(
            demo_round_no=self.demo_round_no,
            round_meta=self.round_meta,
            tick_rate=self.tick_rate,
            alignment=alignment,
            anchor_video_sec=representative.video_sec,
            anchor_tick=representative.video_sec * self.tick_rate + center,
            offset_tick=center,
            anchor_count=len(cluster),
            residual_median_sec=float(statistics.median(residuals)),
            round_evidence=round_evidence,
            anchor_offsets={round(item.video_sec, 5): item.offset_tick for item in cluster},
        )


@dataclass
class RoundTables:
    """DEM 整表的局前/局后双侧比分与阶段索引（MVP 214aff2 移植）。

    总和只作粗候选：``12:16`` 与 ``14:14`` 总和相同、含义不同，必须比较两侧
    数字。局前比分由 ``ct_score/t_score/winner`` 推出（无需改 DEM 解析器）。
    """

    during_sum: dict[int, int] = field(default_factory=dict)
    after_sum: dict[int, int] = field(default_factory=dict)
    rounds_ordered: list[int] = field(default_factory=list)
    before_pair: dict[int, tuple[int, int]] = field(default_factory=dict)
    after_pair: dict[int, tuple[int, int]] = field(default_factory=dict)

    @classmethod
    def build(cls, demo_rounds: list[dict]) -> "RoundTables":
        tables = cls()
        previous_after: int | None = None
        for round_meta in demo_rounds or []:
            try:
                round_no = int(round_meta.get("round_no", 0))
            except (TypeError, ValueError):
                continue
            if round_no <= 0:
                continue
            tables.rounds_ordered.append(round_no)
            ct, t = round_meta.get("ct_score"), round_meta.get("t_score")
            has_scores = (
                isinstance(ct, (int, float)) and not isinstance(ct, bool)
                and isinstance(t, (int, float)) and not isinstance(t, bool)
            )
            if has_scores:
                tables.after_sum[round_no] = int(ct) + int(t)
                tables.after_pair[round_no] = (int(ct), int(t))
                winner = str(round_meta.get("winner") or "").upper()
                if winner in {"CT", "T"}:
                    tables.before_pair[round_no] = (
                        max(0, int(ct) - int(winner == "CT")),
                        max(0, int(t) - int(winner == "T")),
                    )
            # 第一局进行中显示 0:0；之后每局进行中显示上一局的结束总和。
            tables.during_sum[round_no] = previous_after if previous_after is not None else 0
            previous_after = tables.after_sum.get(round_no)
        return tables

    def rounds_for_observed_sum(self, observed_sum: int, *, settled: bool = False) -> list[int]:
        table = self.after_sum if settled else self.during_sum
        return [round_no for round_no, total in table.items() if total == int(observed_sum)]

    def interpret(self, observed_sum: int) -> dict[str, list[int]]:
        """一个屏幕比分总和的两种解释（spec v2 §6.1）。

        ``during``：本局进行中显示（= 上一局结束总和，首局为 0）；
        ``after``：某局结算后显示（= 该局结束总和）。两者可能同时命中
        不同的回合——交界显示由递减 timer 与阶段进一步解决，不永久"总和加一"。
        总和只产生粗候选：真正采纳还要看双侧比分是否相符（见 ``match_pair``）。
        """
        return {
            "during": self.rounds_for_observed_sum(observed_sum, settled=False),
            "after": self.rounds_for_observed_sum(observed_sum, settled=True),
        }

    def match_pair(self, left: int, right: int, *, settled: bool = False) -> dict[str, list[int]]:
        """双侧比分与 DEM 局前/局后比分比较；朝向未知时左右两种对应都比。

        画面左右不等于 CT/T：有可靠队伍对应关系时按对应关系比较，否则两种
        方向都算候选，绝不把不匹配的 OCR 数字改成 DEM 数字。
        """
        observed = (int(left), int(right))
        swapped = (int(right), int(left))
        table = self.after_pair if settled else self.before_pair
        exact = [round_no for round_no, pair in table.items() if pair in (observed, swapped)]
        reversed_only = [round_no for round_no in exact
                         if table.get(round_no) == swapped and swapped != observed]
        return {"exact": exact, "orientation_reversed": reversed_only}

    def interpret_pair(self, left: int, right: int, *, settled: bool | None = None) -> dict:
        """双侧比分的完整解释：先按局前/局后精确匹配，再退回总和粗候选。

        ``settled`` 未知（None）时两种表都参与精确匹配，阶段不清保留两种解释。
        """
        if settled is None:
            exact = sorted(set(self.match_pair(left, right, settled=False)["exact"])
                           | set(self.match_pair(left, right, settled=True)["exact"]))
            reversed_only = [no for no in exact
                             if self.match_pair(left, right, settled=False)["orientation_reversed"]
                             or self.match_pair(left, right, settled=True)["orientation_reversed"]]
        else:
            matched = self.match_pair(left, right, settled=settled)
            exact, reversed_only = matched["exact"], matched["orientation_reversed"]
        total = int(left) + int(right)
        coarse = self.interpret(total)
        return {
            "pair_exact": exact,
            "pair_reversed": sorted(set(reversed_only)),
            "during": coarse["during"],
            "after": coarse["after"],
            "observed_pair": [int(left), int(right)],
        }

    def phase_pair_candidates(self, left: int, right: int, phase: str) -> dict:
        """按阶段选择该比对应比对局前还是局后；阶段不清时两者都给。

        返回结构与 ``interpret_pair`` 完全一致（``pair_exact`` / ``pair_reversed`` /
        ``during`` / ``after`` / ``observed_pair``）：阶段明确与否，调用方都用同一套
        键名读取，不再因阶段分支拿不到 ``pair_exact``。
        """
        coarse = self.interpret(int(left) + int(right))
        if phase == "post_round":
            matched = self.match_pair(left, right, settled=True)
            exact, reversed_only = matched["exact"], matched["orientation_reversed"]
        elif phase in {"in_round", "pre_round", "postplant"}:
            matched = self.match_pair(left, right, settled=False)
            exact, reversed_only = matched["exact"], matched["orientation_reversed"]
        else:
            before = self.match_pair(left, right, settled=False)
            after = self.match_pair(left, right, settled=True)
            exact = sorted(set(before["exact"]) | set(after["exact"]))
            reversed_only = list(before["orientation_reversed"]) + list(after["orientation_reversed"])
        return {
            "pair_exact": exact,
            "pair_reversed": sorted(set(reversed_only)),
            "during": coarse["during"],
            "after": coarse["after"],
            "observed_pair": [int(left), int(right)],
        }
