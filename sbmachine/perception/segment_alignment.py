"""P2 对齐器共用基底：数据类、观测前奏、gap/roster 追踪、run 封口与重放收束。

两条线共用本文件的类与函数。清单模式的强制对齐在
`sbmachine.perception.manual_alignment.ManualAligner`；自动线的局号推断与身份
解释在 `sbmachine.perception.auto_line.aligner.AutoAligner`（实验性、不稳定）。

身份和时间质量分开保存；跳切只由不同实际帧上的一致解释确认。补读回到
原视频位置，历史上下文传值，外场和回放不推进目标比赛进度。
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field

from sbmachine.perception.clock import ClockBuilder, LocalClock, RoundTables, timer_implied_tick
from sbmachine.perception.hud_ocr import merge_round_readings
from sbmachine.perception.observation_sampling import restore_raw_parse


@dataclass
class AlignmentConfig:
    interval_sec: float = 1.0
    residual_tolerance_sec: float = 2.0
    lock_min_samples: int = 3
    jump_backward_sec: float = 5.0
    jump_forward_sec: float = 8.0
    raw_backward_tolerance_sec: float = 3.0
    raw_increase_tolerance_sec: float = 3.0
    reset_low_sec: float = 10.0
    reset_high_sec: float = 100.0
    reset_confirm_samples: int = 3
    reset_gap_sec: float = 6.0
    freeze_countdown_max_sec: float = 25.0
    late_round_reset_min_elapsed_sec: float = 50.0
    boundary_confirm_samples: int = 2
    boundary_window_sec: float = 4.0
    gap_open_after_sec: float = 3.0
    foreign_recheck_interval_sec: float = 15.0
    max_candidate_rounds: int = 8
    max_rereads_per_suspicion: int = 4
    relocate_after_conflicts: int = 4
    finalize_max_rereads: int = 8
    # 正向连续性证据：独立直播钟有限外推上限（25 秒为统一上限，非可调阈值）。
    live_clock_extrapolation_max_sec: float = 25.0


@dataclass
class SegmentSeed:
    source_segment_no: int
    candidates: list[int] = field(default_factory=list)
    sources: dict[int, str] = field(default_factory=dict)
    legacy_offset: float | None = None

    def describe(self, round_no: int) -> str:
        return self.sources.get(round_no, "seed")


def seed_round_candidates(*, source_segment_no, duration_hint, duration_offset, demo_rounds, confirmed_round):
    existing = sorted({int(number) for number in demo_rounds if int(number) > 0})
    seed = SegmentSeed(source_segment_no, legacy_offset=duration_offset)
    proposals = [(duration_hint, "duration_dp"), (confirmed_round, "confirmed_progress_adjacent")]
    if confirmed_round is not None:
        proposals.append((confirmed_round + 1, "confirmed_progress_adjacent"))
    proposals.extend((number, "demo_table_fallback") for number in existing)
    for number, source in proposals:
        if number in existing and number not in seed.candidates:
            seed.candidates.append(int(number))
            seed.sources[int(number)] = source
    return seed


@dataclass
class ConfirmedProgress:
    round_no: int | None = None
    tick: int | None = None
    video_sec: float | None = None
    source: str = ""

    def update(self, round_no: int, tick: int, video_sec: float, source: str) -> None:
        if self.round_no is not None and (round_no < self.round_no or (
            round_no == self.round_no and self.tick is not None and tick < self.tick
        )):
            return
        self.round_no, self.tick = int(round_no), int(tick)
        self.video_sec, self.source = float(video_sec), str(source)

    def is_backward(self, round_no: int, tick: int, *, tolerance_ticks: int = 0) -> bool:
        return self.round_no is not None and (round_no < self.round_no or (
            round_no == self.round_no and self.tick is not None and tick < self.tick - tolerance_ticks
        ))


@dataclass
class AlignmentContext:
    confirmed_progress: ConfirmedProgress = field(default_factory=ConfirmedProgress)
    playback_state: str = "tracking"
    replay_return_position: ConfirmedProgress | None = None
    match_state: str = "not_checked"
    # D2/D3：HUD 显示方式（unknown/round_text/first_to）。first_to 只是皮肤
    # 提示，不是局号或加时的证明；跨粗片继承，避免新局重复寻找不存在的 Round。
    round_display_mode: str = "unknown"
    competition_rules: dict = field(default_factory=dict)
    overtime_bases: dict[int, dict] = field(default_factory=dict)
    # ⑥ 第四刀：已采纳 inferred 身份的最后位置（局号 → (video_sec, tick)）。
    # 跨粗片继承，用来判断"该局是否已被自己确认过的边界走完"，避免同一个
    # inferred 钟被一段段向后无限延续。
    inferred_positions: dict = field(default_factory=dict)
    # 上一粗段收尾处那条回放的后向依据（结束时刻＋证明）。新粗段开场的 run 只有在
    # 时间上紧接它、且自己没有合格身份时，才可据此继承回放；回放态本身不是默认值。
    replay_last_evidence: dict | None = None

    def snapshot(self) -> AlignmentContext:
        return deepcopy(self)


@dataclass
class Suspicion:
    kind: str
    video_sec: float
    target_round: int | None = None
    detail: dict = field(default_factory=dict)
    observations: dict[float, object] = field(default_factory=dict)
    # ⑦ 疑点更新：后续有效读数对这条疑点的最新裁定（"support"／"updated"），
    # 与只增不减的 ``observations`` 分开。旧实现只在 kind 改变时往
    # ``contradictions`` 追加，一致的后续读数既不支持也不撤销，疑点会一直挂着。
    verdict: str | None = None
    verdict_sec: float | None = None
    # ⑦ 疑点更新：类别不同的后续有效读数连同观测对象一起留档（秒 → (kind, obs)），
    # 用于在同类读数成串时更新疑点类别，而不是只留一行 ``contradictions`` 文本。
    conflicts: dict = field(default_factory=dict)
    # 本次冲突范围内的实际支持事实（统一资格与薄适配共用同一份收集结果）。
    support_collection: dict = field(default_factory=dict)
    rereads: int = 0


@dataclass
class RunState:
    start_video_sec: float
    observations: list = field(default_factory=list)
    first_to_pending: bool = False
    clock: LocalClock | None = None
    demo_round_no: int | None = None
    builders: dict[int, ClockBuilder] = field(default_factory=dict)
    round_evidence: str = ""
    # 身份证据实际来自哪条读取路径（round_text / cluster_round_text / score_pair …）。
    # 只作留痕：策略判断仍用上面的摘要字段，避免新来源名改变既有优先级语义。
    round_evidence_channel: str = ""
    round_status: str = "unresolved"
    strong_round: int | None = None
    score_interpretations: dict | None = None
    score_conflicts: list[dict] = field(default_factory=list)
    round_text_notes: list[dict] = field(default_factory=list)
    correction_frames: dict[int, set[float]] = field(default_factory=dict)
    direct_round_frames: dict[int, dict[float, dict]] = field(default_factory=dict)
    round_identity_frames: dict[int, dict[float, dict]] = field(default_factory=dict)
    round_identity_history: list[dict] = field(default_factory=list)
    score_requested: bool = False
    candidates_extended: bool = False
    classified: str | None = None
    reason: str = ""
    suspicion: Suspicion | None = None
    last_timer: tuple[float, float] | None = None
    last_good_sec: float | None = None
    last_identity_sec: float | None = None
    end_video_sec: float | None = None
    return_observations: dict[float, object] = field(default_factory=dict)
    identity_conflict: bool = False
    score_signature: tuple | None = None
    # ⑥ 第五刀片 2：本 run 内因"过时／边界矛盾"被拒的候选（局号 → 原因）。
    # 最高档候选被这样拒掉后，后续候选不能仅凭 seed 顺序顺次接替身份。
    rejected_succession: dict = field(default_factory=dict)
    succession_reread_requested: bool = False
    # ⑥ 第五刀片 4：First to 新阶段里，比分解指向某局的独立帧时刻集合。
    # 只有来自多帧（≥2 个不同时刻）的同一指向才算"独立帧佐证"。
    score_target_frames: dict = field(default_factory=dict)
    first_to_sec: float | None = None
    # ⑥ 第六刀片 2：本 run 实际读到的双侧比分（秒 → (left, right)）。后续阶段
    # 解释要用它重判先前仅由局后命中建立的身份，不必等下一次完整比分 OCR。
    # 只在读序里累积，不因窗口滑动丢掉仍能解释本段身份的读数。
    score_pair_reads: dict = field(default_factory=dict)
    # ⑥ 第六刀片 2：只被局后表命中过、从未被局前（活动期）表支持的局。身份若
    # 只由这类读数建立，后续活动期解释就能撤销它。
    settled_score_rounds: set = field(default_factory=set)
    # 跳局候选保留原比分和首次出现位置；只有独立旁证才能解除。
    score_jump_pending: dict | None = None
    # 只记录已通过原比分共识的状态变化，重复静止帧不产生新状态。
    score_states: list[dict] = field(default_factory=list)
    score_jump_conflicts: list[dict] = field(default_factory=list)
    identity_bases: list[dict] = field(default_factory=list)
    # 当前采纳的身份依据（含来源、时刻与作用范围）；标签只是它的摘要。
    identity_basis: dict | None = None
    last_qualification: dict | None = None
    # 本 run 实际产出过的因果进度事件（身份+位置均合格时才写；不从最终区间倒推）。
    progress_events: list[dict] = field(default_factory=list)
    # 进入回放时的返回参照（来自合格 causal 进度，不从最终回填区间创建）。
    replay_reference: dict | None = None
    # 身份首次过复核的时刻（局号 → 秒）：只在第一次 qualified 时写，之后依据记录
    # 被替换也不漂移。判回放所用身份必须在区间结束前已过复核。
    identity_first_qualified: dict = field(default_factory=dict)
    # 回放审计结论：本 run 判回放所依据的后向证据；不靠全场状态。
    replay_proof: dict | None = None
    # 由回放改判后的交付依据（沿连续性交主线，或证据不足落不确定）。
    delivery_basis: dict | None = None
    # 同类复核留痕去重键（同一 run 内同一结论只写一次）。
    noted_reviews: dict = field(default_factory=dict)
    # 补充 Round 来源实际读到并采纳的帧（局号 → 帧时刻 → 记录）。它与老路
    # 的 direct_round_frames 分开记：不同读取路径不能互相充作对方的实际帧。
    cluster_round_frames: dict = field(default_factory=dict)
    review_generation: int = 0
    input_revision: int = 0
    live_clock_conflict: list | None = None
    live_clock_support_count: int = 0
    # 首轮缺独立线时挂待复核，收集完成后在定案前复判。
    live_clock_review: dict | None = None


@dataclass
class SealedInterval:
    segment_id: int
    source_segment_no: int
    start_sec: float
    end_sec: float
    demo_round_no: int | None
    playback: str
    alignment: str
    mapping: dict | None
    reason: str
    round_status: str = "unresolved"
    delivery_round_no: int | None = None
    clock: LocalClock | None = None
    observations: list = field(default_factory=list)
    evidence: dict = field(default_factory=dict)
    diagnostics: dict | None = None

    def to_list_json(self, *, debug: bool = True) -> dict:
        payload = {
            "segment_id": self.segment_id, "source_segment_no": self.source_segment_no,
            "start_sec": round(self.start_sec, 3), "end_sec": round(self.end_sec, 3),
            "demo_round_no": self.demo_round_no, "round_status": self.round_status,
            "playback": self.playback, "alignment": self.alignment,
            "reason": self.reason,
        }
        if self.delivery_round_no is not None:
            payload["delivery_round_no"] = self.delivery_round_no
        if not debug:
            return payload
        payload["mapping"] = self.mapping
        if self.evidence:
            payload["evidence"] = self.evidence
        if self.diagnostics:
            payload["diagnostics"] = self.diagnostics
        return payload


def observation_time(obs) -> float:
    value = getattr(obs, "frame_video_sec", None)
    return float(obs.video_sec if value is None else value)


def _timer_usable(obs) -> bool:
    timer = obs.timer_obs or {}
    return (timer.get("parse_status") == "parsed" and timer.get("timer_sec") is not None
            and float(timer.get("ocr_confidence", 1.0)) >= float(timer.get("min_confidence", 0.35)))


class FinalizeObserver:
    """补读在重放前合并，重放判断不再打开模型。"""

    def reset_channels_for_run(self, video_sec):
        pass

    def arm_roster(self, demo, **kwargs):
        pass

    def roster_rearm(self, **kwargs):
        pass

    def set_alignment_needs(self, **kwargs):
        pass


def choose_finalize_timestamps(observations, *, max_timestamps, interval_sec, intervals=None):
    if max_timestamps <= 0 or not observations:
        return []
    pending = [item for item in (intervals or []) if item.playback == "uncertain"
               or item.evidence.get("pending_suspicion") or item.evidence.get("score_jump_pending")]
    candidates = [obs for obs in observations if obs.has_frame and (
        not intervals or any(item.start_sec <= observation_time(obs) < item.end_sec for item in pending))]
    if not candidates:
        return []
    failures = [obs for obs in candidates if not _timer_usable(obs) or (obs.round_text_obs or {}).get("parse_status") == "conflict"]
    selected = sorted(failures or candidates, key=observation_time)
    if len(selected) <= max_timestamps:
        return list(dict.fromkeys(observation_time(obs) for obs in selected))
    indices = [round(index * (len(selected) - 1) / max(1, max_timestamps - 1)) for index in range(max_timestamps)]
    return list(dict.fromkeys(observation_time(selected[index]) for index in indices))


_SCORE_STATUS_RANK = {"accepted_for_alignment": 3, "pending_votes": 2,
                      "conflict": 1, "incomplete": 0}


def _score_rank(score) -> tuple[int, int]:
    if not isinstance(score, dict):
        return (0, 0)
    complete = all(isinstance(score.get(side), dict)
                   and score[side].get("value") is not None
                   for side in ("left", "right"))
    return (1 if complete else 0, _SCORE_STATUS_RANK.get(score.get("pair_status"), 0))


def _merged_refs(*groups) -> list:
    """同刻合并只并集实际读数引用，不生成新票、不洗掉复用标记。"""
    merged: dict[str, dict] = {}
    for refs in groups:
        for ref in refs or []:
            if not isinstance(ref, dict) or not ref.get("read_id"):
                continue
            previous = merged.get(str(ref["read_id"]))
            merged[str(ref["read_id"])] = deepcopy(ref)
            if previous and previous.get("is_reused"):
                merged[str(ref["read_id"])]["is_reused"] = True
    return list(merged.values())


def _merge_score_observations(first, second):
    """同刻两份比分读数逐侧合并：成色高者为底，缺侧从另一份同刻读数
    补齐（同帧异读、逐侧独立成立）。拼出的完整对没经过共识，状态只
    记 pending_votes，不冒充已采纳；共识快照与引用同步保留。"""
    if _score_rank(second) > _score_rank(first):
        first, second = second, first
    if not isinstance(first, dict):
        return second if isinstance(second, dict) else first
    merged = deepcopy(first)
    if isinstance(second, dict):
        stitched = False
        for side in ("left", "right"):
            current = merged.get(side)
            if not (isinstance(current, dict) and current.get("value") is not None):
                other = second.get(side)
                if isinstance(other, dict) and other.get("value") is not None:
                    merged[side] = deepcopy(other)
                    stitched = True
        merged["read_refs"] = _merged_refs(merged.get("read_refs"), second.get("read_refs"),
                                           *[merged.get(side, {}).get("read_refs")
                                             for side in ("left", "right")
                                             if isinstance(merged.get(side), dict)])
        if merged.get("consensus_evidence") is None or stitched:
            # 拼出的对没有经过原共识：不继承旧快照，也不新造一份。
            merged["consensus_evidence"] = (None if stitched
                                            else deepcopy(second.get("consensus_evidence")))
        if stitched and _score_rank(merged)[0] == 1 and merged.get("pair_status") != "accepted_for_alignment":
            merged["pair_status"] = "pending_votes"
    return merged


def merge_observations(observations):
    merged = {}
    for source in observations:
        obs = deepcopy(source)
        if obs.round_text_obs is not None:
            obs.round_text_obs.pop("identity_resolution", None)
        key = round(observation_time(obs), 5)
        if key in merged:
            previous = merged[key]
            if not _timer_usable(obs) and _timer_usable(previous):
                obs.timer_obs = previous.timer_obs
            current_round = obs.round_text_obs or {}
            previous_round = previous.round_text_obs or {}
            obs.round_text_obs = merge_round_readings([previous_round, current_round]) if current_round else previous_round or None
            if obs.round_text_obs is not None:
                # 合并语义可能丢掉顶层引用：这里按实际 read_id 并集补齐。
                obs.round_text_obs["read_refs"] = _merged_refs(
                    previous_round.get("read_refs"), current_round.get("read_refs"))
            obs.score_obs = _merge_score_observations(previous.score_obs, obs.score_obs)
            # 补充来源读数与老路读数并存：谁有值留谁，两者都有就留已合并的
            # 那一份来源记录——不互相覆盖，也不把新读数洗成老路原读数。
            if obs.cluster_round_obs is None and previous.cluster_round_obs is not None:
                obs.cluster_round_obs = deepcopy(previous.cluster_round_obs)
            if not obs.cluster_round_trace and previous.cluster_round_trace:
                obs.cluster_round_trace = deepcopy(previous.cluster_round_trace)
            if not obs.yolo_bg:
                obs.yolo_bg = previous.yolo_bg
            if not obs.roster_state:
                obs.roster_state = previous.roster_state
        obs.tick, obs.time_source = None, "inferred"
        if _timer_usable(obs):
            obs.timer_obs["alignment_status"] = "pending"
        obs.timer_obs.pop("phase_display", None)
        merged[key] = obs
    return [merged[key] for key in sorted(merged)]


def _restore_raw_observations(observations):
    """重放前把每份观测还原到原始解析；缺快照如实降级，不从对齐结果反推。"""
    restored = []
    for source in observations:
        obs = deepcopy(source)
        if not restore_raw_parse(obs):
            # 无原解析快照：只保留其他通道来源（比分引用等），不带对齐派生值。
            timer = obs.timer_obs or {}
            if timer.get("alignment_status") in {"accepted", "state_rejected"} \
                    or timer.get("correction_confirmed"):
                obs.timer_obs = {key: value for key, value in timer.items()
                                 if key in {"read_refs", "min_confidence", "roi_source"}}
                obs.timer_obs["parse_status"] = "raw_parse_unavailable"
                obs.timer_obs["timer_sec"] = None
            reading = obs.round_text_obs or {}
            if reading.get("identity_resolution"):
                obs.round_text_obs = None
        restored.append(obs)
    return restored


def finalize_pending_segment(*, source_segment_no, start_sec, end_sec, observations, seed_candidates,
                             seed_sources, legacy_offset, demo, config, interval_id_counter,
                             entry_context, intervals=None, observer=None, allow_rereads=True,
                             aligner_cls, aligner_kwargs=None, demand_plan=None, cluster_rereads=None):
    """共享重放入口：补读后还原原解析、合并同刻读数、再交对齐器重放一遍。

    补读需求与补充来源的执行由调用方按线路注入：`demand_plan` 给出补读需求
    队列（自动线的队列含比分需求，C6），`cluster_rereads` 执行补充 Round 来源
    的补读（C5）。清单线两处都不传，整段补读不执行——与拆分前清单模式
    跳过补读分支的行为等价。重放本身用无模型的重放观察者，
    因此补读之外的读取不会在重放里打开第二模型。
    """
    merged = list(observations)
    if allow_rereads and observer is not None and demand_plan is not None:
        spent = len(observer.reread_times)
        allowance = max(0, config.finalize_max_rereads - spent)
        demands = demand_plan(observations, max_timestamps=allowance,
                              interval_sec=config.interval_sec, intervals=intervals)
        for sec, channels, reason, recheck in demands:
            if len(observer.reread_times) - spent >= allowance:
                break
            original = next((obs for obs in observations if abs(observation_time(obs) - sec) <= 1e-5), None)
            if channels is None:
                reading = observer.reread_observation(sec, original=original)
            else:
                reading = observer.reread_observation(sec, original=original, channels=channels,
                                                      reason=reason, recheck=recheck)
            if reading is not None:
                merged.append(reading)
        if cluster_rereads is not None:
            cluster_rereads(merged, observations=observations, intervals=intervals,
                            allowance=allowance, spent=spent, observer=observer)
    # 先从原解析快照还原待重放材料，再合并；缺快照的旧观测不拿对齐修订值冒充原读数。
    merged = _restore_raw_observations(merged)
    observations[:] = merge_observations(merged)
    aligner_params = {
        "source_segment_no": source_segment_no, "start_sec": start_sec, "end_sec": end_sec,
        "seed": SegmentSeed(source_segment_no, list(seed_candidates), dict(seed_sources), legacy_offset),
        "demo": demo, "entry_context": entry_context, "observer": FinalizeObserver(),
        "config": config, "interval_id_counter": interval_id_counter,
    }
    aligner_params.update(aligner_kwargs or {})
    aligner = aligner_cls(**aligner_params)
    for obs in observations:
        aligner.observe(obs)
    updated = aligner.finish()
    for interval in updated:
        interval.diagnostics = {"ui_gaps": aligner.gap_diagnostics(), "alignment_notes": aligner.alignment_notes()}
    return updated, aligner.exit_context


class SegmentAligner:
    """两条对齐器共用的基底：观测前奏、gap/roster 追踪、run 封口与重放收束。

    只放两条线都会执行的方法。两个子类各实现 `_observe_segment` 与
    `_finish_segment`；开局身份由 `_init_run_identity` 承接，清单线写人工局号，
    自动线的沿用与注记留在封存子类内。
    """

    def __init__(self, *, source_segment_no, start_sec, end_sec, seed, demo, observer,
                 config, interval_id_counter, entry_context=None, progress=None) -> None:
        self.source_segment_no = int(source_segment_no)
        self.start_sec, self.end_sec = float(start_sec), float(end_sec)
        self.seed, self.demo, self.observer, self.config = seed, demo, observer, config
        self.context = entry_context.snapshot() if entry_context is not None else AlignmentContext(
            confirmed_progress=deepcopy(progress) if progress is not None else ConfirmedProgress())
        self._entry_context = self.context.snapshot()
        self.progress = self.context.confirmed_progress
        self.tables = RoundTables.build(demo.rounds if demo is not None else [])
        self._demo_round_set = set(self.tables.rounds_ordered)
        self._real_rounds_ordered = sorted({int(item) for item in self.tables.rounds_ordered
                                            if int((self._round_meta(item) or {}).get("end_tick") or 0) > 0})
        self._interval_id_counter = interval_id_counter
        self._runs, self._carry = [], []
        self._all_observations = {}
        self._competition_rules = deepcopy(self.context.competition_rules or {})
        self._ui_gaps, self._gap_samples, self._notes = [], [], []
        self._gap_start = None
        self._foreign_recheck_due = self.start_sec
        self._run = RunState(self.start_sec, classified=(
            "foreign" if self.context.match_state == "foreign_match" else
            "replay" if self.context.playback_state == "replay" else None))
        self._init_run_identity()
        self._stamp_replay_reference(self._run)
        observer.reset_channels_for_run(self.start_sec)
        observer.arm_roster(demo, video_round_no=self.source_segment_no, demo_round_no=None)

    def _init_run_identity(self) -> None:
        """开局身份：清单线写人工局号与 manual_selection 依据，自动线不写。"""

    def _stamp_replay_reference(self, run) -> None:
        """任何一条路把 run 标成回放时，把当时的返回参照记到 run 上（留痕，不作判据）。"""
        reference = self.context.replay_return_position
        if run.classified == "replay" and run.replay_reference is None and reference is not None:
            run.replay_reference = deepcopy(reference.__dict__)

    @property
    def exit_context(self) -> AlignmentContext:
        return self.context.snapshot()

    def observations(self) -> list:
        return [self._all_observations[key] for key in sorted(self._all_observations)]

    def _round_meta(self, round_no):
        return self.demo.round_by_no(int(round_no)) if self.demo is not None else None

    def observe(self, obs) -> None:
        sec = observation_time(obs)
        if not self.start_sec - 1e-5 <= sec < self.end_sec:
            return
        self._all_observations[round(sec, 5)] = obs
        obs.tick, obs.time_source = None, "inferred"
        self._run.observations.append(obs)
        self._track_gap(obs)
        self._track_roster(obs)
        self._observe_segment(obs, sec)

    def _observe_segment(self, obs, sec) -> None:
        raise NotImplementedError

    def _track_gap(self, obs):
        if obs.has_frame and obs.gate_reason == "no_ui_yolo_signal":
            if self._gap_start is None:
                self._gap_start = observation_time(obs)
            obs.in_gap = True
            self._gap_samples.append({"video_sec": observation_time(obs), "route_reason": obs.gate_reason,
                                      "had_regions": bool((obs.yolo_bg or {}).get("regions"))})
        elif self._gap_start is not None:
            self._close_gap(observation_time(obs), recovered=True)

    def _close_gap(self, sec, *, recovered):
        if self._gap_start is None:
            return
        self._ui_gaps.append({"start_sec": self._gap_start, "end_sec": sec, "sample_count": len(self._gap_samples),
                              "samples": self._gap_samples, "reasons": ["no_ui_yolo_signal"],
                              "long_gap": sec - self._gap_start >= self.config.gap_open_after_sec,
                              "resolved": "recovered" if recovered else "open_at_boundary"})
        self._gap_start, self._gap_samples = None, []

    def _track_roster(self, obs):
        status = (obs.roster_state or {}).get("status", self.context.match_state)
        if status not in {"passed", "foreign_match"}:
            return
        was_foreign = self.context.match_state == "foreign_match"
        self.context.match_state = status
        sec = observation_time(obs)
        if status == "foreign_match":
            if not was_foreign or self._run.classified != "foreign":
                low, high = self._locate_match_boundary(obs, "passed")
                if not any((reading.roster_state or {}).get("status") == "passed"
                           for reading in self._all_observations.values()):
                    self.context = self._entry_context.snapshot()
                    self.progress = self.context.confirmed_progress
                    self.context.match_state = "foreign_match"
                    for previous in self._runs:
                        previous.classified = "foreign"
                    low = high = self._run.start_video_sec
                self._seal_run(low)
                if high > low + 1e-5:
                    self._new_run(low, classified="uncertain", reason="match_identity_boundary")
                    self._seal_run(high)
                self._new_run(high, classified="foreign", reason="foreign_match_roster")
            if sec >= self._foreign_recheck_due:
                self.observer.roster_rearm(video_round_no=self.source_segment_no, demo_round_no=None, force=True)
                self._foreign_recheck_due = sec + self.config.foreign_recheck_interval_sec
        elif was_foreign:
            low, high = self._locate_match_boundary(obs, "foreign_match")
            self._seal_run(low)
            if high > low + 1e-5:
                self._new_run(low, classified="uncertain", reason="match_identity_boundary")
                self._seal_run(high)
            self._new_run(high, classified="replay" if self.context.playback_state == "replay" else None,
                          reason="reanchored_after_foreign")

    def _locate_match_boundary(self, obs, previous_status):
        right = observation_time(obs)
        run = self._run
        prior = [reading for reading in run.observations if observation_time(reading) < right
                 and (reading.roster_state or {}).get("status") == previous_status]
        if not prior:
            return right, right
        left = max(observation_time(reading) for reading in prior)
        reread = getattr(self.observer, "reread_observation", None)
        attempts = 0
        while right - left > self.config.interval_sec + 0.05 and attempts < self.config.max_rereads_per_suspicion:
            existing = [reading for reading in run.observations if left < observation_time(reading) < right
                        and (reading.roster_state or {}).get("status") in {"passed", "foreign_match"}]
            reading = min(existing, key=lambda reading: abs(observation_time(reading) - (left + right) / 2)) if existing else None
            if reading is None:
                if reread is None:
                    break
                reading = reread((left + right) / 2, match_identity=True)
                attempts += 1
            if reading is None:
                break
            sec = observation_time(reading)
            status = (reading.roster_state or {}).get("status")
            if not left < sec < right or status not in {"passed", "foreign_match"}:
                break
            self._all_observations[round(sec, 5)] = reading
            if reading not in run.observations:
                run.observations.append(reading)
            if status == previous_status:
                left = sec
            else:
                right = sec
        self._notes.append({"transition": "match_identity_boundary", "uncertain_range": [left, right]})
        return (right, right) if right - left <= self.config.interval_sec + 0.05 else (left, right)

    def _confirm_timer_correction(self, obs, run):
        timer = obs.timer_obs or {}
        if timer.get("timer_sec") is not None or not timer.get("correction") or run.strong_round is None:
            return
        candidates = timer.get("candidate_timer_secs", [])
        if len(candidates) != 1:
            return
        sec = observation_time(obs)
        value = float(candidates[0])
        offset = timer_implied_tick(self._round_meta(run.strong_round), self.demo.tick_rate, value) - sec * self.demo.tick_rate
        support = []
        for previous in run.observations:
            previous_sec = observation_time(previous)
            if abs(previous_sec - sec) <= 1e-5:
                continue
            previous_timer = previous.timer_obs or {}
            previous_values = ([previous_timer["timer_sec"]] if _timer_usable(previous)
                               else previous_timer.get("candidate_timer_secs", []) if previous_timer.get("correction") else [])
            if len(previous_values) != 1:
                continue
            other = timer_implied_tick(self._round_meta(run.strong_round), self.demo.tick_rate, float(previous_values[0])) - previous_sec * self.demo.tick_rate
            if abs(other - offset) / self.demo.tick_rate <= self.config.residual_tolerance_sec:
                support.append(previous)
        if not support:
            return
        for reading in [obs, *support]:
            parsed = reading.timer_obs
            if parsed.get("timer_sec") is None:
                adopted = int(parsed["candidate_timer_secs"][0])
                parsed.update(timer_sec=adopted, normalized=f"{adopted // 60}:{adopted % 60:02d}",
                              value=f"{adopted // 60}:{adopted % 60:02d}", parse_status="parsed",
                              correction_confirmed=True)

    def _seal_run(self, boundary_sec):
        run = self._run
        if run.end_video_sec is not None:
            return
        boundary = min(self.end_sec, max(run.start_video_sec, float(boundary_sec)))
        run.end_video_sec = boundary
        # 依据的作用范围随真实边界封口；原读数与引用保留，不按新身份起点删除。
        if isinstance(run.identity_basis, dict):
            for key in ("causal_scope", "delivery_scope"):
                scope = list(run.identity_basis.get(key) or [run.start_video_sec, None])
                run.identity_basis[key] = [float(scope[0]), boundary]
        self._carry = [obs for obs in run.observations if observation_time(obs) >= boundary - 1e-5]
        run.observations = [obs for obs in run.observations if observation_time(obs) < boundary - 1e-5]
        self._runs.append(run)

    def _new_run(self, start_sec, *, classified=None, reason="", round_no=None, round_evidence=""):
        previous = self._run
        pending = deepcopy(previous.score_jump_pending)
        self._run = RunState(float(start_sec), classified=classified, reason=reason, observations=list(self._carry),
                             demo_round_no=round_no, strong_round=round_no if round_evidence in {"round_text", "score", "score_pair"} else None,
                             round_evidence=round_evidence, round_status="inferred" if round_no is not None else "unresolved",
                             score_jump_pending=pending)
        for obs in self._run.observations:
            obs.tick, obs.time_source = None, "inferred"
        self._carry = []
        self._stamp_replay_reference(self._run)
        self.observer.reset_channels_for_run(float(start_sec))

    def finish(self):
        return self._finish_segment()

    def _finish_segment(self):
        raise NotImplementedError

    def gap_diagnostics(self):
        return deepcopy(self._ui_gaps)

    def alignment_notes(self):
        return {"seed_candidates": self.seed.candidates, "seed_sources": self.seed.sources, "transitions": deepcopy(self._notes),
                "round_text_notes": [deepcopy(note) for run in self._runs for note in run.round_text_notes]}
