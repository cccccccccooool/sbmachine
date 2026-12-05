"""P2 清单模式对齐器：局号由选择文件给定，不做任何身份推断。

`runtime.workbench_line: true` 的官方线路走这里：每段观测只建钟与段内读数，
收束时把人工局号与区间原样封成一段，不撤段、不切段、不改派；账本合入本段全部
run 的观测与人工身份依据，单一交付映射仍取当前 run 的钟。
"""
from __future__ import annotations

from copy import deepcopy

from sbmachine.perception.clock import ClockBuilder
from sbmachine.perception.segment_alignment import (
    SealedInterval,
    SegmentAligner,
    _timer_usable,
    observation_time,
)


class ManualAligner(SegmentAligner):
    """清单模式：人工局号即身份，不做局号推断或比分解释。"""

    def __init__(self, *, forced_round_no, **kwargs) -> None:
        self._forced_round_no = int(forced_round_no)
        super().__init__(**kwargs)

    def _init_run_identity(self) -> None:
        if self._forced_round_no is not None and self._forced_round_no not in self._demo_round_set:
            raise ValueError(
                f"p2-selection forced round_no {self._forced_round_no} not in parsed demo rounds")
        self._run.demo_round_no = self._forced_round_no
        self._run.strong_round = self._forced_round_no
        self._run.round_status = "inferred"
        self._run.round_evidence = "manual_selection"
        self._run.round_evidence_channel = "manual_selection"
        self._run.identity_basis = {
            "basis_id": f"manual_selection:{self._forced_round_no}",
            "kind": "manual_selection", "target_round": self._forced_round_no,
            "reason": "manual_selection", "review": "pass",
            "causal_scope": [self.start_sec, self.end_sec],
            "delivery_scope": [self.start_sec, self.end_sec],
        }
        self._run.identity_bases = [deepcopy(self._run.identity_basis)]
        self._run.identity_first_qualified = {self._forced_round_no: self.start_sec}

    def _observe_segment(self, obs, sec) -> None:
        self._observe_manual(obs, sec)

    def _observe_manual(self, obs, sec) -> None:
        """清单模式：只建钟与段内读数，不做任何局号推断或比分解释。"""
        run = self._run
        round_no = self._forced_round_no
        # 段内时钟证据照常收；不把 Round 文字、补充 Round、比分当身份证据。
        if obs.timer_obs.get("alignment_status") != "scope_deferred":
            self._confirm_timer_correction(obs, run)
        if _timer_usable(obs) and obs.timer_obs.get("alignment_status") != "scope_deferred":
            run.demo_round_no = round_no
            builder = run.builders.setdefault(round_no, ClockBuilder(
                round_no, self._round_meta(round_no), self.demo.tick_rate,
                residual_tolerance_sec=self.config.residual_tolerance_sec))
            builder.submit(observation_time(obs), float(obs.timer_obs["timer_sec"]))
            clock = builder.try_lock(
                self.config.lock_min_samples,
                alignment="anchored" if builder.cluster_size() >= 2 else "inferred",
                round_evidence="manual_selection")
            if clock is not None:
                run.clock = clock
                run.demo_round_no = round_no
                obs.time_source = "observed"
        run = self._run
        run.demo_round_no = round_no
        run.strong_round = round_no
        run.round_status = "inferred"
        run.round_evidence = "manual_selection"
        run.round_evidence_channel = "manual_selection"
        self.observer.set_alignment_needs(timer=run.clock is None, round_text=False, score=False)

    def _finish_segment(self):
        return self._build_manual_intervals()

    def _manual_segment_observations(self) -> list:
        """全观测账与各 run 原始对象并集：carry 只留一份，按实际帧时刻排序。"""
        collected: dict[int, object] = {}
        for obs in self.observations():
            collected[id(obs)] = obs
        for item in [*self._runs, self._run]:
            for obs in item.observations:
                collected[id(obs)] = obs
        return sorted(collected.values(), key=observation_time)

    def _manual_basis_template(self) -> dict:
        """复用本段已写的 manual_selection 依据，不另造身份令牌。"""
        for item in [*self._runs, self._run]:
            bases = item.identity_bases if isinstance(item.identity_bases, list) else []
            for basis in reversed(bases):
                if isinstance(basis, dict) and basis.get("kind") == "manual_selection":
                    return deepcopy(basis)
            basis = item.identity_basis
            if isinstance(basis, dict) and basis.get("kind") == "manual_selection":
                return deepcopy(basis)
        return {}

    def _manual_run_basis(self, run, template: dict) -> dict:
        """各 run 沿用人工依据，作用范围落在该 run 的实际边界。"""
        own = None
        bases = run.identity_bases if isinstance(run.identity_bases, list) else []
        for basis in reversed(bases):
            if (isinstance(basis, dict) and basis.get("kind") == "manual_selection"
                    and int(basis.get("target_round") or -1) == self._forced_round_no):
                own = basis
                break
        if (own is None and isinstance(run.identity_basis, dict)
                and run.identity_basis.get("kind") == "manual_selection"
                and int(run.identity_basis.get("target_round") or -1) == self._forced_round_no):
            own = run.identity_basis
        basis = deepcopy(own) if own is not None else deepcopy(template)
        end = run.end_video_sec if run.end_video_sec is not None else self.end_sec
        for key in ("causal_scope", "delivery_scope"):
            basis[key] = [run.start_video_sec, end]
        return basis

    def _build_manual_intervals(self):
        """清单模式收束：整段单一交付，逐 run 观测与人工依据如实入账。"""
        run = self._run
        end = self.end_sec
        if run.end_video_sec is None:
            run.end_video_sec = end
        clock = run.clock
        alignment = clock.alignment if clock is not None else "unresolved"
        reason = "manual_selection" if clock is not None else "manual_selection_no_reliable_clock"
        selected = self._manual_segment_observations()
        if clock is not None:
            for obs in selected:
                obs.tick = clock.to_tick(observation_time(obs))
        basis_template = self._manual_basis_template()
        current_basis = (run.identity_basis if isinstance(run.identity_basis, dict)
                         and run.identity_basis.get("kind") == "manual_selection" else None)
        identity_basis = deepcopy(current_basis) if current_basis is not None else deepcopy(basis_template)
        for key in ("causal_scope", "delivery_scope"):
            identity_basis[key] = [self.start_sec, end]
        runs = [item for item in [*self._runs, run] if item.end_video_sec is not None]
        identity_bases = [self._manual_run_basis(item, basis_template) for item in runs]
        evidence = {
            "round_evidence": "manual_selection",
            "round_evidence_channel": "manual_selection",
            "identity_basis": identity_basis,
            "identity_bases": identity_bases,
            "manual_selection": {
                "source_segment_no": self.source_segment_no,
                "round_no": self._forced_round_no,
            },
            "anchors": clock.anchor_count if clock else 0,
            "residual_median_sec": clock.residual_median_sec if clock else None,
            "score_interpretations": None,
            "score_conflicts": [],
            "score_states": [],
            "score_jump_pending": None,
            "score_jump_conflicts": [],
            "round_text_notes": [],
            "run_snapshot": {
                "classified": run.classified,
                "reason": run.reason or "manual_selection",
                "start_video_sec": run.start_video_sec,
                "end_video_sec": run.end_video_sec,
                "first_qualified_at": self.start_sec,
                "identity_conflict": bool(run.identity_conflict),
                "demo_round_no": self._forced_round_no,
                "round_status": "inferred",
                "clock_alignment": clock.alignment if clock else None,
                "clock_anchor_count": clock.anchor_count if clock else 0,
            },
            "runs_snapshot": [
                {
                    "classified": item.classified,
                    "reason": item.reason or "manual_selection",
                    "start_video_sec": item.start_video_sec,
                    "end_video_sec": item.end_video_sec,
                    "demo_round_no": item.demo_round_no,
                    "round_status": item.round_status,
                    "clock_alignment": item.clock.alignment if item.clock else None,
                    "clock_anchor_count": item.clock.anchor_count if item.clock else 0,
                    "observation_count": len(item.observations),
                }
                for item in runs
            ],
        }
        # 每段按计数器取号并递增：同一局多段各自成段，段号不得重复，否则下游按段号
        # 取映射时会把两段认成同一段（组级 locked 映射因此判成多义而丢失）。
        interval_id = self._interval_id_counter[0]
        self._interval_id_counter[0] += 1
        return [SealedInterval(
            interval_id, self.source_segment_no, self.start_sec, end,
            self._forced_round_no, "mainline", alignment,
            clock.as_mapping() if clock is not None else None, reason,
            round_status="inferred", clock=clock,
            observations=selected, evidence=evidence)]
