"""P3A 规则与事实构建层（direct_round_v1）：从合流线交接与已解析 DEM 构建事实流。
依据 Claude 第二阶段 spec §1.1/§4.2：正式输入只有 `p2_handoff.json` 与已解析 DEM。
按 handoff 的段级映射投影 DEM 帧，不读自动线的 rounds_with_yolo 两份产物，
不重新 solve/observe，不调模型、不启服务、不写 TTS。
唯一画面观测 POV 若由 handoff 带出则原样传递；缺观测保留空串语义。
规则依赖缺失与规则未命中分开记录；缺必要材料报工程输入缺失，不伪造事实。
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from sbmachine.common import (
    load_config,
    load_cs_game_rules,
    read_json,
    require_kill_chain_gap_sec,
    resolve_path,
)
from sbmachine.commentary.facts.event_budget import (
    EventBudget, select_round_events, state_snapshot_facts, with_state_snapshots,
)
from sbmachine.commentary.facts.process_facts import collect_process_inputs
from sbmachine.demo.query import DemoQuery
from sbmachine.media.probe import sha256_file
from sbmachine.commentary.facts.round_facts import (
    CONTRACT,
    KEY_FACT_KINDS,
    POSITION_MAX_GAP_SEC,
    POSITION_MIN_STAY_SEC,
    build_round_fact_stream,
    stable_fact_id,
)
from sbmachine.commentary.facts.spatial_context import load_map_template
from sbmachine.commentary.facts.spatial_focus_pipeline import (
    build_spatial_focus_states,
    spatial_params_from_rules,
)
from sbmachine.commentary.facts.supply_enrichment import enrich_round_facts
from sbmachine.commentary.facts.narrative_facts import build_match_narrative_facts


class _HandoffRound:
    """handoff 回合的只读记录面；交付号、原始 DEM 局号与边界都保留原值。"""

    def __init__(self, record: dict):
        self.raw = record
        self.round_no = int(record["round_no"])
        self.start_sec = float(record["start_sec"])
        self.end_sec = float(record["end_sec"])
        hint = record.get("demo_round_hint")
        try:
            self.demo_round_hint = int(hint)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"video round {self.round_no}: invalid demo_round_hint {hint!r}") from exc
        if self.demo_round_hint <= 0:
            raise ValueError(f"video round {self.round_no}: invalid demo_round_hint {hint!r}")
        self.segments = [item for item in record.get("segments") or [] if isinstance(item, dict)]


class _SegmentClock:
    """单段锚点换算；段间空隙与无可信映射的段不参与事实投影。"""

    def __init__(self, mapping: dict):
        try:
            rate = float(mapping["tick_rate"])
            anchor_video_sec = float(mapping["anchor_video_sec"])
            anchor_tick = float(mapping["anchor_tick"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"incomplete segment mapping: {exc}") from exc
        if not math.isfinite(rate) or rate <= 0:
            raise ValueError(f"invalid segment mapping tick_rate: {rate!r}")
        if not math.isfinite(anchor_video_sec) or not math.isfinite(anchor_tick):
            raise ValueError("invalid segment mapping anchor")
        self.tick_rate = rate
        self.slope_tick_per_sec = rate
        self.anchor_video_sec = anchor_video_sec
        self.anchor_tick = anchor_tick
        self.offset_tick = anchor_tick - anchor_video_sec * rate
        self.state = "LOCKED"

    @property
    def is_locked(self) -> bool:
        return True

    def to_tick(self, video_time: float) -> int:
        return int(round(self.anchor_tick + (float(video_time) - self.anchor_video_sec) * self.tick_rate))

    def to_video_time(self, tick: int) -> float:
        return self.anchor_video_sec + (float(tick) - self.anchor_tick) / self.tick_rate


def _segment_clock(segment: dict) -> _SegmentClock | None:
    """段级无映射/非主线区间返回 None；锁定但映射损坏时记因后剔除该段。"""
    if str(segment.get("alignment") or "") not in ("anchored", "inferred"):
        return None
    mapping = segment.get("mapping")
    if not isinstance(mapping, dict) or not mapping:
        return None
    try:
        return _SegmentClock(mapping)
    except ValueError as exc:
        raise ValueError(f"segment {int(segment.get('segment_id') or 0)}: {exc}") from exc


def _blocked_stream(*, round_record, demo, video_range, demo_sha256,
                    align, kill_chain_gap_sec, tactic_book, position_segment_params,
                    reason: str) -> dict:
    """单回合不可构建时的 blocked 事实流；形状仍为 p2_round_facts_v2。"""
    return build_round_fact_stream(
        round_no=round_record.round_no,
        demo_round_no=round_record.demo_round_hint,
        demo=demo, align=align, video_range=video_range,
        demo_sha256=demo_sha256,
        initial_tick=None, kill_chain_gap_sec=kill_chain_gap_sec,
        spatial_focus_params=None, spatial_focus_states=None,
        tactic_book=tactic_book, position_snapshots=None,
        position_segment_params=position_segment_params,
        process_inputs=None,
        alignment_reason=reason,
    )


def _has_usable_alignment(stream: dict) -> bool:
    return str((stream.get("alignment") or {}).get("status") or "blocked") == "usable"


class _RoundFactsSource:
    """P3A 唯一正式输入：handoff 锁定段界与映射，帧从已解析 DEM 重建。"""

    def __init__(self, *, handoff_path: Path, demo):
        path = Path(handoff_path)
        if not path.is_file():
            raise ValueError(f"missing Phase3A handoff artifact: {path}")
        payload = read_json(path)
        if not isinstance(payload, dict) or not isinstance(payload.get("rounds"), list):
            raise ValueError(f"invalid Phase3A handoff artifact: {path}")
        self.handoff_path = path
        self.video_path = str(payload.get("video_path") or "")
        self.handoff = payload
        self.rounds = [_HandoffRound(item) for item in payload["rounds"] if isinstance(item, dict)]
        self.demo = demo
        self._frame_cache: dict[tuple[int, int, int], list[dict]] = {}

    def sample_interval_sec(self, record) -> float:
        value = record.raw.get("sample_interval_sec")
        if value is None:
            return 1.0
        return float(value)

    def segments(self, round_no: int) -> list[dict]:
        for record in self.rounds:
            if record.round_no == round_no:
                return record.segments
        return []

    def segment_clock(self, round_no: int, segment_id: int) -> _SegmentClock | None:
        for segment in self.segments(round_no):
            if int(segment.get("segment_id") or 0) == segment_id:
                return _segment_clock(segment)
        return None

    def segment_bounds(self, round_no: int, segment_id: int) -> tuple[float, float] | None:
        for segment in self.segments(round_no):
            if int(segment.get("segment_id") or 0) == segment_id:
                return (float(segment["start_sec"]), float(segment["end_sec"]))
        return None

    def frames(self, round_no: int) -> list[dict]:
        frames: list[dict] = []
        for segment in self.segments(round_no):
            segment_id = int(segment.get("segment_id") or 0)
            if segment_id <= 0:
                continue
            frames.extend(self.segment_frames(round_no, segment_id))
        return frames

    def segment_frames(self, round_no: int, segment_id: int) -> list[dict]:
        key = (round_no, segment_id)
        cached = self._frame_cache.get(key)
        if cached is not None:
            return cached
        bounds = self.segment_bounds(round_no, segment_id)
        clock = self.segment_clock(round_no, segment_id)
        if bounds is None or clock is None:
            self._frame_cache[key] = []
            return []
        record = next((item for item in self.rounds if item.round_no == round_no), None)
        if record is None:
            self._frame_cache[key] = []
            return []
        start_tick = clock.to_tick(bounds[0])
        end_tick = clock.to_tick(bounds[1])
        step_ticks = max(1, int(round(self.sample_interval_sec(record) * clock.tick_rate)))
        frames: list[dict] = []
        for query_tick in range(start_tick, end_tick + 1, step_ticks):
            rows, actual_tick = self.demo.state_upto(
                query_tick, record.demo_round_hint,
                max_distance_ticks=max(1, int(round(clock.tick_rate))),
            )
            if not rows or actual_tick is None:
                continue
            players = []
            for row in rows:
                players.append({
                    "name": row.get("name"),
                    "side": row.get("side"),
                    "hp": row.get("hp"),
                    "callout": row.get("callout") or "",
                    "weapon": row.get("active_weapon") or "",
                })
            if not players:
                continue
            frames.append({
                "when": {
                    "tick": query_tick,
                    "actual_tick": actual_tick,
                    "video_time": bounds[0] + (actual_tick - start_tick) / clock.tick_rate,
                    "round_no": record.demo_round_hint,
                    "delivery_round_no": round_no,
                    "segment_id": segment_id,
                },
                "who": {"pov_player": ""},
                "where": {"players": players},
            })
        self._frame_cache[key] = frames
        return frames


    def _handoff_pov_by_segment(self):
        """handoff 逐段画面观测，按段整理成升序时间线。

        观测时刻在 P2 采样网格上，重建帧时刻由 DEM tick 量化导出，两条时间线
        不同源；因此这里只给段内时间线，回填时按"最近一条 ≤ 帧时刻"取值，
        不做精确同键匹配。缺字段的段返回空表（沿用全空语义，不报错）。
        """
        by_segment: dict[tuple[int, int], list[tuple[float, str]]] = {}
        for record in self.rounds:
            for segment in record.segments:
                observations = segment.get("pov_observations")
                if not isinstance(observations, list):
                    continue
                segment_id = int(segment.get("segment_id") or 0)
                timeline = by_segment.setdefault((record.round_no, segment_id), [])
                for item in observations:
                    if not isinstance(item, dict):
                        continue
                    try:
                        at_sec = float(item.get("video_time", item.get("at_sec")))
                    except (TypeError, ValueError):
                        continue
                    if not math.isfinite(at_sec):
                        continue
                    timeline.append((at_sec, str(item.get("pov_player") or "")))
        for timeline in by_segment.values():
            timeline.sort(key=lambda entry: entry[0])
        return by_segment


def _pov_state_at(timeline: list[tuple[float, str]], at_sec: float) -> str:
    """段内状态式归属：取 ≤ 帧时刻的最近一条观测；早于首条观测时保持空串。

    与 `pov_timeline_upto` 同口径（POV 是状态量，空串同样覆盖旧身份）。
    """
    state = ""
    for observed_at, player in timeline:
        if observed_at > at_sec:
            break
        state = player
    return state


# ── A0：段级映射恢复已并入 source ──────────────────────────────────────────
# ── 身份兜底（迁自 3142371 phase2_yolo.py）──────────────────────────────


def _parsed_demo_identity(parsed_dir: Path) -> str:
    """无 .dem 文件时的 DEM 身份兜底：解析工件中事件账本与清单的联合哈希。"""
    digest = hashlib.sha256()
    for name in ("demo_manifest.json", "kills.json"):
        source = Path(parsed_dir) / name
        if source.is_file():
            digest.update(name.encode("utf-8"))
            digest.update(source.read_bytes())
    return digest.hexdigest()


# ── 空间焦点与位置快照（迁自 3142371 phase2_yolo.py 胶水）──────────────


def _round_action_evidence(demo, demo_round_no: int, align, video_range) -> list[dict]:
    """本回合可用于空间评分的动作证据（击杀/下包/拆包，**限片段范围内**）。

    followup A1：片段前（established < 片段起点）的动作不进入——当前正式
    事实流不保留片段外击杀，参与评分却无对应依赖是输入污染。取参与者字段、
    事件时刻与动作种类；每快照评分只使用 tick ≤ 快照的事件。
    """
    actions: list[dict] = []
    range_start_tick = int(align.to_tick(video_range["start_sec"]))
    for kill in demo.kills_in_round(demo_round_no) or []:
        if kill.get("is_corpse_shoot"):
            continue
        tick = int(kill.get("tick", -1))
        if tick < 0 or tick < range_start_tick:
            continue
        actions.append({"kind": "kill", "tick": tick,
                        "attacker": str(kill.get("attacker") or ""),
                        "victim": str(kill.get("victim") or "")})
    round_meta = demo.round_by_no(demo_round_no)
    for key in ("bomb_planted_tick", "bomb_begin_defuse_tick"):
        raw = round_meta.get(key)
        if raw in (None, "", 0):
            continue
        if int(raw) < range_start_tick:
            continue
        actions.append({"kind": key, "tick": int(raw), "actor": "", "player": ""})
    actions.sort(key=lambda item: item["tick"])
    return actions


def _build_round_spatial_focus(*, round_record, demo, align, video_range, spatial_params, demo_sha256="", source=None, segment_frames=None):
    """为一个视频回合构建 spatial_focus 参数与 focus_states（M5-R1 生产链，迁自 P2 胶水）。

    快照节奏：以对齐映射 tick 序列为查询节奏，实际采样由 state_upto 判定
    （截至当前可知的最近已完成采样；无过去采样跳过，不猜位置）。
    评分依据：实际采样时刻之前已成立的击杀/下包/拆包（established ≤ 采样
    tick，管线二次过滤），未来动作不可进入当前评分（R2 §4.3）；动作携带
    与事实流一致的稳定事实 ID，depends_on 的精确过滤由
    round_facts._spatial_focus_facts 按事实流时间执行（R4 §3）。
    POV 观测按时间线消费最新观测的完整状态（R3：明确未知覆盖旧确认）。
    """
    demo_round_no = round_record.demo_round_hint
    tick_rate = max(1, int(round(float(getattr(demo, "tick_rate", 64) or 64))))
    interval_sec = source.sample_interval_sec(round_record)
    step_ticks = max(tick_rate, int(round(interval_sec * tick_rate)))
    start_tick = int(align.to_tick(video_range["start_sec"]))
    end_tick = int(align.to_tick(video_range["end_sec"]))
    snapshot_ticks = list(range(start_tick, end_tick + 1, step_ticks))
    if end_tick >= start_tick and snapshot_ticks[-1] != end_tick:
        snapshot_ticks.append(end_tick)

    # POV 观测只使用 handoff 明确带出的段内画面观测；空名字覆盖旧身份。
    pov_timeline: list[tuple[int, str]] = []

    for bg in segment_frames or []:
        frame_tick = int((bg.get("when") or {}).get("tick") or 0)
        if frame_tick > 0:
            pov_timeline.append((frame_tick, str((bg.get("who") or {}).get("pov_player") or "")))
    pov_timeline.sort(key=lambda item: item[0])

    def pov_timeline_upto(tick: int) -> list[tuple[int, str]]:
        return [(t, name) for t, name in pov_timeline if t <= tick]

    # 评分依据动作：established ≤ 请求时刻的击杀/下包/拆包（同一映射时间轴）。
    # 每条动作携带与事实流一致的稳定事实 ID（R4 §3：使用了什么就能追到什么；
    # 下拆包无参与者时不产生 ID，仅空间理由的合法情形不虚构依赖）。
    established_actions_by_tick: dict[int, list[dict]] = {}
    for fact in _round_action_evidence(demo, demo_round_no, align, video_range):
        tick_bucket = min((t for t in snapshot_ticks if t >= fact["tick"]), default=None)
        if tick_bucket is None:
            continue
        action = dict(fact)
        if fact["kind"] == "kill":
            action["stable_fact_id"] = stable_fact_id(
                demo_sha256, demo_round_no, "kill", fact["tick"],
                f"{fact.get('attacker', '')}>{fact.get('victim', '')}",
            )
        established_actions_by_tick.setdefault(tick_bucket, []).append(action)

    # 精确死亡时间线（followup S3）：片段内击杀 established（映射视频秒）按
    # 受击者索引——接触成员/焦点在两采样之间死亡时，关系有效期不得越过死亡
    # 时刻。片段前死亡不影响空间关系有效期（那时关系尚未在本片段成立）。
    range_start_tick = int(align.to_tick(video_range["start_sec"]))
    exact_death_sec_by_player: dict[str, float] = {}
    for kill in demo.kills_in_round(demo_round_no) or []:
        if kill.get("is_corpse_shoot"):
            continue
        tick = int(kill.get("tick", -1))
        victim = str(kill.get("victim") or "")
        if tick < 0 or not victim or tick < range_start_tick:
            continue
        exact_death_sec_by_player[victim] = round(float(align.to_video_time(tick)), 3)

    states = build_spatial_focus_states(
        map_name=demo.map_name,
        demo=demo,
        demo_round_no=demo_round_no,
        align=align,
        video_range=video_range,
        snapshot_ticks=snapshot_ticks,
        established_actions_by_tick=established_actions_by_tick,
        pov_by_tick={tick: pov_timeline_upto(tick) for tick in snapshot_ticks},
        spatial_params=spatial_params,
        exact_death_sec_by_player=exact_death_sec_by_player,
    )
    # R4 §1/§2 + followup A2：规则依据登记本次实际使用、会改变选择行为的
    # 全部空间参数（含完整评分权重）；地图模板只留普通引用与描述。
    template = load_map_template(demo.map_name)
    safe_map = "".join(ch for ch in str(template.get("map_name") or demo.map_name or "").lower() if ch.isalnum() or ch in "_-")
    basis_params = {
        "contact_radius_units": spatial_params["contact_radius_units"],
        "nearby_limit_per_side": spatial_params["nearby_limit_per_side"],
        "focus_score_weights": dict(spatial_params["focus_score_weights"]),
        "switch_requires_score_lead": spatial_params["switch_requires_score_lead"],
        "map_template": {
            "map_name": str(getattr(demo, "map_name", "") or ""),
            "template_file": f"database/maps/{safe_map}.json" if template else "",
            "callout_count": len(template.get("callouts") or {}) if template else 0,
        },
    }
    return basis_params, states


def _build_round_position_snapshots(round_record, align, source=None, segment_frames=None) -> list[dict]:
    """按段级映射重建的 DEM 帧构建全体选手快照。

    established_at_sec 取实际采样 tick 的对齐映射时刻（与 spatial_focus 同一
    R1 规则：不用请求时刻冒充采样时刻）。不在此派生事实——段合成与阈值判断
    统一在 round_facts._position_segment_facts。

    segment_frames：调用方已按可用段筛出的帧列表。提供时直接遍历该列表，
    不再回查 source.frames()——坏段映射会在回查时再次抛 ValueError，把整回合
    连带打成 blocked。
    """
    snapshots: list[dict] = []
    if segment_frames is None:
        segment_frames = source.frames(round_record.round_no) if source is not None else []
    for bg in segment_frames:
        when = bg.get("when") or {}
        try:
            tick = int(when.get("tick") or 0)
        except (TypeError, ValueError):
            continue
        players_raw = (bg.get("where") or {}).get("players") or []
        if tick <= 0 or not players_raw:
            continue
        players = [
            {"name": p.get("name"), "side": p.get("side"),
             "hp": p.get("hp"), "callout": p.get("callout")}
            for p in players_raw if isinstance(p, dict)
        ]
        snapshots.append({
            "event_tick": tick,
            "established_at_sec": round(float(align.to_video_time(tick)), 3),
            "players": players,
        })
    return snapshots


def collect_pov_observations(frames: list, video_range: dict) -> list[dict]:
    """只摘录确有来源的段内 POV 观测；空串保留未知/观战语义。"""
    start_sec = float(video_range["start_sec"])
    end_sec = float(video_range["end_sec"])
    by_time: dict[float, str] = {}
    for item in frames:
        if not isinstance(item, dict):
            continue
        observed_at = (item.get("when") or {}).get("video_time")
        if not isinstance(observed_at, (int, float)) or not math.isfinite(observed_at):
            continue
        if start_sec <= observed_at <= end_sec:
            by_time[float(observed_at)] = str((item.get("who") or {}).get("pov_player") or "")
    observations: list[dict] = []
    for at_sec, player in sorted(by_time.items()):
        if not observations or observations[-1]["player"] != player:
            observations.append({"at_sec": at_sec, "player": player})
    return observations


# ── 密度第 4 步：比赛上下文事实（A 阶段，纯加法）──────────────────────────────
#
# 本层只负责把素材发布出去，不设任何引用上限、
# 采用检查、内容过滤或稿面约束；B/C 采用多少是观察结果，不是交付门槛。
#
# 依赖齐备才发：某字段的来源数据不全就不发该字段，不猜、不填占位。首局没有
# 上一局，省略「上一局胜方/结束方式/连胜」三类。全部字段只取**本局开打前
# 已知**的信息，成立时刻统一为本局局首（视频秒），有效期覆盖本局。

# 事实合同沿用现行一套，不新造 kind：上下文事实走既有的后台状态类（kind=state），
# 用 payload.context_phase 与既有 phase/bomb_phase 判别口径并列区分（与 bomb_phase
# 同一套纪律：同 kind 分相位，消费者必须按自己的相位读取）。这样做有两个硬理由：
# 1) state 不在计费类别里，A 出口无条件发布、不占 token 桶——第 4 步才能是纯加法，
#    不改变任何原有事实的选材结果；
# 2) 新造 kind 会被 C 的已知种类表拒绝排程，而 C 不在本单写集内。
CONTEXT_MATCH_KIND = "state"
CONTEXT_RULE_ID = "match_context"
CONTEXT_PHASE = "match_context"
ROUND_START_ARRIVAL_MARKER = "round_start_arrival"
ECONOMY_RULE_ID = "round_start_economy"
ECONOMY_CONTEXT_PHASE = ECONOMY_RULE_ID
ECONOMY_CONFIG_KEY = "round_start_economy_facts"
FINAL_SCORE_RULE_ID = "round_final_score"
FINAL_SCORE_PHASE = "round_final_score"
FINAL_SCORE_ARRIVAL_MARKER = "round_final_score"





def _team_side_membership(demo, demo_round_no: int) -> dict[str, Any] | None:
    """本局开局侧别的整队归属（steamid 集合 → 名单），拿不到完整 5v5 就是 None。

    只用 DEM 帧里的 name/side/steamid：不读别队名、不按选手推测组队，避免把
    名单当队伍身份（本步不发布队名，仅用队伍身份判分与连胜）。
    """
    try:
        round_meta = demo.round_by_no(demo_round_no)
    except IndexError:
        return None
    raw_tick = round_meta.get("freeze_end_tick", round_meta.get("start_tick"))
    if raw_tick in (None, "", 0):
        return None
    try:
        rows = demo.state_at(int(raw_tick), demo_round_no,
                            max_distance_ticks=max(1, int(round(demo.tick_rate))))
    except (ValueError, TypeError):
        return None
    if not rows:
        return None
    by_steamid: dict[str, tuple[str, str]] = {}
    for row in rows:
        steamid = str(row.get("steamid") or "").strip()
        side = str(row.get("side") or "").strip().upper()
        name = str(row.get("name") or "").strip()
        if not steamid or not name or side not in ("CT", "T"):
            continue
        by_steamid[steamid] = (side, name)
    ct_key = tuple(sorted(sid for sid, value in by_steamid.items() if value[0] == "CT"))
    t_key = tuple(sorted(sid for sid, value in by_steamid.items() if value[0] == "T"))
    if len(by_steamid) != 10 or len(ct_key) != 5 or len(t_key) != 5:
        return None  # 侧别数据不全：不发布任何上下文事实
    return {
        "ct_key": ct_key, "t_key": t_key,
        "ct_names": sorted(by_steamid[sid][1] for sid in ct_key),
        "t_names": sorted(by_steamid[sid][1] for sid in t_key),
    }


def _played_rounds_before(demo, demo_round_no: int) -> list[dict]:
    """同场 DEM 局表中、严格早于本局的逐局记录（升序）；缺比分/胜方的局如实保留。"""
    earlier = [item for item in demo.rounds if int(item.get("round_no") or 0) < int(demo_round_no)]
    earlier.sort(key=lambda item: int(item.get("round_no") or 0))
    return earlier


# DEM 结束原因 → 结束方式的口播取值；表里没出现过的取值一律不发布（不猜）。
_END_REASON_LABELS = {
    "TerroristsWin": "t_eliminated_ct",
    "CTWin": "ct_eliminated_t",
    "TargetBombed": "bomb_exploded",
    "BombDefused": "bomb_defused",
}


def _round_end_fact(round_record: dict) -> dict[str, Any] | None:
    """某一已打局的结果：胜方、结束原因与结束方式（来源不全就缺哪项缺哪项）。"""
    winner = str(round_record.get("winner") or "").strip().upper()
    if winner not in ("CT", "T"):
        return None
    reason = str(round_record.get("reason") or "").strip()
    payload: dict[str, Any] = {"winner_side": winner}
    if reason:
        payload["reason"] = reason
    end_way = _END_REASON_LABELS.get(reason)
    if end_way is not None:
        payload["end_way"] = end_way
    return payload


def _record_final_score(record: dict) -> tuple[int, int] | None:
    """解析层明确的局终比分（本局侧别口径）；任一数缺失即不返回。"""
    ct, t = record.get("ct_score"), record.get("t_score")
    if isinstance(ct, bool) or isinstance(t, bool) or not isinstance(ct, int) or not isinstance(t, int):
        return None
    if ct < 0 or t < 0:
        return None
    return ct, t


def build_round_final_score_facts(
    *,
    demo,
    demo_round_no: int,
    demo_sha256: str,
    align,
    video_range: dict[str, float],
    result_fact: dict | None,
    score_before_fact: dict | None,
) -> tuple[list[dict], dict[str, Any]]:
    """发布一条局终比分事实；成立点不早于 round_result。

    优先 DEM 明确的局终比分。缺明确比分时，只用本局局首比分（同侧别口径）
    与确定胜方推导；局首比分或胜方缺一项就不补值。
    """
    if result_fact is None:
        return [], {"status": "skipped", "reason": "round_result_unavailable"}
    try:
        round_meta = demo.round_by_no(demo_round_no)
    except IndexError:
        return [], {"status": "skipped", "reason": "round_meta_unavailable"}
    established = max(float(result_fact["established_at_sec"]), float(video_range["start_sec"]))
    if established > float(video_range["end_sec"]):
        return [], {"status": "skipped", "reason": "round_result_outside_video_range"}
    end_tick = int(result_fact["event_tick"])
    winner = str((result_fact.get("payload") or {}).get("winner") or "").upper()
    if winner not in {"CT", "T"}:
        return [], {"status": "skipped", "reason": "winner_unavailable"}
    payload: dict[str, Any] = {"context_phase": FINAL_SCORE_PHASE,
                               "rule_id": FINAL_SCORE_RULE_ID,
                               "arrival_marker": FINAL_SCORE_ARRIVAL_MARKER,
                               "winner_side": winner}
    explicit = _record_final_score(round_meta)
    if explicit is not None:
        ct_score, t_score = explicit
        source = "demo_final_score"
    else:
        before_payload = (score_before_fact or {}).get("payload") or {}
        before = (before_payload.get("ct_score"), before_payload.get("t_score"))
        if (isinstance(before[0], bool) or isinstance(before[1], bool) or
                not isinstance(before[0], int) or not isinstance(before[1], int) or
                before[0] < 0 or before[1] < 0):
            return [], {"status": "skipped", "reason": "score_before_unavailable"}
        ct_score, t_score = before
        if winner == "CT":
            ct_score += 1
        else:
            t_score += 1
        source = "score_before_plus_result"
    payload.update({"ct_score": ct_score, "t_score": t_score,
                    "score_source": source, "round_no": demo_round_no})
    fact = {
        "fact_id": stable_fact_id(demo_sha256, demo_round_no, FINAL_SCORE_RULE_ID, end_tick, "score"),
        "kind": CONTEXT_MATCH_KIND, "event_tick": end_tick,
        "established_at_sec": round(established, 3), "observed_at_sec": None,
        # 局终比分在 round_result 之后永久成立（与 round_result 同口径），不截断在 video_range.end_sec 以允许合法使用局尾余量。
        "valid_until_sec": None,
        "payload": payload, "depends_on": [fid for fid in (result_fact["fact_id"],
                                               (score_before_fact or {}).get("fact_id")) if fid],
        "evidence_ref": f"round_meta:{demo_round_no}:final_score",
    }
    return [fact], {"status": "published", "fact_id": fact["fact_id"], "source": source}
def build_match_context_facts(
    *,
    demo,
    demo_round_no: int,
    demo_sha256: str,
    established_at_sec: float,
    ends_at_sec: float,
) -> tuple[list[dict], dict[str, Any]]:
    """为一个视频回合构造「比赛上下文」事实（本局开打前已知的背景素材）。

    字段与成立口径：
    - score_before：本局开始时的局数比（ct/t 两个数，按本局侧别口径）；
    - side：本局两队各在哪一侧（只给侧别，不给队名）；
    - previous_round：上一局胜方与结束方式；
    - streak：截至上一局的连胜（哪队连赢几局）。
    每个字段独立判依赖：来源数据不全就不发该字段，不猜、不填占位；首局没有
    上一局，省略上一局胜方/结束方式/连胜。全部事实成立时刻＝本局局首，有效期
    覆盖本局（ends_at_sec）。ID 走现行稳定 ID 规则，事件 tick 用本局局首 tick。
    """
    membership = _team_side_membership(demo, demo_round_no)
    if membership is None:
        return [], {"status": "skipped", "reason": "side_membership_unavailable"}

    round_meta = demo.round_by_no(demo_round_no)
    start_tick = int(round_meta.get("freeze_end_tick", round_meta.get("start_tick", 0)) or 0)
    earlier = _played_rounds_before(demo, demo_round_no)
    ct_key, t_key = membership["ct_key"], membership["t_key"]

    facts: list[dict] = []
    published: list[dict] = []
    skipped: list[dict] = []

    def _emit(field_name: str, payload: dict[str, Any]) -> None:
        fid = stable_fact_id(demo_sha256, demo_round_no, CONTEXT_MATCH_KIND, start_tick, field_name)
        facts.append({
            "fact_id": fid, "kind": CONTEXT_MATCH_KIND, "event_tick": start_tick,
            "established_at_sec": round(float(established_at_sec), 3),
            "observed_at_sec": None,
            "valid_until_sec": round(float(ends_at_sec), 3),
            "payload": {"context_phase": CONTEXT_PHASE, "rule_id": CONTEXT_RULE_ID,
                        "arrival_marker": ROUND_START_ARRIVAL_MARKER,
                        "field": field_name, **payload},
            "depends_on": [],
            "evidence_ref": f"round_meta:{demo_round_no}:{field_name}",
        })
        published.append({"field": field_name, "fact_id": fid})

    # MVP-S2：库存装载（AWP 持有者／携包者／双方道具总数）并入下方既有的 sides
    # 局首事实 payload，不另发 state。库存不可得（旧件无 inventory.json）时不写
    # 该键，全部既有事实与 S0 逐字节一致。
    from sbmachine.commentary.facts.loadout import round_start_loadout
    # 1) 当前比分：按本局各自的侧别把历局胜方点数摆回来；每一局都要有可判的胜方
    #    与完整 5v5 侧别，否则整项不发（不许猜一个比分）。
    score_by_key: dict[tuple[str, ...], int] = {}
    score_known = True
    history_reasons: list[str] = []
    for item in earlier:
        meta = _team_side_membership(demo, int(item.get("round_no") or 0))
        end = _round_end_fact(item)
        if meta is None or end is None:
            score_known = False
            history_reasons.append(f"round_{int(item.get('round_no') or 0)}")
            continue
        winner_key = meta["ct_key"] if end["winner_side"] == "CT" else meta["t_key"]
        score_by_key[winner_key] = score_by_key.get(winner_key, 0) + 1
        history_reasons.append(int(item.get("round_no") or 0))
    if score_known:
        _emit("score_before", {
            "ct_score": int(score_by_key.get(ct_key, 0)),
            "t_score": int(score_by_key.get(t_key, 0)),
            "round_no": int(demo_round_no),
        })
    else:
        skipped.append({"field": "score_before", "reason": "history_score_incomplete",
                        "rounds": history_reasons})

    # 2) 本局侧别：两队各在哪一侧（只给侧别；队名不在本步范围）。
    #    MVP-S2：冻结结束库存装载（AWP 持有者／携包者／双方道具总数）并入本事实
    #    payload，不另发 state。库存不可得（旧件无 inventory.json）时不写这三个键，
    #    本条事实与 S0 逐字节一致。
    sides_payload: dict[str, Any] = {"ct_players": list(membership["ct_names"]),
                                      "t_players": list(membership["t_names"])}
    loadout = round_start_loadout(
        demo=demo, round_no=demo_round_no, freeze_tick=start_tick,
        side_by_steamid={
            **{steamid: "CT" for steamid in ct_key},
            **{steamid: "T" for steamid in t_key},
        },
        name_by_steamid={
            str(row.get("steamid") or ""): str(row.get("name") or "")
            for row in getattr(demo, "roster", []) or []
            if isinstance(row, dict)
        },
    )
    if loadout is not None:
        sides_payload["loadout"] = loadout
    else:
        skipped.append({"field": "round_start_loadout", "reason": "inventory_unavailable"})
    _emit("sides", sides_payload)
    # 3) 上一局胜方与结束方式；4) 截至上一局的连胜。首局两项都不发。
    if not earlier:
        skipped.append({"field": "previous_round", "reason": "first_round"})
        skipped.append({"field": "streak", "reason": "first_round"})
        return facts, {"status": "published", "fields": published, "skipped": skipped}

    previous = earlier[-1]
    previous_meta = _team_side_membership(demo, int(previous.get("round_no") or 0))
    previous_end = _round_end_fact(previous)
    if previous_meta is not None and previous_end is not None:
        previous_payload: dict[str, Any] = {
            "round_no": int(previous.get("round_no") or 0),
            "winner_side": previous_end["winner_side"],
        }
        for key in ("reason", "end_way"):
            if key in previous_end:
                previous_payload[key] = previous_end[key]
        _emit("previous_round", previous_payload)
    else:
        skipped.append({"field": "previous_round", "reason": "previous_round_incomplete"})

    # 连胜只从「上一局」往回数：任何一局缺胜负或侧别，就不再往回数（不许截断冒充连胜）。
    #
    # 连胜按**队伍身份**（整队 steamid 集合）判定，不按侧别字母：防守方/进攻方每半场
    # 互换，按 "CT"/"T" 比较会把换边后的同一支队判成另一支队（本地实测：r014–r016
    # 会各多算一局）。对外仍用侧别落笔，且用**本局**的侧别口径——上下文事实统一在
    # 本局局首成立，读者只看得到本局的 CT/T。
    streak_len = 0
    streak_known = previous_meta is not None and previous_end is not None
    if streak_known:
        streak_team = previous_meta["ct_key"] if previous_end["winner_side"] == "CT" else previous_meta["t_key"]
        for item in reversed(earlier):
            meta = _team_side_membership(demo, int(item.get("round_no") or 0))
            end = _round_end_fact(item)
            if meta is None or end is None:
                streak_known = False
                break
            winner_key = meta["ct_key"] if end["winner_side"] == "CT" else meta["t_key"]
            if winner_key != streak_team:
                break
            streak_len += 1
    if streak_known and streak_len >= 1:
        _emit("streak", {
            "winner_side": "CT" if streak_team == ct_key else "T",
            "length": int(streak_len),
        })
    elif streak_known:
        skipped.append({"field": "streak", "reason": "no_streak"})
    else:
        skipped.append({"field": "streak", "reason": "streak_history_incomplete"})

    return facts, {"status": "published", "fields": published, "skipped": skipped}


def build_round_start_economy_facts(
    *,
    demo,
    demo_round_no: int,
    demo_sha256: str,
    align,
    video_range: dict[str, float],
    enabled: bool,
) -> tuple[list[dict], dict[str, Any]]:
    """冻局结束时的每方金钱与花费（新相位，默认不发布）。

    队伍身份取冻局结束帧里 CT/T 各自的 steamid 集合。
    数值取冻局结束时或之前的最近采样（sampled_tick）；成立时刻取本局局首与
    冻局结束视频秒（freeze_tick 映射）的较晚者。缺 money/money_spent_this_round
    字段就省略该项。"""
    if not enabled:
        return [], {"status": "disabled"}
    try:
        round_meta = demo.round_by_no(demo_round_no)
    except IndexError:
        return [], {"status": "skipped", "reason": "round_meta_unavailable"}
    try:
        freeze_tick = int(round_meta.get("freeze_end_tick", round_meta.get("start_tick", 0)) or 0)
    except (TypeError, ValueError):
        return [], {"status": "skipped", "reason": "freeze_tick_invalid"}
    if freeze_tick <= 0:
        return [], {"status": "skipped", "reason": "freeze_tick_missing"}
    rows, sampled_tick = demo.state_upto(
        freeze_tick, demo_round_no,
        max_distance_ticks=max(1, int(round(demo.tick_rate))),
    )
    if not rows or sampled_tick is None:
        return [], {"status": "skipped", "reason": "freeze_state_unavailable"}

    # 按选手身份去重，避免同 tick 重复行重复叠加金钱。
    dedup_rows: dict[str, dict] = {}
    for row in rows:
        ident = str(row.get("steamid") or "").strip() or str(row.get("name") or "").strip().casefold()
        if ident:
            dedup_rows[ident] = row
    unique_rows = list(dedup_rows.values()) or list(rows)
    totals: dict[str, dict[str, int]] = {}
    side_counts: dict[str, int] = {}
    seen_sides: set[str] = set()
    for row in unique_rows:
        side = str(row.get("side") or "").strip().upper()
        if side not in ("CT", "T"):
            continue
        seen_sides.add(side)
        side_counts[side] = side_counts.get(side, 0) + 1
        bucket = totals.setdefault(side, {})
        for field in ("money", "money_spent_this_round"):
            value = row.get(field)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                continue
            bucket[field] = bucket.get(field, 0) + int(value)
    if seen_sides != {"CT", "T"}:
        return [], {"status": "skipped", "reason": "side_membership_unavailable"}
    capabilities = demo.capabilities
    if not capabilities.get("money_spent", False):
        totals = {side: {"money": values["money"]} for side, values in totals.items() if "money" in values}

    sampled_sec = round(float(align.to_video_time(sampled_tick)), 3)
    freeze_sec = round(float(align.to_video_time(freeze_tick)), 3)
    established_sec = max(float(video_range["start_sec"]), freeze_sec)
    # MVP4 瘦身：把原先每局 4 条拆散的经济事实（含重复 5 个 SteamID team_key）合并为单条紧凑事实。
    econ_payload: dict[str, Any] = {"context_phase": ECONOMY_CONTEXT_PHASE}
    for side in ("CT", "T"):
        vals = totals.get(side) or {}
        prefix = side.lower()
        if "money" in vals:
            econ_payload[f"{prefix}_money"] = int(vals["money"])
        if "money_spent_this_round" in vals:
            econ_payload[f"{prefix}_spent"] = int(vals["money_spent_this_round"])
        if side_counts.get(side):
            econ_payload[f"{prefix}_players"] = int(side_counts[side])
    fid = stable_fact_id(demo_sha256, demo_round_no, CONTEXT_MATCH_KIND, sampled_tick, f"{ECONOMY_RULE_ID}:merged")
    facts = [{
        "fact_id": fid,
        "kind": CONTEXT_MATCH_KIND,
        "event_tick": sampled_tick,
        "established_at_sec": round(established_sec, 3),
        "observed_at_sec": None,
        "valid_until_sec": round(float(video_range["end_sec"]), 3),
        "payload": econ_payload,
        "depends_on": [],
        "evidence_ref": f"ticks:{demo_round_no}:{sampled_tick}:economy",
    }]
    published = [{"field": "merged_economy", "fact_id": fid}]
    return facts, {
        "status": "published", "fields": published,
        "source_tick": sampled_tick, "freeze_tick": freeze_tick,
        "sampled_at_sec": sampled_sec, "freeze_at_sec": freeze_sec,
        "established_at_sec": round(established_sec, 3),
        "reason": "freeze_end_after_round_start" if freeze_sec > float(video_range["start_sec"]) else "freeze_end_at_or_before_round_start",
    }


def membership_key(rows: list[dict], side: str) -> tuple[str, ...]:
    """从同一冻局结束帧取一侧的 steamid 集合，作队伍身份；不按侧别字母猜队伍。"""
    return tuple(sorted(
        str(row.get("steamid") or "").strip()
        for row in rows
        if str(row.get("side") or "").strip().upper() == side and str(row.get("steamid") or "").strip()
    ))



# ── 四步主干 ──────────────────────────────────────────────────────────────


@dataclass
class _BaseRuleFacts:
    """Stage 1 纯基准的内存结果；只在内存接力，不新增供数文件、版本或哈希层。"""

    payload: list[dict]
    full_payload: list[dict] | None
    align_by_round: dict[int, Any]
    round_meta: dict[int, dict]
    handoff_by_round: dict[int, dict]
    base_facts_by_round: dict[int, list[dict]]
    demo: Any
    demo_sha256: str
    handoff_path: str
    video_path: str
    video_sha256: str
    event_budget: Any
    selections: list[dict]
    spatial_diagnostic: dict
    supply_diagnostic: dict
    narrative_diagnostic: dict
    total: int
    status_counts: dict[str, int]


def _build_base_rule_facts(
    *,
    config: dict,
    handoff_path: Path,
    progress_sink: Callable | None = None,
) -> _BaseRuleFacts:
    """Stage 1：只用 handoff 与已解析 DEM 构建纯基准事实。

    按段级映射重建事实帧；不读自动线的两份旧产物，不重新 solve/observe，
    不调模型、不启服务、不写 TTS。段间空隙与无可信映射的段按现行口径缺事实。
    本函数内没有增强模块导入、开关判断、分支或增强诊断；不定位、不检查、
    不读取视频；视频摘要不是必须发布的源合同字段，内部留中性占位。
    """
    event_budget = EventBudget.from_config(config)
    include_positions = bool((config.get("semantic") or {}).get("b_include_position_segments", False))
    economy_enabled = bool((config.get("semantic") or {}).get(ECONOMY_CONFIG_KEY, False))
    demo_config = config.get("demo", {}) if isinstance(config.get("demo", {}), dict) else {}
    parsed_demo_dir = resolve_path(demo_config.get("parsed_dir", "output/demo"))
    if parsed_demo_dir is None:
        raise ValueError("phase3a rule facts requires demo.parsed_dir (parsed DEM artifacts)")
    demo = DemoQuery.load(parsed_demo_dir)
    source = _RoundFactsSource(handoff_path=handoff_path, demo=demo)

    demo_source = resolve_path((config.get("paths") or {}).get("demo"))
    demo_sha256 = sha256_file(demo_source) if demo_source is not None and demo_source.is_file() else ""
    if not demo_sha256:
        demo_sha256 = _parsed_demo_identity(parsed_demo_dir)

    from sbmachine.commentary.facts.spatial_facts import SpatialSupply

    spatial_supply = SpatialSupply(demo, demo_sha256)
    # 内部视觉处理占位：Stage 1 不定位、不检查、不读取视频，也不为填字段读视频；
    # 该值只供视觉分支内部使用，不作为必须发布的源合同字段。
    video_sha256 = ""
    rules = load_cs_game_rules()
    kill_chain_gap_sec = require_kill_chain_gap_sec(rules)
    spatial_params = spatial_params_from_rules(rules)
    from sbmachine.commentary.facts.tactic_book import TacticBookError, resolve_tactic_book

    try:
        tactic_book = resolve_tactic_book(demo.map_name, rules)
    except TacticBookError as exc:
        raise ValueError(f"tactic book load failed for map {demo.map_name!r}: {exc}") from exc
    position_segment_params = {
        "min_stay_sec": POSITION_MIN_STAY_SEC,
        "max_gap_sec": POSITION_MAX_GAP_SEC,
    }

    pov_by_segment = source._handoff_pov_by_segment()
    payload: list[dict] = []
    full_payload: list[dict] = []
    selections: list[dict] = []
    # 同场叙事：累计击杀需要「本场全部回合的击杀记录」按比赛顺序聚合，
    # 因此在逐局循环里先攒下每局的身份/顺序/已发布击杀事实，全场跑完再统一算。
    narrative_rounds: list[dict] = []
    round_full_facts: dict[int, list[dict]] = {}
    align_by_round: dict[int, Any] = {}
    round_meta: dict[int, dict] = {}
    handoff_by_round: dict[int, dict] = {}
    # 选材/enrich/narrative 之前冻结的纯基准事实：full/payload 同源、只读，
    # 不因任何增强开关、事实数或诊断反向生成。
    base_facts_by_round: dict[int, list[dict]] = {}
    status_counts = {"usable": 0, "blocked": 0}
    total = len(source.rounds)
    for completed, round_record in enumerate(source.rounds, start=1):
        align = None
        segment_ids = [int(segment.get("segment_id") or 0) for segment in round_record.segments]
        segment_ids = [segment_id for segment_id in segment_ids if segment_id > 0]
        usable_segment_ids: set[int] = set()
        blocked_segments: list[dict] = []
        frames: list[dict] = []
        clocks: list[_SegmentClock | None] = []
        for segment_id in segment_ids:
            try:
                clock = source.segment_clock(round_record.round_no, segment_id)
                segment_bounds = source.segment_bounds(round_record.round_no, segment_id)
            except ValueError as exc:
                clocks.append(None)
                blocked_segments.append({"segment_id": segment_id,
                                         "reason": "mapping_invalid", "detail": str(exc)})
                continue
            clocks.append(clock)
            if clock is None or segment_bounds is None:
                continue
            usable_segment_ids.add(segment_id)
            segment_frames = source.segment_frames(round_record.round_no, segment_id)
            timeline = pov_by_segment.get((round_record.round_no, segment_id)) or []
            if timeline:
                for frame in segment_frames:
                    at_sec = float(frame["when"]["video_time"])
                    frame["who"]["pov_player"] = _pov_state_at(timeline, at_sec)
            frames.extend(segment_frames)
        video_range = {"start_sec": round_record.start_sec, "end_sec": round_record.end_sec}
        initial_tick = None
        spatial_focus_params = None
        spatial_focus_states = None
        position_snapshots = None
        process_inputs = None
        stream = None
        try:
            # 局部坏段只剔除该段本身：只要还剩至少一个可用映射段，就用剩余
            # 有效段构建事实流；整回合全段皆无可用映射才落 blocked（见下方
            # stream is None 分支）。usable_segment_ids 仅收 clock 与 bounds 都
            # 有效的段，故非空即代表存在可用映射。
            if usable_segment_ids:
                usable_clocks = [clock for clock in clocks if clock is not None]
                if usable_clocks:
                    align = usable_clocks[0]
                    initial_tick = int(align.to_tick(round_record.start_sec))
                    active_frames = [frame for frame in frames
                                     if int((frame.get("when") or {}).get("segment_id") or 0) in usable_segment_ids]
                    if spatial_params is not None:
                        spatial_focus_params, spatial_focus_states = _build_round_spatial_focus(
                            round_record=round_record, demo=demo, align=align,
                            video_range=video_range, spatial_params=spatial_params,
                            demo_sha256=demo_sha256, source=source, segment_frames=active_frames,
                        )
                    position_snapshots = _build_round_position_snapshots(
                        round_record, align, source=source, segment_frames=active_frames,
                    )
                    process_inputs = collect_process_inputs(
                        demo=demo, demo_round_no=round_record.demo_round_hint,
                        align=align, video_range=video_range, backgrounds=active_frames,
                    )
                    stream = build_round_fact_stream(
                        round_no=round_record.round_no,
                        demo_round_no=round_record.demo_round_hint,
                        demo=demo, align=align, video_range=video_range,
                        demo_sha256=demo_sha256,
                        initial_tick=initial_tick, kill_chain_gap_sec=kill_chain_gap_sec,
                        spatial_focus_params=spatial_focus_params,
                        spatial_focus_states=spatial_focus_states,
                        tactic_book=tactic_book, position_snapshots=position_snapshots,
                        position_segment_params=position_segment_params,
                        process_inputs=process_inputs, spatial_supply=spatial_supply,
                    )
        except Exception as exc:
            stream = _blocked_stream(
                round_record=round_record, demo=demo, video_range=video_range,
                demo_sha256=demo_sha256,
                align=None, kill_chain_gap_sec=kill_chain_gap_sec,
                tactic_book=tactic_book, position_segment_params=position_segment_params,
                reason=f"round_build_exception:{type(exc).__name__}: {exc}",
            )
        if stream is None:
            align = next((clock for clock in clocks if clock is not None), None)
            stream = _blocked_stream(
                round_record=round_record, demo=demo, video_range=video_range,
                demo_sha256=demo_sha256,
                align=align, kill_chain_gap_sec=kill_chain_gap_sec,
                tactic_book=tactic_book, position_segment_params=position_segment_params,
                reason="mapping_invalid_all_segments" if blocked_segments else "alignment_missing",
                # 整回合无可用映射：坏映射覆盖全段时明示原因，否则保留无映射口径
            )
        stream["pov_observations"] = collect_pov_observations(frames, video_range)
        # 密度第 4 步：先把上下文事实追加进全账（纯加法），再走既有选材。
        # 上下文事实是 kind=state 的后台状态，不在计费类别里：select_round_events
        # 对非计费事实一律保留（reason=unbudgeted_background_or_core），因此它们
        # 无条件进入发布集、不占 token 桶、也不改变任何原有事实的选材与次序。
        if _has_usable_alignment(stream):
            context_facts, context_diagnostic = build_match_context_facts(
                demo=demo, demo_round_no=round_record.demo_round_hint,
                demo_sha256=demo_sha256,
                established_at_sec=video_range["start_sec"],
                ends_at_sec=video_range["end_sec"],
            )
            if context_facts:
                stream["facts"] = sorted(
                    list(stream.get("facts") or []) + context_facts,
                    key=lambda f: (f["established_at_sec"], f["event_tick"], f["fact_id"]),
                )
                stream["key_fact_count"] = sum(f["kind"] in KEY_FACT_KINDS for f in stream["facts"])
            stream.setdefault("diagnostics", {})["match_context"] = context_diagnostic
            economy_facts, economy_diagnostic = build_round_start_economy_facts(
                demo=demo, demo_round_no=round_record.demo_round_hint,
                demo_sha256=demo_sha256, align=align, video_range=video_range,
                enabled=economy_enabled,
            )
            if economy_facts:
                stream["facts"] = sorted(
                    list(stream.get("facts") or []) + economy_facts,
                    key=lambda f: (f["established_at_sec"], f["event_tick"], f["fact_id"]),
                )
                stream["key_fact_count"] = sum(f["kind"] in KEY_FACT_KINDS for f in stream["facts"])
            stream.setdefault("diagnostics", {})[ECONOMY_CONFIG_KEY] = economy_diagnostic
            result_fact = next((fact for fact in stream["facts"] if fact["kind"] == "round_result"), None)
            score_before_fact = next(
                (fact for fact in stream["facts"]
                 if (fact.get("payload") or {}).get("field") == "score_before"), None)
            final_score_facts, final_score_diagnostic = build_round_final_score_facts(
                demo=demo, demo_round_no=round_record.demo_round_hint,
                demo_sha256=demo_sha256, align=align, video_range=video_range,
                result_fact=result_fact, score_before_fact=score_before_fact,
            )
            if final_score_facts:
                stream["facts"] = sorted(
                    list(stream.get("facts") or []) + final_score_facts,
                    key=lambda f: (f["established_at_sec"], f["event_tick"], f["fact_id"]),
                )
            stream.setdefault("diagnostics", {})[FINAL_SCORE_RULE_ID] = final_score_diagnostic
        # 同场叙事要按「本回合全部已成立事实」取成立点：预算选材后的 stream 只留
        # 入选集，未入选的击杀/结果事实不在其中。这份全账随回合暂存，供叙事层引用。
        round_full_facts[round_record.round_no] = list(stream.get("facts") or [])
        # Stage 1 冻结点：context/economy/final_score 之后、select/enrich/narrative 之前。
        # 深拷贝是为了 enrich 就地富化或后续追加都改不到 Stage 3 的 DEM 任务书。
        base_facts_by_round[round_record.round_no] = copy.deepcopy(list(stream.get("facts") or []))
        if blocked_segments:
            stream.setdefault("diagnostics", {})["blocked_segments"] = blocked_segments
        if event_budget is not None:
            full_payload.append({"round_no": round_record.round_no, "round_fact_stream": stream})
            if blocked_segments:
                selections.append({"enabled": True, "round_id": stream["round_id"],
                                   "status": "blocked_segment", "segments": blocked_segments})
            if not _has_usable_alignment(stream):
                selections.append({"enabled": True, "round_id": stream["round_id"],
                                   "status": "skipped", "reason": "blocked_alignment"})
            else:
                stream, selection = select_round_events(
                    stream, event_budget, include_position_segments=include_positions,
                )
                if event_budget.quiet_stretch_fill is not None:
                    stream, snapshot_diagnostic = with_state_snapshots(
                        stream, demo=demo, demo_round_no=round_record.demo_round_hint,
                        demo_sha256=demo_sha256, align=align,
                        settings=event_budget.quiet_stretch_fill,
                        stretched_slots=(selection.get("quiet_stretch_fill") or {}).get("stretches") or [],
                        snapshot_builder=state_snapshot_facts,
                    )
                    selection.setdefault("quiet_stretch_fill", {})["state_snapshot"] = snapshot_diagnostic
                selections.append(selection)
        alignment_status = str((stream.get("alignment") or {}).get("status") or "blocked")
        status_counts[alignment_status if alignment_status in status_counts else "blocked"] += 1
        payload.append({"round_no": round_record.round_no, "round_fact_stream": stream})
        align_by_round[round_record.round_no] = align
        round_meta[round_record.round_no] = {
            "demo_round_no": round_record.demo_round_hint,
            "video_range": dict(video_range),
        }
        handoff_by_round[round_record.round_no] = round_record.raw
        narrative_rounds.append({
            "round_no": int(round_record.round_no),
            "round_id": str(stream.get("round_id") or ""),
            "demo_round_no": int(round_record.demo_round_hint),
            # 累计击杀以完整 DEM 记录为准：成立点依据取选材**之前**的全账 kill
            # （选材只决定讲哪些，不决定战绩；预算未选中的击杀照样进累计）。
            "kill_facts": [fact for fact in round_full_facts.get(round_record.round_no) or []
                           if fact.get("kind") == "kill"],
        })
        if progress_sink is not None:
            try:
                progress_sink(completed, total, "round", None)
            except Exception:
                pass
    if total and not any(_has_usable_alignment(entry["round_fact_stream"]) for entry in payload):
        raise ValueError("no usable segment mapping in any round; rerun Phase2 handoff alignment")
    supply_diagnostic = enrich_round_facts(payload, demo.map_name)
    # 同场叙事三件：必须在 enrich 之后——上一局/本局局型由那一步聚合产出，
    # 顺序反了就拿不到买型对照。三类都是 kind=state 的成品事实，不占 token 桶，
    # 对既有选材结果是纯加法。
    narrative_diagnostic = build_match_narrative_facts(
        payload=payload, demo=demo, demo_sha256=demo_sha256, rounds=narrative_rounds,
        membership_resolver=_team_side_membership,
    )
    return _BaseRuleFacts(
        payload=payload,
        full_payload=full_payload if event_budget is not None else None,
        align_by_round=align_by_round,
        round_meta=round_meta,
        handoff_by_round=handoff_by_round,
        base_facts_by_round=base_facts_by_round,
        demo=demo,
        demo_sha256=demo_sha256,
        handoff_path=str(source.handoff_path),
        video_path=str(source.video_path),
        video_sha256=video_sha256,
        event_budget=event_budget,
        selections=selections,
        spatial_diagnostic=spatial_supply.diagnostics(),
        supply_diagnostic=supply_diagnostic,
        narrative_diagnostic=narrative_diagnostic,
        total=total,
        status_counts=status_counts,
    )


def run_phase3a_rule_facts(
    *,
    handoff_path: Path,
    output_path: Path,
    config_path: Path,
    progress_sink: Callable | None = None,
) -> dict:
    """P3A 四步主干：纯基准 → MVP1 差量 → 在线 VLM → 统一排序单次落盘。

    Stage 1 只建 DEM/P2 基准事实；Stage 2/3 各自惰性导入、只在开关开启时向
    共享事实池做加法，互不导入/引用/调用；Stage 4 统一排序后每个正式产物各写一次。
    """
    config = load_config(config_path)
    output_path = Path(output_path)
    diagnostics_dir = output_path.parent / "diagnostics"

    # ── Stage 1：纯 DEM/P2 基准（函数内无增强符号/开关/导入）──
    base = _build_base_rule_facts(
        config=config, handoff_path=handoff_path, progress_sink=progress_sink,
    )

    # ── Stage 2：MVP1 独立加法注入（关闭时不进函数、不读额外输入、不写摘要键）──
    engagement_stats = None
    if bool((config.get("semantic") or {}).get("p3a_engagement_delta_enabled", False)):
        from sbmachine.commentary.facts.engagement_delta import publish_engagement_deltas

        engagement_stats = publish_engagement_deltas(
            payload=base.payload, full_payload=base.full_payload,
            demo=base.demo, demo_sha256=base.demo_sha256,
            align_by_round=base.align_by_round, round_meta=base.round_meta,
        )

    # ── Stage 3：在线 MVP2 独立加法注入（关闭时不访问视频、.env 或视觉诊断）──
    from sbmachine.commentary.facts.visual_desc import CONFIG_KEY as VISUAL_DESC_CONFIG_KEY
    from sbmachine.commentary.facts.visual_desc import VisualDescConfig

    visual_settings = VisualDescConfig.from_config(config)
    visual_diagnostics = None
    if visual_settings.enabled:
        from sbmachine.commentary.facts.visual_desc import (
            publish_visual_descs,
            write_visual_diagnostics,
        )

        handoff_video = resolve_path(base.video_path)
        visual_video = (handoff_video if handoff_video is not None and handoff_video.is_file()
                        else resolve_path((config.get("paths") or {}).get("video")))
        visual_sha256 = base.video_sha256
        if visual_video is not None and visual_video.is_file():
            visual_sha256 = sha256_file(visual_video)
        visual_diagnostics = publish_visual_descs(
            payload=base.payload, full_payload=base.full_payload,
            base_facts_by_round=base.base_facts_by_round,
            handoff_by_round=base.handoff_by_round,
            demo=base.demo, video_path=visual_video, video_sha256=visual_sha256,
            config=config, settings=visual_settings, diagnostics_dir=diagnostics_dir,
        )

    # ── Stage 4：统一排序、唯一写出点（不再用磁盘产物串接阶段）──
    views = [base.payload] + ([base.full_payload] if base.full_payload is not None else [])
    for view in views:
        for entry in view:
            stream = entry["round_fact_stream"]
            stream["facts"] = sorted(
                stream.get("facts") or [],
                key=lambda f: (float(f.get("established_at_sec") or 0.0),
                               int(f.get("event_tick") or 0), str(f.get("fact_id") or "")),
            )

    first_basis = (base.payload[0]["round_fact_stream"].get("source") or {}).get("rule_basis") or {} if base.payload else {}
    # 逐局规则来源按 round_id 登记；不再输出摘要字段。
    round_rule_bases = [
        {
            "round_id": str((entry["round_fact_stream"] or {}).get("round_id") or ""),
            "round_rule_keys": (((entry["round_fact_stream"] or {}).get("source") or {})
                                 .get("rule_basis") or {}).get("round_rule_keys") or [],
        }
        for entry in base.payload
    ]
    summary: dict[str, Any] = {
        "producer": "phase3a_rule_facts",
        "fact_contract": CONTRACT,
        "rounds_total": base.total,
        "rounds_usable": base.status_counts["usable"],
        "rounds_blocked": base.status_counts["blocked"],
        "rule_basis": {"ledger_id": first_basis.get("ledger_id")},
        "round_rule_bases": round_rule_bases,
        "source": {
            "p2_handoff": base.handoff_path,
            "map_name": base.demo.map_name,
        },
        "output": str(output_path),
        "supply_enrichment": base.supply_diagnostic,
        "match_narrative": base.narrative_diagnostic,
    }
    if engagement_stats is not None:
        summary["engagement_delta"] = engagement_stats
    if visual_diagnostics is not None:
        summary[VISUAL_DESC_CONFIG_KEY] = visual_diagnostics["summary"]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(base.payload, ensure_ascii=False, indent=2), encoding="utf-8")
    diagnostics_dir.mkdir(parents=True, exist_ok=True)
    (diagnostics_dir / "phase3a_spatial.json").write_text(
        json.dumps(base.spatial_diagnostic, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    if visual_diagnostics is not None:
        write_visual_diagnostics(diagnostics_dir=diagnostics_dir, diagnostics=visual_diagnostics)
    if base.event_budget is not None:
        for filename, data in (("phase3a_full_facts.json", base.full_payload),
                               ("phase3a_event_selection.json", base.selections)):
            (diagnostics_dir / filename).write_text(
                json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8",
            )
        summary["event_budget"] = {"capacity": base.event_budget.capacity,
                                   "refill_interval_sec": base.event_budget.refill_interval_sec}
    (diagnostics_dir / "phase3a_rule_facts_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary
