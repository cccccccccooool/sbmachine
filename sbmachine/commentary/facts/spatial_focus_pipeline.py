"""M5-R1/R2 生产接线：P2 写出边界内的空间快照 → 关注对象 → focus_states。

整改计划：docs/plan/commentary-m5-acceptance-remediation-20260910.md §3/§4。
账本：docs/plan/done/m5-spatial-focus-ledger-20260911.md。
followup：docs/plan/commentary-m0-m5-reacceptance-followup-20260911.md §5（S1–S4）。
复合生命周期：docs/plan/commentary-m0-m5-composite-lifecycle-remediation-20260911.md（J1/J2/J3）。

职责链（同一条 p2_round_facts_v2，不另立并行空间 JSON）：
    同源 DEM + 已锁定映射 + 已审核地图模板 + cs_game_rules.spatial
    → 按请求节奏取「截至当前可知」的最近已完成采样（demo.state_upto）
    → compute_local_contacts（完整敌友集合；来源无有效 callout/坐标不成候选）
    → 已知死亡过滤（J1：死亡时刻早于请求的选手不进入候选/接触/理由）
    → select_focus_player（POV 优先，否则规则关注对象；迟滞用当前评分）
    → focus_state 列表（生命周期按复合证据不变量封口）
    → build_round_fact_stream(..., spatial_focus_params, spatial_focus_states)

复合证据生命周期不变量（J1/J2/J3 统一合同）：
    一个关注关系是「空间采样 × POV 观测 × 动作 × 存活状态」的复合体。
    - 成立时刻 = 全部实际前提的最晚时刻（采样映射、POV 观测**实际发生**
      时刻、参与动作映射；不用请求点冒充观测时刻——J2）；
    - 失效时刻 = 全部已知失效边界的最早时刻（下一请求边界、下一有效状态
      成立时刻、精确死亡时刻、POV 观测变化时刻——清空/重确认在观测发生
      时刻生效，不等下一请求——J2）；
    - 死亡约束进入构建输入：死亡时刻早于请求的选手不进入候选、接触成员
      与理由（不只封口旧关系——J1）；较晚死亡不反向否定死亡前的关系；
    - 前提变化 → 新关系段：身份绑定 (采样 tick, 前提序列号)，同采样上
      POV 确认段与清空后规则段 ID 不同（J3）；前提不变的同采样重复请求
      复用同一关系（可复现，不为唯一性随机造 ID）。

边界：
- 快照是唯一空间事实来源；不伪造快照间过点时刻，不在快照之间内插位置；
- event_tick=实际采样 tick；established_at_sec=复合前提最晚时刻（不早于
  event_tick 映射）；requested_tick=触发评估的请求（单独登记不参与身份）；
- POV 观测来自 P2 关键帧 who.pov_player 的最新观测完整状态：明确未知
  （空名字/观战转场）覆盖旧确认，观测携带实际发生 tick；
- 只使用当前快照与「本快照之前已成立」的动作（限片段范围内，A1）；
  理由与 support_fact_ids 只携带选中对象实际参与的动作（R4 §3/§5）。

本模块全部为纯函数；DEM/对齐/模板/POV/死亡时间线由调用方提供，不写文件。
"""
from __future__ import annotations

from sbmachine.commentary.facts.spatial_contacts import compute_local_contacts, limit_display_list
from sbmachine.commentary.facts.spatial_focus import select_focus_player
from sbmachine.commentary.facts.spatial_context import load_map_template

# 空间事实写出所需的最小参数集（账本 §二/§三；缺失即不写出空间事实，
# 不用默认值冒充已配置——与二次整改 R3「参数必须显式来自配置入口」一致）。
_REQUIRED_SPATIAL_PARAMS = (
    "contact_radius_units",
    "nearby_limit_per_side",
    "focus_score_weights",
    "focus_stability",
    "pov_unconfirmed_source_label",
)


def spatial_params_from_rules(rules: dict) -> dict | None:
    """从 cs_game_rules.spatial 提取并校验空间参数；非法/缺失 fail-closed。

    返回 None 表示配置未提供完整空间参数段（不写出空间事实的合法情形）；
    字段存在但类型/数值非法 → ValueError（配置损坏如实失败，不静默降级）。
    """
    spatial = (rules or {}).get("spatial")
    if not isinstance(spatial, dict):
        return None
    if any(key not in spatial for key in _REQUIRED_SPATIAL_PARAMS):
        return None
    radius = spatial["contact_radius_units"]
    if isinstance(radius, bool) or not isinstance(radius, (int, float)) or radius <= 0:
        raise ValueError(f"cs_game_rules.json: spatial.contact_radius_units is invalid: {radius!r}")
    limit = spatial["nearby_limit_per_side"]
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
        raise ValueError(f"cs_game_rules.json: spatial.nearby_limit_per_side is invalid: {limit!r}")
    weights = spatial["focus_score_weights"]
    if not isinstance(weights, dict) or not all(
        isinstance(weights.get(key), (int, float)) and not isinstance(weights.get(key), bool)
        for key in ("enemy_contacts", "teammate_contacts", "recent_local_action")
    ):
        raise ValueError("cs_game_rules.json: spatial.focus_score_weights is invalid")
    stability = spatial["focus_stability"]
    if not isinstance(stability, dict) or not isinstance(stability.get("switch_requires_score_lead"), (int, float)) \
            or isinstance(stability.get("switch_requires_score_lead"), bool) \
            or float(stability["switch_requires_score_lead"]) <= 0:
        raise ValueError("cs_game_rules.json: spatial.focus_stability.switch_requires_score_lead is invalid")
    return {
        "contact_radius_units": float(radius),
        "nearby_limit_per_side": int(limit),
        "focus_score_weights": dict(weights),
        "switch_requires_score_lead": float(stability["switch_requires_score_lead"]),
        "pov_unconfirmed_source_label": str(spatial["pov_unconfirmed_source_label"]),
        "focus_stability_raw": dict(stability),
    }


def _actions_involving(actions: list[dict], player: str) -> list[dict]:
    """选中对象实际参与的动作（attacker/victim/actor/player 任一字段命中）。"""
    out: list[dict] = []
    for action in actions or []:
        if any(str(action.get(key) or "") == player for key in ("attacker", "victim", "actor", "player")):
            out.append(action)
    return out


def _pov_observation_at(pov_timeline: list[tuple[int, str]], tick: int) -> tuple[str, int | None]:
    """截至 tick 的最新 POV 观测：(名字, 观测实际发生 tick)。

    时间线元素 (observed_tick, name) 升序。返回的 observed_tick 是该观测
    **实际发生**的时刻（J2：不用请求点冒充观测时刻）；无任何 ≤tick 的
    观测时返回 ("", None)。
    """
    name, observed_tick = "", None
    for frame_tick, pov_name in pov_timeline:
        if frame_tick > tick:
            break
        name, observed_tick = pov_name, frame_tick
    return name, observed_tick


def _pov_lapsed_between(
    pov_timeline: list[tuple[int, str]],
    carried_observed_tick: int,
    carried_name: str,
    request_tick: int,
) -> bool:
    """(carried_observed_tick, request_tick] 期间 POV 状态是否失效过。

    R1（尾项修补计划 §3）：同采样复用前检查——期间任一观测的名字与
    carried 段的名字不同（清空/换人，即使之后恢复同名）即为失效过，
    旧段已被观测变化截断，不得复用。carried_observed_tick=0（无观测
    记录）时不判失效（保守复用，与旧行为一致）。
    """
    if carried_observed_tick <= 0:
        return False
    for frame_tick, pov_name in pov_timeline:
        if carried_observed_tick < frame_tick <= request_tick and pov_name != carried_name:
            return True
    return False


def build_spatial_focus_states(
    *,
    map_name: str | None,
    demo,
    demo_round_no: int,
    align,
    video_range: dict[str, float],
    snapshot_ticks: list[int],
    established_actions_by_tick: dict[int, list[dict]] | None = None,
    pov_by_tick: dict[int, list[tuple[int, str]]] | None = None,
    spatial_params: dict,
    exact_death_sec_by_player: dict[str, float] | None = None,
) -> list[dict]:
    """按快照请求 tick 序列构建 focus_states（复合证据生命周期版，J1/J2/J3）。

    snapshot_ticks：请求 DEM tick（升序、去重、片段范围内）。每个请求的
    实际人物状态用 demo.state_upto 取"截至该时刻可知"的最近已完成采样；
    无可用过去采样 → 该请求无空间事实，不猜位置。

    established_actions_by_tick：请求 tick → 已成立动作列表（限片段范围内，
    A1）。动作窗口 = (上一实际采样, 本实际采样]；只有选中对象实际参与的
    动作进入理由与 support_fact_ids。

    pov_by_tick：请求 tick → POV 观测时间线 [(observed_tick, name), ...]
    （升序；调用方从 P2 关键帧构建）。管线按 `_pov_observation_at` 取截至
    请求的最新观测及其**实际发生时刻**——观测变化（清空/重确认）在观测
    时刻生效（J2），不用请求点冒充观测点。

    exact_death_sec_by_player：选手名 → 精确死亡时刻（视频秒，片段内击杀
    established）。双重作用（J1）：死亡早于请求的选手不进入候选/接触成员/
    理由（构建输入约束）；死亡晚于关系成立的，关系有效期止于死亡时刻。

    输出每项含：established_at_sec（复合前提最晚时刻）、event_tick（实际
    采样）、requested_tick（触发评估的请求）、premise_seq（前提序列号，
    参与关系身份——J3）、valid_until_sec（全部失效边界最早者）。
    """
    template = load_map_template(map_name)
    actions_by_tick = established_actions_by_tick or {}
    pov_map = pov_by_tick or {}
    deaths = exact_death_sec_by_player or {}
    weights = dict(spatial_params["focus_score_weights"])
    lead = float(spatial_params["switch_requires_score_lead"])
    limit = int(spatial_params["nearby_limit_per_side"])
    max_distance = max(1, int(round(float(getattr(demo, "tick_rate", 64) or 64))))

    request_ticks = sorted(set(int(t) for t in snapshot_ticks))
    start_sec = float(video_range["start_sec"])
    end_sec = float(video_range["end_sec"])

    raw_states: list[dict] = []
    last_focus_name: str | None = None
    last_snapshot_tick: int | None = None
    # 同采样复用（S2/J3）：记录当前关系的非空间前提（POV 观测身份 + 观测时刻），
    # 前提变化才新开关系段
    carried_premise: dict | None = None

    for request_tick in request_ticks:
        request_sec = round(float(align.to_video_time(request_tick)), 3)
        players, snapshot_tick = demo.state_upto(request_tick, demo_round_no, max_distance_ticks=max_distance)
        if not players or snapshot_tick is None:
            last_focus_name = None
            last_snapshot_tick = None
            carried_premise = None
            continue
        snapshot_tick = int(snapshot_tick)
        pov_name, pov_observed_tick = _pov_observation_at(
            pov_map.get(request_tick) or [], request_tick,
        )
        same_sample = last_snapshot_tick == snapshot_tick

        # J1：已知死亡约束构建输入——死亡时刻早于本请求的选手不进入候选、
        # 接触成员与理由（不只封口旧关系）。较晚死亡不反向否定（封口阶段处理）。
        dead_before_request = {
            name for name, death_sec in deaths.items()
            if death_sec <= request_sec + 1e-6
        }
        live_players = [p for p in players if str(p.get("name") or "") not in dead_before_request]

        # 动作窗口 (上一实际采样, 本实际采样] ∩ [片段起点, ∞)（A1）
        window_lo = last_snapshot_tick if last_snapshot_tick is not None else None
        actions = [
            action
            for bucket_tick, bucket in actions_by_tick.items()
            if bucket_tick <= request_tick
            for action in bucket
            if int(action.get("tick") or 0) <= snapshot_tick
            and (window_lo is None or window_lo < int(action.get("tick") or 0))
            and float(align.to_video_time(int(action.get("tick") or 0))) >= start_sec - 1e-6
        ]

        # 同采样 + POV 状态（观测名字）未变**且期间未失效过**：复用当前关系，
        # 推进确认边界到本请求，不开新段（S2/J3：前提状态不变可复现同一身份）。
        # R1（尾项修补计划 §3）：复用不能只比较最终名字——若 (上一确认观测,
        # 本请求] 期间出现过名字不同的观测（清空/换人后恢复同名），旧段已被
        # 观测变化截断，必须开新段（恢复段从本请求求值时刻成立，不回填间隙）。
        if (
            same_sample
            and carried_premise is not None
            and carried_premise.get("pov_name") == pov_name
            and not _pov_lapsed_between(
                pov_map.get(request_tick) or [],
                int(carried_premise.get("pov_observed_tick") or 0),
                pov_name, request_tick,
            )
        ):
            carried_premise["last_request_tick"] = request_tick
            if raw_states:
                raw_states[-1]["_last_request_tick"] = request_tick
                raw_states[-1]["requested_tick"] = request_tick
            continue

        contacts = compute_local_contacts(
            template, live_players, contact_radius_units=spatial_params["contact_radius_units"],
        )
        if not contacts:
            last_focus_name = None
            last_snapshot_tick = None
            carried_premise = None
            continue

        previous = {"player": last_focus_name} if last_focus_name else None
        focus = select_focus_player(
            contacts, live_players, actions,
            pov_player=pov_name,
            focus_weights=weights,
            switch_requires_score_lead=lead,
            previous=previous,
        )
        if focus is None:
            last_focus_name = None
            last_snapshot_tick = None
            carried_premise = None
            continue

        entry = contacts[focus["player"]]
        focus_player = next((p for p in live_players if str(p.get("name")) == focus["player"]), {})
        focus_callout = str(focus_player.get("callout") or "")
        template_node = (template.get("callouts") or {}).get(focus_callout)
        reason_parts = []
        if focus["source"] == "pov":
            reason_parts.append("POV 可靠，围绕观看对象组织")
        else:
            reason_parts.append(
                f"局部存在{entry['enemy_count']}名可接触对手、{entry['teammate_count']}名可接触队友"
            )
        focus_actions = _actions_involving(actions, focus["player"])
        support_ids = sorted({
            str(action.get("stable_fact_id"))
            for action in focus_actions if action.get("stable_fact_id")
        })
        if focus_actions:
            reason_parts.append("且当前窗内有已成立动作")
        if entry["unproven_enemy_count"] or entry["unproven_teammate_count"]:
            reason_parts.append(
                f"另有{entry['unproven_enemy_count']}名对手、{entry['unproven_teammate_count']}名队友位置未知未计入"
            )

        # 复合成立时刻（J2）：全部实际前提的最晚时刻——空间采样映射、
        # POV 观测**实际发生**时刻（pov 关系才计入；规则关系以触发请求时刻
        # 起算，不得"在过去成立"）、参与动作映射。
        premise_secs = [
            round(float(align.to_video_time(snapshot_tick)), 3),
            request_sec,
        ]
        if focus["source"] == "pov" and pov_observed_tick is not None:
            premise_secs.append(round(float(align.to_video_time(pov_observed_tick)), 3))
        for action in focus_actions:
            premise_secs.append(round(float(align.to_video_time(int(action.get("tick") or 0))), 3))
        established = max(premise_secs)

        raw_states.append({
            "established_at_sec": established,
            "event_tick": snapshot_tick,
            "requested_tick": request_tick,
            "_last_request_tick": request_tick,
            "_pov_name": pov_name,
            "_pov_observed_tick": pov_observed_tick,
            "_contact_members": {e["name"] for e in entry["enemies"]} | {t["name"] for t in entry["teammates"]} | {focus["player"]},
            "focus": {
                "player": focus["player"],
                "side": str(focus_player.get("side") or ""),
                "callout": focus_callout,
                "callout_zh": str(template_node.get("zh") or "") if isinstance(template_node, dict) else "",
                "enemy_count": int(entry["enemy_count"]),
                "teammate_count": int(entry["teammate_count"]),
                "source": str(focus["source"]),
                "pov_confirmed": bool(focus["source"] == "pov"),
            },
            "reason": "，".join(reason_parts),
            "support_fact_ids": support_ids,
            "display_enemies": [e["name"] for e in limit_display_list(entry["enemies"], limit)],
            "display_teammates": [t["name"] for t in limit_display_list(entry["teammates"], limit)],
        })
        last_focus_name = str(focus["player"])
        last_snapshot_tick = snapshot_tick
        carried_premise = {
            "pov_name": pov_name,
            "pov_observed_tick": pov_observed_tick,
            "last_request_tick": request_tick,
        }

    # 前提序列号（J3）：每个关系段在本次单回合生成内的确定性段序号
    # （enumerate(raw_states)，尾项修补计划 R2 如实口径）——同采样上前提
    # 不同的段获得不同序号，进入关系身份。已验证：单次唯一、同输入复现、
    # 更晚事件不改早段 ID；不承诺修改前序采样或重新裁片后序号/ID 不变。
    # 前提不变的同采样复用段不产生新条目（上面的 continue），序号稳定。
    for seq_no, state in enumerate(raw_states):
        state["premise_seq"] = seq_no

    # 封口：失效时刻 = 全部已知失效边界最早者
    request_pos = {tick: index for index, tick in enumerate(request_ticks)}
    states: list[dict] = []
    for index, state in enumerate(raw_states):
        bounds = [end_sec]
        # 下一请求边界（无论求值成败）与下一有效状态成立时刻
        next_pos = request_pos[state["_last_request_tick"]] + 1
        if next_pos < len(request_ticks):
            bounds.append(round(float(align.to_video_time(request_ticks[next_pos])), 3))
        if index + 1 < len(raw_states):
            bounds.append(float(raw_states[index + 1]["established_at_sec"]))
        # 精确死亡（S3/J1）：关系涉及的任一成员在成立之后死亡 → 不越过死亡
        # 时刻（较晚死亡不反向否定成立前的关系——death > established 才截断）
        for member in state.pop("_contact_members"):
            death = deaths.get(member)
            if death is not None and death > state["established_at_sec"] + 1e-6:
                bounds.append(round(float(death), 3))
        # POV 观测变化（J2）：本关系的 POV 前提被后续观测（清空/换人）取代的，
        # 在**观测发生时刻**失效，不等下一请求。观测时间线由各请求携带，
        # 下一观测 = 时间线上晚于本段观测的首个变化。
        pov_tick = state.pop("_pov_observed_tick", None)
        state.pop("_pov_name", None)
        if pov_tick is not None:
            next_change_sec = _next_pov_change_sec(
                pov_map, request_ticks, align, pov_tick, state["_last_request_tick"],
            )
            if next_change_sec is not None:
                bounds.append(next_change_sec)
        state["valid_until_sec"] = round(min(bounds), 3)
        state.pop("_last_request_tick", None)
        states.append(state)
    return states


def _next_pov_change_sec(
    pov_map: dict[int, list[tuple[int, str]]],
    request_ticks: list[int],
    align,
    pov_observed_tick: int,
    last_request_tick: int,
) -> float | None:
    """本段 POV 前提之后的首个观测变化时刻（视频秒）；无变化返回 None。

    扫描晚于本段观测的各请求时间线：首个名字与 (pov_observed_tick 处名字)
    不同的观测即失效边界。观测变化在**观测发生时刻**生效（J2），即使它
    早于携带它的请求点。
    """
    observed_names: dict[int, str] = {}
    for frame_tick, name in sorted(
        (obs for timeline in pov_map.values() for obs in timeline)
    ):
        observed_names[frame_tick] = name
    current_name = observed_names.get(pov_observed_tick, "")
    for frame_tick in sorted(observed_names):
        if frame_tick > pov_observed_tick and observed_names[frame_tick] != current_name:
            return round(float(align.to_video_time(frame_tick)), 3)
    return None
