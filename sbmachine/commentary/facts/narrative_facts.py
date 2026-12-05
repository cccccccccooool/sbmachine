"""同场叙事成品事实（A 供给侧程序聚合）：累计击杀、上一局对照、本图主线。

设计正本 docs（操作侧）：同场三件只做**同一场**内的聚合，跨场历史不在本层。
三类都是 kind=state（不新造 kind），用 payload.context_phase 与既有相位并列区分，
与 match_context / round_buy_style / round_final_score 同一套纪律：同 kind 分相位，
消费者按自己的相位读取。state 不在计费类别里，A 出口无条件发布、不占 token 桶，
因此本层对既有选材结果是纯加法。

三条硬纪律（简报与设计稿一致）：
- 一切计数与对照在这里算成成品事实，写手只引用、不自算；
- 每条事实带 established_at，只允许引用成立时点不晚于依据的事实——因此本层的
  成立时点一律取「最后一个依据事实的成立时点」，绝不提前；
- 依据不全就缺哪项缺哪项（payload 的 missing 列出缺口原因），不推算、不猜。

同场三件：
1. player_match_tally：每条 kill 记录后更新该选手本场累计（击杀数、爆头数、
   本局内已击杀数）。累计以截至当时的完整 DEM 记录为准；身份不明确的击杀
   不计入、不猜，出现即整条标「已观测」口径（tally_scope=observed_only）。
2. previous_round_digest：每局局首一条，上一局胜方/胜法、比分（引
   round_final_score）、上局与本局局型对照（两侧均引 round_buy_style 既有标签）、
   上一局关键事件的事实编号。
3. match_thread：首版三类模式（三连胜、击杀里程碑、连续两局强起失利后转经济局），
   只在模式完成时生成，payload 附构成事实编号；只记模式成立，不写因果，
   不预测后续。
"""
from __future__ import annotations

from typing import Any, Callable

from sbmachine.commentary.facts.round_facts import KEY_FACT_KINDS

CONTEXT_STATE_KIND = "state"

TALLY_PHASE = "player_match_tally"
TALLY_RULE_ID = "player_match_tally"
DIGEST_PHASE = "previous_round_digest"
DIGEST_RULE_ID = "previous_round_digest"
THREAD_PHASE = "match_thread"
THREAD_RULE_ID = "match_thread"

# 到达标记：局首对照按「局首到达」进 timeline；主线只在模式新成立时到达。
# 累计击杀不进到达表（纯背景支撑，按 valid_until 有效）。
ROUND_START_ARRIVAL_MARKER = "round_start_arrival"
THREAD_ARRIVAL_MARKER = "match_thread_arrival"

# 摘要阈值（只管 coverage_hint 是否给提示行，不管事实本身生成）：
# 累计击杀本图首次 10 杀、此后每增 5 杀；本局首次达到 2 杀。
TALLY_HINT_FIRST_KILLS = 10
TALLY_HINT_STEP_KILLS = 5
TALLY_HINT_ROUND_KILLS = 2

# 主线模式阈值（程序判定，payload 只陈述模式成立）。
STREAK_THREAD_WINS = 3
FORCE_LOSS_THREAD_ROUNDS = 2


def _fact(*, fact_id: str, event_tick: int, established: float, valid_until: float | None,
          payload: dict[str, Any], depends_on: list[str], evidence_ref: str) -> dict:
    return {
        "fact_id": fact_id,
        "kind": CONTEXT_STATE_KIND,
        "event_tick": int(event_tick),
        "established_at_sec": round(float(established), 3),
        "observed_at_sec": None,
        "valid_until_sec": None if valid_until is None else round(float(valid_until), 3),
        "payload": payload,
        "depends_on": [fid for fid in depends_on if fid],
        "evidence_ref": evidence_ref,
    }


def _membership_side(membership: dict | None, steamid: str) -> str | None:
    """队伍身份字段给出的当局侧别；不在该局名单里就是身份不明确（None）。"""
    if not membership or not steamid:
        return None
    if steamid in (membership.get("ct_key") or ()):
        return "CT"
    if steamid in (membership.get("t_key") or ()):
        return "T"
    return None


def _side_team_key(membership: dict | None, side: str) -> tuple[str, ...] | None:
    if not membership:
        return None
    if side == "CT":
        return tuple(membership.get("ct_key") or ())
    if side == "T":
        return tuple(membership.get("t_key") or ())
    return None


def _milestone_kills(count: int) -> bool:
    if count < TALLY_HINT_FIRST_KILLS:
        return False
    return (count - TALLY_HINT_FIRST_KILLS) % TALLY_HINT_STEP_KILLS == 0


def _match_kill_index(demo) -> dict[int, list[dict]]:
    """按 DEM 回合号索引全量去重击杀记录；只读，不改事实流。"""
    index: dict[int, list[dict]] = {}
    for kill in demo.kills:
        if not isinstance(kill, dict) or kill.get("is_corpse_shoot"):
            continue
        try:
            round_no = int(kill.get("round_no") or 0)
        except (TypeError, ValueError):
            continue
        index.setdefault(round_no, []).append(kill)
    for round_no, items in index.items():
        seen: set[tuple[int, str, str]] = set()
        dedup: list[dict] = []
        for kill in sorted(items, key=lambda item: int(item.get("tick", -1))):
            key = (int(kill.get("tick", -1)), str(kill.get("attacker") or ""),
                   str(kill.get("victim") or ""))
            if key in seen:
                continue
            seen.add(key)
            dedup.append(kill)
        index[round_no] = dedup
    return index


def _round_kill_window(demo, demo_round_no: int) -> tuple[int, int] | None:
    """本局有效击杀窗口 [冻局结束（无则开始）, 局终 tick]。

    DEM 的击杀记录里混有不属本局的噪声：第 1 局开局 tick 之前的暖场击杀、
    以及局终 tick 之后的收尾击杀。它们不是本局战绩，计入累计会把「本场累计」
    抬高。窗口两端都取 DEM 明确给出的 tick，不自造边界。
    """
    try:
        meta = demo.round_by_no(demo_round_no)
    except IndexError:
        return None
    raw_lo = meta.get("freeze_end_tick") or meta.get("start_tick")
    raw_hi = meta.get("end_tick")
    try:
        lo = int(raw_lo)
        hi = int(raw_hi)
    except (TypeError, ValueError):
        return None
    if lo <= 0 or hi <= 0 or hi < lo:
        return None
    return lo, hi


def build_player_match_tally_facts(*, rounds: list[dict], demo, demo_sha256: str,
                                   match_end_sec: float,
                                   ) -> tuple[dict[int, list[dict]], list[dict], dict[str, Any]]:
    """累计击杀事实：每条 kill 记录后更新该选手的本场累计。

    round 顺序即比赛顺序；累计以完整 DEM 击杀记录为准，只有「该条击杀在本回合
    视频区间内有成立时点」时才落一条事实（不把区间外的时刻冒充成立点）。
    选手身份以 DEM 记录的 steamid 与当局队伍名单核对，不明确的那条不计入、
    不猜，并让整条事实转「已观测」口径。
    payload 额外留 kill_fact_id，便于回查这条累计依据的是哪条击杀事实。
    """
    facts_by_round: dict[int, list[dict]] = {}
    milestones: list[dict] = []
    per_player: dict[str, dict[str, Any]] = {}
    round_kills: dict[str, int] = {}
    cumulative = 0
    identity_gap = 0
    unobserved: list[dict] = []
    identity_gaps: list[dict] = []
    excluded: list[dict] = []
    match_kills: dict[int, list[dict]] | None = None
    current_round = None
    for ctx in rounds:
        round_no = int(ctx["round_no"])
        if round_no != current_round:
            round_kills = {}
            current_round = round_no
        if match_kills is None:
            match_kills = _match_kill_index(demo)
        in_range: dict[tuple[int, str, str], dict] = {}
        for fact in ctx.get("kill_facts") or []:
            payload = fact.get("payload") or {}
            in_range[(int(fact["event_tick"]), str(payload.get("attacker") or ""),
                      str(payload.get("victim") or ""))] = fact
        membership = ctx.get("membership")
        window = _round_kill_window(demo, int(ctx["demo_round_no"]))
        for kill in match_kills.get(int(ctx["demo_round_no"])) or []:
            tick = int(kill.get("tick", -1))
            if window is not None and not (window[0] <= tick <= window[1]):
                # 窗口外的记录不属本局（暖场／收尾），不计入、也不冒充本局战绩。
                excluded.append({"round_no": round_no, "tick": tick,
                                 "window": list(window),
                                 "attacker": str(kill.get("attacker") or "")})
                continue
            attacker = str(kill.get("attacker") or "").strip()
            victim = str(kill.get("victim") or "").strip()
            steamid = str(kill.get("attacker_steamid") or "").strip()
            side = _membership_side(membership, steamid)
            if not attacker or not steamid or side is None:
                identity_gap += 1
                identity_gaps.append({"round_no": round_no, "tick": tick,
                                      "attacker": attacker,
                                      "reason": "identity_unresolved" if attacker else "attacker_missing"})
                continue
            cumulative += 1
            state = per_player.setdefault(attacker, {"kills": 0, "headshots": 0, "headshot_unknown": 0})
            state["kills"] += 1
            headshot = kill.get("headshot")
            if isinstance(headshot, bool):
                if headshot:
                    state["headshots"] += 1
            else:
                state["headshot_unknown"] += 1
            round_kills[attacker] = round_kills.get(attacker, 0) + 1
            round_count = round_kills[attacker]
            basis = in_range.get((tick, attacker, victim))
            if basis is None:
                # 该击杀落在本回合视频区间外：计数成立（记录在这里），但不冒充事实成立点。
                unobserved.append({"round_no": round_no, "tick": tick, "attacker": attacker,
                                   "reason": "no_established_at_in_video_range"})
                continue
            milestone: dict[str, int] = {}
            if _milestone_kills(state["kills"]):
                milestone["match_kills"] = int(state["kills"])
            if round_count >= TALLY_HINT_ROUND_KILLS:
                milestone["round_kills"] = int(round_count)
            # MVP4 瘦身：只在本局多杀（>=2K）或本场击杀里程碑（10/15/20...）时发布累计事实，
            # 淘汰利用率不足 5% 的普通单杀流水账。
            if not milestone:
                continue
            payload: dict[str, Any] = {
                "context_phase": TALLY_PHASE,
                "player": attacker,
                "team_side": side,
                "match_kills": int(state["kills"]),
                "round_kills": int(round_count),
                "tally_scope": "observed_only" if identity_gap else "full_match",
                "hint_milestone": milestone,
            }
            if state["headshots"]:
                payload["match_headshots"] = int(state["headshots"])
            if state["headshot_unknown"]:
                payload["headshot_unknown"] = int(state["headshot_unknown"])
            if identity_gap:
                payload["identity_gap_kills"] = int(identity_gap)
            basis_id = str(basis["fact_id"])
            fact = _fact(
                fact_id=f"{ctx['round_id']}_tally_{len(facts_by_round.get(round_no) or []) + 1:03d}",
                event_tick=int(basis["event_tick"]),
                established=float(basis["established_at_sec"]),
                valid_until=match_end_sec,
                payload=payload,
                depends_on=[basis_id],
                evidence_ref=f"demo_kills:{ctx['demo_round_no']}:{tick}",
            )
            facts_by_round.setdefault(round_no, []).append(fact)
            if milestone.get("match_kills"):
                milestones.append({
                    "round_no": round_no,
                    "tally_fact_id": fact["fact_id"],
                    "kill_fact_id": str(basis["fact_id"]),
                    "event_tick": int(basis["event_tick"]),
                    "established_at_sec": float(basis["established_at_sec"]),
                    "player": attacker,
                    "team_side": side,
                    "match_kills": int(state["kills"]),
                    "threshold": int(milestone["match_kills"]),
                })
    diagnostic = {
        "facts": sum(len(items) for items in facts_by_round.values()),
        "kill_records": cumulative + identity_gap,
        "counted_kills": cumulative,
        "identity_gap_kills": len(identity_gaps),
        "unobserved_kill_sites": len(unobserved),
        "excluded_out_of_round": len(excluded),
        "identity_gaps": identity_gaps,
        "unobserved": unobserved,
        "excluded": excluded,
        "players": {name: dict(values) for name, values in sorted(per_player.items())},
        "milestones": [item["threshold"] for item in milestones],
    }
    return facts_by_round, milestones, diagnostic


def _facts_of(stream: dict, *, kind: str | None = None, phase: str | None = None) -> list[dict]:
    out = []
    for fact in stream.get("facts") or []:
        payload = fact.get("payload") or {}
        if kind is not None and fact.get("kind") != kind:
            continue
        if phase is not None and str(payload.get("context_phase") or "") != phase:
            continue
        out.append(fact)
    return out


def _last_fact(facts: list[dict]) -> dict | None:
    if not facts:
        return None
    return max(facts, key=lambda fact: (float(fact["established_at_sec"]), str(fact["fact_id"])))


def _key_event(facts: list[dict], *, limit_established: float) -> dict | None:
    """上一局的关键事件：成立时点最靠后的一件关键事件（不评价重要性）。

    只从既有 KEY_FACT_KINDS 里取，且不得晚于 digest 的成立时点。
    """
    candidates = [fact for fact in facts
                  if fact.get("kind") in KEY_FACT_KINDS
                  and float(fact["established_at_sec"]) <= limit_established + 1e-6]
    chosen = _last_fact(candidates)
    if chosen is None:
        return None
    return {"fact_id": str(chosen["fact_id"]), "kind": str(chosen.get("kind")),
            "established_at_sec": float(chosen["established_at_sec"]),
            "selection_rule": "last_key_event_by_established_at"}


def build_previous_round_digests(*, payload: list[dict], match_end_sec: float | None = None,
                                 ) -> tuple[dict[int, list[dict]], dict[str, Any]]:
    """每局局首一条上一局对照（含买型晚到时的补发更新条）。

    成立时点＝max（上一局 round_result 成立时点，本局局首）；只含已成立信息。
    本局买型晚于该时点成立时，另发一条 update 事实（成立时点＝买型成立时点），
    不改已发 digest 的成立时点。
    """
    streams = {int(entry["round_no"]): entry.get("round_fact_stream") or {} for entry in payload}
    order = sorted(streams)
    facts_by_round: dict[int, list[dict]] = {}
    digests: list[dict] = []
    updates: list[dict] = []
    gaps: list[dict] = []
    for index, round_no in enumerate(order):
        if index == 0:
            continue  # 首局没有上一局
        stream = streams[round_no]
        previous_no = order[index - 1]
        previous = streams[previous_no]
        start_sec = float((stream.get("video_range") or {}).get("start_sec") or 0.0)
        end_sec = float((stream.get("video_range") or {}).get("end_sec") or start_sec)
        previous_result = _last_fact(_facts_of(previous, kind="round_result"))
        established = start_sec
        if previous_result is not None:
            established = max(float(previous_result["established_at_sec"]), start_sec)
        missing: list[str] = []
        payload_out: dict[str, Any] = {
            "context_phase": DIGEST_PHASE,
            "rule_id": DIGEST_RULE_ID,
            "arrival_marker": ROUND_START_ARRIVAL_MARKER,
            "round_no": int(stream.get("round_no") or round_no),
            "previous_round_no": int(previous.get("round_no") or previous_no),
        }
        depends: list[str] = []
        if previous_result is not None and float(previous_result["established_at_sec"]) <= established + 1e-6:
            result_payload = previous_result.get("payload") or {}
            winner = str(result_payload.get("winner") or "").upper()
            if winner in {"CT", "T"}:
                payload_out["previous_winner_side"] = winner
            else:
                missing.append("previous_winner")
            if result_payload.get("end_way"):
                payload_out["previous_end_way"] = str(result_payload["end_way"])
            elif result_payload.get("reason"):
                payload_out["previous_reason"] = str(result_payload["reason"])
            depends.append(str(previous_result["fact_id"]))
        else:
            missing.extend(["previous_winner", "previous_end_way"])

        final_score = _last_fact(_facts_of(previous, phase="round_final_score"))
        score_before = next((fact for fact in previous.get("facts") or []
                             if (fact.get("payload") or {}).get("field") == "score_before"), None)
        after = None
        before = None
        if final_score is not None and float(final_score["established_at_sec"]) <= established + 1e-6:
            score_payload = final_score.get("payload") or {}
            after = {"ct_score": score_payload.get("ct_score"), "t_score": score_payload.get("t_score"),
                     "score_source": score_payload.get("score_source"),
                     "fact_id": str(final_score["fact_id"])}
            depends.append(str(final_score["fact_id"]))
        if score_before is not None:
            before_payload = score_before.get("payload") or {}
            before = {"ct_score": before_payload.get("ct_score"), "t_score": before_payload.get("t_score"),
                      "fact_id": str(score_before["fact_id"])}
            depends.append(str(score_before["fact_id"]))
        if after is None or before is None:
            missing.append("score_change")
        else:
            payload_out["score"] = {"before": before, "after": after}

        previous_style = _last_fact(_facts_of(previous, phase="round_buy_style"))
        if previous_style is not None and float(previous_style["established_at_sec"]) <= established + 1e-6:
            style_payload = previous_style.get("payload") or {}
            payload_out["previous_buy_style"] = {
                "ct_style_zh": style_payload.get("ct_style_zh"),
                "t_style_zh": style_payload.get("t_style_zh"),
                "fact_id": str(previous_style["fact_id"]),
            }
            depends.append(str(previous_style["fact_id"]))
        else:
            missing.append("previous_buy_style")

        key_event = _key_event(previous.get("facts") or [], limit_established=established)
        if key_event is not None:
            payload_out["key_event"] = key_event
            depends.append(key_event["fact_id"])
        else:
            missing.append("key_event")

        current_style = _last_fact(_facts_of(stream, phase="round_buy_style"))
        current_style_payload = None
        if current_style is not None:
            style_payload = current_style.get("payload") or {}
            current_style_payload = {
                "ct_style_zh": style_payload.get("ct_style_zh"),
                "t_style_zh": style_payload.get("t_style_zh"),
                "fact_id": str(current_style["fact_id"]),
                "established_at_sec": float(current_style["established_at_sec"]),
            }
        late_style = (current_style_payload is not None
                      and current_style_payload["established_at_sec"] > established + 1e-6)
        if current_style_payload is not None and not late_style:
            payload_out["current_buy_style"] = current_style_payload
            depends.append(current_style_payload["fact_id"])
        else:
            missing.append("current_buy_style")
        if missing:
            payload_out["missing"] = list(missing)

        round_id = str(stream.get("round_id") or f"r{round_no:03d}")
        digest_fact = _fact(
            fact_id=f"{round_id}_previous_round_digest",
            event_tick=int(previous_result["event_tick"]) if previous_result is not None
            else int(stream.get("event_tick") or 0) or 0,
            established=established,
            valid_until=end_sec if match_end_sec is None else max(end_sec, established),
            payload=payload_out,
            depends_on=depends,
            evidence_ref=f"round_digest:{round_no}:{previous_no}",
        )
        facts_by_round.setdefault(round_no, []).append(digest_fact)
        digests.append({"round_no": round_no, "previous_round_no": previous_no,
                        "established_at_sec": digest_fact["established_at_sec"],
                        "missing": list(missing)})
        if missing:
            gaps.append({"round_no": round_no, "previous_round_no": previous_no,
                         "missing": list(missing)})

        if late_style:
            update_payload = dict(payload_out)
            update_payload["update"] = True
            update_payload["digest_fact_id"] = digest_fact["fact_id"]
            update_payload["digest_established_at_sec"] = digest_fact["established_at_sec"]
            update_payload["current_buy_style"] = current_style_payload
            remaining = [key for key in (update_payload.get("missing") or []) if key != "current_buy_style"]
            if remaining:
                update_payload["missing"] = remaining
            else:
                update_payload.pop("missing", None)
            update_fact = _fact(
                fact_id=f"{round_id}_previous_round_digest_buy_style",
                event_tick=int(current_style["event_tick"]),
                established=float(current_style["established_at_sec"]),
                valid_until=max(end_sec, float(current_style["established_at_sec"])),
                payload=update_payload,
                depends_on=list(depends) + [current_style_payload["fact_id"], digest_fact["fact_id"]],
                evidence_ref=f"round_digest:{round_no}:buy_style_update",
            )
            facts_by_round.setdefault(round_no, []).append(update_fact)
            updates.append({"round_no": round_no,
                            "established_at_sec": update_fact["established_at_sec"]})
    diagnostic = {
        "facts": len(digests), "updates": len(updates),
        "per_round": digests, "gaps": gaps,
        "update_rounds": [item["round_no"] for item in updates],
    }
    return facts_by_round, diagnostic


def build_match_thread_facts(*, payload: list[dict], rounds: list[dict],
                             match_end_sec: float,
                             milestones: list[dict]) -> tuple[dict[int, list[dict]], dict[str, Any]]:
    """本图主线：只报已成立的模式，只在模式完成时生成，不预测后续。

    首版三类：
    ①某队三连胜（按队伍身份跨换边延续，结果缺口中断走势）；
    ②击杀里程碑（与累计击杀的摘要阈值同口径）；
    ③连续两局强起失利后转经济局。
    换图清零：本层只处理同一场 DEM 的分局序列，跨图不延续。
    """
    streams = {int(entry["round_no"]): entry.get("round_fact_stream") or {} for entry in payload}
    membership_by_round = {int(ctx["round_no"]): ctx.get("membership") for ctx in rounds}
    facts_by_round: dict[int, list[dict]] = {}
    threads: list[dict] = []

    def _emit(round_no: int, *, event_tick: int, established: float, payload_out: dict[str, Any],
              depends: list[str], suffix: str) -> None:
        stream = streams.get(round_no) or {}
        round_id = str(stream.get("round_id") or f"r{round_no:03d}")
        fact = _fact(
            fact_id=f"{round_id}_match_thread_{suffix}",
            event_tick=event_tick,
            established=established,
            valid_until=match_end_sec,
            payload={"context_phase": THREAD_PHASE, "rule_id": THREAD_RULE_ID,
                     "arrival_marker": THREAD_ARRIVAL_MARKER, **payload_out},
            depends_on=depends,
            evidence_ref=f"match_thread:{round_no}:{suffix}",
        )
        facts_by_round.setdefault(round_no, []).append(fact)
        threads.append({"round_no": round_no, "pattern": payload_out.get("pattern"),
                        "established_at_sec": fact["established_at_sec"],
                        "fact_id": fact["fact_id"]})

    # ①三连胜：按队伍身份（steamid 集合）跨换边延续；缺结果的局中断走势。
    streak_team: tuple[str, ...] | None = None
    streak_members: list[dict] = []
    for round_no in sorted(streams):
        stream = streams[round_no]
        result = _last_fact(_facts_of(stream, kind="round_result"))
        membership = membership_by_round.get(round_no)
        winner_side = str((result.get("payload") or {}).get("winner") or "").upper() if result else ""
        team_key = _side_team_key(membership, winner_side) if winner_side in {"CT", "T"} else None
        if result is None or not team_key:
            streak_team, streak_members = None, []
            continue
        if streak_team == team_key:
            streak_members.append({"round_no": round_no, "fact_id": str(result["fact_id"]),
                                   "winner_side": winner_side})
        else:
            streak_team = team_key
            streak_members = [{"round_no": round_no, "fact_id": str(result["fact_id"]),
                               "winner_side": winner_side}]
        if len(streak_members) == STREAK_THREAD_WINS:
            side_label = streak_members[-1]["winner_side"]
            _emit(
                round_no,
                event_tick=int(result["event_tick"]),
                established=float(result["established_at_sec"]),
                payload_out={
                    "pattern": "team_win_streak",
                    "wins": STREAK_THREAD_WINS,
                    "team_side": side_label,
                    "round_nos": [item["round_no"] for item in streak_members],
                },
                depends=[item["fact_id"] for item in streak_members],
                suffix=f"streak_{streak_members[-1]['round_no']:03d}",
            )

    # ②击杀里程碑：与累计击杀的摘要阈值同口径（本图首次 10 杀，此后每增 5 杀）。
    for item in milestones:
        _emit(
            int(item["round_no"]),
            event_tick=int(item["event_tick"]),
            established=float(item["established_at_sec"]),
            payload_out={
                "pattern": "kill_milestone",
                "player": item["player"],
                "team_side": item["team_side"],
                "match_kills": int(item["match_kills"]),
                "threshold": int(item["threshold"]),
            },
            depends=[item["tally_fact_id"], item["kill_fact_id"]],
            suffix=(f"kills_{item['threshold']:02d}_"
                    f"{str(item['player']).lower()}_r{item['round_no']:03d}"),
        )

    # ③连续两局强起失利后转经济局：逐队跟连续计数，结果缺口或非强起即中断。
    force_loss: dict[tuple[str, ...], list[dict]] = {}
    for round_no in sorted(streams):
        stream = streams[round_no]
        membership = membership_by_round.get(round_no)
        style_fact = _last_fact(_facts_of(stream, phase="round_buy_style"))
        result = _last_fact(_facts_of(stream, kind="round_result"))
        if style_fact is None or membership is None:
            force_loss = {}
            continue
        style_payload = style_fact.get("payload") or {}
        winner_side = str((result.get("payload") or {}).get("winner") or "").upper() if result else ""
        for side in ("CT", "T"):
            team_key = _side_team_key(membership, side)
            if not team_key:
                continue
            style = str(style_payload.get(f"{side.lower()}_style") or "")
            won = None
            if winner_side in {"CT", "T"}:
                won = winner_side == side
            if style == "force" and won is False:
                force_loss[team_key] = (force_loss.get(team_key) or []) + [{
                    "round_no": round_no,
                    "side": side,
                    "buy_style_fact_id": str(style_fact["fact_id"]),
                    "result_fact_id": str(result["fact_id"]),
                }]
                continue
            if style == "eco" and len(force_loss.get(team_key) or []) >= FORCE_LOSS_THREAD_ROUNDS:
                members = (force_loss.get(team_key) or [])[-FORCE_LOSS_THREAD_ROUNDS:]
                depends = [item["buy_style_fact_id"] for item in members]
                depends += [item["result_fact_id"] for item in members]
                depends.append(str(style_fact["fact_id"]))
                _emit(
                    round_no,
                    event_tick=int(style_fact["event_tick"]),
                    established=float(style_fact["established_at_sec"]),
                    payload_out={
                        "pattern": "force_loss_to_eco",
                        "team_side": side,
                        "force_loss_round_nos": [item["round_no"] for item in members],
                        "eco_round_no": round_no,
                    },
                    depends=depends,
                    suffix=f"force_eco_r{round_no:03d}_{side.lower()}",
                )
            force_loss[team_key] = []

    diagnostic = {
        "facts": len(threads),
        "patterns": {
            name: sum(1 for item in threads if item["pattern"] == name)
            for name in ("team_win_streak", "kill_milestone", "force_loss_to_eco")
        },
        "threads": threads,
    }
    return facts_by_round, diagnostic


def build_match_narrative_facts(
    *, payload: list[dict], demo, demo_sha256: str, rounds: list[dict],
    membership_resolver: Callable[[Any, int], dict | None],
) -> dict[str, Any]:
    """把同场高价值叙事事实（里程碑/多杀、本图主线）追加进各回合事实流。"""
    if not payload or not rounds:
        return {"status": "skipped", "reason": "no_rounds"}
    match_end_sec = max(float((entry["round_fact_stream"].get("video_range") or {}).get("end_sec") or 0.0)
                        for entry in payload)
    prepared: list[dict] = []
    for ctx in rounds:
        membership = membership_resolver(demo, int(ctx["demo_round_no"]))
        prepared.append({**ctx, "membership": membership})
    tally_by_round, milestones, tally_diag = build_player_match_tally_facts(
        rounds=prepared, demo=demo, demo_sha256=demo_sha256, match_end_sec=match_end_sec,
    )
    # MVP4 瘦身：previous_round_digest 与 match_context（score_before/previous_round/streak）高度重复且利用率 <14%，不再注入。
    digest_by_round: dict[int, list[dict]] = {}
    digest_diag: dict[str, Any] = {"facts": 0, "updates": 0, "status": "pruned_redundant"}
    thread_by_round, thread_diag = build_match_thread_facts(
        payload=payload, rounds=prepared, match_end_sec=match_end_sec, milestones=milestones,
    )
    streams = {int(entry["round_no"]): entry["round_fact_stream"] for entry in payload}
    published = {round_no: {f["fact_id"] for f in stream.get("facts") or []}
                 for round_no, stream in streams.items()}
    projected: list[dict] = []
    added = 0
    for group in (tally_by_round, digest_by_round, thread_by_round):
        for round_no, facts in group.items():
            stream = streams.get(round_no)
            if stream is None:
                continue
            local = published.get(round_no) or set()
            for fact in facts:
                original = list(fact.get("depends_on") or [])
                kept = [fid for fid in original if fid in local]
                if kept != original:
                    fact["depends_on"] = kept
                    projected.append({"fact_id": fact["fact_id"], "original": original,
                                      "published": kept})
            stream["facts"] = sorted(
                list(stream.get("facts") or []) + facts,
                key=lambda fact: (fact["established_at_sec"], fact["event_tick"], fact["fact_id"]),
            )
            added += len(facts)
    for stream in streams.values():
        stream["key_fact_count"] = sum(fact["kind"] in KEY_FACT_KINDS for fact in stream["facts"])
    return {
        "status": "published",
        "facts_added": added,
        "projected_dependencies": projected,
        "player_match_tally": tally_diag,
        "previous_round_digest": digest_diag,
        "match_thread": thread_diag,
    }
