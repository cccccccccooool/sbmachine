"""direct_round_v1：P2 回合事实 → B 候选台词 的确定性适配与验收。

合同（docs/plan/commentary-m0-m2-foundation-plan.md §6、M3 计划 §3.4）：
- 请求按文风使用 REQUEST_CONTRACT / ENTERTAINMENT_REQUEST_CONTRACT：事实记录与 timeline，无执行槽位；
  M3 起投影六字段白名单（含 depends_on），规则关系连同其支撑事实一起进入请求；
- 响应按 RESPONSE_CONTRACT 收裸数组：text/refs，可附 expression、delivery_mode、beat_id；speed_eligibility 由 B 每句声明（normal/short_reaction），解码缺失/非法按 1.0x 兜底；
- 封存 ``llmb_draft_package_v5``：事实快照 + 加工候选（含开口上下界）+ 遗漏账本，无槽位；
  M3 起 source 必须带 fact_contract=p2_round_facts_v2 与 rule_basis。

本模块全部为纯函数/校验，不调用云端、不读 DEM、不写文件（加载函数除外）。
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

# 口播计数唯一入口：复用 count_spoken_chars（中文逐字、拉丁按近似音节）。
from sbmachine.common import count_spoken_chars  # noqa: E402
from sbmachine.commentary.facts.rule_compare import _normalize_weapon
from sbmachine.commentary.facts.supply_enrichment import (
    ZONE_CODE_NAMES, load_callout_areas, load_callout_labels,
)
from sbmachine.commentary.style.prompt import _fact_visual_identity, is_visual_desc_fact  # noqa: E402
from sbmachine.commentary.facts.narrative_facts import (
    DIGEST_PHASE as PREVIOUS_ROUND_DIGEST_PHASE,
    TALLY_PHASE as PLAYER_MATCH_TALLY_PHASE,
    THREAD_PHASE as MATCH_THREAD_PHASE,
)
from sbmachine.commentary.facts.round_facts import shared_rule_basis  # noqa: E402

# MVP-S2：局首上下文相位名（装载事实并入既有 match_context，不新造相位）。
from sbmachine.commentary.style.density import MATCH_CONTEXT_PHASE, build_timeline  # noqa: E402
from sbmachine.commentary.style.view_context import build_view_context

REQUEST_CONTRACT = "cloud_round_script_request_v6"
ENTERTAINMENT_REQUEST_CONTRACT = "cloud_round_script_request_v7"
RESPONSE_CONTRACT = "cloud_round_script_response_v4"
DRAFT_CONTRACT = "llmb_draft_package_v5"
PIPELINE_MODE = "direct_round_v1"
# M3 单一新事实合同（计划 §3.4）：只读写这一版，不做版本探测/双轨/升级。
FACT_CONTRACT = "p2_round_facts_v2"
# 表达意图词汇表（M1，2026-09-16，MVP1 方向一移植）：B 写稿时声明的"这段怎么念"。
# 事件热度是场面参考不是表演指令——同一场面可爆发赞叹也可克制调侃，选择权在
# 作者（B/C），程序只做"表达名→声音档位"映射与漏填兜底（C 侧定稿规则 M2 落地）。
# 四词为试验词汇，不冻结（大纲原话：跑批看模型使用分布再定）；每个表达名映射
# 到下游三档（平述/激动/惊叹）之一。
_EXPRESSIONS = {
    "从容叙述": "平述",
    "克制调侃": "平述",
    "紧张推进": "激动",
    "爆发赞叹": "惊叹",
}


_CANDIDATE_KEYS = {"candidate_id", "text", "fact_ids", "requires_candidate_ids"}


def request_metrics(request: dict) -> dict:
    """请求计量：整请求序列化字节数（含 system/aliases/背景，不只 facts JSON）。"""
    return {"request_bytes": len(json.dumps(request, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))}


def load_round_fact_streams(semantic_path: Path) -> list[dict]:
    """读取 P3A 规则事实产物并校验逐回合事实流存在且为 v2 合同（缺失/旧版不补默认值）。

    A2（p3a-rule-fact-layer 大纲）：事实流生产者已是 P3A（rounds_with_rule_facts.json）；
    合同名 p2_round_facts_v2 为历史命名，不代表生产者必须是 P2。

    逐局参数段按本回合实际材料有无登记，不作为跨回合身份或凭证要求。
    """
    payload = json.loads(Path(semantic_path).read_text(encoding="utf-8"))
    if not isinstance(payload, list) or not payload:
        raise ValueError("p2 semantic artifact must be a non-empty list of rounds")
    for entry in payload:
        stream = entry.get("round_fact_stream") if isinstance(entry, dict) else None
        if not isinstance(stream, dict) or stream.get("contract") != FACT_CONTRACT:
            raise ValueError(
                f"round {entry.get('round_no') if isinstance(entry, dict) else '?'}: "
                f"missing {FACT_CONTRACT}; run Phase3A rule facts (phase3a_semantic) to produce it"
            )
        entry_basis = (stream.get("source") or {}).get("rule_basis")
        if not isinstance(entry_basis, dict):
            raise ValueError(
                f"round {stream.get('round_id')}: p2_round_facts_v2 source.rule_basis is required"
            )
    return payload


def _digest_hint(fact: dict, payload: dict) -> str:
    """上一局对照的局首一行：只列已成立项，缺口照实写缺。"""
    parts: list[str] = []
    winner = str(payload.get("previous_winner_side") or "")
    end_way = str(payload.get("previous_end_way") or payload.get("previous_reason") or "")
    if winner:
        parts.append("上局 " + winner + " 胜" + (f"（{end_way}）" if end_way else ""))
    score = payload.get("score") or {}
    before = score.get("before") or {}
    after = score.get("after") or {}
    if before and after:
        parts.append(
            "比分 {a}:{b}→{c}:{d}".format(
                a=before.get("ct_score"), b=before.get("t_score"),
                c=after.get("ct_score"), d=after.get("t_score"),
            )
        )
    previous_style = payload.get("previous_buy_style") or {}
    current_style = payload.get("current_buy_style") or {}
    if previous_style and current_style:
        parts.append(
            "局型 上局 CT {pc}/T {pt} → 本局 CT {cc}/T {ct}".format(
                pc=previous_style.get("ct_style_zh") or "未知",
                pt=previous_style.get("t_style_zh") or "未知",
                cc=current_style.get("ct_style_zh") or "未知",
                ct=current_style.get("t_style_zh") or "未知",
            )
        )
    key_event = payload.get("key_event") or {}
    if key_event:
        parts.append(f"上局关键事件事实 {key_event.get('fact_id')}（{key_event.get('kind')}）")
    head = "（上局买型晚到，补发更新）" if payload.get("update") else ""
    missing = payload.get("missing") or []
    tail = "；缺：" + "、".join(str(item) for item in missing) if missing else ""
    body = "；".join(parts) if parts else "无可引用的上局信息"
    return (f"上局对照@{fact['established_at_sec']}s{head}：{body}{tail}"
            "——只陈述既有事实，不推算、不补值")


def _thread_hint(fact: dict, payload: dict) -> str:
    """主线新成立时一行：只陈述模式成立，不写因果、不预测后续。"""
    pattern = str(payload.get("pattern") or "")
    if pattern == "team_win_streak":
        body = (f"{payload.get('wins')} 连胜（{payload.get('team_side')}，"
                f"局 {payload.get('round_nos')}）")
    elif pattern == "kill_milestone":
        body = (f"{payload.get('player')} 本场 {payload.get('match_kills')} 杀"
                f"（里程碑 {payload.get('threshold')}）")
    elif pattern == "force_loss_to_eco":
        body = (f"{payload.get('team_side')} 连续两局强起失利后转经济局"
                f"（强起局 {payload.get('force_loss_round_nos')} → "
                f"经济局 {payload.get('eco_round_no')}）")
    else:
        body = pattern
    return (f"主线新成立@{fact['established_at_sec']}s：{body}"
            "——只记模式成立，不写为什么、不推后续")
_ZONE_CODE_TO_NAME = {code: name for name, code in ZONE_CODE_NAMES.items()}
_ZONE_CODE_TOKEN_RE = re.compile(
    r"(\d+|[零一二三四五六七八九十]+)("
    + "|".join(re.escape(code) for code in sorted(_ZONE_CODE_TO_NAME, key=len, reverse=True))
    + r")"
)
_CN_DIGITS = {"零": 0, "一": 1, "二": 2, "三": 3, "四": 4,
              "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}


def _zone_code_count(token: str) -> int | None:
    """站位码计数段：阿拉伯数字或中文数字，解析不了返回 None 不猜测。"""
    if token.isdigit():
        return int(token)
    if token == "十":
        return 10
    if "十" in token:
        tens, _, ones = token.partition("十")
        tens_n = _CN_DIGITS.get(tens)
        ones_n = _CN_DIGITS.get(ones, 0) if ones else 0
        if tens_n is None or (ones and ones_n is None):
            return None
        return tens_n * 10 + ones_n
    return _CN_DIGITS.get(token)


def _zone_code_to_natural(code: object) -> str | None:
    """把「一B二A二中」投影成「B区1人、A区2人、中路2人」；非完整可解析串返回 None。"""
    text = str(code or "").strip()
    if not text:
        return None
    parts: list[str] = []
    cursor = 0
    for match in _ZONE_CODE_TOKEN_RE.finditer(text):
        if match.start() != cursor:
            return None
        count = _zone_code_count(match.group(1))
        zone = _ZONE_CODE_TO_NAME.get(match.group(2))
        if count is None or count <= 0 or zone is None:
            return None
        parts.append(f"{zone}{count}人")
        cursor = match.end()
    if not parts or cursor != len(text):
        return None
    return "、".join(parts)


def coverage_hints(stream: dict, max_hints: int = 40, style_flavor: str = "standard") -> list[str]:
    """只从传入事实整理可选线索，不预分配句数或槽位。

    重复空间关注按人物和位置归并，完整区间仍由请求事实承载。
    过程事实只给一条线索，不按有效期展开成多次动作。
    提示上限控制请求体大小，不设播报配额，也不代表全回合事件总数。
    """
    entertainment = style_flavor == "entertainment"
    facts = [f for f in stream.get("facts", []) if f.get("kind") in {"kill", "bomb_plant", "bomb_defuse_start", "bomb_defused", "bomb_exploded", "round_result", "state", "rule_relation", "utility_throw", "utility_effect", "engagement"}]
    hints: list[str] = []
    # 携包提示单列：不进主循环顺序，只在原有提示选满后填剩余额度。
    carrier_hints: list[str] = []
    for fact in facts:
        payload = fact.get("payload") or {}
        phase = str(payload.get("context_phase") or "")
        if phase == "round_final_score":
            hints.append(
                f"局终比分成立@{fact['established_at_sec']}s（{payload.get('ct_score')}:{payload.get('t_score')}，"
                f"{payload.get('winner_side')}胜）——收尾可引，不自行推算"
            )
        elif phase == "utility_wave":
            hints.append(
                f"道具波次@{fact['established_at_sec']}s（{payload.get('side')}、{payload.get('area')}、"
                f"{payload.get('count')}颗，跨度{payload.get('span_sec')}秒）——分区聚合现象，意图可结合明细分析"
            )
        elif phase == "group_move":
            hints.append(
                f"共同移动@{fact['established_at_sec']}s（{payload.get('side')}，{'、'.join(payload.get('players') or [])}，"
                f"{payload.get('from_area')}到{payload.get('to_area')}）——采样确认共同移动，不宣告战术意图"
            )
        elif phase == "bomb_carrier":
            # MVP-S1：携包变化逐条给素材；situation 已由程序区分四种情形，不合并成「掉包」。
            # 携包提示单列收集：原有提示先按现行规则选满，携包提示只填剩余额度（上限不变）。
            carrier = str(payload.get("carrier") or "")
            # 点位表达按 sol 裁决（2026-11-29 问2–5）：有中文名用中文名；
            # 无中文名但有可靠分区就用分区；两者都不足则省略，不投喂英文 callout。
            where = str(payload.get("callout_zh") or payload.get("area") or "")
            carrier_hints.append(
                f"携包状态@{fact['established_at_sec']}s（{payload.get('situation_zh') or payload.get('situation')}"
                f"{f'，{carrier}' if carrier else ''}{f'@{where}' if where else ''}）——按解析器变化流记录，不推断战术意图"
            )
        elif phase == "round_buy_style":
            hints.append(
                f"局型确认@{fact['established_at_sec']}s（CT {payload.get('ct_style_zh') or ''}、"
                f"T {payload.get('t_style_zh') or ''}）——可据此处落局型称谓"
            )
        elif phase == MATCH_CONTEXT_PHASE and payload.get("field") == "sides" \
                and isinstance(payload.get("loadout"), dict):
            # MVP-S2：库存装载并入既有 sides 局首事实（不另发 state）。
            loadout = payload["loadout"]
            awp = loadout.get("awp_holders") or []
            totals = loadout.get("utility_total") or {}
            bomb = str(loadout.get("bomb_carrier") or "")
            hints.append(
                f"局首装载@{fact['established_at_sec']}s（"
                f"道具总数 CT {totals.get('CT')}/T {totals.get('T')}"
                f"{f'，携包 {bomb}' if bomb else ''}"
                f"{f'，AWP {chr(12289).join(awp)}' if awp else ''}）——按冻结结束库存，不推断战术"
            )
        elif phase == "state_snapshot" and (payload.get("ct_zone_code") or payload.get("t_zone_code")):
            ct_natural = _zone_code_to_natural(payload.get("ct_zone_code"))
            t_natural = _zone_code_to_natural(payload.get("t_zone_code"))
            ct_text = ct_natural or str(payload.get("ct_zone_code") or "")
            t_text = t_natural or str(payload.get("t_zone_code") or "")
            bomb = f"，{payload.get('has_bomb')} 持包" if payload.get("has_bomb") else ""
            # MVP-S2：双方剩余道具数（inventory.json）。旧件无该字段 → 提示与 S0 逐字一致。
            left = payload.get("utility_left")
            util = (f"，道具余量 CT {left.get('CT')}/T {left.get('T')}"
                    if isinstance(left, dict) and "CT" in left and "T" in left else "")
            hints.append(
                f"站位计数@{fact['established_at_sec']}s（CT {ct_text}、"
                f"T {t_text}{bomb}{util}）——按快照分区人数转自然口语，勿生念缩写码"
            )
        elif phase == "state_snapshot" and payload.get("has_bomb"):
            # MVP-S1：快照携包者（bomb_events）。只报「谁带着」，不推意图。
            hints.append(
                f"携包快照@{fact['established_at_sec']}s（{payload.get('has_bomb')} 持包）——可直接点携包者"
            )
        elif phase == PLAYER_MATCH_TALLY_PHASE and payload.get("hint_milestone"):
            # 阈值只管摘要提示：累计击杀仅在本图首次达标/每增一段时给一行。
            hints.append(
                f"累计击杀@{fact['established_at_sec']}s（{payload.get('player')} 本场 "
                f"{payload.get('match_kills')} 杀、本局 {payload.get('round_kills')} 杀）"
                f"——成品计数，直接引用，不自算"
            )
        elif phase == PREVIOUS_ROUND_DIGEST_PHASE:
            hints.append(_digest_hint(fact, payload))
        elif phase == MATCH_THREAD_PHASE:
            hints.append(_thread_hint(fact, payload))
        elif fact["kind"] == "engagement":
            people = "、".join(str(name) for name in (payload.get("related_players") or []) if name)
            bits = []
            if payload.get("opening"):
                bits.append("开端")
            if payload.get("hits"):
                bits.append("换血")
            if payload.get("directions"):
                bits.append("来向")
            change_types = {str(item.get("type") or "")
                            for item in payload.get("changes", ()) if isinstance(item, dict)}
            bits.extend(kind for kind in ("move", "hold", "join", "bomb") if kind in change_types)
            hints.append(
                f"交火差量@{fact['established_at_sec']}s（{people}，{payload.get('label') or '一波交火'}"
                f"{'，' + '、'.join(bits) if bits else ''}）——可选参考，不预配句数"
            )
    kills = [f for f in facts if f["kind"] == "kill"]
    if kills:
        first = kills[0]
        hints.append(
            (f"所选交火起点：{first['payload'].get('attacker')}击杀{first['payload'].get('victim')}"
             f"@{first['established_at_sec']}s——精选材料不代表首杀，不推断完整战绩" if entertainment else
             f"所选交火起点：{first['payload'].get('attacker')}击杀{first['payload'].get('victim')}"
             f"@{first['established_at_sec']}s")
        )
    index = 0
    while index < len(kills):
        cluster = [kills[index]]
        while index + 1 < len(kills) and kills[index + 1]["established_at_sec"] - cluster[-1]["established_at_sec"] <= 6.0:
            index += 1
            cluster.append(kills[index])
        if len(cluster) >= 2:
            span = f"{cluster[0]['established_at_sec']}-{cluster[-1]['established_at_sec']}s"
            hints.append(
                f"所选交火密集段（{span}）——优先概括关键过程，不按目录计完整杀数" if entertainment else
                f"所选连续交火（{span}），可抓关键过程合讲，不代表完整杀数"
            )
        index += 1
    seen_focus: set[tuple[str, str]] = set()
    seen_position: set[tuple[str, str]] = set()
    for fact in facts:
        if fact["kind"] == "rule_relation":
            payload = fact.get("payload") or {}
            rule_id = str(payload.get("rule_id") or "")
            if rule_id in {"process/move", "process/return", "process/action_context"}:
                continue
            if rule_id.startswith("process/"):
                hints.append(
                    f"可选过程 {rule_id}：{payload.get('actor') or ''}，{payload.get('label') or ''}"
                    f"@{fact['established_at_sec']}s（此时才成立；{payload.get('hint') or ''}）"
                )
            elif rule_id.startswith("tactic/"):
                # 战术材料单独展示名称，不把参与者误作连杀计数。
                hints.append(
                    f"可选战术材料 {rule_id}（{payload.get('label')}）"
                    f"@{fact['established_at_sec']}s，label/hint 供选材与常识解释参考，可不采用"
                )
            elif rule_id == "trade_kill":
                hints.append(
                    f"短时补枪 trade_kill：{payload.get('victim')}击杀{payload.get('traded_player')}后，"
                    f"{payload.get('actor')}在{payload.get('gap_sec')}秒后击杀{payload.get('victim')}"
                    f"@{fact['established_at_sec']}s（此时才成立；关系本身不证明事先配合）"
                )
            elif rule_id == "spatial_focus":
                key = (str(payload.get("focus_player") or ""),
                       str(payload.get("callout_zh") or payload.get("callout") or ""))
                if key in seen_focus:
                    continue
                seen_focus.add(key)
                hints.append(
                    f"空间关注 spatial_focus：{payload.get('focus_player')}"
                    f"@{fact['established_at_sec']}s（辅助选材，非 POV）"
                )
            elif rule_id == "position_segment":
                # 密度修缮 R2：位置段提示——单点区间/移动证据可讲，路线不生成。
                if str(payload.get("segment")) == "move":
                    key = (str(payload.get("player") or ""), str(payload.get("to_callout") or ""))
                    if key in seen_position:
                        continue
                    seen_position.add(key)
                    hints.append(
                        f"位置移动证据：{payload.get('player')}从{payload.get('from_callout')}"
                        f"到{payload.get('to_callout')}@{fact['established_at_sec']}s（连续快照支撑）"
                    )
                else:
                    key = (str(payload.get("player") or ""), str(payload.get("callout") or ""))
                    if key in seen_position:
                        continue
                    seen_position.add(key)
                    hints.append(
                        f"位置区间：{payload.get('player')}在{payload.get('callout')}附近"
                        f"@{fact['established_at_sec']}s（停留段，可做位置短话）"
                    )
            else:
                hints.append(
                    f"规则关系 {rule_id}（{payload.get('actor')}×{payload.get('count')}）"
                    f"@{fact['established_at_sec']}s，主体与范围以该关系 payload 为准"
                )
        elif fact["kind"] == "bomb_plant":
            # MVP-S1：下包点与执行者来自事件原生字段（rounds.json），缺失时只说包点字母。
            site = fact["payload"].get("site") or "未知"
            place = fact["payload"].get("callout_zh") or fact["payload"].get("callout") or ""
            planter = fact["payload"].get("planter") or ""
            detail = f"包点 {site}" + (f"、{place}" if place else "") + (f"、{planter}下包" if planter else "")
            hints.append(
                f"下包@{fact['established_at_sec']}s（{detail}）——剧情转折素材" if entertainment else
                f"下包@{fact['established_at_sec']}s（{detail}），局面转变"
            )
        elif fact["kind"] in {"bomb_defused", "bomb_exploded"}:
            outcome = "拆除" if fact["kind"] == "bomb_defused" else "爆炸"
            hints.append(
                f"包体结局@{fact['established_at_sec']}s（{outcome}）——收尾素材，表达强度自行选择" if entertainment else
                f"包体结局@{fact['established_at_sec']}s（{outcome}）"
            )
        elif not entertainment and (
            (fact["kind"] == "state" and fact["payload"].get("phase") == "after_kill")
            or (fact["kind"] == "kill" and "ct_alive" in fact["payload"] and "t_alive" in fact["payload"])
        ):
            ct, t = int(fact["payload"].get("ct_alive") or 0), int(fact["payload"].get("t_alive") or 0)
            if 0 < min(ct, t) <= 2:
                hints.append(
                    f"残局局面 {ct}v{t}@{fact['established_at_sec']}s，有助于解释选择时再提人数"
                )
    # 密度修缮 R1：道具材料提示。生效事实逐条给出（安静期可说的局势材料，
    # 数量有限）；投掷事实整场可达两位数，按类型聚合，逐条时间由事实本体承载。
    throws = [f for f in facts if f["kind"] == "utility_throw" and not entertainment]
    by_label: dict[str, list[dict]] = {}
    for fact in throws:
        by_label.setdefault(str((fact.get("payload") or {}).get("utility_label") or "投掷物"), []).append(fact)
    for label, group in sorted(by_label.items()):
        if len(group) <= 3:
            for fact in group:
                payload = fact.get("payload") or {}
                thrower = str(payload.get("thrower") or "")
                # MVP-S2：解析器给出弹跳次数时随投掷线索一并给出（单事件属性，
                # 不新造事实种类）；旧件无该键 → 提示与 S0 逐字一致。
                hints.append(f"{thrower}投{label}@{fact['established_at_sec']}s")
        else:
            # 总次数不代表局部密度；范围用于找素材，逐条时刻仍以事实为准。
            hints.append(
                f"{label}多次投掷（{group[0]['established_at_sec']}-{group[-1]['established_at_sec']}s）——按实际发生时刻选材，贴投掷事实说" if entertainment else
                f"{label}投掷共{len(group)}次"
                f"（{group[0]['established_at_sec']}-{group[-1]['established_at_sec']}s），安静段可取用"
            )
    for fact in facts:
        if fact["kind"] != "utility_effect" or entertainment:
            continue
        label = str((fact.get("payload") or {}).get("utility_label") or "投掷物")
        hints.append(
            f"{label}生效@{fact['established_at_sec']}s——道具现状，吐槽素材" if entertainment else
            f"{label}生效@{fact['established_at_sec']}s，可结合常识解释作用；区分当前状态与事后回顾"
        )
    results = [f for f in facts if f["kind"] == "round_result"]
    if results:
        hints.append(
            f"回合结果@{results[-1]['established_at_sec']}s（{results[-1]['payload'].get('winner')} 胜）——收尾素材，整活收束" if entertainment else
            f"回合结果@{results[-1]['established_at_sec']}s（{results[-1]['payload'].get('winner')} 胜）"
        )
    # 原有提示先按现行规则选满，携包提示只填剩余额度；上限仍为 max_hints，
    # 携包提示内部保持原有事实时间顺序。
    selected = hints[:max_hints]
    if len(selected) < max_hints:
        selected.extend(carrier_hints[:max_hints - len(selected)])
    return selected


# 交火差量图例：唯一原文常量，round_facts 发出、cloud_prompts 精确剔除。
_ENGAGEMENT_DELTA_COVERAGE_HINT = (
    "交火差量图例：directions 的 toward/axis8 只说大致朝哪片打（粗方向，不是落点、不代表命中），"
    "hits 才是确实打中的换血；两者分开讲，不把方向当命中；"
    "position 是单端观测，不代表持续站位或路线"
)
_ENGAGEMENT_CONTENT_KEYS = ("opening", "hits", "directions", "changes", "tactics")
# MVP1 engagement：writer 可见白名单。没值不发键，白名单外不放行。
_ENGAGEMENT_DELTA_ITEM_KEYS = {
    "opening": ("type", "by"),
    "directions": ("by", "from", "toward"),
    "hits": ("by", "on", "weapon", "hp_damage"),
    "tactics": ("type", "basis", "area"),
}
# changes 按 type 取各自子键；bomb 两种形态（位置 from/to、易手 from_carrier/to_carrier）
# 由供给端择一给出，本层不重判。人物项可带已观测 hp_after；position 只作单端观测。
_ENGAGEMENT_DELTA_CHANGE_KEYS = {
    "move": ("type", "player", "from", "to", "hp_after"),
    "hold": ("type", "player", "at", "hp_after"),
    "position": ("type", "player", "at", "phase"),
    "join": ("type", "player", "to", "hp_after"),
    "bomb": ("type", "from", "to", "from_carrier", "to_carrier"),
}


def _weapon_key(value: Any) -> str:
    return _normalize_weapon(value) or str(value or "").strip()


def _same_wave_kills(fact: dict, kills: list[dict]) -> list[dict]:
    """6 秒波次窗内、参与者对已进请求视图的 kill，才参与差量去重。"""
    at = float(fact.get("established_at_sec") or 0.0)
    players = {str(name) for name in ((fact.get("payload") or {}).get("related_players") or [])}
    result = []
    for kill in kills:
        payload = kill.get("payload") or {}
        pair = {str(payload.get("attacker") or ""), str(payload.get("victim") or "")}
        if not pair <= players:
            continue
        if abs(float(kill.get("established_at_sec") or 0.0) - at) <= 6.0:
            result.append(kill)
    return result


def _localize_callout(value: Any, labels: dict[str, str], areas: dict[str, str]) -> Any:
    """用地图中文名/分区映射英文 callout；无映射则原样保留。"""
    if not isinstance(value, str) or not value:
        return value
    return labels.get(value) or areas.get(value) or value


def _resolve_callout_maps(stream: dict, map_name: str = "") -> tuple[dict[str, str], dict[str, str]]:
    """合并地图模板与本回合已富化事实里的英文点位→中文名/分区映射。"""
    labels: dict[str, str] = {}
    areas: dict[str, str] = {}
    candidates: list[str] = []
    cleaned = str(map_name or "").strip()
    if cleaned:
        candidates.append(cleaned)
        if not cleaned.lower().startswith("de_"):
            candidates.append(f"de_{cleaned}")
    for name in candidates:
        loaded_labels = load_callout_labels(name)
        loaded_areas = load_callout_areas(name)
        if loaded_labels:
            labels.update(loaded_labels)
        if loaded_areas:
            areas.update(loaded_areas)
        if labels or areas:
            break
    for fact in stream.get("facts") or ():
        payload = fact.get("payload") if isinstance(fact, dict) else None
        if not isinstance(payload, dict):
            continue
        for prefix, area_key in (("callout", "area"), ("attacker_callout", "attacker_callout_area"),
                                 ("victim_callout", "victim_callout_area"), ("from_callout", "from_callout_area")):
            raw_loc = payload.get(prefix)
            if not isinstance(raw_loc, str) or not raw_loc:
                continue
            zh = payload.get(f"{prefix}_zh")
            if isinstance(zh, str) and zh and raw_loc not in labels:
                labels[raw_loc] = zh
            area = payload.get(area_key)
            if isinstance(area, str) and area and raw_loc not in areas:
                areas[raw_loc] = area
    return labels, areas


def _project_engagement_payload(payload: Any, *, same_wave_kills: list[dict] | None = None,
                                callout_labels: dict[str, str] | None = None,
                                callout_areas: dict[str, str] | None = None) -> dict:
    """独立 engagement payload 的紧凑投影；按 g21 逐 tick 精确扣减已入请求 kill 的内容。"""
    if not isinstance(payload, dict):
        return {}
    out: dict[str, Any] = {}
    for key in ("actor", "label", "related_players"):
        if key in payload:
            out[key] = payload[key]

    opening_source: dict | None = None
    opening = payload.get("opening")
    if isinstance(opening, dict):
        short = {k: opening[k] for k in _ENGAGEMENT_DELTA_ITEM_KEYS["opening"] if k in opening}
        if short:
            out["opening"] = short
            opening_source = opening

    hit_rows: list[tuple[dict, list[dict]]] = []
    raw_hits = payload.get("hits")
    if isinstance(raw_hits, list):
        for item in raw_hits:
            if not isinstance(item, dict):
                continue
            short = {k: item[k] for k in _ENGAGEMENT_DELTA_ITEM_KEYS["hits"] if k in item}
            if not short:
                continue
            ticks = item.get("damage_ticks")
            tick_rows = [row for row in ticks if isinstance(row, dict)] if isinstance(ticks, list) else []
            hit_rows.append((short, tick_rows))
    if hit_rows:
        out["hits"] = [short for short, _ in hit_rows]

    for key in ("directions", "tactics"):
        items = payload.get(key)
        if not isinstance(items, list):
            continue
        short_items = []
        for item in items:
            if not isinstance(item, dict):
                continue
            short = {k: item[k] for k in _ENGAGEMENT_DELTA_ITEM_KEYS[key] if k in item}
            if short:
                short_items.append(short)
        if short_items:
            out[key] = short_items
    changes = payload.get("changes")
    if isinstance(changes, list):
        short_changes = []
        for item in changes:
            if not isinstance(item, dict):
                continue
            keys = _ENGAGEMENT_DELTA_CHANGE_KEYS.get(str(item.get("type") or ""))
            if keys is None:
                continue
            short = {k: item[k] for k in keys if k in item}
            if short:
                short_changes.append(short)
        if short_changes:
            out["changes"] = short_changes

    lethal_covered: set[tuple[str, str, str, int]] = set()
    trade_covered: set[tuple[str, str, int]] = set()
    opening_covered = False
    for kill in same_wave_kills or []:
        kp = kill.get("payload") or {}
        attacker, victim = str(kp.get("attacker") or ""), str(kp.get("victim") or "")
        weapon = _weapon_key(kp.get("weapon"))
        try:
            kill_tick = int(kill.get("event_tick") or 0)
        except (TypeError, ValueError):
            kill_tick = 0
        if attacker and victim and weapon and kill_tick:
            lethal_covered.add((attacker, victim, weapon, kill_tick))
        evidence = kill.get("evidence_ref")
        spatial = evidence.get("spatial") if isinstance(evidence, dict) else None
        prior_ticks = spatial.get("prior_damage_ticks") if isinstance(spatial, dict) else None
        if kp.get("trade_back_hp") is not None and isinstance(prior_ticks, list):
            for tick in prior_ticks:
                try:
                    trade_covered.add((victim, attacker, int(tick)))
                except (TypeError, ValueError):
                    continue
        if (opening_source is not None and not opening_covered
                and attacker and kill_tick and weapon
                and str(opening_source.get("by") or "") == attacker
                and _weapon_key(opening_source.get("weapon")) == weapon):
            try:
                opening_covered = int(opening_source.get("tick")) == kill_tick
            except (TypeError, ValueError):
                opening_covered = False
    if opening_covered:
        out.pop("opening", None)

    kept_hits: list[dict] = []
    for short, tick_rows in hit_rows:
        if not tick_rows:
            kept_hits.append(dict(short))
            continue
        by = str(short.get("by") or "")
        on = str(short.get("on") or "")
        weapon = _weapon_key(short.get("weapon"))
        parsed: list[tuple[int, int]] = []
        try:
            stated_total = int(short.get("hp_damage") or 0)
        except (TypeError, ValueError):
            stated_total = -1
        for row in tick_rows:
            try:
                tick = int(row.get("tick"))
                damage = int(row.get("hp_damage") or 0)
            except (TypeError, ValueError):
                parsed = []
                break
            parsed.append((tick, damage))
        if not parsed or sum(damage for _, damage in parsed) != stated_total:
            kept_hits.append(dict(short))
            continue
        remaining = [(tick, damage) for tick, damage in parsed
                     if (by, on, weapon, tick) not in lethal_covered
                     and (by, on, tick) not in trade_covered]
        remaining_total = sum(damage for _, damage in remaining)
        if remaining_total > 0:
            item = dict(short)
            item["hp_damage"] = remaining_total
            kept_hits.append(item)
    if kept_hits:
        out["hits"] = kept_hits
    else:
        out.pop("hits", None)

    attacker_place = victim_place = ""
    for kill in same_wave_kills or []:
        kp = kill.get("payload") or {}
        attacker_place, victim_place = str(kp.get("attacker_callout") or ""), str(kp.get("victim_callout") or "")
        attacker_by, victim_by = str(kp.get("attacker") or ""), str(kp.get("victim") or "")
        directions = []
        for direction in out.get("directions", []):
            by = str(direction.get("by") or "")
            from_place, toward = str(direction.get("from") or ""), str(direction.get("toward") or "")
            # F-04：只扣减明确的 toward 方向；axis8（无 toward）以及缺失端点、
            # 另一 toward、缺少匹配依据的方向一律保留，不推算方向代替来源。
            ends_ready = bool(attacker_place and victim_place)
            direction_ready = bool(by and from_place and toward)
            if (ends_ready and direction_ready
                    and ((by == attacker_by and from_place == attacker_place
                          and toward == victim_place)
                         or (by == victim_by and from_place == victim_place
                             and toward == attacker_place))):
                continue
            directions.append(direction)
        if directions:
            out["directions"] = directions
        else:
            out.pop("directions", None)

        changes = []
        for change in out.get("changes", []):
            player, place = str(change.get("player") or ""), str(change.get("at") or "")
            if (change.get("type") == "hold" and place
                    and ((attacker_place and player == str(kp.get("attacker") or "") and place == attacker_place)
                         or (victim_place and player == str(kp.get("victim") or "") and place == victim_place))):
                continue
            changes.append(change)
        if changes:
            out["changes"] = changes
        else:
            out.pop("changes", None)

        dropped = {"duel"}
        if kp.get("through_smoke") is True:
            dropped.add("smoke_kill")
        if kp.get("is_wallbang") is True:
            dropped.add("wallbang_kill")
        tactics = [item for item in out.get("tactics", [])
                   if str(item.get("type") or "") not in dropped]
        if tactics:
            out["tactics"] = tactics
        else:
            out.pop("tactics", None)

    if callout_labels or callout_areas:
        labels_map = callout_labels or {}
        areas_map = callout_areas or {}
        if isinstance(out.get("directions"), list):
            out["directions"] = [
                {k: (_localize_callout(v, labels_map, areas_map) if k in ("from", "toward") else v)
                 for k, v in item.items()}
                for item in out["directions"]
            ]
        if isinstance(out.get("changes"), list):
            out["changes"] = [
                {k: (_localize_callout(v, labels_map, areas_map) if k in ("from", "to", "at") else v)
                 for k, v in item.items()}
                for item in out["changes"]
            ]
    for key in ("directions", "hits", "changes", "tactics"):
        if isinstance(out.get(key), list):
            out[key] = out[key][:2]
    for key in _ENGAGEMENT_CONTENT_KEYS:
        if not out.get(key):
            out.pop(key, None)
    return out


def _loc_text(payload: dict, key: str = "callout", *, labels: dict[str, str] | None = None, areas: dict[str, str] | None = None) -> str:
    """点位优先用中文名，其次分区，最后原名。"""
    zh = payload.get(f"{key}_zh")
    if isinstance(zh, str) and zh.strip():
        return zh.strip()
    raw = str(payload.get(key) or "").strip()
    if raw and labels and raw in labels:
        return labels[raw]
    area_key = "area" if key == "callout" else f"{key}_area"
    area = payload.get(area_key)
    if isinstance(area, str) and area.strip():
        return area.strip()
    if raw and areas and raw in areas:
        return areas[raw]
    return raw


_UTILITY_KIND_SHORT_ZH = {
    "smoke": "烟", "flash": "闪", "molotov": "火", "incgrenade": "火", "he": "雷", "hegrenade": "雷", "decoy": "诱",
}


def _localize_payload_callouts(payload: dict, labels: dict[str, str] | None, areas: dict[str, str] | None) -> dict:
    """按地图词典为缺省 callout_zh 的载荷补齐中文点位/分区（不覆盖已有中文名）。"""
    if not labels and not areas:
        return payload
    out = dict(payload)
    for key in ("callout", "attacker_callout", "victim_callout", "thrower_callout", "from_callout"):
        raw = str(out.get(key) or "").strip()
        if raw and not out.get(f"{key}_zh"):
            zh = (labels or {}).get(raw)
            if zh:
                out[f"{key}_zh"] = zh
            elif not out.get("area" if key == "callout" else f"{key}_area"):
                area = (areas or {}).get(raw)
                if area:
                    out["area" if key == "callout" else f"{key}_area"] = area
    if isinstance(out.get("players"), list):
        out["players"] = [
            _localize_payload_callouts(p, labels, areas) if isinstance(p, dict) else p
            for p in out["players"]
        ]
    for list_key in ("enemies_blinded", "teammates_blinded"):
        if isinstance(out.get(list_key), list):
            out[list_key] = [
                _localize_payload_callouts(e, labels, areas) if isinstance(e, dict) else e
                for e in out[list_key]
            ]
    return out


def _script_fact_payload(
    fact: dict,
    *,
    labels: dict[str, str] | None = None,
    areas: dict[str, str] | None = None,
) -> dict:
    """保留供程序校验与覆盖提示读取的干净载荷（去除调试/坐标噪音，保留全部高价值业务字段）。"""
    payload = fact.get("payload") or {}
    if is_visual_desc_fact(fact):
        from sbmachine.commentary.facts.visual_desc import _clean_seen_text
        seen_text = _clean_seen_text(payload.get("seen"))
        projected: dict[str, Any] = {"context_phase": "visual_desc", "seen": seen_text}
        pov = payload.get("pov")
        if isinstance(pov, str) and pov.strip() and pov.strip().casefold() not in seen_text.casefold():
            projected["pov"] = pov.strip()
        return projected
    if fact.get("kind") == "kill":
        cleaned = {k: v for k, v in payload.items()
                   if k not in ("victim_facing", "victim_facing_note", "attacker_callout_source", "victim_callout_source")}
        return _localize_payload_callouts(cleaned, labels, areas)
    if fact.get("kind") == "utility_throw":
        cleaned = {k: v for k, v in payload.items() if k not in ("bounce_count", "thrower_callout_source", "callout_source")}
        return _localize_payload_callouts(cleaned, labels, areas)
    if fact.get("kind") == "utility_effect":
        cleaned = {k: v for k, v in payload.items() if k not in ("effect_note", "result_note", "callout_source")}
        return _localize_payload_callouts(cleaned, labels, areas)
    if str(payload.get("context_phase") or "") == "state_snapshot":
        ct_natural = _zone_code_to_natural(payload.get("ct_zone_code"))
        t_natural = _zone_code_to_natural(payload.get("t_zone_code"))
        cleaned = {k: v for k, v in payload.items()
                   if k not in ("ct_zone_code", "t_zone_code", "callout_counts")}
        if isinstance(cleaned.get("players"), list):
            cleaned["players"] = [
                {pk: pv for pk, pv in p.items() if pk not in ("x", "y", "z")}
                for p in cleaned["players"] if isinstance(p, dict) and (p.get("hp") is None or p.get("hp") > 0)
            ]
        if ct_natural:
            cleaned["ct_zone_desc"] = ct_natural
        if t_natural:
            cleaned["t_zone_desc"] = t_natural
        return _localize_payload_callouts(cleaned, labels, areas)
    if fact.get("kind") != "rule_relation":
        cleaned = {k: v for k, v in payload.items() if k not in ("team_key", "steamid", "planter_steamid", "depends_on_projected", "callout_source")}
        return _localize_payload_callouts(cleaned, labels, areas)
    rule_id = str(payload.get("rule_id") or "")
    if rule_id.startswith("process/"):
        projected = {key: payload[key] for key in (
            "rule_id", "actor", "label", "action_start_sec", "side", "weapon", "attacker",
            "callout", "callout_zh", "area",
            "from_callout", "from_callout_zh", "from_callout_area", "lead",
        ) if key in payload}
        related_players = payload.get("related_players")
        if isinstance(related_players, list):
            projected["related_players"] = list(dict.fromkeys(
                player.strip() for player in related_players if isinstance(player, str) and player.strip()
            ))
        return _localize_payload_callouts(projected, labels, areas)
    if rule_id.startswith("tactic/"):
        projected = {key: payload[key] for key in (
            "rule_id", "label", "hint", "side", "priority", "condition_summary", "actor",
        ) if key in payload}
        related_players = payload.get("related_players")
        if isinstance(related_players, list):
            projected["related_players"] = [player for player in related_players if isinstance(player, str) and player]
        return projected
    return {k: v for k, v in payload.items() if k != "scope"}


def _format_blind_entries(entries: Any, *, labels: dict[str, str] | None = None, areas: dict[str, str] | None = None) -> list[str]:
    """把受闪者列表压成可读短串：Name(2.8s@A大) / Name(2.8s)。"""
    out: list[str] = []
    for item in entries or []:
        if not isinstance(item, dict) or not item.get("name"):
            continue
        name = str(item["name"])
        sec = item.get("seconds")
        loc = _loc_text(item, "callout", labels=labels, areas=areas)
        detail = ""
        if isinstance(sec, (int, float)) and sec > 0:
            detail = f"{round(float(sec), 1)}s"
        if loc:
            detail = f"{detail}@{loc}" if detail else f"@{loc}"
        out.append(f"{name}({detail})" if detail else name)
    return out


def _format_utility_summary(left: Any, by_kind: Any) -> str | None:
    """优先展示双方道具分项（如 CT3(烟1闪1火1)/T4(烟2闪2)），缺分项时退回总数。"""
    if isinstance(by_kind, dict) and ("CT" in by_kind or "T" in by_kind):
        parts: list[str] = []
        for side in ("CT", "T"):
            counts = by_kind.get(side) if isinstance(by_kind.get(side), dict) else {}
            total = (left.get(side) if isinstance(left, dict) and side in left else sum(int(v) for v in counts.values() if isinstance(v, (int, float))))
            detail = "".join(
                f"{_UTILITY_KIND_SHORT_ZH.get(str(k), str(k))}{int(v)}"
                for k, v in sorted(counts.items()) if isinstance(v, (int, float)) and int(v) > 0
            )
            parts.append(f"{side}{int(total)}({detail})" if detail else f"{side}{int(total)}")
        return "/".join(parts)
    if isinstance(left, dict) and "CT" in left and "T" in left:
        return f"CT{left['CT']}/T{left['T']}"
    return None


def _compact_fact_for_llm(
    fact: dict,
    *,
    labels: dict[str, str] | None = None,
    areas: dict[str, str] | None = None,
    fid_to_n: dict[str, int] | None = None,
    round_end_sec: float | None = None,
) -> dict:
    """MVP4 全量拆信封：拍平发给 LLM 的单条事实（去 hash ID/坐标/SteamID，完整保留战术/道具/时效/依赖等业务语义）。"""
    if "payload" not in fact and "type" in fact:
        return fact  # 已经压缩过，幂等返回
    pl = fact.get("payload") or {}
    kind = str(fact.get("kind") or "")
    phase = str(pl.get("context_phase") or "")
    t_sec = round(float(fact.get("established_at_sec") or 0.0), 1)
    out: dict[str, Any] = {"n": fact["n"], "t": t_sec}
    until = fact.get("valid_until_sec")
    if until is not None and not is_visual_desc_fact(fact):
        until_f = float(until)
        # 跳过跨局整场有效哨兵（远大于本局结尾），其余事实（含 state/snapshot/alive/bomb_carrier/tactic/process）全部保留有效截止秒
        if round_end_sec is None or until_f <= round_end_sec + 5.0:
            out["until"] = round(until_f, 1)
    if fid_to_n:
        dep_ns = sorted({fid_to_n[str(d)] for d in (fact.get("depends_on") or ()) if str(d) in fid_to_n and fid_to_n[str(d)] != fact["n"]})
        if dep_ns:
            out["deps"] = dep_ns

    # 1. visual_desc：彻底拆信封，只留 seen 核心（及未提及时可选 pov）
    if is_visual_desc_fact(fact):
        out["type"] = "visual_desc"
        out["seen"] = str(pl.get("seen") or "")
        if pl.get("pov"):
            out["pov"] = str(pl["pov"])
        return out

    # 2. kill：真值修饰标签 + 距离/高低差/反打血伤 + 内联存活人数
    if kind == "kill":
        out["type"] = "kill"
        att = str(pl.get("attacker") or "")
        att_side = str(pl.get("attacker_side") or "").upper()
        vic = str(pl.get("victim") or "")
        vic_side = str(pl.get("victim_side") or "").upper()
        out["by"] = f"{att}({att_side})" if att and att_side else (att or "C4/环境")
        out["on"] = f"{vic}({vic_side})" if vic and vic_side else vic
        if pl.get("weapon"):
            out["weapon"] = pl["weapon"]
        frm = _loc_text(pl, "attacker_callout", labels=labels, areas=areas)
        at_loc = _loc_text(pl, "victim_callout", labels=labels, areas=areas)
        if frm:
            out["from"] = frm
        if at_loc:
            out["at"] = at_loc
        tags = [name for key, name in (
            ("headshot", "爆头"), ("through_smoke", "穿烟"), ("no_scope", "盲狙"), ("air_noscope", "跳狙盲狙"),
            ("is_wallbang", "穿墙"), ("attacker_blind", "白着杀"), ("killer_airborne", "空中杀"),
            ("victim_airborne", "空中被杀"), ("assisted_flash", "闪助"), ("unaware_kill", "未察觉"),
        ) if pl.get(key) is True]
        if pl.get("assister"):
            tags.append(f"助攻:{pl['assister']}")
        if tags:
            out["tags"] = tags
        rc = pl.get("range_class")
        if rc in {"far", "near"}:
            rm = pl.get("range_m")
            out["range"] = f"{rc}({round(float(rm), 1)}m)" if isinstance(rm, (int, float)) else rc
        ht = pl.get("height")
        if ht in {"attacker_higher", "victim_higher"}:
            ht_zh = "高打低" if ht == "attacker_higher" else "低打高"
            hm = pl.get("height_m")
            out["height"] = f"{ht_zh}({round(float(hm), 1)}m)" if isinstance(hm, (int, float)) else ht_zh
        tb = pl.get("trade_back_hp")
        if isinstance(tb, (int, float)) and tb > 0:
            out["back_dmg"] = int(round(tb))
        if isinstance(pl.get("ct_alive"), int) and isinstance(pl.get("t_alive"), int):
            out["alive"] = f"CT{pl['ct_alive']}vT{pl['t_alive']}"
        return out

    # 3. state_snapshot：去 x/y/z 坐标，保留存活阵型、血量、包钟与道具分项及完整性口径
    if phase == "state_snapshot":
        out["type"] = "snapshot"
        if pl.get("game_clock_remaining_sec") is not None:
            out["clock"] = round(float(pl["game_clock_remaining_sec"]))
        if pl.get("bomb_state"):
            site = f"@{pl['bomb_site']}" if pl.get("bomb_site") else ""
            out["bomb"] = f"{pl['bomb_state']}{site}"
        if pl.get("bomb_clock_remaining_sec") is not None:
            out["bomb_clock"] = round(float(pl["bomb_clock_remaining_sec"]), 1)
        if pl.get("has_bomb"):
            out["carrier"] = pl["has_bomb"]
        util_str = _format_utility_summary(pl.get("utility_left"), pl.get("utility_by_kind"))
        if util_str:
            out["util"] = util_str
        if pl.get("utility_left_complete") is False:
            out["util_partial"] = True
        if pl.get("ct_zone_desc"):
            out["ct_zone"] = pl["ct_zone_desc"]
        if pl.get("t_zone_desc"):
            out["t_zone"] = pl["t_zone_desc"]
        elif not pl.get("ct_zone_desc") and isinstance(pl.get("zone_counts"), dict) and pl["zone_counts"]:
            out["zones"] = pl["zone_counts"]
        ct_list, t_list = [], []
        for p in pl.get("players") or []:
            if not isinstance(p, dict):
                continue
            hp = p.get("hp")
            if isinstance(hp, (int, float)) and hp <= 0:
                continue
            loc = _loc_text(p, "callout", labels=labels, areas=areas)
            hp_tag = f"({int(hp)}hp)" if isinstance(hp, (int, float)) and int(hp) < 100 else ""
            token = f"{p.get('name', '')}@{loc}{hp_tag}" if loc else f"{p.get('name', '')}{hp_tag}"
            if str(p.get("side") or "").upper() == "CT":
                ct_list.append(token)
            else:
                t_list.append(token)
        if ct_list:
            out["ct"] = ct_list
        if t_list:
            out["t_side"] = t_list
        return out

    # 4. engagement：拍平开端、换血、方向与变化，不带 axis8 与固定套话 label
    if kind == "engagement":
        out["type"] = "engagement"
        if pl.get("related_players"):
            out["players"] = pl["related_players"]
        opening = pl.get("opening")
        if isinstance(opening, dict) and opening.get("by"):
            out["opening"] = f"{opening['by']}({opening.get('type', '')})"
        hits = pl.get("hits")
        if isinstance(hits, list) and hits:
            out["hits"] = [
                f"{h.get('by', '')}→{h.get('on', '')}(-{h.get('hp_damage', '')},{h.get('weapon', '')})"
                for h in hits if isinstance(h, dict)
            ]
        dirs = pl.get("directions")
        if isinstance(dirs, list) and dirs:
            compact_dirs = []
            for d in dirs:
                if not isinstance(d, dict):
                    continue
                frm = str(d.get("from") or "")
                twd = str(d.get("toward") or "")
                if frm or twd:
                    compact_dirs.append(f"{d.get('by', '')}:{frm}→{twd}" if twd else f"{d.get('by', '')}@{frm}")
            if compact_dirs:
                out["dirs"] = compact_dirs
        changes = pl.get("changes")
        if isinstance(changes, list) and changes:
            out["changes"] = changes
        tactics = pl.get("tactics")
        if isinstance(tactics, list) and tactics:
            out["tactics"] = tactics
        return out

    # 5. utility_throw / utility_effect（保留受闪时长/点位与队友误闪）
    if kind == "utility_throw":
        out["type"] = "throw"
        out["by"] = pl.get("thrower") or ""
        out["item"] = pl.get("utility_label") or pl.get("utility_kind") or ""
        loc = _loc_text(pl, "thrower_callout", labels=labels, areas=areas) or _loc_text(pl, "callout", labels=labels, areas=areas)
        if loc:
            out["at"] = loc
        return out
    if kind == "utility_effect":
        out["type"] = "util_result" if phase == "utility_result" else "util_effect"
        out["by"] = pl.get("thrower") or ""
        out["item"] = pl.get("utility_label") or pl.get("utility_kind") or ""
        loc = _loc_text(pl, "callout", labels=labels, areas=areas)
        if loc:
            out["at"] = loc
        e_blind = _format_blind_entries(pl.get("enemies_blinded"), labels=labels, areas=areas)
        if e_blind:
            out["blinded"] = e_blind
        t_blind = _format_blind_entries(pl.get("teammates_blinded"), labels=labels, areas=areas)
        if t_blind:
            out["team_blinded"] = t_blind
        if pl.get("victims"):
            out["dmg"] = [f"{v.get('name', '')}(-{v.get('health_lost', '')})" for v in pl["victims"] if isinstance(v, dict)]
        elif pl.get("health_damage"):
            out["dmg"] = pl["health_damage"]
        return out

    # 6. bomb & round_result（下包保留具体点位）
    if kind == "bomb_plant":
        out["type"] = "bomb_plant"
        if pl.get("site"):
            out["site"] = pl["site"]
        if pl.get("planter"):
            out["by"] = pl["planter"]
        loc = _loc_text(pl, "callout", labels=labels, areas=areas)
        if loc:
            out["at"] = loc
        return out
    if kind in {"bomb_defuse_start", "bomb_defused", "bomb_exploded"}:
        out["type"] = kind
        if pl.get("defuser") or pl.get("player"):
            out["by"] = pl.get("defuser") or pl.get("player")
        return out
    if kind == "round_result":
        out["type"] = "round_result"
        out["winner"] = pl.get("winner")
        if pl.get("reason"):
            out["reason"] = pl["reason"]
        return out

    # 7. rule_relation（process 保留起点/lead/参与人；tactic 完整保留 rule/priority/condition/actor/players）
    if kind == "rule_relation":
        rule_id = str(pl.get("rule_id") or "")
        if rule_id == "trade_kill":
            out.update(type="trade_kill", by=pl.get("actor"), on=pl.get("victim"), traded=pl.get("traded_player"))
            if pl.get("gap_sec") is not None:
                out["gap_s"] = round(float(pl["gap_sec"]), 1)
            return out
        if rule_id == "kill_sequence":
            out.update(type="kill_seq", by=pl.get("actor"), count=pl.get("count"))
            return out
        if rule_id.startswith("process/"):
            sub = rule_id.split("/", 1)[1]
            out["type"] = f"proc_{sub}"
            actor = str(pl.get("actor") or "")
            side = str(pl.get("side") or "").upper()
            out["by"] = f"{actor}({side})" if actor and side else actor
            start_s = pl.get("action_start_sec")
            if isinstance(start_s, (int, float)) and abs(float(start_s) - t_sec) >= 0.2:
                out["start"] = round(float(start_s), 1)
            if pl.get("attacker"):
                out["attacker"] = pl["attacker"]
            if pl.get("weapon"):
                out["weapon"] = pl["weapon"]
            frm = _loc_text(pl, "from_callout", labels=labels, areas=areas)
            dst = _loc_text(pl, "callout", labels=labels, areas=areas)
            if frm:
                out["from"] = frm
            if dst:
                out["at"] = dst
            if pl.get("lead"):
                out["lead"] = pl["lead"]
            r_players = [p for p in (pl.get("related_players") or []) if isinstance(p, str) and p and p != actor]
            if r_players:
                out["players"] = r_players
            return out
        if rule_id.startswith("tactic/"):
            out["type"] = "tactic"
            out["rule"] = rule_id.split("/", 1)[1]
            out["label"] = pl.get("label")
            out["side"] = pl.get("side")
            if pl.get("priority") is not None:
                out["priority"] = pl["priority"]
            if pl.get("condition_summary"):
                out["condition"] = pl["condition_summary"]
            if pl.get("hint"):
                out["hint"] = pl["hint"]
            if pl.get("actor"):
                out["actor"] = pl["actor"]
            if pl.get("related_players"):
                out["players"] = pl["related_players"]
            return out
        out["type"] = rule_id or "relation"
        out.update({k: v for k, v in pl.items() if k not in ("rule_id", "scope") and v not in (None, "", [])})
        return out

    # 8. state 各类背景（拆信封拍平并补全口径/局号/道具波次细节）
    if phase == "round_start_economy":
        out["type"] = "economy"
        if pl.get("field"):
            out["side"] = pl.get("side")
            out[pl["field"]] = pl.get("value")
            if pl.get("buy_label"):
                out["style"] = pl["buy_label"]
        else:
            for s in ("ct", "t"):
                bits = []
                if pl.get(f"{s}_spent") is not None:
                    bits.append(f"花{pl[f'{s}_spent']}")
                if pl.get(f"{s}_money") is not None:
                    bits.append(f"剩{pl[f'{s}_money']}")
                if pl.get(f"{s}_style_zh"):
                    bits.append(f"({pl[f'{s}_style_zh']})")
                if bits:
                    out[f"{s}_econ"] = "".join(bits)
        return out
    if phase == "round_buy_style":
        out["type"] = "buy_style"
        if pl.get("ct_style_zh"):
            out["ct"] = pl["ct_style_zh"]
        if pl.get("t_style_zh"):
            out["t_side"] = pl["t_style_zh"]
        return out
    if phase == "round_final_score":
        out["type"] = "final_score"
        out["winner"] = pl.get("winner_side")
        out["score"] = f"CT{pl.get('ct_score')}:T{pl.get('t_score')}"
        return out
    if phase == "match_context":
        field = str(pl.get("field") or "context")
        out["type"] = field
        if field == "score_before":
            out["score"] = f"CT{pl.get('ct_score')}:T{pl.get('t_score')}"
            out["round"] = pl.get("round_no")
        elif field == "sides":
            out["ct"] = pl.get("ct_players") or []
            out["t_side"] = pl.get("t_players") or []
            loadout = pl.get("loadout")
            if isinstance(loadout, dict):
                totals = loadout.get("utility_total") or {}
                if "CT" in totals and "T" in totals:
                    out["util"] = f"CT{totals['CT']}/T{totals['T']}"
                if loadout.get("utility_total_complete") is False:
                    out["util_partial"] = True
                if loadout.get("bomb_carrier"):
                    out["carrier"] = loadout["bomb_carrier"]
                if loadout.get("awp_holders"):
                    out["awp"] = loadout["awp_holders"]
        elif field == "previous_round":
            out["prev_winner"] = pl.get("winner_side")
            if pl.get("round_no") is not None:
                out["prev_round"] = pl["round_no"]
            if pl.get("reason"):
                out["reason"] = pl["reason"]
            if pl.get("end_way") and pl.get("end_way") != pl.get("reason"):
                out["end_way"] = pl["end_way"]
        elif field == "streak":
            out["side"] = pl.get("winner_side")
            out["wins"] = pl.get("length")
        else:
            for k, v in pl.items():
                if k not in ("context_phase", "field", "arrival_marker") and v not in (None, "", []):
                    out[k] = v
        return out
    if phase == "bomb_carrier":
        out["type"] = "bomb_carrier"
        out["status"] = pl.get("situation_zh") or pl.get("situation") or ""
        if pl.get("carrier"):
            out["who"] = pl["carrier"]
        loc = _loc_text(pl, "callout", labels=labels, areas=areas)
        if loc:
            out["at"] = loc
        return out
    if phase == "player_match_tally":
        out["type"] = "kill_tally"
        out["who"] = pl.get("player")
        if pl.get("team_side"):
            out["side"] = pl["team_side"]
        out["round_k"] = pl.get("round_kills")
        out["match_k"] = pl.get("match_kills")
        if pl.get("match_headshots"):
            out["hs"] = pl["match_headshots"]
        if pl.get("headshot_unknown"):
            out["hs_unknown"] = pl["headshot_unknown"]
        if pl.get("hint_milestone"):
            out["milestone"] = pl["hint_milestone"]
        if pl.get("tally_scope") == "observed_only":
            out["scope"] = "部分统计"
            if pl.get("identity_gap_kills"):
                out["gap_kills"] = pl["identity_gap_kills"]
        return out
    if phase == "match_thread":
        out["type"] = "match_thread"
        out["pattern"] = pl.get("pattern")
        for k in ("team_side", "wins", "player", "match_kills", "threshold", "round_nos", "force_loss_round_nos", "eco_round_no"):
            if pl.get(k) is not None:
                out[k] = pl[k]
        return out
    if phase == "utility_wave":
        out["type"] = "utility_wave"
        for src_k, dst_k in (
            ("side", "side"), ("area", "area"), ("count", "count"), ("count_by_kind", "by_kind"),
            ("throwers", "throwers"), ("span_sec", "span_sec"),
            ("enemy_blind_hits", "blind_hits"), ("enemy_blind_seconds", "blind_s"), ("he_health_damage", "he_dmg"),
        ):
            if pl.get(src_k) is not None:
                out[dst_k] = pl[src_k]
        if pl.get("landing_start_sec") is not None and pl.get("landing_end_sec") is not None:
            out["land_span"] = [round(float(pl["landing_start_sec"]), 1), round(float(pl["landing_end_sec"]), 1)]
        return out
    if phase == "group_move":
        out["type"] = "group_move"
        for k in ("side", "players", "from_area", "to_area", "zone_counts"):
            if pl.get(k) is not None:
                out[k] = pl[k]
        return out
    if "ct_alive" in pl and "t_alive" in pl:
        out["type"] = "alive"
        out["alive"] = f"CT{pl['ct_alive']}vT{pl['t_alive']}"
        if pl.get("phase") in {"initial", "clutch"}:
            out["phase"] = pl["phase"]
        return out
    if "bomb_phase" in pl:
        out["type"] = "bomb_phase"
        out["state"] = pl.get("bomb_phase")
        if pl.get("site"):
            out["site"] = pl["site"]
        return out
    out["type"] = phase or kind or "fact"
    for k, v in pl.items():
        if k not in ("context_phase", "rule_id", "arrival_marker", "phase_note", "team_key", "steamid") and v not in (None, "", []):
            out[k] = v
    return out


def compact_request_for_llm(
    request: dict,
    *,
    callout_labels: dict[str, str] | None = None,
    callout_areas: dict[str, str] | None = None,
    fact_numbering: dict[str, int] | None = None,
) -> dict:
    """把发给 P3B / R2 模型的请求 JSON 全面拆信封瘦身（不改动原程序侧 request 对象）。"""
    out: dict[str, Any] = {}
    round_end_sec: float | None = None
    if "round_id" in request:
        out["round_id"] = request["round_id"]
    if "video_range" in request:
        vr = request["video_range"]
        if isinstance(vr, dict):
            out["video_range"] = [round(float(vr["start_sec"]), 1), round(float(vr["end_sec"]), 1)]
            round_end_sec = float(vr["end_sec"])
        else:
            out["video_range"] = vr
            if isinstance(vr, list) and len(vr) >= 2 and isinstance(vr[1], (int, float)):
                round_end_sec = float(vr[1])
    if "playback_range" in request:
        pr = request["playback_range"]
        if isinstance(pr, dict) and pr != request.get("video_range"):
            out["playback_range"] = [round(float(pr["start_sec"]), 1), round(float(pr["end_sec"]), 1)]
            round_end_sec = max(round_end_sec or 0.0, float(pr["end_sec"]))
    if "density_config" in request and isinstance(request["density_config"], dict):
        dc = request["density_config"]
        out["density"] = {
            "fill_ratio": dc.get("fill_ratio"),
            "lookback_delay": dc.get("lookback_max_delay_sec"),
        }
    # view_context：去 unknown/null 垃圾段，区分真实 POV 与规则焦点（focus_rule_selected 带第 4 项 "focus"）
    vc = request.get("view_context")
    if isinstance(vc, dict) and isinstance(vc.get("segments"), list):
        pov_segs = []
        for s in vc["segments"]:
            if not isinstance(s, dict) or not s.get("player"):
                continue
            seg = [round(float(s["start_sec"]), 1), round(float(s["end_sec"]), 1), s["player"]]
            if str(s.get("source") or "pov") != "pov":
                seg.append("focus")
            pov_segs.append(seg)
        if pov_segs:
            out["pov"] = pov_segs
    # timeline：删长 hash 数组，只留整数 refs
    if isinstance(request.get("timeline"), list):
        compact_tl = []
        for beat in request["timeline"]:
            if not isinstance(beat, dict):
                continue
            if "span" in beat:
                compact_tl.append(beat)
                continue
            b_item: dict[str, Any] = {
                "beat_id": beat["beat_id"],
                "span": [round(float(beat["start_sec"]), 1), round(float(beat["end_sec"]), 1)],
                "cap_sec": round(float(beat["capacity_sec"]), 2),
            }
            arrivals = [
                [round(float(a["at_sec"]), 1), a["refs"]]
                for a in (beat.get("arrivals") or [])
                if isinstance(a, dict) and a.get("refs")
            ]
            if arrivals:
                b_item["arrivals"] = arrivals
            if beat.get("background_refs"):
                b_item["bg_refs"] = beat["background_refs"]
            if beat.get("crowded"):
                b_item["crowded"] = True
            if beat.get("round_ends"):
                b_item["round_ends"] = True
            compact_tl.append(b_item)
        out["timeline"] = compact_tl
    # 建立 fact_id -> n 映射，供单条事实 deps 与 R2 current_candidates refs 复用（零长 hash）
    fid_to_n: dict[str, int] = {str(fid): int(n) for fid, n in (fact_numbering or {}).items()}
    for key in ("facts", "background_state"):
        for item in request.get(key) or []:
            if isinstance(item, dict) and item.get("fact_id") and "n" in item:
                fid_to_n[str(item["fact_id"])] = int(item["n"])
    # facts & background_state：逐条拆信封拍平
    if isinstance(request.get("facts"), list):
        out["facts"] = [
            _compact_fact_for_llm(
                f, labels=callout_labels, areas=callout_areas, fid_to_n=fid_to_n, round_end_sec=round_end_sec,
            )
            for f in request["facts"] if isinstance(f, dict)
        ]
    if isinstance(request.get("background_state"), list):
        out["background_state"] = [
            _compact_fact_for_llm(
                f, labels=callout_labels, areas=callout_areas, fid_to_n=fid_to_n, round_end_sec=round_end_sec,
            )
            for f in request["background_state"] if isinstance(f, dict)
        ]
    # speech_hint：保留完整估时秒成本与去绝对秒数的精简线索
    sh = request.get("speech_hint")
    if isinstance(sh, dict):
        compact_sh: dict[str, Any] = {"target_speech_sec": sh.get("target_speech_sec")}
        if isinstance(sh.get("speech_cost"), dict):
            sc = sh["speech_cost"]
            compact_sh["sec_per_zh"] = sc.get("sec_per_zh_char")
            compact_sh["sec_per_en"] = sc.get("sec_per_english_word")
            if sc.get("sec_per_number_group") is not None:
                compact_sh["sec_per_num"] = sc["sec_per_number_group"]
            if sc.get("sec_per_alnum_token") is not None:
                compact_sh["sec_per_alnum"] = sc["sec_per_alnum_token"]
            if sc.get("sec_per_pause_mark") is not None:
                compact_sh["sec_per_pause"] = sc["sec_per_pause_mark"]
        hints = sh.get("coverage_hint")
        if isinstance(hints, list) and hints:
            short_hints: list[str] = []
            seen_hints: set[str] = set()
            for raw_h in hints:
                h = str(raw_h).split("——", 1)[0].strip()
                # 剥离绝对视频轴秒数（@94.0s / （94.0-100.0s）），避免模型把视频时间戳念进解说词
                h = re.sub(r"@\d+(?:\.\d+)?s\b", "", h)
                h = re.sub(r"（\d+(?:\.\d+)?-\d+(?:\.\d+)?s）", "", h).strip()
                if h and h not in seen_hints:
                    seen_hints.add(h)
                    short_hints.append(h)
                    if len(short_hints) >= 20:
                        break
            if short_hints:
                compact_sh["hints"] = short_hints
        out["speech_hint"] = compact_sh
    # aliases：删空外号条目，扁平映射 name -> [aliases]
    raw_aliases = request.get("aliases")
    if isinstance(raw_aliases, dict):
        compact_aliases: dict[str, list[str]] = {}
        for name, info in raw_aliases.items():
            forms = info.get("aliases") if isinstance(info, dict) else (info if isinstance(info, list) else [])
            clean_forms = [str(a) for a in (forms or []) if str(a).strip()]
            if clean_forms:
                compact_aliases[str(name)] = clean_forms
        if compact_aliases:
            out["aliases"] = compact_aliases
    if request.get("recent_style_phrases"):
        out["recent_style_phrases"] = request["recent_style_phrases"]
    if request.get("retry_feedback"):
        out["retry_feedback"] = request["retry_feedback"]
    # R2 修订专用字段（透传并保留候选 refs/节拍/模式/语速资格/承接依赖/合法窗口）
    for rev_key in ("revision_pass", "editorial_windows", "match_budget", "revision_context"):
        if rev_key in request:
            out[rev_key] = request[rev_key]
    if isinstance(request.get("current_candidates"), list):
        compact_cands = []
        for c in request["current_candidates"]:
            if not isinstance(c, dict):
                continue
            item: dict[str, Any] = {
                "candidate_id": c.get("candidate_id"),
                "t": round(float(c.get("opening_sec") or 0.0), 1),
                "text": c.get("text", ""),
                "expression": c.get("expression"),
            }
            cand_refs = [fid_to_n[str(fid)] for fid in (c.get("fact_ids") or []) if str(fid) in fid_to_n]
            if cand_refs:
                item["refs"] = cand_refs
            if c.get("beat_id"):
                item["beat_id"] = c["beat_id"]
            if c.get("delivery_mode"):
                item["mode"] = c["delivery_mode"]
            if c.get("speed_eligibility"):
                item["speed"] = c["speed_eligibility"]
            if c.get("requires_candidate_ids"):
                item["requires"] = list(c["requires_candidate_ids"])
            win_vals = [c.get("release_sec"), c.get("latest_start_sec"), c.get("opening_window_end_sec")]
            if any(isinstance(v, (int, float)) for v in win_vals):
                item["win"] = [round(float(v), 1) if isinstance(v, (int, float)) else None for v in win_vals]
            compact_cands.append(item)
        out["current_candidates"] = compact_cands
    return out


def speech_cost_hint(speech_policy: dict) -> dict:
    """把语义语速配置换算成秒成本，供 writer 按秒估句长（R2：单一尺子）。"""
    ups = float(speech_policy["units_per_sec"])
    weights = speech_policy.get("feature_unit_weights") or {}
    return {
        "metric": "speech_seconds_v1",
        "units_per_sec": ups,
        "sec_per_zh_char": round(float(weights.get("zh_units", 1.0)) / ups, 3),
        "sec_per_english_word": round(float(weights.get("english_words", 1.0)) / ups, 3),
        "sec_per_number_group": round(float(weights.get("number_groups", 1.0)) / ups, 3),
        "sec_per_alnum_token": round(float(weights.get("alnum_tokens", 1.0)) / ups, 3),
        "sec_per_pause_mark": round(float(weights.get("pause_units", 1.0)) / ups, 3),
    }


def _prune_facts_for_script(
    facts: list[dict],
    *,
    video_range: dict[str, Any],
    min_hold_sec: float,
    include_position_segments: bool,
) -> list[dict]:
    """MVP4 P3B 入口统一瘦身：同步兜底历史旧 P3A 产物，压掉低效事件流与死区视觉泛滥。"""
    from sbmachine.commentary.facts.visual_desc import compress_visual_desc_facts

    # 1. 基础过滤（spatial_focus / position_segment / process/action_context）
    base: list[dict] = []
    for f in facts:
        pl = f.get("payload") or {}
        rule_id = str(pl.get("rule_id") or "")
        if rule_id == "spatial_focus":
            continue
        if not include_position_segments and rule_id == "position_segment":
            continue
        if rule_id == "process/action_context":
            continue
        base.append(f)

    # 2. 兼容历史 P3A 产物：把 after_kill 的合理存活数回填到 kill payload（忽略旧 15v15 异常值）
    kill_by_id = {str(f["fact_id"]): f for f in base if f.get("kind") == "kill"}
    for f in base:
        pl = f.get("payload") or {}
        if f.get("kind") == "state" and pl.get("phase") == "after_kill":
            ct, t = pl.get("ct_alive"), pl.get("t_alive")
            if isinstance(ct, int) and isinstance(t, int) and 0 <= ct <= 5 and 0 <= t <= 5:
                for dep in f.get("depends_on") or ():
                    kf = kill_by_id.get(str(dep))
                    if kf is not None:
                        kpl = dict(kf.get("payload") or {})
                        kpl.setdefault("ct_alive", ct)
                        kpl.setdefault("t_alive", t)
                        kf["payload"] = kpl

    # 3. 兼容历史拆分 4 条 round_start_economy：合并成 1 条紧凑经济事实（保留首条 fact_id 维系 round_buy_style 依赖）
    econ_rows = [f for f in base if (f.get("payload") or {}).get("context_phase") == "round_start_economy" and (f.get("payload") or {}).get("field")]
    merged_econ_id: str | None = None
    if len(econ_rows) > 1:
        first_econ = econ_rows[0]
        merged_econ_id = str(first_econ["fact_id"])
        merged_pl: dict[str, Any] = {"context_phase": "round_start_economy"}
        for ef in econ_rows:
            epl = ef.get("payload") or {}
            field = str(epl.get("field") or "")
            val = epl.get("value")
            side_tag = str(epl.get("side") or "").strip().lower()
            buy_lbl = str(epl.get("buy_label") or "").strip()
            if field == "ct_money" and isinstance(val, int):
                merged_pl["ct_money"] = val
            elif field == "ct_money_spent_this_round" and isinstance(val, int):
                merged_pl["ct_spent"] = val
            elif field == "t_money" and isinstance(val, int):
                merged_pl["t_money"] = val
            elif field == "t_money_spent_this_round" and isinstance(val, int):
                merged_pl["t_spent"] = val
            if buy_lbl and side_tag in {"ct", "t"} and f"{side_tag}_style_zh" not in merged_pl:
                merged_pl[f"{side_tag}_style_zh"] = buy_lbl
        econ_id_set = {str(ef["fact_id"]) for ef in econ_rows}
        merged_econ = {**first_econ, "payload": merged_pl}
        base = [merged_econ if str(f["fact_id"]) == merged_econ_id else f for f in base if str(f["fact_id"]) not in econ_id_set or str(f["fact_id"]) == merged_econ_id]

    # 4. 拆分视觉与非视觉事实，视觉走硬压缩节流；传递闭包收集全部依赖与 member_fact_ids
    visual_facts = [f for f in base if is_visual_desc_fact(f)]
    non_visual = [f for f in base if not is_visual_desc_fact(f)]
    has_match_context = any((f.get("payload") or {}).get("context_phase") == "match_context" for f in non_visual)
    nv_by_id = {str(f.get("fact_id") or ""): f for f in non_visual if f.get("fact_id")}
    referenced_deps: set[str] = set()
    dep_frontier: list[str] = []
    for f in non_visual:
        for dep in f.get("depends_on") or ():
            dep_id = str(dep)
            if dep_id and dep_id not in referenced_deps:
                referenced_deps.add(dep_id)
                dep_frontier.append(dep_id)
        ev = f.get("evidence_ref")
        if isinstance(ev, dict):
            for mid in ev.get("member_fact_ids") or ():
                m_id = str(mid)
                if m_id and m_id not in referenced_deps:
                    referenced_deps.add(m_id)
                    dep_frontier.append(m_id)
    while dep_frontier:
        cur = nv_by_id.get(dep_frontier.pop())
        if not cur:
            continue
        for dep in cur.get("depends_on") or ():
            dep_id = str(dep)
            if dep_id and dep_id not in referenced_deps:
                referenced_deps.add(dep_id)
                dep_frontier.append(dep_id)

    # 5. 剔除非视觉低价值/冗余事件流
    kept_non_visual: list[dict] = []
    last_carrier_sec: float | None = None
    for fact in non_visual:
        fid = str(fact.get("fact_id") or "")
        kind = str(fact.get("kind") or "")
        pl = fact.get("payload") or {}
        phase = str(pl.get("context_phase") or "")
        rule_id = str(pl.get("rule_id") or "")
        depended = fid in referenced_deps
        # (a) 无点位与分区变化的空心 process/move
        if rule_id == "process/move" and not depended:
            src_loc = str(pl.get("from_callout") or "").strip()
            dst_loc = str(pl.get("callout") or "").strip()
            src_area = str(pl.get("from_callout_area") or "").strip()
            dst_area = str(pl.get("area") or "").strip()
            area_changed = bool(src_area and dst_area and src_area != dst_area)
            if not area_changed and (not dst_loc or (src_loc and src_loc == dst_loc)):
                continue
        # (b) 非里程碑、非多杀的 player_match_tally（原利用率 <5%）
        if phase == "player_match_tally" and not depended:
            rk = int(pl.get("round_kills") or 0)
            if rk < 2 and not pl.get("hint_milestone"):
                continue
        # (c) 重复的 previous_round_digest（match_context 已有上局/比分/连胜）
        if phase == "previous_round_digest" and has_match_context and not depended:
            continue
        # (d) 冗余的逐杀 ct_alive/t_alive 状态（kill 已内联存活数，且滤掉异常 >5 计数；保留 1vN 残局与非 5v5 起点）
        if kind == "state" and "ct_alive" in pl and "t_alive" in pl and not depended:
            ct, t = pl.get("ct_alive"), pl.get("t_alive")
            if not (isinstance(ct, int) and isinstance(t, int) and 0 <= ct <= 5 and 0 <= t <= 5):
                continue
            is_clutch = min(ct, t) == 1 and max(ct, t) >= 1
            is_nonstandard_init = str(pl.get("phase") or "") == "initial" and (ct != 5 or t != 5)
            if not (is_clutch or is_nonstandard_init):
                continue
        # (e) 冗余的 bomb_carrier（planted 重复项 + 3 秒内连续传包抖动）
        if phase == "bomb_carrier" and not depended:
            sit = str(pl.get("situation") or "")
            if sit == "planted":
                continue
            at = float(fact.get("established_at_sec") or 0.0)
            if sit != "death_drop" and last_carrier_sec is not None and at - last_carrier_sec < 3.0:
                continue
            last_carrier_sec = at
        # (f) 生命周期短于最短句长的瞬态 state / process/hold
        if ((kind == "state" or (kind == "rule_relation" and rule_id == "process/hold"))
                and fact.get("valid_until_sec") is not None and not depended):
            if float(fact["valid_until_sec"]) - float(fact["established_at_sec"]) < min_hold_sec - 1e-6:
                continue
        kept_non_visual.append(fact)

    compressed_visual = compress_visual_desc_facts(
        visual_facts, non_visual_facts=kept_non_visual, video_range=video_range,
    )
    kept_ids = {str(f["fact_id"]) for f in kept_non_visual} | {str(f["fact_id"]) for f in compressed_visual}
    merged = sorted(
        kept_non_visual + compressed_visual,
        key=lambda f: (float(f.get("established_at_sec") or 0.0), int(f.get("event_tick") or 0), str(f.get("fact_id") or "")),
    )
    # 清理悬空依赖，确保所有 depends_on 均落在最终保留集内
    cleaned: list[dict] = []
    for fact in merged:
        deps = [str(d) for d in (fact.get("depends_on") or ()) if str(d) in kept_ids]
        if deps != list(fact.get("depends_on") or ()):
            cleaned.append({**fact, "depends_on": deps})
        else:
            cleaned.append(fact)
    return cleaned


def build_script_request(
    stream: dict,
    *,
    aliases: dict[str, Any],
    recent_style_phrases: list[str],
    speech_policy: dict,
    density: dict,
    include_position_segments: bool = False,
    style_flavor: str = "standard",
    map_name: str = "",
) -> tuple[dict, dict[str, dict], dict[str, int]]:
    """返回请求、事实索引与序号；MVP4 瘦身后剔除低利用事实与冗余元数据。"""
    view_context = build_view_context(stream)
    callout_labels, callout_areas = _resolve_callout_maps(stream, map_name)
    min_hold_sec = float((density or {}).get("short_line_sec") or 1.5)
    facts = _prune_facts_for_script(
        list(stream.get("facts") or []),
        video_range=stream.get("video_range") or {},
        min_hold_sec=min_hold_sec,
        include_position_segments=include_position_segments,
    )
    kills = [f for f in facts if str(f.get("kind")) == "kill"]
    projected_engagements: dict[str, dict] = {}
    request_facts: list[dict] = []
    for fact in facts:
        if str(fact.get("kind")) == "engagement":
            projected = _project_engagement_payload(
                fact.get("payload") or {},
                same_wave_kills=_same_wave_kills(fact, kills),
                callout_labels=callout_labels,
                callout_areas=callout_areas,
            )
            if not any(projected.get(key) for key in _ENGAGEMENT_CONTENT_KEYS):
                continue
            projected_engagements[str(fact["fact_id"])] = projected
        request_facts.append(fact)
    facts = request_facts
    facts_by_id = {str(f["fact_id"]): f for f in facts}
    fact_numbering: dict[str, int] = {f["fact_id"]: i + 1 for i, f in enumerate(facts)}
    timeline = build_timeline(
        facts, stream["video_range"],
        density=density, speech_policy=speech_policy,
        fact_numbering=fact_numbering,
    )
    for beat in timeline:
        for key in ("established_fact_ids", "background_fact_ids"):
            beat[key] = [fid for fid in beat[key] if fid in facts_by_id]
    target_speech_sec = round(sum(beat["capacity_sec"] for beat in timeline), 3)
    hint_facts = [
        {**fact, "payload": projected_engagements[str(fact["fact_id"])]}
        if str(fact.get("kind")) == "engagement" else fact
        for fact in facts
    ]
    request = {
        "contract": REQUEST_CONTRACT,
        "response_contract": RESPONSE_CONTRACT,
        "density_config": dict(density),
        "round_id": stream["round_id"],
        "video_range": dict(stream["video_range"]),
        "view_context": view_context,
        "timeline": timeline,
        "facts": [
            {
                "n": fact_numbering[f["fact_id"]],
                "fact_id": f["fact_id"],
                "kind": f["kind"],
                "established_at_sec": f["established_at_sec"],
                "valid_until_sec": f.get("valid_until_sec"),
                "payload": (projected_engagements[str(f["fact_id"])]
                            if str(f.get("kind")) == "engagement"
                            else _script_fact_payload(f, labels=callout_labels, areas=callout_areas)),
                "depends_on": list(f.get("depends_on") or []),
            }
            for f in facts
        ],
        "speech_hint": {
            "metric": "speech_seconds_v1",
            "target_speech_sec": target_speech_sec,
            "speech_cost": speech_cost_hint(speech_policy),
            "coverage_hint": coverage_hints({**stream, "facts": hint_facts}, max_hints=20, style_flavor=style_flavor),
        },
        "aliases": {
            name: {"aliases": list(info.get("spoken_aliases") or info.get("aliases") or [])}
            for name, info in (aliases or {}).items() if isinstance(info, dict)
        },
    }
    # 差量图例：仅本回合请求里确有 writer 可见差量时在既有 coverage_hint 区补一行。
    if any(str(f.get("kind")) == "engagement" for f in request["facts"]):
        request["speech_hint"]["coverage_hint"].append(_ENGAGEMENT_DELTA_COVERAGE_HINT)
    if style_flavor == "entertainment":
        request["contract"] = ENTERTAINMENT_REQUEST_CONTRACT
        request["background_state"] = [fact for fact in request["facts"]
                                        if fact["kind"] == "state" and not is_visual_desc_fact(fact)]
        request["facts"] = [fact for fact in request["facts"]
                             if fact["kind"] != "state" or is_visual_desc_fact(fact)]
    return request, facts_by_id, fact_numbering


# 直接关键事实（击杀/下包/拆包/结局/结果）
_DIRECT_KEY_KINDS = frozenset({"kill", "bomb_plant", "bomb_defuse_start", "bomb_defused", "bomb_exploded", "round_result"})
# K1 单源（2026-09-14 铁律清理）：关键事件 kind 全集——全链唯一出处，新增
# 种类只改这里（原 5 处内联已收敛）


def has_playable_material(facts_by_id: dict[str, dict]) -> bool:
    """关键事件、状态或已选中的过程/战术均可独立给 B 提供材料。

    不要求过程先伴随击杀或下包；提供材料不等于强制 B 逐条采用。
    没有过程的旧 v2 仍按原有关键事件和状态入口消费。
    """
    for fact in facts_by_id.values():
        kind = str(fact.get("kind"))
        if kind in _DIRECT_KEY_KINDS:
            return True
        if kind == "engagement":
            return True
        if kind == "state":
            return True
        if kind == "rule_relation":
            rule_id = str((fact.get("payload") or {}).get("rule_id") or "")
            if rule_id.startswith(("process/", "tactic/")):
                return True
    return False


def _extract_bare_array(payload: Any) -> list | None:
    """V3（v12）三级容错提取裸台词数组（CS2-insight 哲学：假设模型一定出错）。

    1) payload 本身是 list → 直接用；
    2) 是 dict 且含 candidates/units/items 键 → 取该键（模型套壳的兜底）；
    3) 字符串 → 剥 markdown 围栏后正则抓最外层 [...] 再解析。
    """
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        for key in ("candidates", "units", "items", "lines"):
            if isinstance(payload.get(key), list):
                return payload[key]
        return None
    if isinstance(payload, str):
        text = payload.strip()
        if text.startswith("```"):
            text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
            text = re.sub(r"\s*```\s*$", "", text)
        m = re.search(r"\[.*\]", text, re.DOTALL)
        if not m:
            return None
        try:
            parsed = json.loads(m.group(0))
            return parsed if isinstance(parsed, list) else None
        except json.JSONDecodeError:
            return None
    return None


def _collect_known_latin_tokens(facts_by_id: dict[str, dict], known_names: list[str] | None) -> list[str]:
    """从事实 payload 与选手别名表收割全部含 ASCII 字母的字符串值。

    选手/点位/武器名是提示明文允许原样保留的英文——中文过滤时不算
    "模型自己写的英文"。值整体匹配（大小写不敏感），不拆词：
    'Dual Berettas' 整体剔除，避免 'Berettas' 残留半截误计。
    """
    tokens: set[str] = set()

    def _walk(value) -> None:
        if isinstance(value, dict):
            for v in value.values():
                _walk(v)
        elif isinstance(value, list):
            for v in value:
                _walk(v)
        elif isinstance(value, str):
            if any(ch.isascii() and ch.isalpha() for ch in value):
                tokens.add(value.strip())

    for fact in facts_by_id.values():
        _walk(fact.get("payload") or {})
    for name in known_names or []:
        # 别名表含中文绰号（"简单"）与说明文本——只收含 ASCII 字母的
        if isinstance(name, str) and any(ch.isascii() and ch.isalpha() for ch in name):
            tokens.add(name.strip())
    # 长词优先剔除（'TopofMid' 先于 'T'），避免短词吃掉长词的片段后残留误计
    return sorted(tokens, key=len, reverse=True)


def _scrub_known_latin(text: str, facts_by_id: dict[str, dict],
                       known_names: list[str] | None = None) -> str:
    """剔除文本中出现的已知英文名，返回剩余文本供中文过滤计数。"""
    cache = _scrub_known_latin._cache  # (facts_by_id 对象, known_names 元组) → token 表
    key = (id(facts_by_id), tuple(known_names or ()))
    cached = cache.get(key)
    if cached is None or cached[0] is not facts_by_id:
        cached = (facts_by_id, _collect_known_latin_tokens(facts_by_id, known_names))
        if len(cache) > 8:
            cache.clear()
        cache[key] = cached
    scrubbed = text
    for token in cached[1]:
        scrubbed = re.sub(re.escape(token), "", scrubbed, flags=re.IGNORECASE)
    return scrubbed


_scrub_known_latin._cache = {}


def validate_script_response(
    payload: Any,
    *,
    round_id: str,
    facts_by_id: dict[str, dict],
    fact_numbering: dict[str, int] | None = None,
    known_names: list[str] | None = None,
    density: dict | None = None,
) -> tuple[list[dict], list[dict], str | None, list[dict]]:
    """裸台词数组收卷：text/refs；speed_eligibility 由 B 每句声明，可另附 expression、delivery_mode、beat_id。

    delivery_mode 归一为 live/lookback；beat_id 仅存 requested_beat_id，程序归段不受覆盖。
    speed_eligibility 只收 normal/short_reaction；缺失或非法不补值、不打回，由密度预判按 1.0x 兜底。
    density.short_line_sec 只用于兜底剥离同句短命辅助绑定，不改正文、不按质量打回。
    引用事实的开口下界与回望上界由 density.process_pool 计算。

    程序职责（用户裁定：项目只管包装，不管模型说什么）：
    - 编号：程序分配 b001/b002...（模型不再自编 candidate_id）；
    - 引用：refs 序号 → 真实 fact_id 映射（越界序号丢弃留痕，不整包打回）；
    - 情绪：本地规则（fact_hard_intensity 按引用事实算），模型不再自估数值；
    - 依赖：程序按引用事实时间推（前句引用更早事实+同主体→承接），模型不再声明；
    - 覆盖：程序算（未覆盖关键事件进遗漏账本 gate_uncovered_fact），不再要求交代。

    容错：三级提取（list/套壳 dict/正则抓数组）；坏条（无 text/空 text/refs 越界）
    丢弃留痕不连坐。全部条目坏 → unparseable（唯一打回条件）。
    """
    gate_notes: list[dict] = []
    min_hold_sec = float((density or {}).get("short_line_sec") or 1.5)
    numbering_to_fid: dict[int, str] = {}
    if fact_numbering:
        numbering_to_fid = {n: fid for fid, n in fact_numbering.items()}
    raw = _extract_bare_array(payload)
    if raw is None:
        return [], [], "unparseable", gate_notes
    if not raw:
        # 空数组=模型明确无话可说（B-4 语义）：合法空输出，走调用方 silent 路径；
        # 有关键事实时留痕（可审计，不打回）
        if any(f.get("kind") in _DIRECT_KEY_KINDS for f in facts_by_id.values()):
            gate_notes.append({"candidate_id": None, "kind": "empty_with_key_facts", "detail": "silent"})
        return [], [], None, gate_notes
    candidates: list[dict] = []
    omitted: list[dict] = []
    covered: set[str] = set()
    seq = 0
    for item in raw:
        if not isinstance(item, dict):
            gate_notes.append({"candidate_id": None, "kind": "malformed_item", "detail": str(item)[:40]})
            continue
        text = str(item.get("text") or "").strip()
        if text.startswith(("画面：", "画面:")):
            text = text[3:].strip()
            gate_notes.append({"candidate_id": None, "kind": "visual_prefix_stripped", "detail": "leading_marker"})
        if not text:
            gate_notes.append({"candidate_id": None, "kind": "empty_text", "detail": "dropped"})
            continue
        # 中文约束（程序兜底，1a67890 找回）：英文字母 > 汉字×2 判非中文稿丢弃留痕。
        # 2026-09-14 修正：选手名/点位/武器等已知英文名（提示明文允许原样保留）
        # 先从计数中剔除——否则"apEX一枪带走NertZ！"式短反应句被双英文人名
        # 撑爆 latin 计数而误杀（fcf796ab 批 r001 实测 4 次尝试丢 2 条）。
        # 只数"无主英文"（模型自己写出的英文词）。
        scrubbed = _scrub_known_latin(text, facts_by_id, known_names)
        latin = sum(1 for ch in scrubbed if ch.isascii() and ch.isalpha())
        han = sum(1 for ch in scrubbed if "一" <= ch <= "鿿")
        if latin > han * 2:
            gate_notes.append({"candidate_id": None, "kind": "non_chinese_text",
                               "detail": f"latin={latin},han={han}"})
            continue
        # refs 解析：int 列表或字符串 "[12,13]" 都收
        # （2026-09-14 铁律清理：v12 前的旧对象合同"fact_ids 直通映射"分支
        # 已删——裸数组合同是唯一生产合同，旧形态无生产者，保留只会让旧测试
        # 维持绿色假象。旧合同测试同步删除/改口径。）
        refs_raw = item.get("refs")
        if isinstance(refs_raw, str):
            m = re.findall(r"\d+", refs_raw)
            refs_raw = [int(x) for x in m]
        if not isinstance(refs_raw, list):
            refs_raw = []
        fact_ids: list[str] = []
        bad_refs: list[int] = []
        for n in refs_raw:
            try:
                n_int = int(n)
            except (TypeError, ValueError):
                bad_refs.append(-1)
                continue
            fid = numbering_to_fid.get(n_int)
            if fid is None or fid not in facts_by_id:
                bad_refs.append(n_int)
            else:
                fact_ids.append(fid)
        if bad_refs:
            gate_notes.append({"candidate_id": None, "kind": "refs_out_of_range",
                               "detail": ",".join(str(b) for b in bad_refs[:6])})
        # 过期/短命辅助绑定剔除：同一候选引用多条事实时，若辅助 state / 持续 process/hold
        # 已早于本句最晚成立时刻，或在核心事实同句里连最短句都念不完/另有显著更晚边界，
        # 只剔除辅助引用并留痕；保留核心事实、正文与最早可播下界，不提前播报。
        if len(fact_ids) > 1:
            known_ids = [fid for fid in fact_ids if fid in facts_by_id]
            established = {fid: float(facts_by_id[fid]["established_at_sec"]) for fid in known_ids}
            max_est = max(established.values())
            earliest_release = min(established.values())
            core_refs = [
                fid for fid in known_ids
                if facts_by_id[fid].get("kind") in _DIRECT_KEY_KINDS
                and (facts_by_id[fid].get("valid_until_sec") is None
                     or float(facts_by_id[fid]["valid_until_sec"]) - earliest_release >= min_hold_sec - 1e-6)
            ]
            stale_refs: list[str] = []
            stale_details: dict[str, str] = {}
            for fid in known_ids:
                fact = facts_by_id[fid]
                if not (not is_visual_desc_fact(fact)
                        and (fact.get("kind") == "state"
                             or str((fact.get("payload") or {}).get("rule_id") or "") == "process/hold")):
                    continue
                if fact.get("valid_until_sec") is None:
                    continue
                valid_until = float(fact["valid_until_sec"])
                detail = None
                if valid_until < max_est - 1e-6:
                    detail = "valid_until<max_est"
                elif core_refs:
                    if valid_until - earliest_release < min_hold_sec - 1e-6:
                        detail = f"short_life<{min_hold_sec:.3f}"
                    elif any(
                            other != fid and (
                                facts_by_id[other].get("valid_until_sec") is None
                                or float(facts_by_id[other]["valid_until_sec"]) > valid_until + min_hold_sec - 1e-6)
                            for other in known_ids):
                        detail = "later_valid_bound"
                if detail:
                    stale_refs.append(fid)
                    stale_details[fid] = detail
            if stale_refs:
                stale_set = set(stale_refs)
                remaining = [fid for fid in fact_ids if fid not in stale_set]
                if remaining:
                    fact_ids = remaining
                    for fid in stale_refs:
                        gate_notes.append({"candidate_id": None, "kind": "stale_state_binding",
                                           "detail": f"{fid}:{stale_details[fid]}"})
        seq += 1
        covered.update(fid for fid in fact_ids if fid in facts_by_id)
        # M1（MVP1 方向一移植）：B 声明的表达意图透传——漏填/未知词 →
        # expression=None（gate_note 留痕，不删句不整包打回）；已知词原样保留。
        # B 包 emotion 仍由 assign_emotions 硬事实口径决定（授权书 §5 决策点 2：
        # 存档语义不变，最终档位由 M2 的 C 侧表达链定稿）。
        expression_raw = str(item.get("expression") or "").strip()
        expression = expression_raw if expression_raw in _EXPRESSIONS else None
        if expression_raw and expression is None:
            gate_notes.append({"candidate_id": None, "kind": "expression_unknown",
                               "detail": expression_raw[:20]})
        delivery_raw = str(item.get("delivery_mode") or "live").strip()
        delivery_mode = delivery_raw if delivery_raw in {"live", "lookback"} else "live"
        if delivery_raw != delivery_mode:
            gate_notes.append({"candidate_id": None, "kind": "delivery_mode_unknown",
                               "detail": delivery_raw[:20]})
        requested_beat_id = item.get("beat_id")
        requested_beat_id = requested_beat_id.strip() if isinstance(requested_beat_id, str) else None
        candidates.append({
            "candidate_id": f"b{seq:03d}",
            "text": text,
            "fact_ids": fact_ids,
            "requires_candidate_ids": [],
            "expression": expression,
            "delivery_mode": delivery_mode,
            "requested_beat_id": requested_beat_id or None,
            # 只保留显式合法资格；缺失/非法不补 normal，密度预判按 1.0x 兜底。
            **({"speed_eligibility": str(item["speed_eligibility"])}
               if item.get("speed_eligibility") in ("normal", "short_reaction") else {}),
        })
    if not candidates:
        return [], [], "unparseable", gate_notes
    # 覆盖程序算：未覆盖关键事件进遗漏账本（登记不打回——用户裁定）
    key_ids = {fid for fid, f in facts_by_id.items() if f.get("kind") in _DIRECT_KEY_KINDS}
    for fid in sorted(key_ids - covered):
        omitted.append({"fact_id": fid, "reason": "gate_uncovered_fact"})
        gate_notes.append({"candidate_id": None, "kind": "gate_uncovered_fact", "detail": fid})
    return candidates, omitted, None, gate_notes


def retry_feedback(reason: str, facts_by_id: dict[str, dict], candidates: list[dict],
                   style_flavor: str = "standard") -> str:
    """结构化重试指令：告诉 B 具体缺哪些过程与篇幅目标。

    格式教学按 flavor 分发，保留 expression；speed_eligibility 为必填资格声明，
    delivery_mode/beat_id 为可选作者意图，不能取代程序计算的实际 beat 归属和开口约束。
    """
    if reason.startswith("missing_coverage:"):
        missing = reason.split(":", 1)[1].split(",")
        parts = []
        for fid in missing:
            fact = facts_by_id.get(fid) or {}
            payload = fact.get("payload") or {}
            if fact.get("kind") == "kill":
                parts.append(f"{payload.get('attacker')}击杀{payload.get('victim')}@{fact.get('established_at_sec')}s")
            else:
                parts.append(f"{fact.get('kind')}@{fact.get('established_at_sec')}s")
        return "你遗漏了以下关键事件，必须为每个事件补充一条台词：" + "；".join(parts) + "。"
    if reason == "empty_with_key_facts":
        return "本回合存在关键事件，不允许空输出。按过程展开多条候选台词。"
    if reason.startswith("requires_candidate_unknown_or_forward"):
        rid = reason.split(":", 1)[1]
        return f"requires_candidate_ids 中的 {rid} 不是本回合候选列表中本句之前已出现的候选 ID。只引用前面的候选，未知、自引用、向后引用都不允许。"
    if reason == "requires_candidate_self":
        return "requires_candidate_ids 不能引用候选自身。"
    if reason == "response_fields" or reason == "unparseable":
        # v13 裸台词合同（与提示同口径——2026-09-14 修正：此处曾教旧对象合同，
        # 与提示的裸数组要求矛盾，重试时把模型往错误格式拉）。
        if style_flavor == "entertainment":
            return ('输出格式不对。只输出一个 JSON 数组，每个元素含 text、refs、expression、speed_eligibility：'
                    '[{"text":"台词","refs":[12],"expression":"克制调侃","speed_eligibility":"normal"}, '
                    '{"text":"台词","refs":[13,14],"expression":"爆发赞叹","speed_eligibility":"normal"}]。'
                    'refs 是台词依据的事实序号（事实流里的 n），整活句也贴它依据的事实；'
                    'expression 四选一（从容叙述/克制调侃/紧张推进/爆发赞叹）。'
                    'speed_eligibility 只能是 normal 或 short_reaction；short_reaction 只用于本句自身就是短促、即时的事件反应，普通叙述、铺垫、分析、长复句、回望总结用 normal。'
                    '可选 delivery_mode（live/lookback）和 beat_id（timeline 中的 beat_id）；'
                    '回望采用过去时，安排在同一拍末次到达之后。'
                    '不要输出其他字段、解释或 Markdown。')
        return ('输出格式不对。只输出一个 JSON 数组，每个元素含 text、refs、speed_eligibility：'
                '[{"text":"台词","refs":[12],"speed_eligibility":"normal"}, '
                '{"text":"台词","refs":[13,14],"speed_eligibility":"normal"}]。'
                'refs 是台词依据的事实序号（事实流里的 n），纯气氛句给空数组。'
                '可选 expression（从容叙述/克制调侃/紧张推进/爆发赞叹）、'
                'delivery_mode（live/lookback）和 beat_id（timeline 中的 beat_id）。'
                'speed_eligibility 只能是 normal 或 short_reaction；short_reaction 只用于本句自身就是短促、即时的事件反应，普通叙述、铺垫、分析、长复句、回望总结用 normal。'
                '回望采用过去时，安排在同一拍末次到达之后。'
                '不要输出其他字段、解释或 Markdown。')
    return "修正上一次输出的问题后重新给出完整候选列表。"


def fact_hard_intensity(facts_by_id: dict[str, dict], fact_ids: list[str]) -> float:
    """候选的硬事实强度：按引用事件种类与数量聚合（用于 EmotionPolicy 融合）。"""
    kills = sum(1 for fid in fact_ids if (facts_by_id.get(fid) or {}).get("kind") == "kill")
    kinds = {(facts_by_id.get(fid) or {}).get("kind") for fid in fact_ids}
    intensity = 0.3
    if kills >= 3:
        intensity = 0.72
    elif kills == 2:
        intensity = 0.62
    elif kills == 1:
        intensity = 0.5
    if "round_result" in kinds:
        intensity = max(intensity, 0.75)
    if "bomb_exploded" in kinds:
        intensity = max(intensity, 0.8)
    if {"bomb_plant", "bomb_defused"} & kinds:
        intensity = max(intensity, 0.55)
    return min(1.0, intensity)


def scream_eligible(facts_by_id: dict[str, dict], fact_ids: list[str]) -> bool:
    kills = sum(1 for fid in fact_ids if (facts_by_id.get(fid) or {}).get("kind") == "kill")
    kinds = {(facts_by_id.get(fid) or {}).get("kind") for fid in fact_ids}
    if kills >= 3 or "round_result" in kinds or "bomb_exploded" in kinds:
        return True
    # R4（2026-09-14 首跑复盘）：残局信号——引用了"某方仅剩 1 人"的存活状态，
    # prompt 承诺的"残局进惊叹档"由程序兑现（此前 1vN 残局封顶激动档）。
    for fid in fact_ids:
        fact = facts_by_id.get(fid) or {}
        if fact.get("kind") != "state":
            continue
        payload = fact.get("payload") or {}
        try:
            ct_alive = int(payload.get("ct_alive"))
            t_alive = int(payload.get("t_alive"))
        except (TypeError, ValueError):
            continue
        if min(ct_alive, t_alive) == 1 and max(ct_alive, t_alive) >= 2:
            return True
    return False


def strip_control_tags(text: str) -> tuple[str, list[str]]:
    """密度修缮 R0：剥离正文全部情绪控制标签，返回 (无标签正文, 按出现顺序的标签列表)。

    normalize_commentary_emotion 的设计输出保证以 `[标签]` 开头；该标签若留在
    候选正文里，会被 C 原样带进 final_text，而 TTS 拼装还会按 emotion 字段再加
    一遍前缀（双前缀），句中标签也会把一句话切成多段语音。结构化 emotion/
    emotion_score 字段保留，正文一律不带标签。
    """
    from sbmachine.commentary.style.emotion_policy import _ALL_EMOTION_TAGS

    removed = _ALL_EMOTION_TAGS.findall(str(text or ""))
    cleaned = _ALL_EMOTION_TAGS.sub("", str(text or "")).strip()
    return cleaned, removed


def assign_emotions(candidates: list[dict], facts_by_id: dict[str, dict], policy) -> tuple[list[dict], list[dict]]:
    """EmotionPolicy 融合：硬事实 0.7 + B felt 0.3；返回 (带 emotion/score 的候选, gate_notes)。

    密度修缮 R0：融合归一后剥离正文全部控制标签再进候选；被剥标签写
    gate_notes（kind=control_tag_stripped）留痕。整句只剩标签的候选（剥离后为空）
    直接丢弃，不发布空正文。
    """
    from sbmachine.commentary.style.emotion_policy import normalize_commentary_emotion

    out: list[dict] = []
    gate_notes: list[dict] = []
    for candidate in candidates:
        # 2026-09-14 铁律清理：felt 占位删除——llmb 权重归零，情绪只由硬事实决定
        decision = policy.decide(
            hard_intensity=fact_hard_intensity(facts_by_id, candidate["fact_ids"]),
            llmb_intensity=0.0,
            scream_eligible=scream_eligible(facts_by_id, candidate["fact_ids"]),
        )
        text = normalize_commentary_emotion(candidate["text"], decision.label)
        stripped, removed = strip_control_tags(text)
        if removed:
            gate_notes.append({
                "candidate_id": candidate.get("candidate_id"),
                "kind": "control_tag_stripped",
                "detail": ",".join(removed) if stripped else "empty_after_strip:" + ",".join(removed),
            })
        if not stripped:
            continue
        out.append({**candidate, "text": stripped, "emotion": decision.label, "emotion_score": round(float(decision.score), 3)})
    return out, gate_notes


def build_draft_package_v5(
    *,
    rounds: list[dict],
    fact_contract: str = FACT_CONTRACT,
    rule_basis: dict | None = None,
    round_rule_bases: list[dict] | None = None,
    style_flavor: str = "standard",
) -> dict:
    """llmb_draft_package_v5：事实快照 + 加工候选 + 遗漏账本；无执行槽位。

    候选携带程序计算的最早/最晚开口约束。

    M3 起封存包必须带 fact_contract=p2_round_facts_v2 与 rule_basis（计划 §3.4），
    C 入口据此识别单一新语义，不能对缺失字段补默认值。
    候选保留 requires_candidate_ids（表达承接声明，计划 §6.1）；v5 是当前
    direct 合同，另承载 density beat 归属及开口约束。

    source.rule_basis 声明共享规则基线；source.round_rule_bases 逐局登记实际规则来源段，
    两者都不作为跨阶段身份凭证。
    """
    if not fact_contract:
        raise ValueError("draft package requires fact_contract (p2_round_facts_v2)")
    if not isinstance(rule_basis, dict) or not rule_basis:
        raise ValueError("draft package requires rule_basis from the p2 fact stream source")
    shared_basis = shared_rule_basis(rule_basis)
    source: dict = {
        "fact_contract": fact_contract,
        # 共享基线：全场一致的账本身份与共享规则定义。
        "rule_basis": shared_basis,
        # 逐局登记：round_id → 本局完整规则参数指纹与实际写出的逐局规则段。
        "round_rule_bases": [dict(item) for item in (round_rule_bases or [])],
    }
    return {
        "contract": DRAFT_CONTRACT,
        "pipeline_mode": PIPELINE_MODE,
        "source": source,
        "rounds": rounds,
    }
