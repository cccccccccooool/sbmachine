"""云端特化 prompt 拼装（仅 backend == "api" 路径使用）。

direct_round_v1 链：只保留 run_phase3b_direct 与 draft_revision 复用的 system/user
拼装函数；出网序列化前通过 compact_request_for_llm 拆信封瘦身。
"""
from __future__ import annotations

import json

from core.prompt_loader import load_prompt
from sbmachine.commentary.style.round_facts import (
    _ENGAGEMENT_DELTA_COVERAGE_HINT,
    compact_request_for_llm,
)
from sbmachine.commentary.style.prompt import (
    VISUAL_DESC_GUIDANCE,
    _load_persona,
    render_facts_for_prompt,
    visible_visual_context,
)

_match_meme_profile = ""

# 公共约束仅在本次请求实际含有任一增强事实时装配一次。
_COMMON_VISIBLE_FACT_GUIDANCE = (
    "\n\n【共用口径】DEM 事实流定解说骨架（身份、时间、点位、结果以 DEM 为准）；"
    "engagement 与 visual_desc 用于补充过程/画面细节，不改写骨架。"
    "所有引用各按自身时刻 t 成立：晚到的辅助材料不拖延早到的击杀/下包，也不删必要 refs 骗早播；同一事件只说一次，共享本拍 cap_sec。"
)
_COMMON_REVISION_FACT_GUIDANCE = (
    "\n\n【修订增强口径】补写仍以 DEM 为骨架、遵守各自时刻 t 与窗口可用秒数；"
    "同一事件不换句话重复写，优先补未覆盖的新过程/画面细节，不误删原稿有效句。"
)
_ENGAGEMENT_DELTA_SYSTEM_ADDENDUM = (
    "\n\n【交火差量】type=\"engagement\" 与击杀/道具共用编号 n，补充一波交火中的开端(opening)、实测换血(hits)、粗方向(dirs)、退留/换位/包变化(changes)与打法线索(tactics)。"
    "不要把 hits 念成伤害流水账，应转成对枪压力和局势后果（谁被打残、被迫退位、队友补入夹击）；"
    "dirs 是粗方向（不是命中），changes 只说已观测端点与后果；晚于 kill 的 engagement 不要拖迟 kill，可后置补写后果或省略。"
)
_ENGAGEMENT_REVISION_GUIDANCE = (
    "\n【交火差量修订】可用未引用的 engagement 补写残血压力、退留换位或包变化等新增过程；"
    "不把粗方向当命中，不复读原稿已说过的击杀伤害。"
)
_VISUAL_DESC_ATTACHMENT = (
    VISUAL_DESC_GUIDANCE
    + "只在所属拍近时窗口内使用一次，不跨拍复用。"
)
_VISUAL_DESC_REVISION_GUIDANCE = (
    "\n【画面修订】type=\"visual_desc\" 只在本拍近时窗口内使用一次，且整句必须在 tight_ref_max_sec 上限秒数内讲完；"
    "只采实局动作/架点/视野细节，严禁念出 X 光轮廓/HUD 词，已用画面不可跨窗口复用。"
)


def has_visible_engagement_delta(request: dict) -> bool:
    """只认请求 facts 中可见、非空的独立 engagement 事实（兼容原始与压缩态）。"""
    if not isinstance(request, dict):
        return False
    for fact in request.get("facts") or ():
        if not isinstance(fact, dict):
            continue
        if str(fact.get("type") or "") == "engagement":
            if any(fact.get(key) for key in ("opening", "dirs", "hits", "changes", "tactics")):
                return True
            continue
        if str(fact.get("kind") or "") != "engagement":
            continue
        payload = fact.get("payload")
        if isinstance(payload, dict) and any(
            payload.get(key) for key in ("opening", "directions", "hits", "changes", "tactics")
        ):
            return True
    return False


def apply_visible_fact_guidance(base_system: str, rendered_request: dict, *, revision: bool = False) -> str:
    """按最终可见事实装配公共、交火和视觉指导；初稿/追问/修订共用一个入口。"""
    if not isinstance(base_system, str):
        return base_system
    has_engagement = has_visible_engagement_delta(rendered_request)
    has_visual = bool(
        visible_visual_context(rendered_request).get("identities")
        if isinstance(rendered_request, dict) else False
    )
    if not has_engagement and not has_visual:
        return base_system
    system = base_system
    if revision:
        blocks = (
            (_COMMON_REVISION_FACT_GUIDANCE, True),
            (_ENGAGEMENT_REVISION_GUIDANCE, has_engagement),
            (_VISUAL_DESC_REVISION_GUIDANCE, has_visual),
        )
    else:
        blocks = (
            (_COMMON_VISIBLE_FACT_GUIDANCE, True),
            (_ENGAGEMENT_DELTA_SYSTEM_ADDENDUM, has_engagement),
            (_VISUAL_DESC_ATTACHMENT, has_visual),
        )
    for guidance, enabled in blocks:
        if enabled and guidance not in system:
            system += guidance
    return system


def strip_engagement_delta_legend(hints):
    """按原图例精确剔除一条；没有该图例时原样返回，不复制或重排其它线索。"""
    if not isinstance(hints, list):
        return hints
    cleaned = [hint for hint in hints if hint != _ENGAGEMENT_DELTA_COVERAGE_HINT]
    return cleaned if len(cleaned) != len(hints) else hints


def _fill_style_base(template: str, meme_profile: str) -> str:
    """风格 system 底座共用填充：persona 注入 + meme 基调行（standard/entertainment 同机制）。"""
    system = template.replace("{persona_hint}", _load_persona())
    if meme_profile:
        meme_line = f"本场基调：{meme_profile}（死亡窗口允许玩「研发/坐牢」向梗，事实不变）"
    else:
        meme_line = ""
    return system.replace("{meme_profile_line}", meme_line)


def build_cloud_style_system(config: dict, meme_profile: str = "") -> str:
    """云端 Phase3b system（standard）：persona 仅作表达态度参考；meme 基调注入分档段。"""
    return _fill_style_base(load_prompt("style_system_cloud"), meme_profile)


def build_entertainment_style_system(config: dict, meme_profile: str = "") -> str:
    """云端 Phase3b system（entertainment）：整活人格 + 事实素材化边界。

    与 standard 同机制注入 persona/meme；差异只在模板本体
    （style_system_entertainment.txt：事实降级为素材，幽默授权放开，保留
    「不与事实矛盾 / 人名数字以事实流为准 / 不人身攻击」三条底线）。
    """
    return _fill_style_base(load_prompt("style_system_entertainment"), meme_profile)


_VIEW_SELECTION_GUIDANCE = (
    "\n【视角与事实结构】pov 为 [[起秒,止秒,选手],...] 观战视角摘要（不进 refs；末项带 \"focus\" 仅为规则关注对象而非实测镜头），优先串起 POV 相关过程，场外关键局势照常交代。"
    "facts（核心事件）与 background_state（阵型/经济/比分/存活背景）共用唯一编号 n，t 为最早可说原片秒，until 为持续状态截止秒，deps 为前置依据编号；"
    "kill 已内联存活人数 alive 及距离/高低差/反打血伤；snapshot 给出各队存活点位、残血与道具分项（util_partial=true 时道具统计不完整，勿断言无道具）；"
    "util_result 中 blinded/team_blinded 分别记录敌方受闪与误闪队友；tactic 的 condition/priority/hint/actor/players 仅为条件成立线索（不等于已证实完整战术意图）；"
    "proc_* 中 start 为动作起点、lead 为分析线索（不当既成事实复述），无新变化不反复播报，不把观战视角当选手知情。"
    "refs 只标真正依赖的 n，能早说的动作不塞晚结果，真依赖晚结果时须保留必要 refs。"
)

_TIMELINE_GUIDANCE = (
    "\n【节拍与容量】timeline 每拍给 beat_id、span=[起,止]、cap_sec（可用口播秒）、arrivals=[[时刻,[refs]],...]、bg_refs。"
    "拥挤拍(crowded=true)先抓核心事件写短句；同拍开口句子共享 cap_sec，speech_hint 给整局参考秒与字/词/数字/停顿秒成本，无材料可留白。"
    "直播句开口不早于所引最晚 t；来不及直播的可在本拍末次到达后用 delivery_mode=lookback 回望一次（延迟不超 density.lookback_delay，不越拍尾）；"
    "每条事件事实至多直播+回望各一次，整局背景最多引用一次。"
)

_FOLLOWUP_GUIDANCE = (
    "\n【同局定向追问】若用户消息点名 beats，只为被点名 beats 输出完整替换句（带 beat_id 和 speed_eligibility）；"
    "无值得说的内容就不为该 beat 输出，未点名 beats 由程序保留。"
)

_OUTPUT_FIELDS_TAIL = (
    "每句必填 speed_eligibility（normal 或 short_reaction）；"
    "还可带 delivery_mode（live 或 lookback）和 beat_id（timeline 中的节拍编号）。"
)
_SPEED_ELIGIBILITY_GUIDANCE = (
    "\n【语速资格】speed_eligibility 必填 normal 或 short_reaction："
    "仅本句自身为短促即时的事件反应才标 short_reaction，普通叙述/铺垫/分析/长句/回望一律 normal；B 只声明资格不决定语速。"
)


def build_cloud_round_script_system(config: dict, meme_profile: str = "") -> str:
    """direct_round_v1：整回合事实直达 B 的 system（standard）。"""
    base = build_cloud_style_system(config, meme_profile)
    system = base + (
        "\n\n只写简体中文口播稿；选手名按事实流原样保留，点位用中文名或分区，不自行翻译英文 callout。"
        "\n【回合解说】铺垫段讲道具/站位/阵型，没得讲就短；交火段先报人名动作，连杀出气势；残局给足情绪，交代转折与结果。"
        "按重点取舍不必全覆，refs 标依据编号 n，纯气氛句留空数组。"
        "\n【输出】只输出一个 JSON 数组，每句必填 text、refs。"
        + _OUTPUT_FIELDS_TAIL
        + "不要输出合同之外的字段、解释或 Markdown。"
    ) + _VIEW_SELECTION_GUIDANCE + _TIMELINE_GUIDANCE + _SPEED_ELIGIBILITY_GUIDANCE + _FOLLOWUP_GUIDANCE
    return system


_SELECTED_MATERIAL_GUIDANCE = (
    "\n【素材边界】facts 与 background_state 共用编号 n，refs 可引任一表；上游可能已筛选，不数目录条数推断战绩。"
    "先讲关键动作，不固定用 5v5 开场；道具投出时就说不必重复报生效，可结合 CS 常识解释意图但不虚构伤害/击杀。"
    "下包缺执行者可说 T 下包，拆包开始不等于成功；胜负只按 round_result，缺结果保留悬念。"
)


def build_cloud_round_script_system_entertainment(config: dict, meme_profile: str = "") -> str:
    """娱乐B保留表达自由，事件选材与状态背景分开呈现。"""
    return (
        build_entertainment_style_system(config, meme_profile)
        + _VIEW_SELECTION_GUIDANCE
        + _SELECTED_MATERIAL_GUIDANCE
        + _TIMELINE_GUIDANCE
        + _SPEED_ELIGIBILITY_GUIDANCE
        + _FOLLOWUP_GUIDANCE
    )


def build_cloud_round_script_user(
    request: dict,
    recent_style_phrases: list[str],
    retry_feedback: str | None = None,
    style_flavor: str = "standard",
    *,
    already_rendered: bool = False,
) -> str:
    rendered_request = request if already_rendered else render_facts_for_prompt(request)[0]
    payload = dict(rendered_request)
    if recent_style_phrases:
        payload["recent_style_phrases"] = list(recent_style_phrases)
    if retry_feedback:
        payload["retry_feedback"] = retry_feedback
    compact = compact_request_for_llm(payload)
    body = json.dumps(compact, ensure_ascii=False, separators=(",", ":"))
    tail = (
        '\n请只输出 JSON 数组，例如 [{"text":"台词","refs":[12],"expression":"克制调侃","speed_eligibility":"normal"}]。'
        "refs 标依据的事实编号 n；expression 四选一（从容叙述/克制调侃/紧张推进/爆发赞叹）；"
        "speed_eligibility 只能是 normal 或 short_reaction。"
    ) if style_flavor == "entertainment" else (
        '\n请只输出 JSON 数组，例如 [{"text":"台词","refs":[12],"speed_eligibility":"normal"}]。'
        "refs 留空数组表示纯气氛句；speed_eligibility 只能是 normal 或 short_reaction。"
    )
    return body + tail + _OUTPUT_FIELDS_TAIL + "不要输出合同之外的字段、解释或 Markdown。"
