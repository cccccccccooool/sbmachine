"""退役 round 编辑器：回合级 LLM 请求、解析、结构校验与截断抢救。"""
from __future__ import annotations

import json
import math
import re
from typing import Callable

from sbmachine.commentary.editing.local_rearrange import LOCAL_R_PROMPT
from sbmachine.commentary.editing.local_time_budget import (
    LOCAL_TIME_BUDGET_PROMPT,
    build_candidate_fact_timing,
)
from sbmachine.commentary.editing.passthrough import _degraded_b_options
from sbmachine.commentary.style.prompt import _extract_json_obj

_OPTIONS_REQUEST_CONTRACT = "llmc_round_options_request_v3"
_OPTIONS_RESPONSE_CONTRACT = "llmc_round_options_response_v3"
_OPTIONS_PROMPT_VERSION = "llmc_options_v6_object_shapes"
_CONTENT_RESPONSE_FIELDS = {"contract", "round_id", "groups", "variants"}

_OPTIONS_OUTPUT_CONTRACT = (
    "\n【输出合同】只输出一个 JSON 对象，四个顶层键必须齐备，值为："
    "contract 固定为 " + _OPTIONS_RESPONSE_CONTRACT + "，round_id 为本回合 id，"
    "groups 是数组，variants 是数组。最小合法形状（照这个写，只是把内容换成你的）："
    '{"contract":"' + _OPTIONS_RESPONSE_CONTRACT + '","round_id":"r001",'
    '"groups":[{"group_id":"g1","variant_ids":["v1"],"selection_mode":"at_most_one","drop_authorized":false}],'
    '"variants":[{"variant_id":"v1","group_id":"g1","text":"这一句的最终正文"}]}。'
    "逐项要求："
    "（1）groups 的每个元素只能有 group_id（字符串）、variant_ids（字符串数组）、"
    "selection_mode（固定 at_most_one）、drop_authorized（布尔，必填）；"
    "（2）variants 的每个元素只能有 variant_id（字符串）、group_id（必须是 groups 里已出现的 group_id）、"
    "text（最终正文，必填非空字符串），可另带 source_candidate_ids、support_fact_ids、"
    "expression、not_before_sec、requires；"
    "（3）groups 里不许出现 beat_id、beat_ids、candidate_ids、candidate_id、fact_ids、text；"
    "（4）variants 里不许出现 lines、line、groups、group_ids、candidate_ids；"
    "（5）不要输出 selected_candidate_ids、candidate_notes、verdict、options、candidates 这类清单字段，"
    "也不要用 Markdown 代码围栏或对象之外的任何文字；"
    "（6）按拍分组不是合同形状：不要拿 beat_id 当 group_id。每个 B 候选通常自成一组，"
    "组内放该候选的一版（或同组互斥的多版）改写，一句话也要写成 groups 一条 + variants 一条、成对出现；"
    "需要标注这句什么时候能开口时，用 support_fact_ids 引用事实、用 not_before_sec 声明下界。"
)
_LLMC_OPTIONS_TIME_GUIDANCE = (
    "你不是B原稿的格式转换器。按timing_guidance理解每段的开口机会和共享尾部空间。"
    "保留关键动作、战术理解和娱乐口吻；信息密集时由你取舍，人数只是背景，不固定报数。"
    "不要把相隔很远的素材串成长句，造成前面空着、后面一起等。按新正文同步拆分时间引用。"
    "drop_authorized=false表示该组必须实际播出，不是重要程度评分；次要细节可授权P4按实测舍弃。"
    "单版本合法，不要求每句双稿。预计用时只是参考，给尾部真实TTS波动留余量。"
    "空间紧时可以拆分、前移铺垫或预判、缩短、舍弃部分，不只给长句换组名。"
    "不要只删晚引用而保持原结论；若前移为预判，把表达一并改好。不要用整局空稿逃避编排。"
)


_LLMC_OPTIONS_SYSTEM = (
    "你是一个完整CS回合的解说总编辑，负责正文、选材、顺序和舍弃权限。"
    "正文使用简体中文，保持原稿解说语气；选手ID和必要游戏术语可保留原文。"
    "输入是B原稿与带时间的事实目录。按叙事顺序输出variants，不必沿用B顺序；同组只选一版。"
    "候选fact_timing.release_sec是原话全部引用的真实开口下界；support_groups只按成立时刻列引用，"
    "不证明原话哪一截对应哪组，也不是强制分句。早动作若可独立重写，先写人名和眼前动作，"
    "再把晚动作另写为后续group；两句可同源于一个candidate，但各自绑定完整必要support_fact_ids。"
    "不要把先后两句放进同组当作二选一。无法安全独立表达时，保留原话完整引用及release，不按标点或引用顺序乱拆。"
    "密集动作抓主线、缩句，次要或过期补报可放弃或给drop_authorized；人数配枪只解释动作，不填空。"
    "不为等结局而压住已成立的开火，也不提前宣布结果；目标未确定不等于行动选手未知，"
    "hold不等于全队等待，return不等于已证快速peek，观战X光不等于选手看见。时间只用事实原片秒，不用视觉稿时码。"
    "一段只有一个版本完全合法，不必强行生成长短版，也不必逐条证明内容质量。"
    "CS常识、战术解读、道具作用推断、走位理解与娱乐发挥由你创作，不设缺证据禁说规则。"
    "facts用于定位实际事件时间，不是限制发挥的白名单。"
    "groups中drop_authorized=true才允许下游整段舍弃，否则该组必须保留一版。"
    "依赖其他台词才能听懂时，在requires.all_of填前提变体ID；替代前提放any_of列表。"
    "需要明确必播责任时可写coverage_obligations（mandatory=true）及variants.covers。"
    "expression可为从容叙述、克制调侃、紧张推进、爆发赞叹。"
    "source_candidate_ids记录编辑来源；改写后可重新声明事实依赖，但涉及lookback来源时仍保留B的最早和最晚开口窗口。"
    "timeline是B同一组到达聚簇节拍（不分忙静），每拍有capacity_sec秒容量、arrivals与room_after_last_arrival_sec；"
    "local_time_budget.b_beat_load给出B逐拍播报秒数与负载比，speech_cost给出每个汉字、名字与停顿的秒成本；"
    "开口归同一拍的各组共享该拍容量，目标是主版本逐拍负载至多1倍；不以超载拒绝整局。"
    "support_fact_ids只列该句开口需要等到的事件；拆分或改写后按新表达填写，独立铺垫/判断可显式填[]。"
    "正文仍是原话时，不得只删引用骗早播；改变事实依赖必须同步改写正文，事实结果仍须等其成立。"
    "省略support_fact_ids才沿用来源候选时间锚。可用not_before_sec声明开口下界，单位是原片绝对秒。"
    "结论、复盘、预测的口吻与时间定位由你同时编排，别让晚事件拖住本来可先说的内容。"
    "不用输出时长或最终槽位。P4只执行封存后的授权，不改写正文。只输出JSON："
    '{"contract":"llmc_round_options_response_v3","round_id":"...",'
    '"groups":[{"group_id":"g1","variant_ids":["v1"],"selection_mode":"at_most_one",'
    '"drop_authorized":false}],"variants":[{"variant_id":"v1","group_id":"g1",'
    '"text":"正文","source_candidate_ids":["b001"],"support_fact_ids":[],"expression":"紧张推进"}]}。'
)

def build_round_arrange_request(
    round_data: dict, facts_by_id: dict, capacity: dict | None, issues: list,
    *, timing_guidance: dict | None = None,
) -> dict:
    """组装 llmc_round_final_request_v1（最终稿编辑语义）。

    默认透传事实目录（六字段白名单含 depends_on）、视频区间、B 候选
    （含表达意图、承接声明与跨时引用分组）及回合长度；试验开启时附加局部估时提示。
    提示只辅助编辑，不是可播性裁决，也不要求模型输出时间字段或自证；
    最终排程仍归 P4A。
    """
    facts_view = [
        {
            "fact_id": f["fact_id"],
            "kind": f["kind"],
            "established_at_sec": f["established_at_sec"],
            "valid_until_sec": f.get("valid_until_sec"),
            "payload": f.get("payload") or {},
            "depends_on": list(f.get("depends_on") or []),
        }
        for f in round_data.get("facts", [])
    ]
    candidates_view = []
    for candidate in round_data.get("candidates", []):
        candidates_view.append({
            "candidate_id": candidate["candidate_id"],
            "text": candidate["text"],
            "fact_ids": list(candidate["fact_ids"]),
            "fact_timing": build_candidate_fact_timing(
                candidate, facts_by_id, float(round_data["video_range"]["start_sec"]),
            ),
            "emotion": candidate.get("emotion"),
            # B 声明的表达意图透传（原值或 None）——"从容叙述/克制调侃"
            # 均映射"平述"，仅 emotion 无法恢复原意，必须带原词。
            "expression": candidate.get("expression"),
            "requires_candidate_ids": list(candidate.get("requires_candidate_ids") or []),
            **{key: candidate.get(key) for key in (
                "delivery_mode", "beat_id", "opening_sec", "release_sec",
                "latest_start_sec", "opening_window_end_sec", "source_beat_id",
            )},
        })
    request = {
        "contract": _OPTIONS_REQUEST_CONTRACT,
        "prompt_version": _OPTIONS_PROMPT_VERSION,
        "round_id": round_data["round_id"],
        "video_range": dict(round_data["video_range"]),
        "round_duration_sec": round(
            float(round_data["video_range"]["end_sec"]) - float(round_data["video_range"]["start_sec"]), 3),
        "candidates": candidates_view,
        "facts": facts_view,
    }
    if round_data.get("playback_range"):
        request["playback_range"] = dict(round_data["playback_range"])
        request["playback_basis"] = round_data.get("playback_basis", {})
    if timing_guidance is not None:
        # 时间与正文放在一起，避免模型跨表联结后再换算时间坐标。
        timing_by_candidate = {
            item["candidate_id"]: item for item in timing_guidance["candidates"]
        }
        for candidate in candidates_view:
            candidate["timing_guidance"] = {
                key: value
                for key, value in timing_by_candidate[candidate["candidate_id"]].items()
                if key != "candidate_id"
            }
        request["local_time_budget"] = {
            key: value for key, value in timing_guidance.items() if key != "candidates"
        }
        for key in ("timeline", "density_config", "speech_cost", "b_beat_load"):
            request[key] = timing_guidance[key]
    return request


def _structural_feedback(reason: str) -> dict:
    """把结构错误码翻成模型能照着改的字段清单（返修二）。

    只给错误码时，模型会继续按自己的形状补内容（返修一实测：它反问字段名，
    或把 groups 写成按拍分组的 candidate_ids 清单）。这里按错误码点名缺失
    字段与禁止形状，让重试有可执行目标——不做形状映射容忍，形状不对就要求
    按合同重写。
    """
    if reason in {"group_fields", "group_identity", "group_selection_mode"}:
        return {
            "fix": "groups 数组的每个元素缺失或写错下列字段时按下述补齐",
            "required_group_fields": {
                "group_id": "字符串，组内唯一",
                "variant_ids": "字符串数组，列出本组候选版本的 variant_id",
                "selection_mode": "固定字符串 at_most_one",
                "drop_authorized": "布尔值，必填",
            },
            "forbidden_in_groups": ["beat_id", "beat_ids", "candidate_ids",
                                    "candidate_id", "fact_ids", "text"],
        }
    if reason in {"variant_text", "variant_identity"}:
        return {
            "fix": "variants 数组的每个元素必须是带正文的候选版本",
            "required_variant_fields": {
                "variant_id": "字符串，组内唯一",
                "group_id": "必须是 groups 里已出现的 group_id",
                "text": "最终正文，必填非空字符串",
            },
            "forbidden_in_variants": ["lines", "line", "groups", "group_ids",
                                      "candidate_ids"],
        }
    if reason == "response_identity":
        return {"fix": "contract 必须等于 %s，round_id 必须等于本请求的 round_id"
                       % _OPTIONS_RESPONSE_CONTRACT}
    if reason == "response_fields":
        return {"fix": "顶层只放 contract/round_id/groups/variants 四个键，"
                       "不要放 selected_candidate_ids、candidate_notes、verdict、"
                       "options、candidates 等清单字段"}
    return {}

def _options_system_for_request(request: dict) -> str:
    # 输出合同贴脸复读：模型动笔前最后一眼是字段与外壳，密度说明放前面。
    # （2b 首跑 16 流全部死在 response_fields/unparseable：模型只给了选句
    #   结论，说明长提示里"怎么算密度"盖过了"必须回什么外壳"。）
    if "local_repair" in request:
        return LOCAL_TIME_BUDGET_PROMPT + _LLMC_OPTIONS_SYSTEM + LOCAL_R_PROMPT + _OPTIONS_OUTPUT_CONTRACT
    if "local_time_budget" in request:
        return _LLMC_OPTIONS_TIME_GUIDANCE + LOCAL_TIME_BUDGET_PROMPT + _LLMC_OPTIONS_SYSTEM + _OPTIONS_OUTPUT_CONTRACT
    return _LLMC_OPTIONS_SYSTEM + _OPTIONS_OUTPUT_CONTRACT


def _call_round_arranger(gen_fn: Callable, llm_cfg: dict, request: dict, round_id: str,
                          attempt: int = 0) -> tuple[dict | None, str | None, str | None]:
    """调用回合编辑并解析。返回 (parsed, 错误原因或 None, 实际收到的原串)——
    原串与解析结果分开返回（F2 封存用）；纯传输异常无返回时原串为 None。

    输出上限已撤除：请求不带 max_tokens，重试也不再按次追加预算。
    """
    payload = json.dumps(request, ensure_ascii=False, separators=(",", ":"))
    try:
        raw = gen_fn(
            payload, llm_cfg, _options_system_for_request(request),
            max_tokens=None,
            log_ctx={"round": round_id,
                     "scene": "llmc_local_r" if "local_repair" in request else "llmc_final"},
            response_format={"type": "json_object"},
        )
    except Exception as exc:  # 传输异常按本轮失败处理，走业务重试预算
        return None, f"transport_error:{type(exc).__name__}", None
    content = raw if isinstance(raw, str) else (getattr(raw, "content", "") or str(raw))
    data = _extract_json_obj(content)
    if data is not None and not _is_arrange_envelope(data):
        # 严格解析出的对象缺顶层键（模型换了形状）：交给容错扫描再确认一次，
        # 仍不是外壳就按形状错误处理，不拿内层对象冒充顶层。
        data = None
    if data is None:
        data = _extract_options_object(content)
    if data is None:
        return None, _arrange_failure_reason(content, getattr(raw, "finish_reason", None)), content
    for key in ("think", "reasoning", "reasoning_content"):
        data.pop(key, None)
    if not _CONTENT_RESPONSE_FIELDS <= set(data):
        return None, "response_fields", content
    if data["contract"] != _OPTIONS_RESPONSE_CONTRACT or data["round_id"] != round_id:
        return None, "response_identity", content
    return data, None, content

def _extract_options_object(content: str) -> dict | None:
    """从代码围栏或带散文的回复里取出唯一的**合同外壳** JSON 对象（C 侧解析容错）。

    2b 首跑有模型把合同对象包在 ```json 里、或在对象后面补一段说明；这类
    只是包装噪音，结构本身完整。只认能整体解析且带齐四个顶层键的片段，
    不拼不猜：截断原文里先配平的往往是某个 group/variant 内层对象，把它
    当成顶层返回会让截断态被误判成 response_fields（形状错误），而不是走
    截断抢救。真正的半截 JSON 仍走 truncated 路径。
    """
    text = str(content or "")
    for match in re.finditer(r"```(?:json)?\s*([\s\S]*?)```", text, re.IGNORECASE):
        try:
            value = json.loads(match.group(1).strip())
        except (json.JSONDecodeError, ValueError):
            continue
        if _is_arrange_envelope(value):
            return value
    decoder = json.JSONDecoder()
    for index, ch in enumerate(text):
        if ch != "{":
            continue
        try:
            value, _end = decoder.raw_decode(text[index:])
        except (json.JSONDecodeError, ValueError):
            continue
        if _is_arrange_envelope(value):
            return value
    return None


def _is_arrange_envelope(value: object) -> bool:
    """是否为 C 回合编辑的合同外壳（四个顶层键齐备的 JSON 对象）。

    解析容错只认外壳：截断响应里先出现的往往是某个 group 或 variant 的内层
    对象，把内层对象当成"模型返回的顶层"会把它误判成 response_fields（run-c
    5 例 response_fields 全是这么来的：正文被推理吃掉、JSON 在 variants 中途
    断掉，扫描器抓到第一个配平的内层对象就返回了）。
    """
    return isinstance(value, dict) and _CONTENT_RESPONSE_FIELDS <= set(value)

def _arrange_failure_reason(content: str, finish_reason: str | None) -> str:
    """区分"被截断"与"压根不是 JSON"：两者都拿不到外壳，但成因不同。

    只有"写到一半"才算截断（finish_reason=length，或原文里已出现合同外壳/
    主数组的开头）——这类走截断抢救与降级兜底。整段 JSON 能解析、只是顶层
    形状不是合同（run-c4 r001：模型回了 selected_candidate_ids + notes），
    以及完全没有 JSON 痕迹的散文，都属于形状/格式问题，记 unparseable_json
    走结构反馈重试，不能冒充截断（否则抢救器必然空手、还白烧一次机会）。

    不能只看 finish_reason：正文可能被上游按服务端默认上限切断，此时
    finish_reason 常是 stop。
    """
    text = str(content or "")
    if _extract_json_obj(text) is not None or _extract_options_object(text) is not None:
        # 能整段解析成对象：结构问题，不是截断。
        return "unparseable_json"
    if finish_reason == "length":
        return "truncated_response"
    if _OPTIONS_RESPONSE_CONTRACT in text:
        return "truncated_response"
    if '"groups"' in text or '"variants"' in text:
        return "truncated_response"
    return "unparseable_json"

def _scan_truncated_json_objects(text: str, key: str) -> tuple[list[dict], bool]:
    """在截断原文里剥出某个数组键下**完整**的 JSON 对象前缀。

    截断的坏尾丢弃不连坐（B 收卷同款哲学）：括号/引号配平的完整对象才收，
    半截对象直接放弃。返回 (完整对象列表, 数组是否已闭合)。
    """
    idx = text.find(f'"{key}"')
    if idx < 0:
        return [], False
    arr_start = text.find("[", idx)
    if arr_start < 0:
        return [], False
    items: list[dict] = []
    depth = 0
    in_str = False
    esc = False
    obj_start = -1
    closed = False
    for pos in range(arr_start, len(text)):
        ch = text[pos]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            if depth == 0:
                obj_start = pos
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0 and obj_start >= 0:
                try:
                    parsed = json.loads(text[obj_start:pos + 1])
                except json.JSONDecodeError:
                    parsed = None
                if isinstance(parsed, dict):
                    items.append(parsed)
                obj_start = -1
        elif ch == "]" and depth == 0:
            closed = True
            break
    return items, closed

def _salvage_truncated_arrange(
    content: str, *, round_id: str | None = None,
) -> tuple[dict | None, list[str]]:
    """截断响应抢救：JSON 写到一半的 variants/groups 数组剥出完整前缀条目。

    只认 llmc_round_options_response_v3 包壳。返回 (可校验候选, 保留范围说明)：
    - 剥出完整 variants 与 groups 时按同形返回，交给 validate_arrange_response
      走与正常响应同一条结构门禁（不另开验收口径）；
    - 组与变体的标识在剥离后统一走 _normalize_arrange_shape：模型常把
      group_id 只写在组里（variants 不带）、或把成员的 candidate_ids 写在组上，
      这些只是标识写法，不该让能救的正文作废；
    - 依赖闭合：只保留 requires.all_of / any_of 引用的变体都在保留集合内的
      条目（截断把前提丢在后面时，依赖它的句子一并放弃，不制造悬空引用）；
    - 剥不出任何完整条目、或回合身份不在截断头部时返回 (None, [])——调用方
      按既有 B 稿兜底处理。
    """
    text = str(content or "").strip()
    if _OPTIONS_RESPONSE_CONTRACT not in text:
        return None, []
    if '"variants"' not in text and '"groups"' not in text:
        # 两个主数组都还没写出来：没有可抢救的完整条目。
        return None, []
    variants, variants_closed = _scan_truncated_json_objects(text, "variants")
    groups, groups_closed = _scan_truncated_json_objects(text, "groups")
    if not variants or not groups:
        return None, []
    round_id_m = re.search(r'"round_id"\s*:\s*"([^"]+)"', text)
    if not round_id_m:
        return None, []
    salvaged_round = round_id_m.group(1)
    if round_id is not None and salvaged_round != round_id:
        return None, []

    # 标识写法先归一：截断响应里组常只列 variant_ids、变体不带 group_id，
    # 或组把成员写在 candidate_ids 上。这些是标识写法而非正文缺失，先归一再
    # 收敛，避免"能救的正文因为标识写法被整体放弃"。
    partial = {
        "contract": _OPTIONS_RESPONSE_CONTRACT,
        "round_id": salvaged_round,
        "groups": groups,
        "variants": variants,
    }
    partial, shape_notes = _normalize_arrange_shape(partial)
    groups, variants = partial["groups"], partial["variants"]

    # 组身份与成员先收敛：只认形状合法、组名唯一的组。
    group_ids: set[str] = set()
    kept_groups: list[dict] = []
    for group in groups:
        gid = group.get("group_id")
        members = group.get("variant_ids")
        if not isinstance(gid, str) or not gid or gid in group_ids:
            continue
        if not isinstance(members, list) or any(not isinstance(v, str) for v in members):
            continue
        group_ids.add(gid)
        kept_groups.append(group)
    variant_by_id: dict[str, dict] = {}
    for variant in variants:
        vid = variant.get("variant_id")
        gid = variant.get("group_id")
        if not isinstance(vid, str) or not vid or vid in variant_by_id:
            continue
        if not isinstance(gid, str) or gid not in group_ids:
            continue
        if not isinstance(variant.get("text"), str) or not variant["text"].strip():
            continue
        variant_by_id[vid] = variant

    # 依赖闭合：requires 引用必须落在保留集合内（all_of 直接依赖、any_of 成员）。
    dropped_dependencies: list[str] = []
    changed = True
    while changed:
        changed = False
        for vid in list(variant_by_id):
            requires = variant_by_id[vid].get("requires")
            if requires is None:
                continue
            if not isinstance(requires, dict):
                variant_by_id.pop(vid)
                dropped_dependencies.append(vid)
                changed = True
                continue
            all_of = requires.get("all_of", [])
            any_of = requires.get("any_of", [])
            if not isinstance(all_of, list) or not isinstance(any_of, list) or any(
                not isinstance(group, list) or not group for group in any_of
            ):
                variant_by_id.pop(vid)
                dropped_dependencies.append(vid)
                changed = True
                continue
            refs = [*all_of, *(m for group in any_of for m in group)]
            if any(not isinstance(ref, str) or ref not in variant_by_id for ref in refs):
                variant_by_id.pop(vid)
                dropped_dependencies.append(vid)
                changed = True
    if not variant_by_id:
        return None, []

    # 组-变体一致性：组清单按存活变体收敛，空组一并放弃。
    final_groups: list[dict] = []
    for group in kept_groups:
        gid = str(group["group_id"])
        alive = [vid for vid, v in variant_by_id.items() if str(v["group_id"]) == gid]
        if not alive:
            continue
        final_groups.append({**group, "variant_ids": alive})
    final_group_ids = {str(g["group_id"]) for g in final_groups}
    kept_variants = [v for v in variant_by_id.values()
                     if str(v["group_id"]) in final_group_ids]

    if not kept_variants or not final_groups:
        return None, []

    dropped_variants = len(variants) - len(kept_variants)
    notes: list[str] = [
        f"variants_kept:{len(kept_variants)}/{len(variants)}",
        f"groups_kept:{len(final_groups)}/{len(groups)}",
        f"variants_array_closed:{str(variants_closed).lower()}",
        f"groups_array_closed:{str(groups_closed).lower()}",
    ]
    if shape_notes:
        notes.append("shape_normalized:" + ",".join(
            sorted({str(note.get("kind")) for note in shape_notes})))
    if dropped_variants:
        notes.append(f"variants_dropped:{dropped_variants}")
    if dropped_dependencies:
        notes.append(f"dependency_dropped:{','.join(sorted(set(dropped_dependencies))[:8])}")
    return {
        "contract": _OPTIONS_RESPONSE_CONTRACT,
        "round_id": salvaged_round,
        "groups": final_groups,
        "variants": kept_variants,
        "coverage_obligations": [],
        "conflict_sets": [],
        "uncovered_ledger": [],
    }, notes

def _normalize_arrange_shape(data: dict) -> tuple[dict, list[dict]]:
    """把模型给的**同一份正文**归一到合同形状（只动标识与壳，不动正文）。

    P3 阶段 LLM 享有最高创作权，程序只管格式与管线（用户 13:16 亲裁）：正文
    一个字都不改，只修结构标识与容器形状。run-c 13 条失败里 6 例 variant_identity
    / 1 例 group_identity 全是同源——正文齐全，只是标识写法与合同不同：

    - 组内联标识：variant 自带 group_id（或 group_ids 首项），组也用 variant_ids
      列出成员 → 直接沿用，不覆盖；
    - 组壳缺 variant_ids 但带 candidate_ids/beat_id(s)：按同名字段把组的成员
      改写成 variant_ids（组只装标识，不装正文）；
    - variant 缺 group_id 但组已按 variant_ids 列出它 → 由成员关系反推；
    - variant 缺 group_id 且组用 candidate_ids 认领它 → 由候选来源反推；
    - variant 标识在组内重复（同一 variant_id 被多个组各用一次，run-c r004 的
      v1/g1..g11 形态）→ 按所属组去重编号，组内引用同步改；
    - groups/variants 写成对象字典（键即 ID，run-c r007 重试态）→ 展开成数组，
      键作为标识来源。

    任何一步都只在"能唯一确定"时动手，歧义照旧留给定点报错。返回 (归一后
    数据, 归一明细)，明细随 gate_notes 留痕，便于核对程序只碰了标识。
    """
    notes: list[dict] = []
    if not isinstance(data, dict):
        return data, notes
    normalized = dict(data)

    def _as_list(value):
        if isinstance(value, dict):
            return [{**({'id': key} if isinstance(item, dict) and not any(
                k for k in ('group_id', 'variant_id') if isinstance(item.get(k), str)
            ) else {}), **(item if isinstance(item, dict) else {})}
                    for key, item in value.items()]
        return value

    for key in ("groups", "variants"):
        before = normalized.get(key)
        after = _as_list(before)
        if isinstance(before, dict) and isinstance(after, list):
            notes.append({"kind": "shape_mapping_object_to_list", "detail": key,
                          "edit_id": None})
            normalized[key] = after
    groups = normalized.get("groups")
    variants = normalized.get("variants")
    if not isinstance(groups, list) or not isinstance(variants, list):
        return normalized, notes
    # 对象字典展开时把键当标识：groups 的键是 group_id，variants 的键是 variant_id。
    if isinstance(data.get("groups"), dict):
        for key, group in zip(data["groups"], groups):
            if isinstance(group, dict) and not isinstance(group.get("group_id"), str):
                group["group_id"] = str(key)
    if isinstance(data.get("variants"), dict):
        for key, variant in zip(data["variants"], variants):
            if isinstance(variant, dict) and not isinstance(variant.get("variant_id"), str):
                variant["variant_id"] = str(key)

    # 1) 组壳成员：组的 variant_ids 才是成员清单。模型有时把它写成
    #    candidate_ids（组认领的是候选）——这只在 variant_id 恰好等于候选 ID
    #    时才等价，所以先记下认领关系，等变体标识齐了再换算（见 1b）。
    #    beat_id/beat_ids 只是节拍标注，不是成员，绝不能当成员用。
    claims: dict[str, list[str]] = {}
    for group in groups:
        if not isinstance(group, dict):
            continue
        if isinstance(group.get("variant_ids"), list) and group["variant_ids"]:
            continue
        claimed = []
        for key in ("candidate_ids", "variant_id"):
            value = group.get(key)
            if isinstance(value, list) and value:
                claimed = [str(v) for v in value if isinstance(v, str)]
            elif isinstance(value, str) and value:
                claimed = [value]
            if claimed:
                break
        gid = group.get("group_id")
        if not isinstance(gid, str) and claimed and len(claimed) == 1:
            # 组壳没写 group_id、但认领了一个唯一成员（run-c2 r007：组只有
            # beat_id + variant_id + lines）：组名由该成员反推，成员关系随之
            # 成立。用成员 ID 而不用 beat_id——一拍可以有多条变体，不唯一。
            gid = claimed[0]
            group["group_id"] = gid
            group["group_id_source"] = "member_claim"
            notes.append({"kind": "shape_mapping_group_id_from_member",
                          "detail": gid, "edit_id": None})
        if claimed and isinstance(gid, str):
            claims[gid] = claimed


    # 2) 变体标识去重：同一 variant_id 被多个组各用一次时按组编号。
    members: dict[str, str] = {}
    for group in groups:
        if not isinstance(group, dict) or not isinstance(group.get("variant_ids"), list):
            continue
        gid = group.get("group_id")
        for vid in group["variant_ids"]:
            if isinstance(gid, str) and isinstance(vid, str):
                members.setdefault(vid, gid)
    seen: dict[str, str] = {}
    renamed = 0
    for variant in variants:
        if not isinstance(variant, dict):
            continue
        vid = variant.get("variant_id")
        gid = variant.get("group_id")
        if not isinstance(vid, str) or not vid:
            continue
        owner = gid if isinstance(gid, str) and gid else members.get(vid)
        if not isinstance(owner, str) or not owner:
            continue
        if vid not in seen:
            seen[vid] = owner
            if not isinstance(variant.get("group_id"), str):
                variant["group_id"] = owner
                variant["group_id_source"] = "group_membership"
                notes.append({"kind": "group_id_filled_by_membership",
                              "detail": vid, "edit_id": vid})
            continue
        if seen[vid] == owner:
            # 同组同 ID 重复出现：保留首条，其余留给一致性校验报错（不猜删）。
            continue
        new_vid = f"{vid}__{owner}"
        suffix = 1
        while new_vid in seen or any(
            new_vid in (g.get("variant_ids") or []) for g in groups if isinstance(g, dict)
        ):
            suffix += 1
            new_vid = f"{vid}__{owner}_{suffix}"
        for group in groups:
            if isinstance(group, dict) and isinstance(group.get("variant_ids"), list):
                group["variant_ids"] = [new_vid if v == vid and group.get("group_id") == owner else v
                                         for v in group["variant_ids"]]
        variant["variant_id"] = new_vid
        variant["variant_id_source"] = f"deduplicated_from:{vid}"
        seen[new_vid] = owner
        renamed += 1
    if renamed:
        notes.append({"kind": "variant_id_deduplicated", "detail": str(renamed),
                      "edit_id": None})

    # 3) 反向成员推导：模型把成员关系全写在 variant.group_id 上、组壳只当节拍
    #    容器（run-c2 的 r001/r003/r014 形态：group_id=b001 而组没有 variant_ids）。
    #    此时"某组有哪些变体"由变体的 group_id 反推——组已显式列出成员时不覆盖。
    for group in groups:
        if not isinstance(group, dict) or not isinstance(group.get("group_id"), str):
            continue
        if isinstance(group.get("variant_ids"), list) and group["variant_ids"]:
            continue
        gid = group["group_id"]
        owned = [str(v.get("variant_id")) for v in variants
                 if isinstance(v, dict) and v.get("group_id") == gid
                 and isinstance(v.get("variant_id"), str)]
        if owned:
            group["variant_ids"] = owned
            group["variant_ids_source"] = "variant_group_id"
            notes.append({"kind": "shape_mapping_group_members_from_variants",
                          "detail": f"{gid}: {len(owned)}", "edit_id": None})

    # 3b) 组只认领了候选、没列成员：把候选认领换算成该组名下变体的标识。
    #     模型常见写法是 group.candidate_ids 认领 B 候选、variant.source_candidate_ids
    #     或 variant_id 沿用候选 ID。只在能唯一对上时换算，对不上就留白交给报错。
    for group in groups:
        if not isinstance(group, dict) or not isinstance(group.get("group_id"), str):
            continue
        gid = group["group_id"]
        claimed = claims.get(gid)
        if not claimed:
            continue
        if isinstance(group.get("variant_ids"), list) and group["variant_ids"]:
            continue
        by_id = {str(v.get("variant_id")): v for v in variants if isinstance(v, dict)}
        owned: list[str] = []
        for cid in claimed:
            if cid in by_id and str(by_id[cid].get("group_id") or gid) == gid:
                owned.append(cid)
                continue
            matches = [str(v.get("variant_id")) for v in variants
                       if isinstance(v, dict)
                       and cid in [str(c) for c in (v.get("source_candidate_ids") or [])]
                       and str(v.get("group_id") or gid) == gid]
            if len(matches) == 1:
                owned.append(matches[0])
        if owned:
            group["variant_ids"] = owned
            group["variant_ids_source"] = "candidate_claim"
            notes.append({"kind": "shape_mapping_group_members_from_candidates",
                          "detail": f"{gid}: {len(owned)}/{len(claimed)}",
                          "edit_id": None})
    # 3c) 变体侧只写了拍号（gap_id/beat_id/source_beat_id）而没写组号：当该拍
    #     在已成立的组里唯一对应一个组时，按拍把组号补上（run-c2 r007：组名由
    #     成员反推成 v001，变体侧只有 gap_id=b001）。一拍多组时不猜，留白报错。
    beat_to_group: dict[str, set[str]] = {}
    for group in groups:
        if not isinstance(group, dict) or not isinstance(group.get("group_id"), str):
            continue
        for key in ("beat_id", "beat_ids"):
            value = group.get(key)
            beats = value if isinstance(value, list) else [value]
            for beat in beats:
                if isinstance(beat, str) and beat:
                    beat_to_group.setdefault(beat, set()).add(group["group_id"])
    filled_by_beat = 0
    for variant in variants:
        if not isinstance(variant, dict) or isinstance(variant.get("group_id"), str):
            continue
        for key in ("gap_id", "beat_id", "source_beat_id"):
            beat = variant.get(key)
            owners = beat_to_group.get(beat) if isinstance(beat, str) else None
            if owners and len(owners) == 1:
                variant["group_id"] = next(iter(owners))
                variant["group_id_source"] = f"{key}_unique"
                filled_by_beat += 1
                break
    if filled_by_beat:
        notes.append({"kind": "group_id_filled_by_beat_container",
                      "detail": str(filled_by_beat), "edit_id": None})

    # 3d) 变体仍然没有组号时，按"组认领了它的成员"反推：组壳的 lines/
    #     candidate_ids/variant_id 里出现该变体（或它的来源候选），且这个认领
    #     在全部组里唯一，就归那个组。一拍多组（b006→v006/v007）靠这条区分，
    #     拍号本身无法区分。
    claimed_by: dict[str, set[str]] = {}
    for group in groups:
        if not isinstance(group, dict) or not isinstance(group.get("group_id"), str):
            continue
        gid = group["group_id"]
        keys: set[str] = set()
        for key in ("variant_id", "candidate_ids", "variant_ids"):
            value = group.get(key)
            values = value if isinstance(value, list) else [value]
            keys.update(str(v) for v in values if isinstance(v, str) and v)
        for line in group.get("lines") or []:
            if isinstance(line, dict):
                for key in ("variant_id", "candidate_id"):
                    if isinstance(line.get(key), str) and line[key]:
                        keys.add(line[key])
        for key in keys:
            claimed_by.setdefault(key, set()).add(gid)
    filled_by_claim = 0
    for variant in variants:
        if not isinstance(variant, dict) or isinstance(variant.get("group_id"), str):
            continue
        candidates = [str(variant.get("variant_id"))]
        candidates += [str(c) for c in (variant.get("source_candidate_ids") or [])]
        candidates += [str(c) for c in (variant.get("includes_candidate_ids") or [])]
        owners: set[str] = set()
        for key in candidates:
            owners.update(claimed_by.get(key) or set())
        if len(owners) == 1:
            variant["group_id"] = next(iter(owners))
            variant["group_id_source"] = "group_claim_unique"
            filled_by_claim += 1
    if filled_by_claim:
        notes.append({"kind": "group_id_filled_by_group_claim",
                      "detail": str(filled_by_claim), "edit_id": None})
    # 4) 正文容器错位：模型把正文写在 groups 一侧（lines/候选认领），variants
    #    只写标识与选材清单。正文是模型的创作成果，不能因此判失败——按标识把
    #    groups 侧的正文搬到对应 variant 上（一字不改），只补缺，不覆盖已有正文。
    #    索引按标识全局建（不要求先归好组号），所以与上面的标识推导互不依赖。
    group_texts: dict[str, str] = {}
    for group in groups:
        if not isinstance(group, dict):
            continue
        for line in group.get("lines") or []:
            if not isinstance(line, dict):
                continue
            text = line.get("text")
            if not isinstance(text, str) or not text.strip():
                continue
            for key in ("variant_id", "candidate_id"):
                if isinstance(line.get(key), str) and line[key]:
                    group_texts.setdefault(line[key], text)
    moved = 0
    for variant in variants:
        if not isinstance(variant, dict):
            continue
        if isinstance(variant.get("text"), str) and variant["text"].strip():
            continue
        keys = [str(variant.get("variant_id"))]
        keys += [str(c) for c in (variant.get("source_candidate_ids") or [])]
        keys += [str(c) for c in (variant.get("includes_candidate_ids") or [])]
        keys += [str(c) for c in (variant.get("adds_candidate_ids") or [])]
        text = next((group_texts[k] for k in keys if k in group_texts), None)
        if text is None:
            continue
        variant["text"] = text
        variant["text_source_from"] = "group_lines"
        moved += 1
    if moved:
        notes.append({"kind": "variant_text_moved_from_group_lines",
                      "detail": str(moved), "edit_id": None})
    return normalized, notes

def _fill_group_id_by_beat(data: dict, groups: list[dict]) -> tuple[int, list[dict]]:
    """按 beat_id 唯一补齐 variant 缺失的 group_id（返修三裁决）。

    模型的 beat_id 写在 variant 上、组里通常没有：所以"某拍属于哪个组"要由
    组内成员的 beat_id 反推——对每个组，收集其 variant_ids 各自声明的
    beat_id，得到 拍 → {组} 的映射。仅当下列条件同时成立才补：

    - variant 自己没有 group_id（自带的一律照常校验，不覆盖、不纠正）；
    - variant 带 beat_id，且该拍的映射里**恰好一个**已通过校验的组；
    - 该 variant 的 variant_id 也被这个组列入 variant_ids（成员关系自洽）。

    其余一律不补不猜，沿用现有局部降级：无 beat_id 可对（缺拍）、一拍对应
    多个组或未被任一组声明（歧义）。返回 (补齐条数, 明细)，明细供账本留痕。
    """
    beats_of_variant: dict[str, str] = {}
    for item in data.get("variants") or []:
        if isinstance(item, dict) and isinstance(item.get("beat_id"), str) and item["beat_id"]:
            beats_of_variant.setdefault(str(item.get("variant_id") or ""), item["beat_id"])
    groups_of_beat: dict[str, set[str]] = {}
    for group in groups:
        gid = str(group["group_id"])
        for vid in group.get("variant_ids") or []:
            beat = beats_of_variant.get(str(vid))
            if beat:
                groups_of_beat.setdefault(beat, set()).add(gid)
    filled = 0
    detail: list[dict] = []
    for item in data.get("variants") or []:
        if not isinstance(item, dict) or "group_id" in item:
            continue
        vid = str(item.get("variant_id") or "")
        beat = item.get("beat_id")
        owners = groups_of_beat.get(beat) if isinstance(beat, str) else None
        if not owners or len(owners) != 1:
            detail.append({"variant_id": vid, "beat_id": beat, "outcome": "unfilled"})
            continue
        group_id = next(iter(owners))
        members = next(({str(v) for v in g.get("variant_ids") or []}
                        for g in groups if str(g["group_id"]) == group_id), set())
        if vid not in members:
            detail.append({"variant_id": vid, "beat_id": beat, "outcome": "unfilled"})
            continue
        item["group_id"] = group_id
        item["group_id_source"] = "beat_id_unique"
        filled += 1
        detail.append({"variant_id": vid, "beat_id": beat, "group_id": group_id,
                       "outcome": "filled"})
    return filled, detail

def validate_arrange_response(data: dict, round_data: dict) -> tuple[dict | None, str | None, list[dict]]:
    """只验可消费结构；缺少辅助说明不退稿，正文和显式执行权限分别保存。

    校验前先做形状归一（_normalize_arrange_shape）：模型正文一字不动，只把
    标识与容器写法归到合同上。归一只在能唯一确定时动手，归不到的仍按结构
    错误码定点报出，不用形状映射掩盖真缺失。
    """
    notes: list[dict] = []
    if not isinstance(data, dict) or not _CONTENT_RESPONSE_FIELDS <= data.keys():
        return None, "response_fields", notes
    if data["contract"] != _OPTIONS_RESPONSE_CONTRACT or data["round_id"] != round_data["round_id"]:
        return None, "response_identity", notes
    data, shape_notes = _normalize_arrange_shape(data)
    notes.extend(shape_notes)
    if not isinstance(data["groups"], list) or not isinstance(data["variants"], list):
        return None, "options_shape", notes
    # 执行责任不可猜测或静默删除；坏结构沿既有技术失败路径处理。
    for key in ("coverage_obligations", "conflict_sets", "uncovered_ledger"):
        ledger = data.get(key, [])
        if not isinstance(ledger, list) or any(not isinstance(item, dict) for item in ledger):
            return None, "execution_ledger_shape", notes
    groups = []
    group_ids = set()
    for group in data["groups"]:
        if not isinstance(group, dict) or not isinstance(group.get("group_id"), str):
            return None, "group_fields", notes
        gid = group["group_id"]
        if (not gid or gid in group_ids or not isinstance(group.get("variant_ids"), list)
                or any(not isinstance(vid, str) for vid in group["variant_ids"])):
            return None, "group_identity", notes
        group_ids.add(gid)
        if group.get("selection_mode", "at_most_one") != "at_most_one":
            return None, "group_selection_mode", notes
        authorized = group.get("drop_authorized")
        if not isinstance(authorized, bool):
            notes.append({"kind": "drop_authorized_missing", "detail": gid, "edit_id": None})
        groups.append({"group_id": gid, "variant_ids": list(group["variant_ids"]),
                       "selection_mode": "at_most_one", "drop_authorized": authorized is True})
    # 组已通过校验后才按 beat_id 补齐；补齐明细随 notes 留痕。
    filled, fill_detail = _fill_group_id_by_beat(data, groups)
    if filled:
        notes.append({"kind": "group_id_filled_by_beat", "detail": str(filled), "edit_id": None})
    for row in fill_detail:
        if row["outcome"] == "unfilled":
            notes.append({"kind": "group_id_unfilled_ambiguous", "edit_id": row["variant_id"],
                          "detail": f"beat_id={row['beat_id']!r}; no unique group"})
    variants = []
    variant_ids = set()
    for item in data["variants"]:
        if not isinstance(item, dict) or not isinstance(item.get("text"), str) or not item["text"].strip():
            return None, "variant_text", notes
        vid, gid = item.get("variant_id"), item.get("group_id")
        if (not isinstance(vid, str) or not vid or vid in variant_ids
                or not isinstance(gid, str) or gid not in group_ids):
            return None, "variant_identity", notes
        variant_ids.add(vid)
        variant = dict(item)
        variant["text_source"] = "llmc_edited"
        for key in ("source_candidate_ids", "assertions", "covers", "merge_of"):
            if not isinstance(variant.get(key), list):
                if key in variant:
                    notes.append({"kind": f"{key}_shape", "detail": vid, "edit_id": vid})
                variant[key] = []
        # 省略与显式空数组不同：前者继承B，后者是模型声明独立表达。
        if "support_fact_ids" in variant and not isinstance(variant["support_fact_ids"], list):
            notes.append({"kind": "support_fact_ids_shape", "detail": vid, "edit_id": vid})
            variant.pop("support_fact_ids")
        not_before = variant.get("not_before_sec")
        if not_before is not None and (
            isinstance(not_before, bool) or not isinstance(not_before, (int, float))
            or not math.isfinite(not_before)
        ):
            return None, "not_before_sec_shape", notes
        assertions = []
        for assertion in variant["assertions"]:
            if (not isinstance(assertion, dict)
                    or not isinstance(assertion.get("fact_ids", []), list)):
                notes.append({"kind": "assertions_shape", "detail": vid, "edit_id": vid})
                continue
            assertions.append(assertion)
        variant["assertions"] = assertions
        variant.setdefault("requires", {"all_of": [], "any_of": []})
        variants.append(variant)
    for variant in variants:
        requires = variant["requires"]
        if not isinstance(requires, dict):
            return None, "requires_shape", notes
        all_of = requires.get("all_of", [])
        any_of = requires.get("any_of", [])
        if (not isinstance(all_of, list) or not isinstance(any_of, list)
                or any(not isinstance(group, list) or not group for group in any_of)):
            return None, "requires_shape", notes
        references = [*all_of, *(vid for group in any_of for vid in group)]
        if any(not isinstance(vid, str) or vid not in variant_ids for vid in references):
            return None, "requires_reference", notes
    for group in groups:
        actual = {v["variant_id"] for v in variants if v["group_id"] == group["group_id"]}
        if not actual or set(group["variant_ids"]) != actual:
            return None, "group_variant_consistency", notes
    return {
        "groups": groups, "variants": variants,
        "coverage_obligations": data.get("coverage_obligations") or [],
        "conflict_sets": data.get("conflict_sets") or [],
        "uncovered_ledger": data.get("uncovered_ledger") or [],
    }, None, notes

def _merge_salvaged_with_b_draft(
    salvaged: dict | None, round_data: dict, facts_by_id: dict,
) -> tuple[dict, list[str]]:
    """抢救结果与 B 稿兜底合并：保留可完整解析且依赖闭合的部分，其余补 B 稿。

    合并口径（简报改动二）：
    - 抢救变体与其组原样保留（text_source=llmc_edited 由后续校验写入）；
    - B 稿候选按既有 _degraded_b_options 口径整体包装，但跳过已被抢救变体
      覆盖（source_candidate_ids 命中）的候选，避免同句两份；
    - 变体 ID / 组 ID 加 sv_ 前缀，与降级直转的 var_deg_/grp_deg_ 不冲突；
    - 返回 (options, 合并说明)。salvaged 为空时等价于纯 B 稿兜底。
    """
    fallback = _degraded_b_options(round_data, facts_by_id)
    notes: list[str] = []
    if salvaged is None:
        return fallback or {"groups": [], "variants": [], "coverage_obligations": [],
                            "conflict_sets": [], "uncovered_ledger": []}, notes
    if fallback is None:
        return salvaged, notes

    id_map: dict[str, str] = {}
    kept_variants: list[dict] = []
    for variant in salvaged.get("variants") or []:
        vid = str(variant.get("variant_id"))
        new_vid = f"sv_{vid}"
        id_map[vid] = new_vid
        kept_variants.append({
            **variant,
            "variant_id": new_vid,
            "group_id": f"sv_{variant.get('group_id')}",
        })
    for variant in kept_variants:
        requires = variant.get("requires")
        if isinstance(requires, dict):
            requires = dict(requires)
            requires["all_of"] = [id_map.get(str(v), str(v)) for v in requires.get("all_of") or []]
            requires["any_of"] = [[id_map.get(str(v), str(v)) for v in group]
                                  for group in requires.get("any_of") or []]
            variant["requires"] = requires
    kept_groups: list[dict] = []
    for group in salvaged.get("groups") or []:
        kept_groups.append({**group, "group_id": f"sv_{group.get('group_id')}",
                            "variant_ids": [id_map.get(str(v), str(v))
                                            for v in group.get("variant_ids") or []]})
    covered_candidates = {
        str(cid)
        for variant in kept_variants
        for cid in (variant.get("source_candidate_ids") or [])
    }
    fallback_group_by_variant = {
        str(v.get("variant_id")): str(v.get("group_id"))
        for v in fallback.get("variants") or []
    }
    added: list[dict] = []
    added_groups: dict[str, dict] = {}
    for variant in fallback.get("variants") or []:
        if any(str(cid) in covered_candidates
               for cid in (variant.get("source_candidate_ids") or [])):
            continue
        added.append(variant)
        gid = fallback_group_by_variant.get(str(variant.get("variant_id")))
        for group in fallback.get("groups") or []:
            if str(group.get("group_id")) == gid:
                added_groups[gid] = group
                break
    if added:
        # 兜底变体的 requires.all_of 指向被跳过的降级变体时，改指向同源抢救变体；
        # 无对应者则清空该依赖（兜底句本来就是可独立播放的原稿）。
        candidate_to_salvaged: dict[str, str] = {}
        for variant in kept_variants:
            for cid in (variant.get("source_candidate_ids") or []):
                candidate_to_salvaged[str(cid)] = str(variant.get("variant_id"))
        fallback_candidate_of = {
            str(v.get("variant_id")): str((v.get("source_candidate_ids") or [""])[0])
            for v in fallback.get("variants") or []
        }
        kept_fallback_ids = {str(v.get("variant_id")) for v in added}
        for variant in added:
            requires = variant.get("requires")
            if not isinstance(requires, dict):
                continue
            resolved: list[str] = []
            for dep in requires.get("all_of") or []:
                dep = str(dep)
                if dep in kept_fallback_ids:
                    resolved.append(dep)
                    continue
                substitute = candidate_to_salvaged.get(fallback_candidate_of.get(dep, ""))
                if substitute and substitute not in resolved:
                    resolved.append(substitute)
            variant["requires"] = {**requires, "all_of": resolved, "any_of": []}
        kept_variants.extend(added)
        kept_groups.extend(
            g for gid, g in added_groups.items() if gid not in {
                str(x.get("group_id")) for x in kept_groups}
        )
        notes.append(f"b_draft_fallback_added:{len(added)}")
    if not kept_variants:
        return fallback, notes
    notes.insert(0, f"salvaged_kept:{len(id_map)}")
    return {
        "groups": kept_groups,
        "variants": kept_variants,
        "coverage_obligations": [],
        "conflict_sets": [],
        "uncovered_ledger": [],
    }, notes
