"""C 侧表达档位合同：四词到声音档位的固定映射及表达定稿规则。"""
from __future__ import annotations

# 表达→声音档位映射（style 侧该表在 phase3b_round_facts，B 侧同源；
# C 侧本地定义，四词与映射逐字同 style）。
_EXPRESSIONS = {
    "从容叙述": "平述",
    "克制调侃": "平述",
    "紧张推进": "激动",
    "爆发赞叹": "惊叹",
}



def _decide_unit_expression(*, edit_expression: str | None, edit_text: str,
                            source_candidates: list[dict]) -> dict:
    """C 定稿表达的确定性三级规则（声明 > 明确继承 > 中性默认）。

    - declared：C 声明的 expression 是已知词 → 档位 = _EXPRESSIONS 映射
      （作者选择生效，事件种类/硬事实不覆盖）；
    - inherited：恰一个来源候选、正文与来源逐字一致、来源带已知 expression
      → 直接继承（原文照用才允许，改写不继承旧正文的表演方式）；
    - default：其余（改写 / 多来源合并 / 无有效声明）→ expression=None、
      档位=平述（中性默认），由调用方 gate_note 留痕。
    不做正文语义分类、不任取第一条来源（MVP1 顺序兜底缺陷不照搬——多来源
    冲突的结果不得取决于列表顺序）。声音档位与最终正文同版：每次尝试重新
    定稿，失败尝试的旧决策不沿用（同版绑定语义）。
    """
    declared = str(edit_expression or "").strip()
    if declared in _EXPRESSIONS:
        return {"expression": declared, "expression_source": "declared", "label": _EXPRESSIONS[declared]}
    if len(source_candidates) == 1:
        source = source_candidates[0] or {}
        source_expression = str(source.get("expression") or "").strip()
        if source_expression in _EXPRESSIONS \
                and str(edit_text or "").strip() == str(source.get("text") or "").strip():
            return {
                "expression": source_expression,
                "expression_source": "inherited",
                "label": _EXPRESSIONS[source_expression],
            }
    return {"expression": None, "expression_source": "default", "label": "平述"}
