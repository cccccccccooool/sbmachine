"""Phase 3b — 风格模型的提示词组装辅助（persona/绰号加载、visual_desc 渲染、JSON 对象提取）。"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

_PROJECT_ROOT = Path(__file__).resolve().parents[3]


# ── persona / 绰号加载 ──

def _load_persona() -> str:
    path = _PROJECT_ROOT / "Prompt" / "persona.txt"
    if not path.exists():
        return ""
    return path.read_text(encoding="utf-8").strip()


# ── prompt assembly ──

def _load_player_aliases() -> dict:
    path = _PROJECT_ROOT / "database" / "player_aliases.json"
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}



VISUAL_DESC_GUIDANCE = (
    "\n【画面观察】facts 中 type=\"visual_desc\" 的 seen 字段提供第一视角实局动作/架点/持枪/视野遮挡细节，用来补充 DEM，不取代 DEM。"
    "严禁念出转播 X 光透视轮廓、HUD 血条/图标、帧号或选手人脸；按所属拍近时窗口取舍，有画面感就自然融入，没价值可不用。"
)

def is_visual_desc_fact(fact: Any) -> bool:
    """识别 P3A 视觉观察事实（兼容原始 payload 与 MVP4 压缩态）。"""
    if not isinstance(fact, dict):
        return False
    if str(fact.get("type") or "") == "visual_desc":
        return True
    payload = fact.get("payload")
    return isinstance(payload, dict) and str(payload.get("context_phase")) == "visual_desc"


# ── visual_desc 渲染 ──

def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if number == number and abs(number) != float("inf") else None


def _fact_visual_identity(fact: dict) -> str:
    """独立画面身份：原 source_id 优先，缺省沿用既有 fact_id。"""
    if not is_visual_desc_fact(fact):
        return ""
    payload = fact.get("payload") or {}
    return str(payload.get("source_id") or fact.get("fact_id") or f"n:{fact.get('n', '')}").strip()


def render_facts_for_prompt(request: dict) -> tuple[dict, bool]:
    """对请求内独立 visual_desc 按身份去重，不再附加冗余 display_prefix 信封。"""
    rendered = dict(request)
    has_visual_desc = False
    seen_sources: set[str] = set()
    for key in ("facts", "background_state"):
        facts = request.get(key)
        if not isinstance(facts, list):
            continue
        kept_facts: list[Any] = []
        changed = False
        for fact in facts:
            if not is_visual_desc_fact(fact):
                kept_facts.append(fact)
                continue
            has_visual_desc = True
            identity = _fact_visual_identity(fact)
            if identity in seen_sources:
                changed = True
                continue
            if identity:
                seen_sources.add(identity)
            kept_facts.append(fact)
        if changed:
            rendered[key] = kept_facts
    return rendered, has_visual_desc


def visible_visual_context(rendered_request: dict) -> dict:
    """共享画面身份提取：只扫渲染后两表中的独立 visual_desc 事实。"""
    by_fact: dict[str, list[dict]] = {}
    identities: list[str] = []
    seen: set[str] = set()

    for key in ("facts", "background_state"):
        for fact in rendered_request.get(key) or []:
            if not is_visual_desc_fact(fact):
                continue
            fid = str(fact.get("fact_id") or "")
            identity = _fact_visual_identity(fact)
            if not fid or not identity:
                continue
            row = by_fact.setdefault(fid, [])
            entry = {"key": identity, "established_at_sec": _number(fact.get("established_at_sec"))}
            if entry not in row:
                row.append(entry)
            if identity not in seen:
                seen.add(identity)
                identities.append(identity)
    return {"identities": identities, "by_fact": by_fact}


def _strip_tags(s: str) -> str:
    return re.sub(r"\[[^\]]{1,4}\]", "", s).strip()


def _extract_json_obj(raw: str) -> dict | None:
    """只解析恰好一个 JSON 对象；旧版代码围栏与前后散文一律拒绝。"""
    try:
        value = json.loads(raw.strip())
    except (json.JSONDecodeError, ValueError):
        return None
    return value if isinstance(value, dict) else None
