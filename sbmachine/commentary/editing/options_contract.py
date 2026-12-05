"""C 选项包的结构校验。

只保留实际消费所需的合同、时基、回合标识与结构约束；不携带内容摘要证明。
"""
from __future__ import annotations

import math


def resolve_speed_eligibility(unit: dict, source_candidates=()) -> str:
    """资格只绑定具体正文；只有原文不变的单一来源允许继承。"""
    if "speed_eligibility" in unit:
        value = unit["speed_eligibility"]
        return "short_reaction" if value == "short_reaction" else "normal"
    sources = list(source_candidates)
    if len(sources) == 1 and unit.get("text") == sources[0].get("text"):
        return resolve_speed_eligibility(sources[0])
    return "normal"


def validate_options_identity(package: dict) -> None:
    """只校验选项包的可消费结构，不校验内容证明字段。"""
    if not isinstance(package, dict):
        raise ValueError("options package must be an object")
    if package.get("contract") != "commentary_content_options_v1":
        raise ValueError("options contract is unsupported")
    if type(package.get("schema_version")) is not int or package["schema_version"] != 1:
        raise ValueError("options schema_version must be 1")
    if not isinstance(package.get("approval_policy_id"), str) or not package["approval_policy_id"].strip():
        raise ValueError("options approval_policy_id is required")
    timebase = package.get("timebase")
    if not isinstance(timebase, dict) or timebase.get("axis") != "video" or timebase.get("unit") != "seconds":
        raise ValueError("options timebase must use video seconds")
    fps = timebase.get("render_timebase_fps", 30)
    if isinstance(fps, bool) or not isinstance(fps, (int, float)) or not math.isfinite(fps) or fps <= 0:
        raise ValueError("options render_timebase_fps must be finite and positive")
    rounds = package.get("rounds")
    if not isinstance(rounds, list) or not rounds:
        raise ValueError("options rounds must be a non-empty list")
    round_ids: set[str] = set()
    round_numbers: set[int] = set()
    for record in rounds:
        if not isinstance(record, dict):
            raise ValueError("options round must be an identifiable object")
        round_id, round_no = record.get("round_id"), record.get("round_no")
        if not isinstance(round_id, str) or not round_id.strip() or round_id in round_ids:
            raise ValueError("options round_id must be non-empty and unique")
        if type(round_no) is not int or round_no < 1 or round_no in round_numbers:
            raise ValueError("options round_no must be a positive unique integer")
        round_ids.add(round_id)
        round_numbers.add(round_no)
