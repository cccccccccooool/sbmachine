"""HUD 文字解析：Round/Timer 文本候选、共识合并、局号/时间观测解析与短窗文本稳定。

本模块是 HUD 文本解析与 POV 文本稳定的唯一入口；消费方按职责直接 import。
"""
from __future__ import annotations

from collections import deque
import math
import re


class OcrConsensus:
    """在短时间窗内稳定 HUD 文本，但绝不编造 OCR 未曾读到的值。"""
    def __init__(self, window: int = 3, min_confidence: float = 0.35) -> None:
        self._items: deque[tuple[str, float]] = deque(maxlen=max(1, window))
        self.min_confidence = min_confidence

    @staticmethod
    def _key(text: object) -> str:
        return re.sub(r"\s+", "", str(text or "")).casefold()

    def update(self, result: dict) -> dict:
        text = str(result.get("raw_text") or "").strip()
        confidence = float(result.get("confidence") or 0.0)
        # 每一帧都推进窗口。空白或低置信度的 OCR 因此会让旧 POV 过期，
        # 而不是永远保留一个陈旧的玩家。
        if text and confidence >= self.min_confidence:
            self._items.append((text, confidence))
        else:
            self._items.append(("", 0.0))
        weights: dict[str, float] = {}
        render: dict[str, str] = {}
        for observed, score in self._items:
            key = self._key(observed)
            if not key:
                continue
            weights[key] = weights.get(key, 0.0) + score
            render.setdefault(key, observed)
        if not weights:
            return result
        winner = max(weights, key=weights.get)
        stable = render[winner]
        if winner != self._key(text):
            result = dict(result)
            result["raw_text_raw"] = text
            result["raw_text"] = stable
            result["consensus"] = True
        return result



_TIMER_TOKEN = re.compile(r"(?<![A-Za-z0-9])([0-9IlLOo]{1,2})\s*:\s*([A-Za-z0-9]+)(?![A-Za-z0-9])")
# 完整数字串不可截断；有斜线时必须完整读完分母才匹配。
_ROUND_TOKEN = re.compile(
    r"(?i)(?<![a-z])r\s*[o0]\s*u\s*n\s*d\s*([0-9IlLOo]+)"
    r"(?:\s*/\s*([0-9IlLOo]+)(?![a-z0-9]))?(?!\s*/)(?![a-z0-9])"
)
_ROUND_SUSPECT_TOKEN = re.compile(
    r"(?i)(?<![a-z])r\s*[o0]\s*u\s*n\s*d\s*[0-9IlLOo]+(?:\s*/\s*[a-z0-9]+)?"
)
_OT_TOKEN = re.compile(r"(?i)(?<![a-z0-9])(?:overtime|o\s*t)(?![a-z])")
_FIRST_TO_START = re.compile(r"(?i)f\s*[il1]\s*r\s*s\s*t\s*t\s*[o0]\s*[0-9IlLOo]+(?![0-9a-z])")
# "round" 关键词被 OCR 咬字（"R0u1u2/24"、"hRenunoH"）：只做结构松匹配，
# 命中的数字串一律只进候选、不直接当真实局号；读不清时由 B 请求扩框/邻帧。
_ROUND_TOKEN_FUZZY = re.compile(
    r"(?i)(?<![a-z])r[o0u1il]{0,2}[a-z]{0,3}n[a-z0-9]{0,3}d\s*([0-9IlLOo]+)"
    r"(?:\s*/\s*([0-9IlLOo]+)(?![a-z0-9]))?(?!\s*/)(?![a-z0-9])"
)
# Round 关键字整体被咬烂时，只在保留完整 X/Y 结构且分母像赛制总局数时提出候选。
_ROUND_TOKEN_DENOM = re.compile(
    r"(?i)(?<![a-z])r[0-9a-z]{0,6}?(?<![0-9IlLOo])([0-9IlLOo]+)\s*/\s*([0-9IlLOo]{2})(?![a-z0-9])"
)
_ROUND_TOKEN_DENOM_OT = re.compile(
    r"(?i)(?<![a-z])r[0-9a-z]{0,6}?(?<![0-9IlLOo])([0-9IlLOo]+)\s*/\s*([0-9IlLOo]+)(?![a-z0-9])"
)
# 单个 token 长度超过 2 位时不直接当真实局号；完整数字只作待核候选。
_MAX_ROUND_TOKEN_LEN = 2
# 部分赛事皮肤的加时 HUD 不显示 "Round N"，只写 "First to 16"（先到 X 分获胜）。
# 该模式只表示当前处于加时及其目标比分，不提供局号或轮次；供后续消费方使用。
# 容忍 OCR 常见混淆：First/Flrst/F1rst、to/t0。
_FIRST_TO_TOKEN = re.compile(
    r"(?i)(?<![a-z])f\s*[il1]\s*r\s*s\s*t\s*t\s*[o0]\s*([0-9IlLOo]+)(?![0-9a-z])"
)
_DIGIT_CORRECTION = str.maketrans({"I": "1", "i": "1", "l": "1", "L": "1", "O": "0", "o": "0"})

def _extract_timer_values(text: str) -> list[tuple[int, bool]]:
    """返回每段时间字及其是否为直接数字；不截断附加字符。"""
    values: list[tuple[int, bool]] = []
    for match in _TIMER_TOKEN.finditer(text):
        minute_token, second_token = match.groups()
        if len(second_token) != 2:
            continue
        if not (minute_token + second_token).translate(_DIGIT_CORRECTION).isdecimal():
            continue
        minutes = int(minute_token.translate(_DIGIT_CORRECTION))
        seconds = int(second_token.translate(_DIGIT_CORRECTION))
        if seconds > 59:
            continue
        item = (minutes * 60 + seconds, minute_token.isdecimal() and second_token.isdecimal())
        if item not in values:
            values.append(item)
    return values

def _round_line_box(line: dict) -> list[float] | None:
    try:
        box = [float(value) for value in line.get("box", [])]
    except (TypeError, ValueError):
        return None
    if (len(box) != 4 or not all(math.isfinite(value) for value in box)
            or not (0 <= box[0] < box[2] <= 1 and 0 <= box[1] < box[3] <= 1)):
        return None
    return box


def _round_lines_adjacent(first: dict, second: dict, lines: list[dict]) -> bool:
    """不同文本行须在本次裁剪内相互唯一邻接，且相对行高、横向位置相容。"""
    a, b = _round_line_box(first), _round_line_box(second)
    if a is None or b is None:
        return False
    ah, bh = a[3] - a[1], b[3] - b[1]
    overlap = min(a[2], b[2]) - max(a[0], b[0])
    if overlap < 0.25 * min(a[2] - a[0], b[2] - b[0]):
        return False
    if min(ah, bh) < 0.35 * max(ah, bh):
        return False
    gap = max(a[1], b[1]) - min(a[3], b[3])
    if gap < -0.5 * min(ah, bh) or gap > 1.5 * max(ah, bh):
        return False
    ac, bc = (a[1] + a[3]) / 2, (b[1] + b[3]) / 2
    low, high = sorted((ac, bc))
    for line in lines:
        if line is first or line is second:
            continue
        box = _round_line_box(line)
        if box is None:
            continue
        center = (box[1] + box[3]) / 2
        if low < center < high and (
            min(box[2], a[2]) > max(box[0], a[0])
            or min(box[2], b[2]) > max(box[0], b[0])
        ):
            return False
    return True


def _round_token_number(token: str) -> int | None:
    """只接受完整数字串；超出解释器数值长度上限时保留原串。"""
    try:
        return int(token.translate(_DIGIT_CORRECTION))
    except (ValueError, OverflowError):
        return None


def _round_ot_markers(text: str) -> list[dict]:
    """解析完整 OT 轮次，不能把紧随其后的 First to 数字读成轮次。"""
    markers = []
    first_to_spans = [match.span() for match in _FIRST_TO_START.finditer(text)]
    for match in _OT_TOKEN.finditer(text):
        if any(start <= match.start() < end for start, end in first_to_spans):
            continue
        tail = text[match.end():]
        first_to = _FIRST_TO_START.search(tail)
        limit = first_to.start() if first_to else len(tail)
        prefix = tail[:limit]
        # 无 # 时不接受 I/l/O 字符，以免把相邻的普通单词当成轮次。
        number = re.match(r"\s*(?:#\s*([0-9IlLOo]+)|([0-9]+))", prefix)
        token = (number.group(1) or number.group(2)) if number else None
        end = match.end() + (number.end() if number else 0)
        # 紧贴其他字母时不截取数字前缀；First to 是已识别的独立标签。
        value = _round_token_number(token) if token else None
        exact = bool(token and token.isdecimal() and value is not None and value > 0
                     and (number.end() < len(prefix) and not prefix[number.end()].isalnum()
                          or number.end() == len(prefix) and (first_to is not None or end == len(text))))
        markers.append({"overtime_no": value if exact else None,
                        "raw": text[match.start():end], "token": token})
    return markers


def merge_round_readings(readings: list[dict]) -> dict:
    """合并独立读数的语义，不跨调用或帧拼接文字与行框。"""
    readings = [reading for reading in readings if isinstance(reading, dict) and reading]
    if not readings:
        return {}
    if len(readings) == 1:
        return dict(readings[0])
    # 下游可能重复合并一份已含补读的观测；展开并去掉同一份证据，避免重复嵌套。
    leaves = []
    for reading in readings:
        stack = [reading]
        while stack:
            item = stack.pop()
            nested = item.get("readings")
            if isinstance(nested, list) and nested:
                stack.extend(reversed([entry for entry in nested if isinstance(entry, dict)]))
            elif item not in leaves:
                leaves.append(item)
    readings = leaves or readings
    if len(readings) == 1:
        return dict(readings[0])
    # 低于阈值的变体留档，但不能覆盖或否决另一次可用读数。
    usable = [item for item in readings if float(item.get("confidence", 0.0))
              >= float(item.get("min_confidence", 0.35))]
    direct = {int(item["round_no"]) for item in usable if item.get("round_no") is not None
              and item.get("round_semantic", "global") == "global" and not item.get("round_ot")}
    locals_ = [item for item in usable if isinstance(item.get("round_ot"), dict)
               and item.get("round_semantic") == "ot_local"]
    unresolved = [item for item in usable if item.get("round_ot")
                  and item.get("round_semantic") != "ot_local"]
    local_keys = {(item["round_ot"].get("index"), item["round_ot"].get("total")) for item in locals_}
    ot_numbers = {item["round_ot"].get("overtime_no") for item in locals_
                  if item["round_ot"].get("overtime_no") is not None}
    conflict = (len(direct) > 1 or len(local_keys) > 1 or len(ot_numbers) > 1
                or bool(direct and (locals_ or unresolved))
                or any(item.get("parse_status") == "conflict" for item in usable))
    if conflict:
        chosen = max(locals_ + unresolved or readings, key=lambda item: float(item.get("confidence", 0.0)))
        merged = dict(chosen)
        merged.update(round_no=None, round_semantic="unresolved", parse_status="conflict")
        merged.pop("correction", None)
        # 同时存在局内读数时，禁止旧消费者把任何候选当作局内或全局身份。
        if locals_ or unresolved:
            merged.pop("candidate_round_nos", None)
        else:
            candidates = direct | {int(number) for item in readings
                                   for number in item.get("candidate_round_nos", [])}
            if candidates:
                merged["candidate_round_nos"] = sorted(candidates)
    elif unresolved:
        merged = dict(max(unresolved, key=lambda item: float(item.get("confidence", 0.0))))
        if locals_:
            # 关联已决和关联未决的读数并存，旧合并器也不得用别的全局读数覆盖它。
            merged["parse_status"] = "conflict"
        merged.update(round_no=None, round_semantic="unresolved")
        if merged.get("parse_status") == "parsed":
            merged["parse_status"] = "parse_rejected"
        merged.pop("candidate_round_nos", None)
        merged.pop("correction", None)
    elif locals_:
        merged = dict(max(locals_, key=lambda item: (item["round_ot"].get("overtime_no") is not None,
                                                      float(item.get("confidence", 0.0)))))
        merged.pop("candidate_round_nos", None)
        merged.pop("correction", None)
    elif direct:
        merged = dict(max((item for item in usable if item.get("round_no") is not None
                           and item.get("round_semantic", "global") == "global" and not item.get("round_ot")),
                          key=lambda item: float(item.get("confidence", 0.0))))
    else:
        merged = dict(max(usable or readings, key=lambda item: (bool(item.get("candidate_round_nos")),
                                                                 float(item.get("confidence", 0.0)))))
    if not locals_ and not unresolved and merged.get("round_semantic") != "unresolved":
        candidates = {int(number) for item in usable for number in item.get("candidate_round_nos", [])}
        if candidates:
            merged["candidate_round_nos"] = sorted(direct | candidates)
            corrections = [item.get("correction") for item in readings if item.get("correction")]
            if corrections:
                merged["correction"] = corrections[0]
    if merged.get("first_to") is None:
        first_to_readings = [item for item in readings if item.get("first_to") is not None]
        if first_to_readings:
            first_to = max(first_to_readings, key=lambda item: float(item.get("confidence", 0.0)))
            merged["first_to"] = first_to["first_to"]
            merged["first_to_evidence"] = {key: first_to.get(key) for key in
                                           ("raw_text", "lines", "variant", "roi_source", "video_time")}
    if len(readings) > 1:
        merged["readings"] = readings
    return merged


def _parse_round_attempts(payload: dict, attempts: list[dict], base: dict) -> dict:
    """每个 OCR 变体单独关联 Round/OT，之后只合并语义结果。"""
    results = []
    for attempt in attempts:
        raw = str(attempt.get("text", attempt.get("raw_text", "")) or "").strip()
        variant = str(attempt.get("variant", attempt.get("method", "none")) or "none")
        score = float(attempt.get("confidence", base["confidence"]) or 0.0)
        positioned = attempt.get("lines") or []
        lines = [dict(line) for line in positioned] if positioned else [{"raw_text": raw, "confidence": score}]
        result = {**base, "raw_text": raw, "variant": variant, "confidence": score,
                  "round_no": None, "round_semantic": "global",
                  "parse_status": "parse_rejected" if raw else "ocr_empty", "lines": lines}
        if payload.get("region") is not None:
            result["region"] = payload["region"]
        if payload.get("crop_box") is not None:
            result["crop_box"] = payload["crop_box"]
        if payload.get("line_coordinates") is not None:
            result["line_coordinates"] = payload["line_coordinates"]
        if isinstance(payload.get("attempts"), list):
            result["ocr_attempts"] = [entry for entry in payload["attempts"]
                                      if entry.get("variant") == variant]
        rounds, markers = [], []
        has_ot = any(_round_ot_markers(str(line.get("raw_text", ""))) for line in lines)
        for line_index, line in enumerate(lines):
            text = str(line.get("raw_text", ""))
            line_score = float(line.get("confidence", score) or 0.0)
            for match in _FIRST_TO_TOKEN.finditer(text):
                value = _round_token_number(match.group(1))
                if value is not None:
                    result["first_to"] = value
            for marker in _round_ot_markers(text):
                markers.append({**marker, "line_index": line_index, "line": line})
            exact_matches = list(_ROUND_TOKEN.finditer(text))
            if has_ot:
                suspect = _ROUND_SUSPECT_TOKEN.search(text)
                if suspect and not any(match.start() == suspect.start() for match in exact_matches):
                    rounds.append({"index": None, "total": None, "index_token": "", "total_token": None,
                                   "direct": False, "exact_structure": False, "line_index": line_index,
                                   "line": line, "confidence": line_score, "raw": suspect.group(0)})
            for match in exact_matches:
                token, denominator = match.groups()
                rounds.append({"index": _round_token_number(token),
                               "total": _round_token_number(denominator) if denominator else None,
                               "index_token": token, "total_token": denominator,
                               "direct": token.isdecimal() and len(token) <= _MAX_ROUND_TOKEN_LEN,
                               "exact_structure": True, "line_index": line_index,
                               "line": line, "confidence": line_score, "raw": match.group(0)})
            if exact_matches:
                continue
            if has_ot and _ROUND_SUSPECT_TOKEN.search(text):
                continue
            matches = list(_ROUND_TOKEN_FUZZY.finditer(text))
            if not matches:
                matches = list((_ROUND_TOKEN_DENOM_OT if has_ot else _ROUND_TOKEN_DENOM).finditer(text))
            for match in matches:
                token, denominator = match.groups()
                if len(token) > 4 and not has_ot:
                    continue
                rounds.append({"index": _round_token_number(token),
                               "total": _round_token_number(denominator) if denominator else None,
                               "index_token": token, "total_token": denominator,
                               "direct": False, "exact_structure": False, "line_index": line_index,
                               "line": line, "confidence": line_score, "raw": match.group(0)})
        # 同行关系优先；跨行仅在双向唯一且几何相容时成立。
        possible = {}
        for ri, reading in enumerate(rounds):
            same_line = [mi for mi, marker in enumerate(markers)
                         if marker["line_index"] == reading["line_index"]
                         and (positioned or "\n" not in raw)]
            possible[ri] = same_line or [mi for mi, marker in enumerate(markers)
                if marker["line_index"] != reading["line_index"]
                and _round_lines_adjacent(reading["line"], marker["line"], lines)]
        reverse = {mi: [ri for ri, choices in possible.items() if mi in choices]
                   for mi in range(len(markers))}
        local, uncertain, global_rounds = [], [], []
        for ri, reading in enumerate(rounds):
            choices = possible[ri]
            marker = markers[choices[0]] if len(choices) == 1 and len(reverse[choices[0]]) == 1 else None
            # 同次读数中有 OT 标记但关联未决时，不能将 N 作为全局候选。
            if marker is None and markers:
                uncertain.append((reading, None, "unresolved"))
            elif marker is not None:
                association = "same_line" if marker["line_index"] == reading["line_index"] else "adjacent_lines"
                if reading["exact_structure"] and reading["total"] is not None and reading["direct"] \
                        and reading["total_token"].isdecimal() and reading["index"] is not None and reading["index"] > 0 \
                        and reading["total"] > 0 and reading["index"] <= reading["total"]:
                    local.append((reading, marker, association))
                else:
                    uncertain.append((reading, marker, association))
            else:
                global_rounds.append(reading)
        if not rounds and markers:
            uncertain.append((None, markers[0] if len(markers) == 1 else None, "unresolved"))
        ot_entries = []
        for reading, marker, association in local + uncertain:
            evidence = {
                "round_line": dict(reading["line"]) if reading else None,
                "ot_line": dict(marker["line"]) if marker else None,
                "ot_lines": [dict(item["line"]) for item in markers],
                "first_to_lines": [dict(line) for line in lines
                                   if _FIRST_TO_TOKEN.search(str(line.get("raw_text", "")))],
                "association": association, "variant": variant,
                "roi_source": base["roi_source"], "video_time": base["video_time"],
                "region": payload.get("region"), "crop_box": payload.get("crop_box"),
                "line_coordinates": payload.get("line_coordinates"),
            }
            ot_entries.append({
                "index": _round_token_number(reading["index_token"]) if reading and reading["index_token"].isdecimal() else None,
                "total": reading["total"] if reading and reading["total_token"]
                    and reading["total_token"].isdecimal() else None,
                "overtime_no": marker["overtime_no"] if marker else None,
                "raw": raw, "round_raw": reading["raw"] if reading else None,
                "ot_raw": marker["raw"] if marker else None,
                "index_token": reading["index_token"] if reading else None,
                "total_token": reading["total_token"] if reading else None,
                "overtime_token": marker["token"] if marker else None,
                "evidence": evidence,
            })
        if result.get("first_to") is None:
            flattened = _FIRST_TO_TOKEN.search(raw)
            if flattened:
                value = _round_token_number(flattened.group(1))
                if value is not None:
                    result["first_to"] = value
        if ot_entries:
            result["round_ot"] = ot_entries[0]
            if len(ot_entries) > 1:
                result["round_ot_candidates"] = ot_entries
            if len(local) == 1 and len(markers) == 1 and not uncertain and not global_rounds:
                result.update(round_semantic="ot_local", parse_status="parsed",
                              confidence=min(local[0][0]["confidence"],
                                             float(local[0][1]["line"].get("confidence", score) or 0.0)))
            else:
                evidence_scores = [reading["confidence"] for reading, _, _ in uncertain if reading]
                evidence_scores.extend(float(marker["line"].get("confidence", score) or 0.0)
                                       for marker in markers)
                if evidence_scores:
                    result["confidence"] = max(evidence_scores)
                result.update(round_semantic="unresolved",
                              parse_status="conflict" if len(ot_entries) > 1 or len(markers) > 1 or global_rounds else "parse_rejected")
        else:
            direct = {reading["index"] for reading in global_rounds if reading["direct"]}
            candidates = {reading["index"] for reading in global_rounds
                          if not reading["direct"] and reading["index"] is not None
                          and (reading["exact_structure"] or len(reading["index_token"]) <= _MAX_ROUND_TOKEN_LEN)}
            # 沿用长 token 的结构候选；它仍须由其他实际帧确认。
            for reading in global_rounds:
                token = reading["index_token"]
                if reading["direct"] or len(token) <= _MAX_ROUND_TOKEN_LEN:
                    continue
                digits = token.translate(_DIGIT_CORRECTION)
                if reading["exact_structure"]:
                    prefix = digits[:-2]
                    if prefix.isdecimal() and int(prefix) > 0:
                        candidates.add(int(prefix))
                elif len(digits) <= 4:
                    prefix, suffix = digits[:-2], digits[-2:]
                    candidates.add(int(prefix) if prefix.isdecimal() and int(prefix) > 0 else int(suffix))
            if len(direct) == 1:
                value = next(iter(direct))
                chosen = max((reading for reading in global_rounds if reading["direct"] and reading["index"] == value),
                             key=lambda item: item["confidence"])
                result.update(round_no=value, confidence=chosen["confidence"], parse_status="parsed",
                              round_denominator=chosen["total"])
                if chosen["line"].get("box"):
                    result["line_box"] = list(chosen["line"]["box"])
            elif len(direct) > 1:
                result["parse_status"] = "conflict"
            if candidates or len(direct) > 1:
                result["candidate_round_nos"] = sorted(direct | candidates)
            if candidates:
                result["correction"] = "I/i/l/L→1; O/o→0; awaiting_independent_frame"
                if any(not reading["exact_structure"] for reading in global_rounds):
                    result["structure_constrained"] = "round_token_corrupted"
                elif any(len(reading["index_token"]) > _MAX_ROUND_TOKEN_LEN for reading in global_rounds):
                    result["structure_constrained"] = "token_too_long"
                totals = {reading["total"] for reading in global_rounds if reading["total"] is not None}
                if len(totals) == 1:
                    result["round_denominator"] = next(iter(totals))
        results.append(result)
    return merge_round_readings(results)


def parse_hud_observation(
    raw_text: object,
    *,
    video_time: float,
    confidence: float = 0.0,
    roi_source: str = "yolo_timer_region",
    variant: str = "none",
    min_confidence: float = 0.35,
) -> dict:
    """同次 OCR 的时间与局号分别解析；增强结果只修订同一帧，不充当投票。

    优先使用文字行，兼容只有展平原文的旧观测。歧义及字符修正只保存候选，
    是否属于本次 DEM、修正能否采用由不同帧的对齐判断决定。
    """
    payload = raw_text if isinstance(raw_text, dict) else {"raw_text": raw_text}
    raw = str(payload.get("raw_text") or "").strip()
    confidence = float(payload.get("confidence", confidence) or 0.0)
    variant = str(payload.get("variant", variant) or "none")
    timer = {
        "kind": "timer", "video_time": float(video_time), "raw_text": raw,
        "normalized": "", "timer_sec": None, "ocr_confidence": float(confidence or 0.0),
        "roi_source": str(roi_source), "variant": str(variant or "none"),
        "parse_status": "ocr_empty" if not raw else "parse_rejected",
        "alignment_status": "pending", "value": "",
        "min_confidence": float(min_confidence),
    }
    round_text = {
        "raw_text": raw, "round_no": None, "confidence": confidence,
        "video_time": float(video_time), "variant": variant,
        "roi_source": str(roi_source), "parse_status": "ocr_empty" if not raw else "parse_rejected",
        "min_confidence": float(min_confidence),
    }
    attempts = payload.get("candidates") or [{
        "text": raw, "confidence": confidence, "variant": variant, "lines": payload.get("lines", []),
    }]
    timer_values: dict[int, float] = {}
    timer_candidates: set[int] = set()
    timer_line_boxes: dict[int, list] = {}
    lines = []
    for attempt in attempts:
        text_lines = attempt.get("lines") or [{
            "raw_text": attempt.get("text", attempt.get("raw_text", "")),
            "confidence": attempt.get("confidence", confidence),
        }]
        for line in text_lines:
            text = str(line.get("raw_text", "")).replace("\uFF1A", ":")
            text = re.sub(r"(:\s*[0-9IlLOo])\s+([0-9IlLOo])(?![A-Za-z0-9])", r"\1\2", text)
            score = float(line.get("confidence", confidence) or 0.0)
            lines.append(dict(line))
            # 不允许 1:5B 或 1:530 被截成一个合法时间。
            for value, direct in _extract_timer_values(text):
                if direct:
                    timer_values[value] = max(score, timer_values.get(value, 0.0))
                    if line.get("box"):
                        timer_line_boxes[value] = list(line["box"])
                else:
                    timer_candidates.add(value)
    if len(timer_values) == 1:
        value, score = next(iter(timer_values.items()))
        timer.update(timer_sec=value, normalized=f"{value // 60}:{value % 60:02d}",
                     value=f"{value // 60}:{value % 60:02d}", parse_status="parsed", ocr_confidence=score)
        if value in timer_line_boxes:
            timer["line_box"] = timer_line_boxes[value]
        if score < min_confidence:
            timer["alignment_status"] = "state_rejected"
    elif len(timer_values) > 1:
        timer["parse_status"] = "conflict"
    if timer_candidates or len(timer_values) > 1:
        timer["candidate_timer_secs"] = sorted(set(timer_values) | timer_candidates)
    round_text = _parse_round_attempts(payload, attempts, round_text)
    if isinstance(payload.get("attempts"), list):
        round_text["ocr_attempts"] = payload["attempts"]
    if timer_candidates:
        timer["correction"] = "I/i/l/L→1; O/o→0; awaiting_independent_frame"
    if lines:
        timer["lines"] = lines
    return {"timer_obs": timer, "round_text_obs": round_text}


def parse_round_observation(
    raw_text: object, *, video_time: float, min_confidence: float = 0.35, **kwargs,
) -> dict:
    """读取旧 Round 记录；同一份 HUD 文字走联合解析，只暴露局号字段。"""
    round_obs = parse_hud_observation(
        raw_text, video_time=video_time, min_confidence=min_confidence, **kwargs,
    )["round_text_obs"]
    return round_obs


def unsampled_timer_observation(video_time: float, status: str, *, source: str = "") -> dict:
    """Create an explicit timer status when OCR was not called."""
    if status not in {"not_scheduled", "no_region", "budget_exhausted"}:
        raise ValueError(f"invalid timer observation status: {status}")
    return {
        "kind": "timer", "video_time": round(float(video_time), 3), "raw_text": "",
        "normalized": "", "timer_sec": None, "ocr_confidence": 0.0,
        "roi_source": source or status, "variant": "none", "parse_status": status,
        "alignment_status": status, "value": "", "variant_inference_calls": 0,
    }
