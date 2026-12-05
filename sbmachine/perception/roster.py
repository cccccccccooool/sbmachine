"""P2 同帧十槽名单核验；仅消费 YOLO 整组 HUD 与本地 OCR，不生成 DEM 事实。"""
from __future__ import annotations

from dataclasses import dataclass
import math
import re

from sbmachine.demo.query import DemoQuery
from sbmachine.perception.ocr_core import get_ocr_engine, iter_ocr_variants
from sbmachine.perception.quality import OcrBudget
from vision_service.region_crops import clip_box, crop_frame, screen_side_for_label


_PLAYERS_PER_GROUP = 5
_ROSTER_SIZE = 10
_MATCH_SCORE_THRESHOLD = 0.7
_FOREIGN_LOW_MATCH_COUNT = 7
_HUD_TEXT_LABELS = {
    "adr", "armor", "assists", "awp", "ak47", "alive", "bomb", "ct", "dead",
    "deaths", "defuse", "deagle", "equipment", "glock", "health", "hp", "hs",
    "kast", "kd", "kda", "kills", "kpr", "dpr", "m4a1s", "m4a4", "money",
    "rating", "total", "usp", "usps", "value",
}


@dataclass
class RosterOcrBudget(OcrBudget):
    """名单只花普通预算的计划余量，计时器/比分及其活动补采窗口优先。"""

    reserved_alignment_roi_calls: int = 0
    roster_roi_calls: int = 0
    roster_variant_inference_calls: int = 0
    roster_budget_exhausted: bool = False

    @property
    def alignment_roi_calls(self) -> int:
        return super().actual_roi_calls

    @property
    def actual_roi_calls(self) -> int:
        return self.alignment_roi_calls + self.roster_roi_calls

    @property
    def roster_roi_limit(self) -> int:
        return max(0, self.hard_limit - self.normal_limit)

    def can_consume(self, roi_calls: int, *, degraded: bool = False) -> bool:
        # P2 Reload（spec §7.2）：默认不启用硬额度拦截，仅保留计数。
        if not self.enforce:
            return True
        # 名单总数另有 hard-normal 上限，原正常对齐配额不会被名单抵扣。
        alignment_limit = self.hard_limit if degraded else self.normal_limit
        allowed = (
            self.alignment_roi_calls + roi_calls <= alignment_limit
            and self.actual_roi_calls + roi_calls <= self.hard_limit
        )
        if not allowed:
            self.budget_exhausted = True
        return allowed

    def can_consume_roster(self, roi_calls: int, *, active_alignment_reserve: int) -> bool:
        if not self.enforce:
            return True
        reserved = self.reserved_alignment_roi_calls + max(0, active_alignment_reserve)
        allowed = (
            self.roster_roi_calls + roi_calls <= self.roster_roi_limit
            and self.actual_roi_calls + roi_calls + reserved <= self.normal_limit
        )
        if not allowed:
            self.roster_budget_exhausted = True
        return allowed

    def consume_roster(self, *, variant_calls: int) -> None:
        self.roster_roi_calls += 1
        self.roster_variant_inference_calls += int(variant_calls)
        self.variant_inference_calls += int(variant_calls)

    def summary(self) -> dict:
        summary = super().summary()
        summary.update({
            "alignment_roi_calls": self.alignment_roi_calls,
            "roster_roi_calls": self.roster_roi_calls,
            "roster_roi_limit": self.roster_roi_limit,
            "roster_variant_inference_calls": self.roster_variant_inference_calls,
            "roster_budget_exhausted": self.roster_budget_exhausted,
            "reserved_alignment_roi_calls": self.reserved_alignment_roi_calls,
        })
        return summary


def _name_key(text: str) -> str:
    return "".join(char for char in text.casefold() if char.isalnum())


def _readable_name(raw_text: str) -> str:
    text = " ".join(str(raw_text or "").split())
    if not text or len(text) > 80 or any(char in text for char in "$€¥%:|/"):
        return ""
    words = text.split()
    # 只去掉 OCR 同行读出的独立数字，不拆改昵称里的数字，也不借 DEM 补名字。
    while words and re.fullmatch(r"\d+(?:\.\d+)?", words[0]):
        words.pop(0)
    while words and re.fullmatch(r"\d+(?:\.\d+)?", words[-1]):
        words.pop()
    name = " ".join(words)
    key = _name_key(name)
    if len(key) < 2 or not any(char.isalpha() for char in key):
        return ""
    if key in _HUD_TEXT_LABELS or any(_name_key(word) in _HUD_TEXT_LABELS for word in words):
        return ""
    return name


def _player_hud_regions(background: dict, frame_shape) -> list[dict]:
    """标注定义为每侧整组五卡；重复框不能扩充为额外选手槽位。"""
    height, width = frame_shape[:2]
    selected: dict[str, dict] = {}
    for region in background.get("player_hud_groups", []) or []:
        if not isinstance(region, dict):
            continue
        label = str(region.get("label", ""))
        if label not in {"left_player_hud_group", "right_player_hud_group", "player_hud_group_unknown"}:
            continue
        try:
            box = clip_box(region.get("box", []), width, height)
            confidence = float(region.get("confidence", 0.0))
        except (TypeError, ValueError, OverflowError):
            continue
        if not math.isfinite(confidence):
            continue
        side = screen_side_for_label(label)
        if side == "unknown":
            side = "left" if (box[0] + box[2]) / 2 < width / 2 else "right"
        if side not in selected or confidence > float(selected[side]["confidence"]):
            selected[side] = {**region, "box": box, "screen_side": side, "confidence": confidence}
    if set(selected) != {"left", "right"}:
        return []
    left, right = selected["left"]["box"], selected["right"]["box"]
    if min(left[2], right[2]) > max(left[0], right[0]) and min(left[3], right[3]) > max(left[1], right[1]):
        return []
    return [selected["left"], selected["right"]]


def _group_name_slots(candidate: dict, *, horizontal: bool, min_confidence: float) -> list[dict]:
    slots: list[dict[str, dict]] = [{} for _ in range(_PLAYERS_PER_GROUP)]
    axis = 0 if horizontal else 1
    for line in candidate.get("lines", []):
        name = _readable_name(line.get("raw_text", ""))
        confidence = float(line.get("confidence", 0.0))
        if not name or confidence < min_confidence:
            continue
        box = line["box"]
        start, end = float(box[axis]), float(box[axis + 2])
        slot = int((start + end) / 2 * _PLAYERS_PER_GROUP)
        if not 0 <= slot < _PLAYERS_PER_GROUP:
            continue
        # 跨卡片的合并 OCR 行不能算某一个槽位，更不能拆成多个凭空的选手。
        if start < slot / _PLAYERS_PER_GROUP or end > (slot + 1) / _PLAYERS_PER_GROUP:
            continue
        key = _name_key(name)
        previous = slots[slot].get(key)
        if previous is None or confidence > previous["ocr_confidence"]:
            slots[slot][key] = {"slot_index": slot, "name": name, "ocr_confidence": confidence}
    # 同槽位有多条不同的姓名候选时不猜；装备/昵称无法区分则等下一张采样帧。
    return [next(iter(names.values())) for names in slots if len(names) == 1]


def _read_side_slots(frame, region: dict, *, padding: int, min_confidence: float) -> dict:
    """单侧名单读取（spec v2 §4.6）：某变体读齐五个不同槽位且置信度达标即
    停止该侧剩余变体；失败或未达标时保留全部候选由调用方选最完整者。"""
    engine = get_ocr_engine()
    if engine is None:
        return {"candidates": [], "variant_inference_calls": 0, "early_stopped": False,
                "attempts": [], "crop_box": None, "line_coordinates": None}
    crop = crop_frame(frame, region.get("box", []), padding=padding)
    # 早停分槽与 observe_frame 的整组读数用同一横竖轴判断：每侧五卡竖排时
    # 槽位沿 y 轴划分，硬编码 horizontal 会让早停永远凑不齐五槽。
    group_box = region.get("box", [0, 0, 0, 0])
    horizontal = float(group_box[2]) - float(group_box[0]) >= float(group_box[3]) - float(group_box[1])
    candidates: list[dict] = []
    calls = 0
    # 框框表：名单通道不走两个 OCR 入口，逐次引擎调用在这里自己留档（空串与
    # 异常也成行）。行框坐标是「送进引擎的那张变体图」内的归一化坐标。
    attempts: list[dict] = []
    try:
        crop_box = [int(v) for v in clip_box(group_box, frame.shape[1], frame.shape[0],
                                            padding=padding)]
    except (TypeError, ValueError):
        crop_box = None
    line_coordinates = {
        "line_box": "normalized_in_engine_input_image",
        "input_box": "frame_pixels_passed_region",
        "crop_box": "frame_pixels_actual_crop" if crop_box is not None else "unknown",
        "transform": "line_box_is_normalized_to_actual_crop_image",
    }
    for variant_name, image in iter_ocr_variants(crop):
        calls += 1
        try:
            result = engine(image)
        except Exception as exc:
            attempts.append({
                "variant": variant_name, "raw_text": "", "confidence": 0.0,
                "engine": f"unavailable:{type(exc).__name__}", "parse_status": "engine_error",
                "lines": [], "input_box": [float(v) for v in group_box],
                "crop_box": crop_box, "coordinates": line_coordinates,
            })
            continue
        lines = []
        texts: list[str] = []
        scores: list[float] = []
        for item in result.lines or []:
            if not isinstance(item, (list, tuple)) or len(item) < 2:
                continue
            text = str(item[1] or "").strip()
            if not text:
                continue
            texts.append(text)
            try:
                scores.append(float(item[2]))
            except (IndexError, TypeError, ValueError):
                scores.append(0.5)
            try:
                height, width = image.shape[:2]
                xs = [float(p[0]) / width for p in item[0]]
                ys = [float(p[1]) / height for p in item[0]]
                lines.append({
                    "raw_text": text, "confidence": float(item[2]),
                    "box": [min(xs), min(ys), max(xs), max(ys)],
                })
            except (IndexError, TypeError, ValueError, ZeroDivisionError):
                continue
        name_lines = [
            line for line in lines
            if _readable_name(line.get("raw_text", ""))
            and float(line.get("confidence", 0.0)) >= min_confidence
        ]
        candidate = {
            "raw_text": " ".join(texts).strip(),
            "confidence": round(sum(scores) / len(scores), 3) if scores else 0.0,
            "variant": variant_name, "lines": lines, "name_lines": name_lines,
        }
        candidates.append(candidate)
        attempts.append({
            "variant": variant_name, "raw_text": candidate["raw_text"],
            "confidence": candidate["confidence"], "engine": result.engine,
            "parse_status": "parsed" if candidate["raw_text"] else "ocr_empty",
            "lines": lines, "input_box": [float(v) for v in group_box],
            "crop_box": crop_box, "coordinates": line_coordinates,
        })
        slots = _group_name_slots(candidate, horizontal=horizontal, min_confidence=min_confidence)
        distinct = {_name_key(item["name"]) for item in slots}
        if len(slots) >= _PLAYERS_PER_GROUP and len(distinct) >= _PLAYERS_PER_GROUP:
            return {"candidates": candidates, "variant_inference_calls": calls, "early_stopped": True,
                    "attempts": attempts, "crop_box": crop_box,
                    "line_coordinates": line_coordinates}
    return {"candidates": candidates, "variant_inference_calls": calls, "early_stopped": False,
            "attempts": attempts, "crop_box": crop_box,
            "line_coordinates": line_coordinates}


class RoundRosterCheck:
    """只在首张完整十槽帧匹配一次；未读全或预算不足都不判外场。"""

    def __init__(self, demo: DemoQuery, *, video_round_no: int, demo_round_no: int) -> None:
        self.demo = demo
        self.demo_roster_available = len({
            _name_key(name) for _, name in demo.roster_names() if _name_key(name)
        }) >= _ROSTER_SIZE
        self.diagnostic = {
            "type": "roster_check", "video_round_no": video_round_no,
            "demo_round_no": demo_round_no, "status": "not_checked",
            "completion_status": "incomplete", "reason": "incomplete",
            "sampled_frames": 0, "attempted_frames": 0,
            "last_frame_time_sec": None, "complete_frame_time_sec": None,
            "last_frame_status": "not_sampled", "last_readable_slot_count": 0,
            "last_names": [], "names": [], "low_match_count": None,
            "match_score_threshold": _MATCH_SCORE_THRESHOLD,
            "foreign_low_match_count": _FOREIGN_LOW_MATCH_COUNT,
            "roi_calls": 0, "variant_inference_calls": 0,
            "budget_exhausted_frames": 0,
        }

    @property
    def checked(self) -> bool:
        return self.diagnostic["completion_status"] == "complete"

    @property
    def foreign_match(self) -> bool:
        return self.diagnostic["status"] == "foreign_match"

    def observe_frame(
        self, frame, background: dict | None, *, video_time: float,
        budget: RosterOcrBudget, padding: int, min_confidence: float,
        active_alignment_reserve: int,
    ) -> None:
        if self.checked:
            return
        diagnostic = self.diagnostic
        diagnostic["sampled_frames"] += 1
        diagnostic["last_frame_time_sec"] = round(float(video_time), 3)
        diagnostic["last_names"] = []
        diagnostic["last_readable_slot_count"] = 0
        if not self.demo_roster_available:
            diagnostic["last_frame_status"] = "demo_roster_incomplete"
            return
        if frame is None:
            diagnostic["last_frame_status"] = "decode_failed"
            return
        regions = _player_hud_regions(background or {}, frame.shape)
        if len(regions) != 2:
            diagnostic["last_frame_status"] = "incomplete_hud_regions"
            return
        # 两侧原子准入；读到半队之后不能因预算不足把另外五个空槽当低匹配。
        if not budget.can_consume_roster(len(regions), active_alignment_reserve=active_alignment_reserve):
            diagnostic["last_frame_status"] = "budget_exhausted"
            diagnostic["budget_exhausted_frames"] += 1
            return
        diagnostic["attempted_frames"] += 1
        names = []
        side_readings: dict[str, dict] = {}
        # 框框表：本帧逐侧逐次引擎调用明细，交给调度层写 ocr_reads。
        read_attempts: list[dict] = []
        for region in regions:
            reading = _read_side_slots(frame, region, padding=padding, min_confidence=min_confidence)
            variant_calls = int(reading.get("variant_inference_calls", 0))
            budget.consume_roster(variant_calls=variant_calls)
            diagnostic["roi_calls"] += 1
            diagnostic["variant_inference_calls"] += variant_calls
            side_attempts = reading.get("attempts") or []
            for attempt in side_attempts:
                read_attempts.append({**attempt, "screen_side": region.get("screen_side", "")})
            if not side_attempts:
                # 引擎不可用或未产出变体：仍记一行，避免该侧调用在账里凭空消失。
                read_attempts.append({
                    "variant": "none", "raw_text": "", "confidence": 0.0,
                    "engine": "no_engine_or_no_variant", "parse_status": "not_scheduled",
                    "lines": [], "input_box": [float(v) for v in region.get("box", [])],
                    "crop_box": None, "coordinates": None,
                    "screen_side": region.get("screen_side", ""),
                })
            diagnostic["last_frame_attempts"] = list(read_attempts)
            box = region["box"]
            horizontal = box[2] - box[0] >= box[3] - box[1]
            candidate_list = reading.get("candidates", [])
            candidates = [
                _group_name_slots(candidate, horizontal=horizontal, min_confidence=min_confidence)
                for candidate in candidate_list
            ]
            # 每侧选一个变体的整组读数，不跨帧、跨变体拼凑缺失的槽位。
            best_index = max(
                range(len(candidates)),
                key=lambda index: (
                    len({_name_key(item["name"]) for item in candidates[index]}),
                    sum(item["ocr_confidence"] for item in candidates[index]),
                ),
                default=-1,
            )
            selected = candidates[best_index] if best_index >= 0 else []
            side_readings[str(region.get("screen_side", ""))] = {
                "region": region, "candidates": candidate_list, "best_index": best_index,
            }
            for item in selected:
                names.append({
                    "slot": f'{region["screen_side"]}_{item["slot_index"] + 1}',
                    "name": item["name"], "ocr_confidence": item["ocr_confidence"],
                })
        diagnostic["last_names"] = names
        diagnostic["last_readable_slot_count"] = len(names)
        if len(names) != _ROSTER_SIZE or len({item["slot"] for item in names}) != _ROSTER_SIZE:
            diagnostic["last_frame_status"] = "incomplete_names"
            return
        if len({_name_key(item["name"]) for item in names}) != _ROSTER_SIZE:
            diagnostic["last_frame_status"] = "duplicate_names"
            return
        matched_names = []
        for item in names:
            matched = self.demo.match_player(item["name"])
            matched_names.append({
                **item, "matched_name": matched.name, "matched_steamid": matched.steamid,
                "match_score": float(matched.score),
            })
        low_match_count = sum(item["match_score"] < _MATCH_SCORE_THRESHOLD for item in matched_names)
        foreign = low_match_count >= _FOREIGN_LOW_MATCH_COUNT
        diagnostic.update({
            "status": "foreign_match" if foreign else "passed",
            "completion_status": "complete",
            "reason": "at_least_seven_low_matches" if foreign else "fewer_than_seven_low_matches",
            "last_frame_status": "complete",
            "complete_frame_time_sec": round(float(video_time), 3),
            "names": matched_names, "low_match_count": low_match_count,
        })
        # 姓名子区（spec v2 §4.2）：成功读数的姓名行并集框，换算回原始画面坐标，
        # 供观察器做"姓名区变化→重核验"的内容比较；不算整张选手卡的动画。
        side_boxes: dict[str, list] = {}
        name_boxes: dict[str, list] = {}
        for side, reading in side_readings.items():
            region = reading["region"]
            side_boxes[side] = [float(v) for v in region.get("box", [])]
            best_index = reading["best_index"]
            if not (0 <= best_index < len(reading["candidates"])):
                continue
            name_lines = reading["candidates"][best_index].get("name_lines") or []
            if not name_lines:
                continue
            try:
                gx0, gy0, gx1, gy1 = (float(v) for v in region.get("box", []))
                gw, gh = max(1.0, gx1 - gx0), max(1.0, gy1 - gy0)
                union = [min(float(l["box"][0]) for l in name_lines),
                         min(float(l["box"][1]) for l in name_lines),
                         max(float(l["box"][2]) for l in name_lines),
                         max(float(l["box"][3]) for l in name_lines)]
                name_boxes[side] = [
                    gx0 + union[0] * gw, gy0 + union[1] * gh,
                    gx0 + union[2] * gw, gy0 + union[3] * gh,
                ]
            except (KeyError, TypeError, ValueError):
                continue
        diagnostic["side_region_boxes"] = side_boxes
        diagnostic["name_region_boxes"] = name_boxes
