"""自动线比分通道：比分与 cluster 补充来源的读取、补读、预算、watcher 与共识。

本文件属自动线（实验性、不稳定），手工线不经过这里。

`SegmentObserver` 把比分通道当可选协作者：自动线构造 `ScoreChannel` 传进来，
手工线传 `None`——此时观察器不读比分、不构造 cluster 读取器、`score_obs` 恒为
`None`。共享层只保留读取几何（`ocr_core._score_regions` 等）：计时框回退与 Round
邻框定位两条线都要用，不随本文件搬走。

读取、补读、预算、watcher 与共识在本文件；逐秒观测与观测结构在
observation_sampling，OCR 引擎/区域几何在 ocr_core，文本解析在 hud_ocr。
宿主共享状态（帧内存、补读取帧、HUD 调用总账、读源引用工厂）仍由观察器持有，
本类在「宿主契约」一节委托给宿主。
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from collections import deque
from copy import deepcopy

from sbmachine.perception.ocr_core import (
    _engine_label,
    _first_timer_region,
    _get_rapid_ocr,
    _join_ocr_lines,
    _positioned_ocr_lines,
    _regions_by_type,
    _score_regions,
    _shrink_for_ocr,
)
from sbmachine.perception.observation_sampling import (
    RegionWatcher,
    _backoff_next,
    _global_round_reading_usable,
    _merge_read_refs,
    _round_reading_usable,
)


def _ocr_import_error():
    """取回共享 OCR 引擎的装配异常；不跨模块导私有状态也可保留真实原因。"""
    from sbmachine.perception import ocr_core

    return ocr_core._ENGINE_IMPORT_ERROR


# 每个采样时刻的 HUD 引擎调用上限：老 timer/Round、同帧变体、补读、以及
# 补充 Round 来源共用这一份余额，不各开一份（账本 `_hud_spent_by_sec` 在观察器）。
_HUD_CALLS_PER_MOMENT = 4


# ── 比分选行与扩边的几何常量 ───────────────────────────────────────────

# 比分框内上下两行的语义（furia-m3 实测）：上排是队伍得分（y 约占框高 0~55%，
# 如 51~104 的框内得分在 y≈52~83），下排 "First to 16"/"Round N" 是赛制与阶段
# 文本（y≈84~99）。只按整块比分框校验时，下行的 "16" 会被当成上排得分，故得分
# 行带只取框高上部 60%，上下两排都能完整落入各自带内。
_SCORE_VALUE_ROW = (0.0, 0.60)
# 比分侧专用的大留白画布：RapidOCR 对紧贴图边的粗体比分数字会整行漏检
# （furia-m3 右框 "12" 在默认 10px 留白下读不到，24px 留白可稳定读出）。
_SCORE_CANVAS_PADDING = 24
# 纵向加宽：横向已按当帧邻框钳制，纵向仍需覆盖细字形的上下出框部分
# （furia-m3 加时帧 "13" 顶部贴框沿，纵向不扩时右框会退回单字 "3"）。
_SCORE_VERTICAL_RATIO = 0.12
# 有效扩边复核档：只有比分专用大留白（24px）能把紧贴框沿的两位数读全，
# 普通留白档会把 "13" 稳定读成 "3"，不构成有效复核（furia-m3 实测）。
_WIDEN_REVIEW_METHODS = frozenset({"wide_canvas"})


# ── 比分单侧解析 ─────────────────────────────────────────────────

def _normalize_score_digit(raw_text: object) -> str:
    text = re.sub(r"\s+", "", str(raw_text or ""))
    # 比分框只保留既有的 1 形近字修正，不把符号强解成数字。
    return "1" if text in {"I", "i", "L", "l"} else text


def parse_score_side(raw_text: object, *, confidence: float, roi_source: str, max_value: int = 30) -> dict:
    """Strictly parse one score box without extracting digits from longer text."""
    raw = str(raw_text or "").strip()
    normalized = _normalize_score_digit(raw)
    parsed = bool(re.fullmatch(r"\d{1,2}", normalized))
    value = int(normalized) if parsed else None
    if value is not None and not 0 <= value <= int(max_value):
        value, parsed = None, False
    return {
        "value": value, "raw_text": raw, "normalized": normalized,
        "ocr_confidence": float(confidence or 0.0), "roi_source": roi_source,
        "parse_status": "parsed" if parsed else ("ocr_empty" if not raw else "parse_rejected"),
    }


# ── 比分两票制共识 ────────────────────────────────────────────────

class ScorePairConsensus:
    """比分两票制（spec v2 §4.4）：最近最多五次不同采样点的实际完整双侧读取，
    最高票唯一且至少两票即采用；两票对两票继续读；新画面换比分后开新窗口。

    内容复用不投票；同一帧的增强变体与补读只修订该帧的一票。
    失败或单侧读数保留原文，不拼成完整票；来源缺失不补造共识证据。
    """

    def __init__(self, window: int = 5, min_votes: int | None = None) -> None:
        self.window = max(2, int(window))
        self.min_votes = int(min_votes) if min_votes is not None else 2
        self._items: deque[dict] = deque(maxlen=self.window)
        self.adopted: tuple[int, int] | None = None
        self.adopted_votes: int = 0
        self.window_closed: bool = False
        self._reopened_after_close: bool = False
        self._consensus_evidence: dict | None = None
        self._window_origin = "initial"

    @staticmethod
    def _vote_sources(observation: dict, pair: tuple[int, int], frame_sec: float) -> tuple[tuple[str, ...], list[dict]]:
        refs: dict[str, dict] = {}
        selected_ids: list[str] = []
        for side, value in zip(("left", "right"), pair):
            parsed = observation.get(side) or {}
            side_refs = parsed.get("read_refs") or [ref for ref in observation.get("read_refs") or []
                                                     if isinstance(ref, dict) and ref.get("channel") == f"score_{side}"]
            selected = []
            for ref in side_refs:
                if not isinstance(ref, dict) or not ref.get("read_id") or ref.get("is_reused"):
                    continue
                try:
                    same_frame = round(float(ref["frame_sec"]), 5) == frame_sec
                except (KeyError, TypeError, ValueError):
                    continue
                if not same_frame or ref.get("channel") != f"score_{side}":
                    continue
                refs[str(ref["read_id"])] = deepcopy(ref)
                raw_ref = ref.get("raw_ref")
                if (isinstance(raw_ref, dict) and raw_ref.get("crop_box") is not None
                        and isinstance(raw_ref.get("region"), dict) and isinstance(raw_ref.get("lines"), list)
                        and raw_ref.get("recognition_path") and raw_ref.get("variant") is not None
                        and raw_ref.get("selected_for_value", True)
                        and ref.get("parsed_value") == value and ref.get("parse_status") == "parsed"):
                    selected.append(str(ref["read_id"]))
            if not selected:
                return (), []
            selected_ids.extend(selected)
        return tuple(dict.fromkeys(selected_ids)), list(refs.values())

    def _freeze_evidence(self, pair: tuple[int, int]) -> None:
        winners = [item for item in self._items if item["pair"] == pair]
        if not winners or any(not item.get("vote_read_ids") for item in winners):
            self._consensus_evidence = None
            return
        vote_read_ids = tuple(dict.fromkeys(read_id for item in winners for read_id in item["vote_read_ids"]))
        vote_frame_secs = tuple(sec for item in winners for sec in item["vote_frame_secs"])
        refs = {ref["read_id"]: deepcopy(ref) for item in winners for ref in item["read_refs"]}
        identity = {"pair": pair, "vote_read_ids": vote_read_ids, "vote_frame_secs": vote_frame_secs,
                    "window_origin": self._window_origin}
        consensus_id = "score_consensus:" + hashlib.sha256(json.dumps(
            identity, sort_keys=True, separators=(",", ":"),
        ).encode("utf-8")).hexdigest()
        self._consensus_evidence = {
            "consensus_id": consensus_id, "pair": pair,
            "vote_read_ids": vote_read_ids, "vote_frame_secs": vote_frame_secs,
            "read_refs": list(refs.values()), "evidence_at": max(vote_frame_secs),
            "window_origin": self._window_origin,
        }

    def evidence_snapshot(self) -> dict | None:
        """返回首次采用时冻结的真实获胜票；后续 adopted/复用不补票。"""
        return deepcopy(self._consensus_evidence)

    def update(self, observation: dict) -> dict:
        result = dict(observation)
        left = observation.get("left") if isinstance(observation.get("left"), dict) else None
        right = observation.get("right") if isinstance(observation.get("right"), dict) else None
        if left is None or right is None or left.get("value") is None or right.get("value") is None:
            result["pair_status"] = result.get("pair_status", "incomplete")
            return result
        if observation.get("reused") or left.get("reused") or right.get("reused"):
            # T1.7：内容复用不构成新票——已采纳的共识继续引用（原帧时间不变）；
            # 新共识必须由独立完整双侧帧在原有限确认窗口内达成。
            pair = (int(left["value"]), int(right["value"]))
            result["reused"] = True
            if self.adopted is not None and pair == self.adopted:
                result["pair_status"] = "accepted_for_alignment"
                result["pair_votes"] = self.adopted_votes
            else:
                result["pair_status"] = "pending_votes"
            return result
        pair = (int(left["value"]), int(right["value"]))
        if self.window_closed and self.adopted is None and not self._reopened_after_close:
            # D8：关窗后的第一份完整读清旧票并重开积累；后续独立完整票继续
            # 入窗，两票制才能重新达成（此前每份读都清空，采纳永不成立）。
            self._items.clear()
            self._consensus_evidence = None
            self._window_origin = "reopened_after_close"
            self._reopened_after_close = True
        if self.adopted is not None and pair != self.adopted:
            # 新画面已换比分：旧局票数不能压住新值，重开窗口。
            self._items.clear()
            self.adopted = None
            self.adopted_votes = 0
            self._consensus_evidence = None
            self._window_origin = "score_changed"
            self.window_closed = False
            self._reopened_after_close = False
        if self.adopted is not None:
            result["pair_status"] = "accepted_for_alignment"
            result["pair_votes"] = self.adopted_votes
            return result
        confidence = (
            float(left.get("ocr_confidence", 0.0)) + float(right.get("ocr_confidence", 0.0))
        ) / 2.0
        frame_sec = round(float(observation.get("frame_video_sec", observation.get("video_time", 0.0))), 5)
        self._items = deque((item for item in self._items if item["frame_sec"] != frame_sec), maxlen=self.window)
        vote_read_ids, read_refs = self._vote_sources(observation, pair, frame_sec)
        vote_frame_secs = tuple(sorted({float(ref["frame_sec"]) for ref in read_refs
                                        if ref["read_id"] in vote_read_ids}))
        self._items.append({"pair": pair, "confidence": confidence, "frame_sec": frame_sec,
                            "vote_read_ids": vote_read_ids, "vote_frame_secs": vote_frame_secs,
                            "read_refs": read_refs})
        votes: dict[tuple[int, int], int] = {}
        weights: dict[tuple[int, int], float] = {}
        for item in self._items:
            votes[item["pair"]] = votes.get(item["pair"], 0) + 1
            weights[item["pair"]] = weights.get(item["pair"], 0.0) + item["confidence"]
        ranked = sorted(votes, key=lambda p: (votes[p], weights[p], p), reverse=True)
        top = ranked[0]
        tied = len(ranked) > 1 and votes[ranked[1]] == votes[top]
        if not tied and votes[top] >= self.min_votes:
            self.adopted = top
            self.adopted_votes = votes[top]
            self.window_closed = True
            self._reopened_after_close = False
            self._freeze_evidence(top)
            result["pair_status"] = "accepted_for_alignment"
            result["pair_votes"] = votes[top]
            return result
        if len(self._items) >= self.window:
            # 五次仍冲突：结束本轮密读，保留候选等待新内容或强制请求。
            self.window_closed = True
            result["pair_status"] = "conflict"
            return result
        result["pair_status"] = "pending_votes"
        return result

    def needs_confirmation(self) -> bool:
        """确认窗口未闭合：即使图像没变也要安排下一秒真实读取。"""
        return self.adopted is None and not self.window_closed
    def force_close(self) -> None:
        """密读上限到点仍凑不齐完整票（如单侧长期读不出）：结束本轮密读，
        保留候选；内容变化、强制请求或定期复核会再次打开。"""
        self.window_closed = True
        self._reopened_after_close = False

    def reset(self) -> None:
        self._items.clear()
        self.adopted = None
        self.adopted_votes = 0
        self._consensus_evidence = None
        self._window_origin = "reset"
        self.window_closed = False
        self._reopened_after_close = False


# ── 有界读数与行级选行 ──────────────────────────────────────────────

def _expand_box(box, frame_shape, *, h_ratio=0.10, v_ratio=0.08, min_px=2, max_px=8):
    """适度扩边：横向约 10%、纵向约 8%，单边限制在 2～8 原图像素（spec v2 §4.3）。"""
    height, width = frame_shape[:2]
    x0, y0, x1, y1 = (float(v) for v in box)
    w, h = max(1.0, x1 - x0), max(1.0, y1 - y0)
    dx = min(max_px, max(min_px, int(round(w * h_ratio / 2.0))))
    dy = min(max_px, max(min_px, int(round(h * v_ratio / 2.0))))
    return [max(0, int(x0) - dx), max(0, int(y0) - dy), min(width, int(x1) + dx), min(height, int(y1) + dy)]


def read_small_text(
    frame,
    box,
    *,
    min_confidence: float,
    parse_fn,
    method_cache: dict | None = None,
    cache_key: str = "",
    max_calls: int = 4,
    canvas_height: int = 96,
    canvas_padding: int = 10,
    full_retry: bool = True,
    keep_line_boxes: bool = False,
    line_observer=None,
    wide_canvas_padding: int = 0,
    neighbor_regions: dict | None = None,
) -> dict:
    """有界读数（spec v2 §4.3）：保留引擎，修改调用输入。

    比分通道传 ``keep_line_boxes=True`` 让每个变体都留行框，并用
    ``line_observer(lines)`` 拿到「当前变体的行框」做位置校验——观测必须在
    早停判定之前发生，否则 parse_fn 只能看到上一变体的行框。

    顺序：上次成功方式（若有）→ 原始 ROI → 留白画布（高 96、四周约 10 像素
    留白、边缘背景色）→ 按需灰度/对比度/阈值变体。每个时间点、每侧最多
    ``max_calls`` 次引擎调用（含首轮）。早停以 ``parse_fn(text, confidence)``
    （通道最终解析规则）为准；成功方式写入 ``method_cache`` 供当前布局复用。

    早停完全由通道的 ``parse_fn(text, confidence, variant)`` 决定：它可以选择在
    「可采纳但还不能定案」的结果上返回 False，让本入口继续跑预算内已有的不同
    档位，最终由调用方用统一行级规则择优。``variant`` 是当前这次调用的档位
    上下文（``method``/``mode``、``expanded`` 是否扩边档、``widen_tried`` 本次
    是否已跑过扩边档），比分侧据此决定单位数要不要等扩边复核。

    返回的 ``lines`` 已换算回原始画面坐标——扩边、缩放、留白后的画布坐标
    不冒充原 HUD 坐标。投影按该档位的**实际输入几何**算：直读档（crop）用传入
    框，留白画布档（canvas/wide_canvas）用微扩后的来源框，两者不同不可互换。
    """
    import cv2
    import numpy as np

    ocr_engine = _get_rapid_ocr()
    height, width = frame.shape[:2]
    if ocr_engine is None:
        raise RuntimeError("P2 OCR 引擎不可用，请检查 RapidOCR 依赖与模型") from _ocr_import_error()

    def _clip(candidate):
        cx0, cy0, cx1, cy1 = (int(round(max(0.0, float(v)))) for v in candidate)
        return [cx0, cy0, min(width, max(cx1, cx0 + 1)), min(height, max(cy1, cy0 + 1))]

    x0, y0, x1, y1 = _clip(box or [0, 0, 0, 0])
    crop = _shrink_for_ocr(frame[y0:y1, x0:x1])
    base_geometry = [x0, y0, x1, y1]

    cached_method = str((method_cache or {}).get(cache_key, "")) if cache_key else ""
    wide_canvas_padding = max(int(canvas_padding), int(wide_canvas_padding or 0))

    # 留白画布的来源裁剪：传入框经 _expand_box 的微扩（每边 2～8 原图像素，
    # spec v2 §4.3 第 2 条），只在加留白时使用；档 0 的直读裁剪仍是传入框本身。
    # 微扩的内缘由当帧邻框现算钳制（_clamp_score_widen），缺邻框就保留比例上限。
    expanded_box = _clamp_score_widen(base_geometry, frame.shape, neighbor_regions)

    def _geometry_for(mode_name: str):
        # 引擎输入的几何：直读档（mode="crop"）送进引擎的就是传入框的裁剪，
        # 行框投影与实际裁剪都必须是 base_geometry；留白画布档
        # （mode="canvas"/"wide_canvas"）的来源裁剪才是微扩后的 expanded_box。
        # 两者混用会把行框按扩边量整段错位，也会让 crop_box 记成没裁过的框。
        return base_geometry if mode_name == "crop" else expanded_box

    def _source_for(geometry):
        return frame[geometry[1]:geometry[3], geometry[0]:geometry[2]]

    def _padded_canvas(geometry, padding: int):
        # 扩边留白画布：缩放后的裁剪贴边放在更高阶的上下文里留白，留白用边缘
        # 背景色填充——RapidOCR 的检测对**紧贴图边的文字**会漏检（furia-m3
        # 比分框内的 "12" 在 padding=10 时被整行跳过），留白是读全比分的前提。
        source = _source_for(geometry)
        if source.size == 0:
            return None
        scale = canvas_height / max(1.0, float(source.shape[0]))
        scaled = cv2.resize(source, (max(1, int(round(source.shape[1] * scale))), canvas_height),
                            interpolation=cv2.INTER_CUBIC)
        border = np.concatenate([
            source[0, :, :], source[-1, :, :], source[:, 0, :], source[:, -1, :]
        ], axis=0)
        fill = tuple(int(v) for v in border.mean(axis=0))
        canvas_image = np.full((canvas_height + 2 * padding, scaled.shape[1] + 2 * padding, 3),
                               fill, dtype=np.uint8)
        canvas_image[padding:padding + canvas_height,
                     padding:padding + scaled.shape[1]] = scaled
        return canvas_image

    # 两张画布：普通留白与比分专用大留白，来源都是上面的微扩裁剪。
    canvas = wide_canvas = None
    try:
        canvas = _padded_canvas(expanded_box, int(canvas_padding))
        if wide_canvas_padding > int(canvas_padding):
            wide_canvas = _padded_canvas(expanded_box, wide_canvas_padding)
    except Exception:
        canvas = None
        wide_canvas = None

    def _convert_lines(result, image_shape, mode_name, geometry):
        # 画布/缩放/留白后的行框换算回原始画面坐标——不冒充原 HUD 坐标。
        gx0, gy0, gx1, gy1 = geometry
        local_scale = canvas_height / max(1.0, float(gy1 - gy0))
        converted = []
        for line in _positioned_ocr_lines(result.lines, image_shape):
            if not line.get("box"):
                continue
            nx0, ny0, nx1, ny1 = line["box"]
            if mode_name == "crop":
                fx0, fy0 = gx0 + nx0 * (gx1 - gx0), gy0 + ny0 * (gy1 - gy0)
                fx1, fy1 = gx0 + nx1 * (gx1 - gx0), gy0 + ny1 * (gy1 - gy0)
            else:
                cw, ch = image_shape[1], image_shape[0]
                pad = canvas_padding if mode_name == "canvas" else wide_canvas_padding
                fx0 = gx0 + (nx0 * cw - pad) / max(1e-6, local_scale)
                fy0 = gy0 + (ny0 * ch - pad) / max(1e-6, local_scale)
                fx1 = gx0 + (nx1 * cw - pad) / max(1e-6, local_scale)
                fy1 = gy0 + (ny1 * ch - pad) / max(1e-6, local_scale)
            converted.append({"raw_text": line["raw_text"], "confidence": line["confidence"],
                              "box": [fx0, fy0, fx1, fy1],
                              "crop_box": [int(v) for v in geometry]})
        return converted

    def _base_images():
        # 有界读数（spec v2 §4.3）：每侧每次最多 max_calls 次引擎调用——
        # 缓存方式与后续固定方案重名时去重，不浪费调用额度。
        plans: list[tuple[str, object]] = []
        seen: set[str] = set()

        def add(name: str, kind) -> None:
            if name == "expanded_canvas" and canvas is None:
                return
            if name == "wide_canvas" and wide_canvas is None:
                return
            if name in seen:
                return
            seen.add(name)
            plans.append((name, kind))

        # 两级重试（spec v2 §4.3 第 4 条）：普通重试只用已选首轮方式；
        # 完整重试才按需扩边、留白与灰度/对比度/阈值变体。
        if cached_method:
            add(cached_method, None)
        if full_retry:
            add("original", None)
            add("expanded_canvas", None)
            add("wide_canvas", None)
            add("gray", "gray")
            add("clahe", "clahe")
            add("threshold", "threshold")
        elif not cached_method:
            add("original", None)
        return plans

    attempts: list[dict] = []
    candidates: list[dict] = []
    lines: list[dict] = []
    # 框框表：本入口每次引擎调用逐条留档。行框已由 _convert_lines 换算为全帧
    # 像素坐标；同时记下传入框、实际裁剪框与画布来源框，避免「region 即裁剪框」
    # 的误读。crop_box 记该档位**实际送进引擎的那块裁剪**：直读档即传入框，
    # 留白画布档即微扩来源框。变换链在 coordinates.transform 里写明。
    line_coordinates = {
        "line_box": "frame_pixels_converted",
        "input_box": "frame_pixels_passed_box",
        "crop_box": "frame_pixels_actual_crop",
        "expanded_box": "frame_pixels_canvas_source",
        "transform": "canvas_or_crop_normalized_to_frame_pixels",
    }
    variant_calls = 0
    accepted: dict | None = None
    used_method = "none"
    inference_error = None
    successful_calls = 0
    # 每档实际用的 mode：最终 crop_box 要按**采纳档位**的实际输入几何记，
    # 不能一律当成留白画布的来源框。
    method_modes: dict[str, str] = {}
    # 真正跑完引擎的档位：parse_fn 据此判断扩边档是否已做过复核。
    attempted_methods: set[str] = set()

    for method_name, kind in _base_images():
        # 调用前查余额：任何一次真实推理都要先确认额度，不够就停，不先跑后扣。
        if variant_calls >= max_calls:
            break
        if method_name == "original":
            image, mode = crop, "crop"
        elif method_name == "expanded_canvas":
            if canvas is None:
                continue
            image, mode = canvas, "canvas"
        elif method_name == "wide_canvas":
            if wide_canvas is None:
                continue
            image, mode = wide_canvas, "wide_canvas"
        elif method_name == "gray":
            base = canvas if canvas is not None else crop
            image, mode = cv2.cvtColor(base, cv2.COLOR_BGR2GRAY), "canvas" if canvas is not None else "crop"
        elif method_name == "clahe":
            base = canvas if canvas is not None else crop
            gray = cv2.cvtColor(base, cv2.COLOR_BGR2GRAY) if base.ndim == 3 else base
            image, mode = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray), \
                "canvas" if canvas is not None else "crop"
        else:
            base = canvas if canvas is not None else crop
            gray = cv2.cvtColor(base, cv2.COLOR_BGR2GRAY) if base.ndim == 3 else base
            _, image = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            mode = "canvas" if canvas is not None else "crop"
        method_modes[method_name] = mode
        try:
            variant_calls += 1
            result = ocr_engine(image)
            successful_calls += 1
            text, confidence = _join_ocr_lines(result.lines)
            attempted_methods.add(method_name)
        except Exception as exc:
            inference_error = exc
            attempts.append({"method": method_name, "raw_text": "", "confidence": 0.0,
                             "engine": f"unavailable:{type(exc).__name__}",
                             "parse_status": "engine_error",
                             "input_box": [float(v) for v in base_geometry],
                             "crop_box": [int(v) for v in _geometry_for(mode)],
                             "expanded_box": [int(v) for v in expanded_box],
                             "coordinates": line_coordinates})
            continue
        attempts.append({"method": method_name, "raw_text": text, "confidence": round(float(confidence), 3),
                         "engine": result.engine,
                         "parse_status": "parsed" if text else "ocr_empty",
                         "input_box": [float(v) for v in base_geometry],
                         "crop_box": [int(v) for v in _geometry_for(mode)],
                         "expanded_box": [int(v) for v in expanded_box],
                         "coordinates": line_coordinates})
        if keep_line_boxes or line_observer is not None:
            try:
                # 每个变体都留行框：邻区文本常使整串解析失败，行级救援
                # （_rescue_score_line）需要跨全部变体找独立数字行。
                attempts[-1]["lines"] = _convert_lines(result.lines, image.shape, mode, _geometry_for(mode))
            except Exception:
                attempts[-1]["lines"] = []
        if line_observer is not None:
            try:
                line_observer(attempts[-1].get("lines") or [])
            except Exception:
                pass
        entry = {"text": text, "confidence": confidence, "method": method_name}
        if text:
            candidates.append(entry)
        # 档位上下文随判定一起交给通道：同一段文字出自哪个变体，决定它能不能
        # 定案（比分侧的单位数要等**有效**扩边复核过才收）。
        variant = {"method": method_name, "mode": mode,
                   "review": method_name in _WIDEN_REVIEW_METHODS,
                   "review_tried": bool(attempted_methods & _WIDEN_REVIEW_METHODS)}
        if text and confidence >= float(min_confidence) and parse_fn(text, confidence, variant):
            accepted = entry
            used_method = method_name
            if method_cache is not None and cache_key:
                method_cache[cache_key] = method_name
            try:
                lines = _convert_lines(result.lines, image.shape, mode, _geometry_for(mode))
            except Exception:
                lines = []
            break
    if inference_error is not None and not successful_calls:
        raise RuntimeError("P2 OCR 引擎推理失败") from inference_error
    best = accepted or max(candidates, key=lambda item: (item["confidence"], len(item["text"])),
                           default={"text": "", "confidence": 0.0, "method": used_method})
    # 最终 crop_box 随采纳档位走：都没有可比文本时落到最后执行档的几何。
    best_mode = method_modes.get(str(best.get("method", used_method))) \
        or (mode if method_modes else "crop")
    return {
        "raw_text": best["text"], "confidence": round(float(best["confidence"]), 3),
        "engine": _engine_label(), "variant_inference_calls": variant_calls,
        "attempts": attempts, "lines": lines, "accepted": accepted is not None,
        "method": best.get("method", used_method),
        "crop_box": [int(v) for v in _geometry_for(best_mode)],
        "expanded_box": [int(v) for v in expanded_box],
        "line_coordinates": line_coordinates,
    }


def _frame_side_of(box, frame_shape) -> str:
    """按框在画面中的横向位置判断属于哪一侧；不引入任何绝对坐标。"""
    width = float(frame_shape[1])
    x0, x1 = float(box[0]), float(box[2])
    return "left" if (x0 + x1) / 2.0 < width / 2.0 else "right"


def _score_gap_span(selected_regions: dict, frame_shape) -> tuple[float, float] | None:
    """中央带边界由当帧检出框现算：左框右缘与右框左缘之间的空档。

    只有同一帧里左右两个比分框都检出时才成立；缺一侧就没有邻框可依，
    返回 None，调用方据此不设该栏（绝不退回固定像素带）。
    返回值是开区间 (左框右缘, 右框左缘)；两侧框重叠时同样返回 None。
    """
    left, right = selected_regions.get("left"), selected_regions.get("right")
    if not isinstance(left, dict) or not isinstance(right, dict):
        return None
    try:
        left_box = [float(v) for v in (left.get("box") or [])]
        right_box = [float(v) for v in (right.get("box") or [])]
        left_edge, right_edge = left_box[2], right_box[0]
    except (IndexError, TypeError, ValueError):
        return None
    width = float(frame_shape[1])
    if not (0.0 <= left_edge < right_edge <= width):
        return None
    return (left_edge, right_edge)


def _clamp_score_widen(box, frame_shape, selected_regions: dict | None) -> list[int]:
    """扩边边界由当帧邻框现算：微扩档（每边 2～8 原图像素）的内缘不得越界。

    spec v2 §4.3 第 2 条的微扩本身是**相对量**（``_expand_box`` 按框宽高比例，
    单边钳在 2～8 像素），不构成绝对坐标；这里只额外保证它不扩进同帧邻区：

    1. 同帧中央 timer 邻框存在时，内缘不得越过它的实际外边缘；
    2. 同帧对侧比分框存在时，内缘不得扩入对侧（界线取两框之间的空档中点）。

    两层都缺时原样返回微扩框——此时没有邻框可依，按标准只保留比例上限。
    历史实现用 920/990 绝对像素钳制，已按用户 2026-11-10 裁定拆除。
    """
    height, width = frame_shape[:2]
    expanded = _expand_box([int(max(0, float(v))) for v in (box or [0, 0, 0, 0])], frame_shape)
    if not selected_regions:
        return expanded
    x0, y0, x1, y1 = (int(max(0, float(v))) for v in (box or [0, 0, 0, 0]))
    wx0, wy0, wx1, wy1 = expanded
    side = _frame_side_of([x0, y0, x1, y1], frame_shape)
    other = selected_regions.get("right" if side == "left" else "left")
    try:
        other_box = [float(v) for v in ((other or {}).get("box") or [])]
        other_edge = other_box[0] if side == "left" else other_box[2]
    except (IndexError, TypeError, ValueError):
        other_edge = None
    if other_edge is not None:
        # 对侧比分框：不得扩入其实际覆盖范围，界线取两框之间的空档中点。
        if side == "left":
            wx1 = min(wx1, int(round((float(x1) + other_edge) / 2.0)))
        else:
            wx0 = max(wx0, int(round((float(x0) + other_edge) / 2.0)))
    timer = (selected_regions.get("timer") or {})
    try:
        timer_box = [float(v) for v in (timer.get("box") or [])]
        timer_left, timer_right = timer_box[0], timer_box[2]
    except (IndexError, TypeError, ValueError):
        timer_left = timer_right = None
    if timer_left is not None and timer_right is not None:
        # 同帧 timer 邻框：内缘停在它的实际外边缘，既不侵入也不跨过。
        if side == "left" and timer_left > float(x1):
            wx1 = min(wx1, int(timer_left))
        elif side == "right" and timer_right < float(x0):
            wx0 = max(wx0, int(round(timer_right)))
    wx0 = max(0, min(wx0, x0))
    wx1 = min(width, max(wx1, x1))
    return [wx0, wy0, wx1, wy1]


def _text_matches_score_box(line: dict, original_box: list, row_band=None,
                            gap_span=None) -> bool:
    """行框是否同时满足比分区域的横向邻域与纵向行位置（坐标一律为画面坐标）。

    智能约简：横向仍按原框邻域，纵向除「落在比分框附近」外，还要落在
    ``row_band``（相对比分框高度的区间，见 _SCORE_VALUE_ROW）
    内。默认只要求纵向落在比分框附近，不区分上下排。行框取 ``line_box``（行级选择的原行框）
    或 ``box``；整串解析没有行框，返回 False，调用方据此改按行框重新选。

    ``gap_span`` 为中央 timer 带（开区间）：左右比分框都已知时传入，行中心
    落在其中一律不算比分——timer 读数居画面中央，加宽裁剪混进来时必须挡掉。"""
    box = line.get("line_box") or line.get("box") or []
    try:
        x0, y0, x1, y1 = (float(v) for v in original_box)
        bx0, by0, bx1, by1 = (float(v) for v in box)
    except (TypeError, ValueError):
        return False
    if not (bx1 > bx0 and by1 > by0):
        return False
    center = (bx0 + bx1) / 2.0
    if gap_span is not None and gap_span[0] < center < gap_span[1]:
        return False
    span = max(1.0, x1 - x0)
    if not (x0 - 0.9 * span) <= center <= (x1 + 0.9 * span):
        return False
    height = max(1.0, y1 - y0)
    line_center = (by0 + by1) / 2.0
    if row_band is None:
        # 纵向：行中心不得越出原比分框的纵向邻域（timer/First-to 行被挤开即排除）。
        return (y0 - 0.5 * height) <= line_center <= (y1 + 0.5 * height)
    top, bottom = row_band
    return (y0 + top * height) <= line_center <= (y0 + bottom * height)


def _select_score_line(bounded: dict, original_box: list, roi_source: str, max_value: int,
                       row_band=None, gap_span=None, *, frame=None) -> dict | None:
    """先筛比分位置，再用实际裁剪中的字形覆盖消歧；同等完整才比较置信度。
    行框可能交叉且偏离字形边界，不能用框面积或原框重叠量代表完整性。
    不同读数无法由字形覆盖区分时保留 conflict，早停与最终重选共用此结果。
    """
    candidate_lines = []
    for attempt in bounded.get("attempts") or []:
        candidate_lines.extend({**line, "crop_box": attempt.get("crop_box")}
                               for line in attempt.get("lines") or [])
    candidate_lines.extend(bounded.get("lines") or [])
    candidates = []
    for line in candidate_lines:
        candidate = parse_score_side(
            line.get("raw_text", ""),
            confidence=float(line.get("confidence", 0.0) or 0.0),
            roi_source=roi_source, max_value=max_value,
        )
        if candidate["value"] is None:
            continue
        if not _text_matches_score_box(line, original_box, row_band, gap_span):
            continue
        candidates.append({**candidate, "line_box": [float(v) for v in line["box"]]})
    if not candidates:
        return None
    if len({candidate["value"] for candidate in candidates}) > 1 and frame is not None:
        import cv2
        import numpy as np

        # 分割的是当帧真实来源裁剪，不把画布留白或 OCR 行框当字形。跨档位
        # 用已执行裁剪的并集统一组件编号，避免各档局部字形被当成不同证据。
        crops = [line["crop_box"] for line in candidate_lines if line.get("crop_box")]
        if crops:
            x0 = max(0, min(int(box[0]) for box in crops))
            y0 = max(0, min(int(box[1]) for box in crops))
            x1 = min(frame.shape[1], max(int(box[2]) for box in crops))
            y1 = min(frame.shape[0], max(int(box[3]) for box in crops))
            source = frame[y0:y1, x0:x1]
            if source.size:
                gray = cv2.cvtColor(source, cv2.COLOR_BGR2GRAY) if source.ndim == 3 else source
                threshold, foreground = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                border = np.concatenate((gray[0], gray[-1], gray[:, 0], gray[:, -1]))
                if float(np.median(border)) > threshold:
                    foreground = cv2.bitwise_not(foreground)
                _, labels, components, centers = cv2.connectedComponentsWithStats(foreground)
                glyphs = []
                # 先分割完整裁剪，再在比分行带内量覆盖，避免行带本身切碎字形。
                if np.count_nonzero(foreground) < foreground.size / 2:
                    yy, xx = np.indices(gray.shape)
                    xx, yy = xx + x0, yy + y0
                    target = (xx >= original_box[0]) & (xx <= original_box[2])
                    top, bottom = row_band if row_band is not None else (0.0, 1.0)
                    height = original_box[3] - original_box[1]
                    target &= (yy >= original_box[1] + top * height)
                    target &= (yy <= original_box[1] + bottom * height)
                    for label, (component, center) in enumerate(zip(components[1:], centers[1:]), 1):
                        gx, gy, gw, gh, _ = component
                        glyph = [float(x0 + gx), float(y0 + gy),
                                 float(x0 + gx + gw), float(y0 + gy + gh)]
                        if not original_box[0] <= x0 + center[0] <= original_box[2]:
                            continue
                        pixels = (labels == label) & target
                        if pixels.any() and _text_matches_score_box(
                                {"box": glyph}, original_box, row_band, gap_span):
                            glyphs.append(pixels)
                coverage = []
                for candidate in candidates:
                    bx0, by0, bx1, by1 = candidate["line_box"]
                    inside = (xx >= bx0) & (xx <= bx1) & (yy >= by0) & (yy <= by1) if glyphs else None
                    coverage.append(sorted(float(np.count_nonzero(pixels & inside)) / np.count_nonzero(pixels)
                                           for pixels in glyphs))
                # 比较比分行带内从最少到最多的组件覆盖分布：一个字形被读全、
                # 另一个只擦边的碎片，应让位于同时覆盖各字形的候选。交叉框
                # 无须逐组件支配；分布不能支配时保留冲突，不靠置信度决胜。
                candidates = [candidate for i, candidate in enumerate(candidates)
                              if not any(coverage[j] and coverage[j][-1] == 1.0
                                         and coverage[j][0] > coverage[i][0]
                                         and all(a >= b for a, b in zip(coverage[j], coverage[i]))
                                         for j in range(len(candidates)))]
    best = max(candidates, key=lambda candidate: candidate["ocr_confidence"])
    if len({candidate["value"] for candidate in candidates}) > 1:
        return {**best, "value": None, "parse_status": "conflict"}
    return best


def _rescue_score_line(bounded: dict, original_box: list, roi_source: str, max_value: int,
                       row_band=None, gap_span=None, *, frame=None) -> dict:
    """宽裁剪混入邻区文本时的行级救援：只接受行框横向落在原框邻域内、纵向落在
    比分行位置、且能独立解析为比分数字的行，按字形完整性统一消歧。timer 与
    "First to N" 子行在比分框下方、居中于左右比分框之间，位置校验天然排除；
    传入 ``row_band=_SCORE_VALUE_ROW`` 时进一步只认比分框上排的得分行，
    ``gap_span`` 进一步挡掉中心落在中央 timer 带的行。"""
    fallback = {"value": None, "raw_text": str(bounded.get("raw_text", "")), "normalized": "",
                "ocr_confidence": float(bounded.get("confidence", 0.0) or 0.0), "roi_source": roi_source,
                "parse_status": "ocr_empty" if not bounded.get("raw_text") else "parse_rejected"}
    try:
        [float(v) for v in original_box]
    except (TypeError, ValueError):
        return fallback
    return _select_score_line(bounded, original_box, roi_source, max_value, row_band,
                               gap_span, frame=frame) or fallback


# ── 比分读取入口 ─────────────────────────────────────────────────

def _first_score_region(background: dict) -> dict | None:
    regions = _regions_by_type(background, {"score", "score_area"})
    return max(regions, key=lambda item: float(item.get("confidence", 0.0))) if regions else None


def _score_frame_regions(yolo_background: dict | None, neighbor_regions: dict | None,
                         frame_shape) -> dict:
    """当帧邻框集合：左右比分框 + 中央 timer 框，全部来自同一次检出。

    只收当帧真实检出（调用方传入的同帧背景或邻框），**不**接历史 tracked 框。
    缺哪个通道就没有哪个键，下游据此不设对应的界线。
    """
    frame_regions: dict[str, dict] = {}
    detected = _score_regions(yolo_background or {})
    if len(detected) >= 2:
        frame_regions["left"], frame_regions["right"] = detected[0], detected[-1]
    elif len(detected) == 1:
        box = detected[0].get("box", [0, 0, 0, 0])
        frame_regions[_frame_side_of(box, frame_shape)] = detected[0]
    timer_region = _first_timer_region(yolo_background or {})
    if timer_region is not None:
        frame_regions["timer"] = timer_region
    for key in ("left", "right", "timer"):
        candidate = (neighbor_regions or {}).get(key)
        if isinstance(candidate, dict) and candidate.get("box"):
            frame_regions[key] = candidate
    return frame_regions


def _detect_score_ocr(
    frame,
    yolo_background: dict | None,
    score_ocr_config: dict,
    crop_padding: int,
    *,
    video_time: float = 0.0,
    method_cache: dict | None = None,
    trigger: str = "scheduled",
    full_retry_sides: set | None = None,
    neighbor_regions: dict | None = None,
    call_budget: dict | None = None,
) -> dict:
    """Read left and right score boxes independently; never fill a missing side.

    spec v2 §4.3/§4.4：左右框始终独立走有界读数（保留原文与每次尝试），
    早停以最终解析规则为准；``+``/``/``/``M``/空串不强转数字。

    ``neighbor_regions`` 是调用方给的同帧邻框（timer / 另一侧比分），供裁剪
    与选行现算界线。没有邻框时就只按比例上限读，绝不退回固定像素带。

    ``call_budget`` 是调用方持有的**同一时刻、同一通道的总账**（每侧剩余可
    调用次数）。每次真实推理前先从本侧余额扣查，不够就不发调用；入口多次
    （常规采样 + 补读）共用这本账，补读不重置。左右分账，互不占用。
    """
    regions = _score_regions(yolo_background or {})
    if not regions:
        return {
            "kind": "score_observation", "video_time": round(float(video_time), 3),
            "left": None, "right": None, "pair_status": "incomplete", "ct": None, "t": None,
            "source": "no_region:yolo_score_pair", "confidence": 0.0, "variant_inference_calls": 0,
        }
    if len(regions) >= 2:
        selected_regions = {"left": regions[0], "right": regions[-1]}
    else:
        box = regions[0].get("box", [0, 0, 0, 0])
        center = (float(box[0]) + float(box[2])) / 2.0
        side = "left" if center < float(frame.shape[1]) / 2.0 else "right"
        selected_regions = {side: regions[0]}
    # 邻框集合取当帧全量（含未被安排实读的另一侧与 timer），由当帧检出框现算。
    frame_regions = _score_frame_regions(yolo_background, neighbor_regions, frame.shape)
    max_value = int(score_ocr_config.get("max_observed_value", 30))
    min_confidence = float(score_ocr_config.get("min_confidence", 0.35))
    max_calls = max(1, int(score_ocr_config.get("max_calls_per_side", 4)))
    # 行过滤兜底只在当帧中央 timer 带可由左右比分框现算时启用。
    gap_span = _score_gap_span(frame_regions, frame.shape)
    parsed_sides: dict[str, dict | None] = {"left": None, "right": None}
    text_boxes: dict[str, list | None] = {}
    # 框框表：逐侧记下实际裁剪框与坐标系说明，供 ocr_reads 逐行引用。
    crop_boxes: dict[str, list | None] = {}
    variant_calls = 0
    side_calls: dict[str, int] = {}
    attempts: list[dict] = []
    line_coordinates: dict | None = None
    for side, region in selected_regions.items():
        roi_source = f"yolo_score_{side}"
        side_full_retry = True if full_retry_sides is None else side in full_retry_sides
        side_box = [float(v) for v in (region.get("box") or [0, 0, 0, 0])]
        # 调用前查余额：本侧上限 = min(配置每侧上限, 同刻总账剩余)。余额为 0
        # 就不发任何调用，本侧保留缺读（不以「跑满预算」替代读数）。
        side_cap = max_calls
        if call_budget is not None:
            side_cap = min(side_cap, max(0, int(call_budget.get(side, max_calls))))
        if side_cap <= 0:
            parsed_sides[side] = _rescue_score_line({"lines": []}, side_box, roi_source,
                                                    max_value, row_band=_SCORE_VALUE_ROW,
                                                    gap_span=gap_span)
            side_calls[side] = 0
            continue
        measured_lines: list[dict] = []
        measured_parsed: dict[str, dict | None] = {"only": None}

        def _observe_lines(lines, _target=measured_lines) -> None:
            # 保留本次各档已见行；wide 跑过不代表其冲突已解，后续不能只看最新档。
            _target.extend(dict(line) for line in (lines or []))

        def _final_ok(text: str, confidence: float, variant: dict | None = None,
                      _lines=measured_lines, _chosen=measured_parsed) -> bool:
            candidate = _select_score_line({"lines": _lines}, side_box, roi_source, max_value,
                                           _SCORE_VALUE_ROW, gap_span, frame=frame)
            _chosen["only"] = candidate
            if candidate is None or candidate["value"] is None:
                return False
            if float(candidate["ocr_confidence"]) < min_confidence:
                return False
            # 单位数仍等有效扩边复核；只有统一选行已消歧，review_tried 才可放行。
            # wide 首发且没有冲突时也适用，不固定追加任何档位。
            if not (0 <= int(candidate["value"]) <= 9):
                return True
            return variant is not None and (bool(variant.get("review"))
                                            or bool(variant.get("review_tried")))
        bounded = read_small_text(
            frame, side_box,
            min_confidence=min_confidence, parse_fn=_final_ok,
            method_cache=method_cache, cache_key=f"score_{side}", max_calls=side_cap,
            full_retry=side_full_retry, keep_line_boxes=True, line_observer=_observe_lines,
            wide_canvas_padding=_SCORE_CANVAS_PADDING,
            # 当帧邻框：微扩档的内缘与行带界线都由它现算，缺项不设该栏。
            neighbor_regions=frame_regions,
        )
        used_calls = int(bounded.get("variant_inference_calls", 0))
        variant_calls += used_calls
        side_calls[side] = used_calls
        if call_budget is not None:
            call_budget[side] = max(0, int(call_budget.get(side, max_calls)) - used_calls)
        for attempt in bounded.get("attempts", []):
            attempts.append({"side": side, "trigger": trigger, **attempt})
        # 只有读取器真的早停（bounded.accepted）时，回调留下的选择结果才是
        # 已采纳的那个候选；未早停时它只是「最近一次回调结果」，不得冒充采纳。
        if bool(bounded.get("accepted")):
            parsed = measured_parsed["only"] or _rescue_score_line(
                bounded, side_box, roi_source, max_value, row_band=_SCORE_VALUE_ROW,
                gap_span=gap_span, frame=frame,
            )
        else:
            # 未早停：在本次全部行框上按同一条行级规则重选；选不出就保留缺读，
            # 不用整串文本补位置，也不放宽行带。
            parsed = _rescue_score_line(
                bounded, side_box, roi_source, max_value, row_band=_SCORE_VALUE_ROW,
                gap_span=gap_span, frame=frame,
            )
        if parsed["value"] is not None \
                and float(parsed["ocr_confidence"]) < min_confidence:
            parsed["parse_status"], parsed["value"] = "state_rejected", None
        text_boxes[side] = bounded.get("lines") or None
        parsed_sides[side] = parsed
        crop_boxes[side] = bounded.get("crop_box")
        if line_coordinates is None:
            line_coordinates = bounded.get("line_coordinates")
    complete = all(isinstance(side, dict) and side["value"] is not None for side in parsed_sides.values())
    observed = [side for side in parsed_sides.values() if isinstance(side, dict)]
    confidence = sum(side["ocr_confidence"] for side in observed) / len(observed)
    return {
        "kind": "score_observation", "video_time": round(float(video_time), 3),
        "left": parsed_sides["left"], "right": parsed_sides["right"],
        "pair_status": "pending_consensus" if complete else "incomplete",
        "observation_status": "observed",
        "ct": None, "t": None, "source": "yolo_score_pair", "confidence": round(confidence, 3),
        "variant_inference_calls": variant_calls,
        "_side_calls": side_calls,
        "_regions": dict(selected_regions),
        "_frame_regions": frame_regions,
        "_gap_span": gap_span,
        "_text_boxes": text_boxes,
        "_attempts": attempts,
        "_crop_boxes": crop_boxes,
        "_line_coordinates": line_coordinates,
        "_trigger": trigger,
    }


# ── 比分邻框与空读数 ──────────────────────────────────────

def _score_neighbor_regions(timer_region: dict | None, sides: dict | None) -> dict:
    """整理比分 OCR 用的当帧邻框：中央 timer 框与另一侧比分框。

    ``timer_region`` 必须是当帧 YOLO 检出（调用方从本帧背景取），
    ``sides`` 是本帧全部比分框；两者都只作几何界线，不决定谁实读。
    缺哪一项就不放哪个键——下游据此不设那条栏，不退回固定像素带。
    """
    neighbors: dict[str, dict] = {}
    if isinstance(timer_region, dict) and timer_region.get("box"):
        neighbors["timer"] = timer_region
    for side in ("left", "right"):
        region = (sides or {}).get(side)
        if isinstance(region, dict) and region.get("box"):
            neighbors[side] = region
    return neighbors


def _empty_score_observation(video_time: float, status: str, *, reason: str = "") -> dict:
    pair_status = "incomplete" if status == "no_region" else status
    payload = {
        "kind": "score_observation", "video_time": round(float(video_time), 3),
        "left": None, "right": None, "pair_status": pair_status,
        "observation_status": status,
        "ct": None, "t": None, "source": status, "confidence": 0.0,
        "variant_inference_calls": 0, "read_refs": [], "consensus_evidence": None,
    }
    if reason:
        payload["reason"] = reason
    return payload


# ── 比分通道协作者 ───────────────────────────────────────────────────────────

class ScoreChannel:
    """比分通道协作者：watcher、共识、逐侧预算、补读与 cluster 补充来源。

    手工线不构造本类；观察器只保存 `score_channel` 一个引用，`None` 即比分通道
    关闭。字段与生命周期随本类整体迁移：搬走的 29 个字段与 12 个方法都在这里，
    观察器不再留半拆状态。
    """

    def __init__(self, *, config, stats, start_sec: float = 0.0, host=None) -> None:
        self.config = config
        self.stats = stats
        self.host = host
        cmp_cfg = dict(
            height=config.compare_height_px,
            shift_px=config.compare_shift_px,
            diff_threshold=config.compare_diff_threshold,
            change_ratio=config.compare_change_ratio,
            confirm_samples=config.compare_confirm_samples,
        )
        # 比分左右分别比较（spec §4.1）；各通道保存自己的上次读取图。
        self._watch_score_left = RegionWatcher(width=48, **cmp_cfg)
        self._watch_score_right = RegionWatcher(width=48, **cmp_cfg)
        self._score_entry_remaining = 2
        self._score_next_due = float(start_sec)
        self._score_forced = False
        self._score_fail: dict[str, tuple[float, int]] = {}  # side → (next_allowed_sec, ladder idx)
        # D5/D6：成功侧最近一次解析值缓存——recheck 内容未变时复用凑票，
        # 只补读失败侧，不重复 OCR（watcher 基线保证不会跨内容变化复用）。
        self._score_last_parsed: dict[str, dict] = {}
        # 比分通道的同刻总账（每侧剩余可调用次数据）：常规采样与补读两个入口
        # 共用，补读不重置；左右分账，互不占用。每次采样点重置一次。
        self._score_calls_remaining: dict[str, int] = {}
        self._score_budget_ts: float | None = None
        self._alignment_need_score = True
        self._score_conflict_active = False
        self._score_confirm_started: float | None = None  # 密读上限计时（spec §4.4 五次完整观测）
        self._score_last_full_retry: dict[str, float] = {}  # side → 上次完整裁剪重试时刻
        self._score_confirm_tries = 0  # 本次确认窗口已消耗的读取尝试（两侧合计）
        # 当前布局下已验证的读数方式（布局变化即失效）。
        self.method_cache: dict[str, str] = {}
        self._score_consensus = ScorePairConsensus(
            window=config.score_window, min_votes=config.score_min_votes,
        )
        # 补充 Round 来源：缺键/enabled=false 时不构造读取器（模型不加载）。
        cluster_cfg = dict(getattr(config, "cluster_round_config", {}) or {})
        self.cluster_round_reader = None
        if cluster_cfg.get("enabled"):
            from sbmachine.perception.auto_line.cluster_round import ClusterRoundReader

            self.cluster_round_reader = ClusterRoundReader(
                cluster_cfg, crop_padding=config.crop_padding,
                min_confidence=float(config.timer_ocr_config.get("min_confidence", 0.35)),
            )

    # ── 宿主契约：共享状态由 SegmentObserver 持有，这里只转发 ──
    def bind(self, host) -> None:
        """观察器构造末尾调用一次，把共享状态的持有者交给本协作者。"""
        self.host = host

    @property
    def memory(self):
        return self.host.memory

    @property
    def _hud_calls_remaining(self) -> int:
        return self.host._hud_calls_remaining

    @_hud_calls_remaining.setter
    def _hud_calls_remaining(self, value: int) -> None:
        self.host._hud_calls_remaining = int(value)

    @property
    def _last_reacquired_sec(self):
        return self.host._last_reacquired_sec

    def reacquire_frame(self, video_sec: float):
        return self.host.reacquire_frame(video_sec)

    def reread_observation(self, video_sec: float, original=None, **kwargs):
        return self.host.reread_observation(video_sec, original=original, **kwargs)

    def _make_read_ref(self, *args, **kwargs):
        return self.host._make_read_ref(*args, **kwargs)

    def _note_hud_spend(self, ts: float, calls: int) -> None:
        self.host._note_hud_spend(ts, calls)

    def hud_calls_spent(self, ts: float) -> int:
        return self.host.hud_calls_spent(ts)

    # ── 观察器在原有位置调用的通道接口（顺序与搬前一致）──
    def reset_for_run(self, video_sec: float) -> None:
        """`reset_channels_for_run` 的比分段：新区间重开确认窗口与共识。"""
        self._score_entry_remaining = 2
        self._score_next_due = float(video_sec)
        self._score_forced = False
        self._score_fail = {}
        self._score_last_full_retry = {}
        self._score_confirm_tries = 0
        self._score_conflict_active = False
        self._alignment_need_score = True
        self._score_confirm_started = None
        self._score_consensus.reset()

    def reset_call_budget(self, video_sec: float) -> None:
        """`_sample` / `reread_observation` 原位置重置同刻比分余额。"""
        self._reset_score_call_budget(video_sec)

    def set_alignment_need(self, need: bool) -> None:
        """`set_alignment_needs` 的比分一侧。"""
        self._alignment_need_score = bool(need)
        if not self._alignment_need_score:
            self._score_conflict_active = False

    def on_layout_change(self, ts: float, *, score_boxes_present: bool) -> None:
        """`_track_layout` 的比分段：比分框签名变化后失效基准与已验证方式。"""
        self._watch_score_left.invalidate()
        self._watch_score_right.invalidate()
        self.method_cache.clear()
        self._score_fail = {}
        if score_boxes_present and self._alignment_need_score:
            self._score_consensus.reset()
            self._score_confirm_tries = 0
            self._score_entry_remaining = 2
            self._score_next_due = ts

    def invalidate_for_layout(self, video_sec: float) -> None:
        """`notify_layout_change` 的比分段：基准、方式缓存与复核时刻一并失效。"""
        self._watch_score_left.invalidate()
        self._watch_score_right.invalidate()
        self.method_cache.clear()
        self._score_fail = {}
        self._score_next_due = min(self._score_next_due, float(video_sec))

    def read(self, ts: float, frame, score_regions: list[dict],
             round_text_obs: dict | None = None, timer_region: dict | None = None) -> dict:
        """常规采样的比分入口：与 `_read_score` 同一实现（`_sample` 调用）。"""
        return self._read_score(ts, frame, score_regions, round_text_obs,
                                timer_region=timer_region)

    def reread(self, ts: float, frame, observation, *, bg, timer_region: dict | None,
               reason: str | None, recheck: bool, same_frame: bool) -> dict:
        """`reread_observation` 的比分分支：与常规采样共用调度、共识与同刻总账。"""
        # 显式需求：按 request_score_read 的口径打开强制窗，让 _read_score 的
        # 逐侧调度把两侧都实读一遍（独立新票须同帧完整双侧实读）；冲突来源
        # 或换法重读再同步打开冲突窗。强制标记由 _read_score 收束时自行消费。
        self._score_forced = True
        self._alignment_need_score = True
        if reason == "score_conflict" or recheck:
            self._score_conflict_active = True
        score = self._read_score(ts, frame, _score_regions(bg or {}),
                                 round_text_obs=observation.round_text_obs,
                                 timer_region=timer_region)
        if same_frame and observation.score_obs:
            previous = deepcopy(observation.score_obs)
            history = previous.pop("readings", [])
            score["readings"] = [*history, previous]
            score["read_refs"] = _merge_read_refs(previous.get("read_refs"), score.get("read_refs"))
        observation.score_obs = score
        if score.get("observation_status") not in {"not_scheduled", "no_region"}:
            self.stats.count("score_rereads")
        return score

    def read_cluster_round(self, ts: float, frame, *, reason: str) -> dict | None:
        """补读入口的 cluster 分支：没有读取器就不读。"""
        if self.cluster_round_reader is None:
            return None
        return self._read_cluster_round_text(ts, frame, reason=str(reason))

    def request_score_read(self, video_sec: float) -> None:
        """局号冲突 / 回合重置 / timer 跳转 / First to 加时：打开比分确认窗口。

        D8：不清空共识票面——同一布局的强制续读与既有票同窗积累；布局
        变化（比分跳变）由 ScorePairConsensus 的换分重开逻辑自愈。
        """
        self._score_forced = True
        self._score_next_due = min(self._score_next_due, float(video_sec))
        self._alignment_need_score = True
        self._score_conflict_active = True

    def reread_score(self, video_sec: float) -> dict | None:
        """比分单通道补读的兼容入口：与 finalize 共用同一条接线——八帧
        预算、同一时刻调用总账、共识与复用不投票都在 reread_observation /
        _read_score 内部，本入口不再单独绕开它们直跑 OCR。"""
        observation = self.reread_observation(
            video_sec, channels=("score",), reason="explicit")
        if observation is None:
            return None
        return observation.score_obs

    def _record_score_reads(self, raw: dict) -> None:
        for side in ("left", "right"):
            parsed = raw.get(side)
            if not isinstance(parsed, dict):
                continue
            self.stats.record_read(
                video_time=round(float(raw.get("video_time", 0.0)), 3),
                channel=f"score_{side}", trigger=str(raw.get("_trigger", "scheduled")),
                roi_source=str(parsed.get("roi_source", "")),
                yolo_confidence=float((raw.get("_regions", {}).get(side) or {}).get("confidence", 0.0)),
                raw_text=str(parsed.get("raw_text", "")),
                ocr_confidence=float(parsed.get("ocr_confidence", 0.0)),
                parse_status=str(parsed.get("parse_status", "")),
                attempts=[a for a in raw.get("_attempts", []) if a.get("side") == side],
                input_box=[float(v) for v in ((raw.get("_regions") or {}).get(side) or {}).get("box", []) or []],
                crop_box=(raw.get("_crop_boxes") or {}).get(side),
                line_coordinates=raw.get("_line_coordinates"),
                reused=bool(parsed.get("reused")),
                votes=not bool(parsed.get("reused")),
                read_refs=deepcopy(parsed.get("read_refs") or []),
                frame_video_sec=raw.get("frame_video_sec"),
            )

    def _bind_score_read_refs(self, ts: float, raw: dict) -> None:
        """按最终选中行回指所有真实匹配尝试，不把最后执行的方法冒充来源。"""
        record_index = len(self.stats.ocr_reads)
        attempts = raw.get("_attempts") or []
        for side in ("left", "right"):
            parsed = raw.get(side)
            if not isinstance(parsed, dict):
                continue
            parsed["frame_video_sec"] = float(ts)
            parsed["read_refs"] = []
            side_attempts = [attempt for attempt in attempts if attempt.get("side") == side]
            for index, attempt in enumerate(side_attempts):
                matching = [line for line in attempt.get("lines") or []
                            if str(line.get("raw_text", "")).strip() == str(parsed.get("raw_text", "")).strip()
                            and line.get("box") == parsed.get("line_box")
                            and float(line.get("confidence", 0.0)) == float(parsed.get("ocr_confidence", 0.0))]
                selected = parsed.get("value") is not None and bool(matching)
                attempt_parse = {"value": parsed.get("value") if selected else None,
                                 "parse_status": parsed.get("parse_status") if selected else attempt.get("parse_status", "unavailable")}
                ref = self._make_read_ref(
                    ts, f"score_{side}", attempt, (raw.get("_regions") or {}).get(side),
                    reader="_read_score", record_channel=f"score_{side}", record_index=record_index,
                    attempt_index=index, parsed=attempt_parse, semantic="not_round", selected=selected,
                )
                # 选行会综合本次已有的行框；全部尝试留在当前引用中供污染消歧审查。
                ref["raw_ref"]["selected_lines"] = deepcopy(matching)
                parsed["read_refs"].append(ref)
            record_index += 1

    def _reset_score_call_budget(self, video_sec: float) -> None:
        """按「同一时刻」重置比分通道的每侧调用余额。

        同一时刻的多次入口（常规采样、reread_score、reread_observation）共用
        一本账：时刻相同就不重置，补读因此不能绕开上限；时刻变了才开新账。
        左右分账，互不占用；timer/Round 的 HUD 余额独立，不在此账内。
        """
        ts = round(float(video_sec), 5)
        if self._score_budget_ts is not None and abs(ts - self._score_budget_ts) < 1e-6:
            return
        self._score_budget_ts = ts
        per_side = max(1, int(self.config.score_ocr_config.get("max_calls_per_side", 4)))
        self._score_calls_remaining = {"left": per_side, "right": per_side}

    def _read_score(
        self, ts: float, frame, score_regions: list[dict], round_text_obs: dict | None = None,
        timer_region: dict | None = None,
    ) -> dict:
        """比分读数。``timer_region`` 是同一帧的 timer 检出框，只用作裁剪与选行
        的几何界线（中央带、扩边内缘），不参与实读侧判定；未检出时该栏不设。"""
        config = self.config
        direct_round = _global_round_reading_usable(round_text_obs)
        if ((direct_round and not self._score_conflict_active) or not self._alignment_need_score) and not self._score_forced:
            return _empty_score_observation(ts, "not_scheduled")
        # 比分通道调度（spec §4.2）：入口两次、确认窗口每秒、内容变化、定期复核、强制。
        confirm_active = self._score_consensus.needs_confirmation()
        recheck_due = ts + 1e-6 >= self._score_next_due
        forced = self._score_forced
        entry = self._score_entry_remaining > 0
        if frame is None:
            self.stats.count("no_box_skips")
            return _empty_score_observation(ts, "no_region")
        if not score_regions:
            self.stats.count("no_box_skips")
            if entry or confirm_active or forced:
                self._consume_score_slot(ts)
            return _empty_score_observation(ts, "no_region")

        sides = {}
        if len(score_regions) >= 2:
            sides = {"left": score_regions[0], "right": score_regions[-1]}
        else:
            box = score_regions[0].get("box", [0, 0, 0, 0])
            center = (float(box[0]) + float(box[2])) / 2.0
            side = "left" if center < float(frame.shape[1]) / 2.0 else "right"
            sides = {side: score_regions[0]}
        # 逐侧调度（spec §4.1/§4.2/§4.3）：左右框始终独立——各自以上次实际
        # 读取图为基准比较内容变化（无基准视为待检查，连续两个采样点确认），
        # 失败退避逐侧生效；入口/确认窗口/定期复核/强制仍读两侧。框抖动经
        # 平移对齐吸收；内容不变时复用，不逐秒重复 OCR。
        sides_changed: dict[str, bool] = {}
        for side, region in sides.items():
            watcher = self._watch_score_left if side == "left" else self._watch_score_right
            # 无基准 = 该侧从未成功读取（如持续空串），不算"内容变化"：
            # 否则持续失败侧每秒都按首要触发跑满完整计划（v2 验收运行慢
            # 2.5 倍的真正根因）。该侧由入口/复核/退避到点驱动。
            sides_changed[side] = watcher.baseline is not None and watcher.observe(
                frame, region.get("box", [0, 0, 0, 0]),
            )
        hard_due = entry or forced
        attempted_sides = {}
        reused_sides: dict[str, dict] = {}
        full_retry_sides = set()
        for side, region in sides.items():
            next_allowed, _idx = self._score_fail.get(side, (0.0, 0))
            watcher = self._watch_score_left if side == "left" else self._watch_score_right
            # 真实内容变化立即解除退避（spec v2 §4.3 第 4 条）；确认窗口续读
            # 与定期复核不豁免失败退避（单侧持续读不出时靠退避节奏，不放大
            # 调用面——性能框定：OCR 只减不增）。
            blocked = ts + 1e-6 < next_allowed and not hard_due and not sides_changed[side]
            if blocked:
                self.stats.count("failure_retries")
                continue
            due = hard_due or recheck_due or (confirm_active and not self._score_confirm_exhausted()) or sides_changed[side]
            if not due:
                self.stats.count("reuse_count")
                continue
            if (recheck_due and not hard_due and not sides_changed[side]
                    and watcher.baseline is not None and side not in self._score_fail
                    and side in self._score_last_parsed):
                # D5/D6：只补读失败侧——成功且内容未变的侧复用上次解析值，
                # 完整票照常凑齐，recheck 不再两侧全读。
                reused_sides[side] = deepcopy(self._score_last_parsed[side])
                self.stats.count("reuse_count")
                continue
            attempted_sides[side] = region
            if hard_due or sides_changed[side]:
                full_retry_sides.add(side)  # 首要触发走完整计划；确认/复核走普通重试
        # 失败窗口内的普通重试：只用已选首轮方式；完整裁剪重试每侧每 10s 一次。
        for side in sorted(attempted_sides):
            if hard_due:
                self._score_last_full_retry[side] = float(ts)
                continue
            last_full = self._score_last_full_retry.get(side)
            if last_full is None or float(ts) - last_full >= 10.0:
                self._score_last_full_retry[side] = float(ts)
            else:
                full_retry_sides.discard(side)
        if not attempted_sides:
            return _empty_score_observation(ts, "not_scheduled")
        started = time.perf_counter()
        raw = _detect_score_ocr(
            frame, {"regions": list(attempted_sides.values())},
            config.score_ocr_config, config.crop_padding,
            video_time=ts, method_cache=self.method_cache,
            trigger="confirm" if confirm_active else "forced" if forced
            else "changed" if any(sides_changed.values()) else "entry" if entry else "recheck",
            full_retry_sides=full_retry_sides,
            # 当帧邻框：中央 timer 框 + 未安排实读的另一侧比分框（只送检出框，
            # 用作几何界线；是否实读仍由 attempted_sides 决定）。
            neighbor_regions=_score_neighbor_regions(timer_region, sides),
            call_budget=self._score_calls_remaining,
        )
        self.stats.add_seconds("ocr_score", time.perf_counter() - started)
        self.stats.count("score_reads")
        self.stats.count("actual_calls", int(raw.get("variant_inference_calls", 0)))
        self.stats.count("variant_inference_calls", int(raw.get("variant_inference_calls", 0)))
        raw["frame_video_sec"] = float(ts)
        self._bind_score_read_refs(ts, raw)
        self._record_score_reads(raw)
        raw["attempted_sides"] = sorted(attempted_sides)
        # D5/D6：把复用侧的缓存解析值注入完整票面（未 OCR 的侧不缺位）。
        # T1.7：保留原读取的 frame 时间并打 reused 标记——复用不构成新票。
        for side, cached in reused_sides.items():
            current = raw.get(side)
            if not (isinstance(current, dict) and current.get("value") is not None):
                refs = deepcopy(cached.get("read_refs") or [])
                for ref in refs:
                    ref["is_reused"] = True
                    ref["reused_from"] = ref.get("reused_from") or ref["read_id"]
                raw[side] = {**cached, "reused": True, "read_refs": refs}
        raw["read_refs"] = _merge_read_refs(*(raw.get(side, {}).get("read_refs")
                                                for side in ("left", "right")
                                                if isinstance(raw.get(side), dict)))
        for side, region in attempted_sides.items():
            parsed = raw.get(side)
            ok = isinstance(parsed, dict) and parsed.get("value") is not None
            if ok:
                self._score_fail.pop(side, None)
                self._score_last_parsed[side] = deepcopy(parsed)
                watcher = self._watch_score_left if side == "left" else self._watch_score_right
                text_boxes = (raw.get("_text_boxes") or {}).get(side)
                if text_boxes:
                    best = max(text_boxes, key=lambda l: (l["box"][2] - l["box"][0]) * (l["box"][3] - l["box"][1]))
                    watcher.set_text_box(best["box"])
                watcher.commit(frame, region.get("box", [0, 0, 0, 0]))
            else:
                self.stats.count("failure_retries")
                self._score_last_parsed.pop(side, None)
                nxt, idx = _backoff_next(
                    ts, list(config.score_fail_backoff_sec), self._score_fail.get(side, (0.0, 0))[1],
                )
                self._score_fail[side] = (nxt, idx)
        if any(isinstance(raw.get(side), dict) and raw[side].get("reused")
               for side in ("left", "right")):
            # T1.7 落到实处：任一侧是复用值时，整对只是旧读数的重现，
            # 不构成独立新票。共识只认顶层 reused 标记，此前半复用对
            # （一侧实读＋一侧缓存）会当成新票漏过去。
            raw["reused"] = True
        consensus = self._score_consensus.update(raw)
        # 当前实读/复用引用与获胜票引用分开；adopted 快路不把当前帧补成旧票。
        consensus["read_refs"] = deepcopy(raw.get("read_refs") or [])
        consensus["consensus_evidence"] = self._score_consensus.evidence_snapshot()
        if confirm_active and attempted_sides:
            # D8：复查首帧计入三次实读尝试，确认窗口不因低频复核无限延长。
            self._score_confirm_tries += 3 if (recheck_due and not hard_due and not any(sides_changed.values())) else 1
        if confirm_active and self._score_consensus.adopted is not None:
            self._score_confirm_started = None
            self._score_confirm_tries = 0
            self._score_next_due = float(ts) + config.score_recheck_sec
        elif confirm_active and self._score_confirm_exhausted():
            # 尝试上限：2×window 次读取仍凑不齐完整票（如单侧长期读不出）就
            # 结束本轮密读，靠内容变化 / 强制请求 / 定期复核再打开（spec §4.4
            # "五次完整观测"在完整票无法取得时以尝试次数为界）。
            self._score_consensus.force_close()
            self._score_confirm_started = None
            self._score_confirm_tries = 0
        self._consume_score_slot(ts)
        return consensus

    def _score_confirm_exhausted(self) -> bool:
        # 性能框定收口（进阶#2）：3 次尝试足够两票采用与一次冲突仲裁
        # （spec §4.4 的 3:3,3:3 与 3:3,8:3,3:3 场景均覆盖），单侧持续读不出
        # 时不放大调用面，交由退避与定期复核。
        return self._score_confirm_tries >= 3

    def _consume_score_slot(self, ts: float) -> None:
        self._score_entry_remaining = max(0, self._score_entry_remaining - 1)
        self._score_forced = False
        if not self._score_consensus.needs_confirmation():
            self._score_next_due = float(ts) + float(self.config.score_recheck_sec)
        else:
            self._score_next_due = float(ts) + 1.0

    def _read_cluster_round_text(self, ts: float, frame, *, reason: str,
                                 budget: int | None = None) -> dict | None:
        """按明确需求用补充来源读一次 Round；预算不足就不调用。"""
        reader = self.cluster_round_reader
        if reader is None or not reader.enabled or frame is None:
            return None
        # 同刻总账：老 timer/Round、同帧变体与这条补充来源共用一份 HUD 余额。
        # 老路已把该时刻额度用完时，这里不能再给一份新的。
        self.stats.count("cluster_round_triggers")
        limit = _HUD_CALLS_PER_MOMENT if budget is None else int(budget)
        remaining = min(limit, _HUD_CALLS_PER_MOMENT - self.hud_calls_spent(ts))
        remaining = min(remaining, self._hud_calls_remaining)
        if remaining <= 0:
            self.stats.count("cluster_round_skipped")
            return {"status": "budget_exhausted", "channel": "cluster_round_text",
                    "frame_sec": float(ts), "trigger_reason": str(reason),
                    "hud_calls_spent": self.hud_calls_spent(ts),
                    "round_text_obs": None, "read_refs": [], "variant_inference_calls": 0}
        started = time.perf_counter()
        try:
            outcome = reader.read(frame, frame_sec=ts, hud_calls_remaining=remaining,
                                  trigger_reason=reason)
        except (FileNotFoundError, ValueError):
            # 配置错误按配置错误口径直接报出，不降级成"没读到"。
            raise
        self.stats.add_seconds("cluster_round_yolo", float(outcome.get("detection_elapsed_sec") or 0.0))
        self.stats.count("cluster_round_detections", 1 if outcome.get("score_cluster_count") else 0)
        self.stats.count("cluster_round_frames")
        calls = int(outcome.get("variant_inference_calls", 0))
        if outcome.get("status") != "read":
            self.stats.count("cluster_round_skipped")
            outcome["status_reason"] = outcome.get("status")
            return outcome
        self.stats.count("cluster_round_reads")
        self.stats.add_seconds("ocr_cluster_round_text", time.perf_counter() - started)
        # 与老路共用同一份 HUD 余额：这条来源的实际引擎调用也要扣。
        self.stats.count("actual_calls", calls)
        self.stats.count("variant_inference_calls", calls)
        self._hud_calls_remaining = max(0, self._hud_calls_remaining - calls)
        self._note_hud_spend(ts, calls)
        parsed = outcome.get("round_text_obs") or {}
        parsed_refs = [ref for ref in (outcome.get("raw") or {}).get("read_refs") or []]
        if not parsed_refs:
            parsed_refs = self._cluster_round_refs(ts, outcome)
        outcome["read_refs"] = parsed_refs
        self.stats.count("cluster_round_successes", 1 if _round_reading_usable(parsed) else 0)
        self.stats.record_read(
            video_time=round(float(ts), 3), channel="cluster_round_text", trigger=reason,
            roi_source="cluster_round_text",
            yolo_confidence=float(outcome.get("detection_confidence") or 0.0),
            raw_text=str(parsed.get("raw_text", "")),
            ocr_confidence=float(parsed.get("confidence", 0.0)),
            parse_status=str(parsed.get("parse_status", "")),
            attempts=list((outcome.get("raw") or {}).get("attempts") or []),
            input_box=outcome.get("ocr_input_box"),
            crop_box=(outcome.get("raw") or {}).get("crop_box"),
            line_coordinates=(outcome.get("raw") or {}).get("line_coordinates"),
            reused=False, votes=False,
            read_refs=deepcopy(parsed_refs),
            frame_video_sec=float(ts),
            cluster_round_trace={key: value for key, value in outcome.items()
                                 if key not in {"raw", "timer_obs", "round_text_obs", "read_refs"}},
        )
        return outcome

    def read_cluster_round_at(self, ts: float, *, reason: str) -> dict | None:
        """在指定真实帧上用补充来源读一次 Round；内存缺帧时按 video_time 现取。

        现取同样先查同刻总账：老路已把该刻额度花满时不开视频、不重检测，
        如实记 budget_exhausted；有额度才解码当帧，几何由当帧检出框现算，
        绝不借内存里其他帧的像素或框。
        """
        if self.cluster_round_reader is None or not self.cluster_round_reader.enabled:
            return None
        actual_sec, frame, _bg = self.memory.find_frame(ts)
        if frame is None:
            # 共享总账先行：该刻已花满时不开视频、不重检测，如实记额度用尽
            # （与 reread_observation 的先预算后取图同序）。有额度才现取当帧；
            # 现取是新的读取现场，本地计数器按补读入口口径重定，同刻总账
            # _hud_spent_by_sec 不重置，花掉的调用照旧记账。
            spent = self.hud_calls_spent(ts)
            if spent >= _HUD_CALLS_PER_MOMENT:
                self.stats.count("cluster_round_skipped")
                return {"status": "budget_exhausted", "channel": "cluster_round_text",
                        "frame_sec": float(ts), "trigger_reason": str(reason),
                        "hud_calls_spent": spent,
                        "round_text_obs": None, "read_refs": [], "variant_inference_calls": 0}
            frame, _bg = self.reacquire_frame(float(ts))
            if frame is None:
                # 源帧也取不到：不借别的帧假装当帧检出。
                self.stats.count("cluster_round_skipped")
                return {"status": "no_frame", "channel": "cluster_round_text",
                        "frame_sec": float(ts), "trigger_reason": str(reason),
                        "round_text_obs": None, "read_refs": [], "variant_inference_calls": 0}
            actual_sec = float(self._last_reacquired_sec or ts)
            self._hud_calls_remaining = max(
                0, _HUD_CALLS_PER_MOMENT - self.hud_calls_spent(actual_sec))
        return self._read_cluster_round_text(float(actual_sec), frame, reason=reason)

    def _cluster_round_refs(self, ts: float, outcome: dict) -> list[dict]:
        """给补充来源的每次实际引擎尝试建来源引用（与主 HUD 同形）。"""
        region = outcome.get("region") or {}
        refs: list[dict] = []
        for index, attempt in enumerate((outcome.get("raw") or {}).get("attempts") or []):
            refs.append(self._make_read_ref(
                ts, "cluster_round_text", attempt, region,
                reader="_read_cluster_round_text", record_channel="cluster_round_text",
                record_index=len(self.stats.ocr_reads), attempt_index=index,
                parsed=outcome.get("round_text_obs") or {},
                semantic="global", selected=True,
            ))
        return refs
