"""OCR 引擎与区域几何：引擎装配/变体/文本读取，以及 YOLO 区域筛选与 POV 裁剪。

消费方按职责直接 import 本模块；引擎可变状态亦以本模块为准。
"""
from __future__ import annotations

import logging
import math
from pathlib import Path
import re

from sbmachine.perception import ocr_engine as ocr_engine_module
from vision_service.region_crops import clip_box, crop_frame



_RAPID_OCR_ENGINE = None
_RAPID_OCR_IMPORT_FAILED = False
# 隐式默认档装配失败时的原始异常；供调用点报错时带上真实原因，不吞。
_ENGINE_IMPORT_ERROR: Exception | None = None
# 识别（rec）权重覆盖：None 表示调用方未指定，不替它选任何内置权重。只影响
# rec 模型路径，不动检测/分类权重、预处理、变体与解析规则。
_REC_MODEL_PATH: str | None = None
# rec 字典（keys）覆盖：None 表示用引擎默认字典解析。只影响 rec 输出解码，
# 不动检测/分类权重、预处理、变体与解析规则。
_REC_KEYS_PATH: str | None = None
# 引擎实际用来构造的权重路径（None＝调用方未指定）；用来发现"构造后再换权重"。
_REC_MODEL_PATH_IN_USE: str | None = None

def set_rec_model_path(path, keys_path=None) -> None:
    """指定识别（rec）权重路径；None 表示调用方未指定，本层不替它选内置权重。

    可选 ``keys_path`` 是 rec 输出解码字典（CTC keys）的路径；None 表示沿用
    引擎默认字典解析。字典路径必须是真实存在的文件，否则抛
    ``FileNotFoundError`` 并写明路径；键缺失（None）时本函数对引擎构造的
    影响与现状逐字一致。

    语义定死：引擎一旦按某份权重构造过，就不许静默换成另一份——路径与已用值
    不同时抛 ``RuntimeError``；显式给出的路径必须是真实存在的文件，否则抛
    ``FileNotFoundError`` 并写明路径。本层不做任何"读不到就回退默认"的兜底。
    """
    global _REC_MODEL_PATH, _REC_KEYS_PATH
    resolved = None if path is None else str(path)
    resolved_keys = None if keys_path is None else str(keys_path)
    if _RAPID_OCR_ENGINE is not None and resolved != _REC_MODEL_PATH_IN_USE:
        raise RuntimeError(
            "OCR 引擎已按 %r 构造，不能再切换到 %r；切换 rec 权重必须在首次使用前完成"
            % (_REC_MODEL_PATH_IN_USE, resolved)
        )
    if resolved is not None:
        candidate = Path(resolved).expanduser()
        if not candidate.is_file():
            raise FileNotFoundError(f"rec 权重文件不存在：{resolved}")
        resolved = str(candidate)
    if resolved_keys is not None:
        keys_candidate = Path(resolved_keys).expanduser()
        if not keys_candidate.is_file():
            raise FileNotFoundError(f"rec 字典文件不存在：{resolved_keys}")
        resolved_keys = str(keys_candidate)
    _REC_MODEL_PATH = resolved
    _REC_KEYS_PATH = resolved_keys


def _get_rapid_ocr():
    """惰性装配 OCR 引擎（适配层统一句柄）；导入/构造失败后缓存标记，避免反复重试。

    显式给了 rec 权重时走覆盖路径——文件缺失、或引擎已构造后再换权重，都由
    setter 直接报错。此处不吞异常：显式权重构造失败向外抛，隐式默认档装配
    失败记下原始异常，调用点按原有方式报"引擎不可用"并保留原因。
    """
    global _RAPID_OCR_ENGINE, _RAPID_OCR_IMPORT_FAILED, _REC_MODEL_PATH_IN_USE, _ENGINE_IMPORT_ERROR
    if _RAPID_OCR_ENGINE is not None or _RAPID_OCR_IMPORT_FAILED:
        return _RAPID_OCR_ENGINE
    if _REC_MODEL_PATH is not None:
        _RAPID_OCR_ENGINE = ocr_engine_module.build_engine(
            rec_model_path=_REC_MODEL_PATH, rec_keys_path=_REC_KEYS_PATH,
        )
        _REC_MODEL_PATH_IN_USE = _REC_MODEL_PATH
        return _RAPID_OCR_ENGINE
    try:
        _RAPID_OCR_ENGINE = ocr_engine_module.build_engine()
        _REC_MODEL_PATH_IN_USE = None
    except Exception as exc:
        _ENGINE_IMPORT_ERROR = exc
        _RAPID_OCR_IMPORT_FAILED = True
    return _RAPID_OCR_ENGINE


def _engine_label() -> str:
    """诊断用引擎标签：已装配成功时用句柄上的真实后端＋版本，否则固定回落。"""
    if _RAPID_OCR_ENGINE is not None:
        return _RAPID_OCR_ENGINE.engine_label
    return ocr_engine_module.engine_label()


def _variants(crop) -> list[tuple[str, object]]:
    """保留原始 ROI，并追加若干保守的放大 / 对比度增强变体。

    增强只是锦上添花：cv2 缺失、裁剪尺寸异常或 OpenCV 算子报错时退化到
    原始 ROI，并记一条 warning 说明退化原因，调用方照常识别原图。
    """
    variants = [("original", crop)]
    try:
        import cv2
    except ImportError as exc:
        logging.getLogger(__name__).warning(
            "OCR 增强变体不可用（cv2 导入失败），仅用原始 ROI：%s", exc)
        return variants
    try:
        enlarged = cv2.resize(crop, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
        gray = cv2.cvtColor(enlarged, cv2.COLOR_BGR2GRAY) if len(enlarged.shape) == 3 else enlarged
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
        _, threshold = cv2.threshold(clahe, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        variants.extend((("upscaled_gray", gray), ("clahe", clahe), ("threshold", threshold)))
    except (cv2.error, ValueError, TypeError, AttributeError) as exc:
        logging.getLogger(__name__).warning(
            "OCR 增强变体构建失败（%s），仅用原始 ROI：%s", type(exc).__name__, exc)
    return variants


def _join_ocr_lines(result: object) -> tuple[str, float]:
    """把 OCR 结果的多行文本拼成一行，并返回其平均置信度。"""
    texts: list[str] = []
    scores: list[float] = []
    for item in result or []:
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
    return " ".join(texts).strip(), round(sum(scores) / len(scores), 3) if scores else 0.0


def _positioned_ocr_lines(result: object, image_shape) -> list[dict]:
    """保留 OCR 文本框；增强变体统一换算为裁剪内的归一化坐标。"""
    height, width = image_shape[:2]
    lines = []
    for item in result or []:
        if not isinstance(item, (list, tuple)) or len(item) < 2:
            continue
        text = str(item[1] or "").strip()
        if not text:
            continue
        try:
            confidence = float(item[2])
        except (IndexError, TypeError, ValueError):
            confidence = 0.5
        if not math.isfinite(confidence):
            confidence = 0.5
        line = {"raw_text": text, "confidence": confidence}
        try:
            xs = [float(point[0]) / width for point in item[0]]
            ys = [float(point[1]) / height for point in item[0]]
            box = [min(xs), min(ys), max(xs), max(ys)]
            if (all(math.isfinite(value) for value in box)
                    and 0 <= box[0] < box[2] <= 1 and 0 <= box[1] < box[3] <= 1):
                line["box"] = box
        except (IndexError, TypeError, ValueError, ZeroDivisionError, OverflowError):
            pass
        lines.append(line)
    return lines


_MAX_OCR_SIDE = 640


def _shrink_for_ocr(image):
    """超大裁剪（YOLO 误检整帧/巨大框）先等比缩放再 OCR：
    RapidOCR 的 det 在全帧尺寸上归一化/推理可达分钟级（furia-m2 实测
    卡死 10+ 分钟），正常 HUD 裁剪几十像素不受影响。"""
    try:
        h, w = image.shape[:2]
        side = max(h, w)
        if side <= _MAX_OCR_SIDE:
            return image
        import cv2
        scale = _MAX_OCR_SIDE / side
        import numpy as np
        return cv2.resize(image, (max(1, int(w * scale)), max(1, int(h * scale))),
                          interpolation=cv2.INTER_AREA)
    except Exception:
        return image


def read_ocr_text(
    frame,
    region: dict,
    *,
    padding: int = 0,
    accept_pattern: str = "",
    early_confidence: float | None = None,
    min_accept_confidence: float = 0.0,
    keep_line_boxes: bool = False,
    early_accept=None,
    early_accept_result=None,
    max_calls: int = 4,
) -> dict:
    """识别单个 OCR 区域，一旦得到调用方可用的结果就提前停止。

    识别失败或不确定的裁剪仍会尝试每一种增强变体。计时器/比分调用方可在
    文本格式合法时停止，POV 调用方则可在置信度达标时停止。名单读取可保留
    各变体的文本框，不能把整组 HUD 的展平文本当成一个选手姓名。

    ``early_accept(text, confidence)`` 是通道最终解析规则的早停判定
    （spec v2 §4.3）：只有最终解析器认可的文字才阻止后续变体，避免
    ``+``/``/`` 之类被旧模式早停接受、最终解析却不认的错位。
    """
    crop = _shrink_for_ocr(crop_frame(frame, region.get("box", []), padding=padding))
    ocr_engine = _get_rapid_ocr()
    if ocr_engine is None:
        raise RuntimeError("P2 OCR 引擎不可用，请检查 RapidOCR 依赖与模型") from _ENGINE_IMPORT_ERROR
    candidates: list[dict] = []
    accepted: dict | None = None
    engine = _engine_label()
    variant_calls = 0
    inference_error = None
    successful_calls = 0
    # 框框表：本入口的每次引擎调用逐条留档（空串与异常也成行）。行框坐标是
    # 「实际送进引擎的那张图」内的归一化坐标；region 是传入框，不等于实际
    # 裁剪框（crop_frame 会按 padding 外扩并裁到画面内），故两者分开记录。
    attempts: list[dict] = []
    try:
        crop_box = [int(v) for v in clip_box(region.get("box", []), frame.shape[1], frame.shape[0],
                                            padding=padding)]
    except (TypeError, ValueError):
        crop_box = None
    line_coordinates = {
        "line_box": "normalized_in_engine_input_image",
        "input_box": "frame_pixels_passed_region",
        "crop_box": "frame_pixels_actual_crop" if crop_box is not None else "unknown",
        "transform": "line_box_is_normalized_to_actual_crop_image",
    }
    for variant_name, image in _variants(crop):
        if variant_calls >= max(0, int(max_calls)):
            break
        try:
            variant_calls += 1
            result = ocr_engine(image)
            successful_calls += 1
            text, confidence = _join_ocr_lines(result.lines)
            positioned_lines = _positioned_ocr_lines(result.lines, image.shape) if keep_line_boxes else []
            attempts.append({
                "variant": variant_name, "raw_text": text,
                "confidence": round(float(confidence), 3), "engine": result.engine,
                "parse_status": "parsed" if text else "ocr_empty",
                "lines": positioned_lines,
                "input_box": [float(v) for v in region.get("box", []) or []],
                "crop_box": crop_box,
                "coordinates": line_coordinates,
            })
            if text:
                candidate = {"text": text, "confidence": confidence, "variant": variant_name}
                if keep_line_boxes:
                    candidate["lines"] = positioned_lines
                candidates.append(candidate)
                pattern_accepted = bool(
                    accept_pattern
                    and confidence >= float(min_accept_confidence)
                    and re.search(accept_pattern, text)
                )
                confidence_accepted = early_confidence is not None and confidence >= float(early_confidence)
                callback_accepted = bool(early_accept is not None and early_accept(text, confidence))
                if early_accept_result is not None:
                    callback_accepted = bool(early_accept_result({
                        "raw_text": text, "confidence": confidence, "variant": variant_name,
                        "candidates": list(candidates), "lines": candidate.get("lines", []),
                        "region": region, "crop_box": crop_box, "line_coordinates": line_coordinates,
                    }))
                if pattern_accepted or confidence_accepted or callback_accepted:
                    accepted = candidate
                    break
        except Exception as exc:
            engine = f"unavailable:{type(exc).__name__}"
            inference_error = exc
            attempts.append({
                "variant": variant_name, "raw_text": "",
                "confidence": 0.0, "engine": engine, "parse_status": "engine_error",
                "lines": [],
                "input_box": [float(v) for v in region.get("box", []) or []],
                "crop_box": crop_box,
                "coordinates": line_coordinates,
            })
    if inference_error is not None and not successful_calls:
        raise RuntimeError("P2 OCR 引擎推理失败") from inference_error
    best = accepted or max(candidates, key=lambda item: (item["confidence"], len(item["text"])),
                           default={"text": "", "confidence": 0.0, "variant": "none"})
    return {
        "region": region, "raw_text": best["text"], "confidence": best["confidence"],
        "variant": best["variant"], "candidates": candidates, "engine": engine,
        "lines": best.get("lines", []),
        "variant_inference_calls": variant_calls,
        "attempts": attempts,
        "crop_box": crop_box,
        "line_coordinates": line_coordinates,
    }

def _regions_by_type(background: dict, names: set[str]) -> list[dict]:
    """按 label 或 type 命中指定名称集合，筛出对应的 HUD 区域。"""
    return [
        region for region in background.get("regions", []) or []
        if str(region.get("label", "")).lower() in names or str(region.get("type", "")).lower() in names
    ]


def _first_pov_region(background: dict) -> dict | None:
    regions = _regions_by_type(background, {"pov_name", "pov_name_area", "pov_player_bar", "pov_marker_bar"})
    return max(regions, key=lambda item: float(item.get("confidence", 0.0))) if regions else None


def _first_timer_region(background: dict) -> dict | None:
    regions = _regions_by_type(background, {"timer", "timer_area", "round_timer"})
    return max(regions, key=lambda item: float(item.get("confidence", 0.0))) if regions else None


def _score_regions(background: dict) -> list[dict]:
    """Return only single-side score boxes; top_hud is never a score candidate."""
    regions = _regions_by_type(background, {"score", "score_area"})
    return sorted(
        regions,
        key=lambda item: (
            (float(item.get("box", [0, 0, 0, 0])[0]) + float(item.get("box", [0, 0, 0, 0])[2])) / 2.0,
            -float(item.get("confidence", 0.0)),
        ),
    )

def _resolve_ocr_box(yolo_region: dict | None, fixed_cfg: dict, frame_shape, yolo_source_name: str = "yolo") -> tuple[dict | None, str]:
    if yolo_region is not None:
        return yolo_region, yolo_source_name
    return None, "no_region"


def _detect_pov_ocr(frame, yolo_background: dict | None, pov_ocr_config: dict, crop_padding: int) -> tuple[dict, str, dict | None]:
    yolo_region = _first_pov_region(yolo_background or {})
    if not yolo_region:
        return {"raw_text": "", "confidence": 0.0, "engine": "no_region:yolo_pov_region", "region": None}, "no_yolo_pov_region", None
    white_ratio = pov_white_text_ratio(frame, yolo_region, pov_ocr_config, crop_padding)
    if white_ratio < float(pov_ocr_config.get("white_ratio_threshold", 0.01)):
        return {
            "raw_text": "", "confidence": 0.0, "engine": "skipped:pov_white_gate",
            "region": yolo_region, "white_ratio": white_ratio,
        }, "yolo_pov_white_gate", yolo_region
    region, source = yolo_region, "yolo_pov_region"
    result = read_ocr_text(
        frame,
        region,
        padding=crop_padding,
        early_confidence=float(pov_ocr_config.get("early_accept_confidence", 0.75)),
    )
    result["white_ratio"] = white_ratio
    if float(result.get("confidence") or 0.0) < float(pov_ocr_config.get("min_confidence", 0.35)):
        result["raw_text_raw"] = result.get("raw_text", "")
        result["raw_text"] = ""
        result["low_confidence"] = True
    return result, source, region


def pov_white_text_ratio(frame, region: dict, pov_ocr_config: dict, crop_padding: int) -> float:
    """估计 YOLO 定位到的 POV 名条内是否含有白色玩家名文字。

    只用于门控是否值得跑 OCR：cv2 缺失、裁剪为空或配置值非法时按 0.0 处理
    （等同于「没看到白字」），并记一条 warning 说明退化原因。
    """
    try:
        import cv2
    except ImportError as exc:
        logging.getLogger(__name__).warning(
            "POV 白字比例不可用（cv2 导入失败），按 0.0 处理：%s", exc)
        return 0.0
    try:
        crop = crop_frame(frame, region.get("box", []), padding=crop_padding)
        if crop.size == 0:
            return 0.0
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        white = (hsv[:, :, 1] <= int(pov_ocr_config.get("white_saturation_max", 60))) & (
            hsv[:, :, 2] >= int(pov_ocr_config.get("white_value_min", 220))
        )
        return round(float(white.mean()), 4)
    except (cv2.error, ValueError, TypeError, AttributeError) as exc:
        logging.getLogger(__name__).warning(
            "POV 白字比例计算失败（%s），按 0.0 处理：%s", type(exc).__name__, exc)
        return 0.0

def iter_ocr_variants(crop):
    """按需产出 (variant_name, image)；供名单分槽等需要逐变体判断的调用方使用。"""
    return _variants(crop)


def get_ocr_engine():
    """共享 OCR 引擎句柄（适配层统一对象）；名单等模块用它实现自定义早停循环。

    返回对象的 ``__call__`` 收一张图、回 ``OcrResult``（``lines`` 与旧版原生
    返回同构）；名单侧逐变体循环与外面的早停规则因此不需要知道后端是谁。
    """
    return _get_rapid_ocr()
