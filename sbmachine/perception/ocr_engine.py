"""P2 OCR 引擎薄适配层：隔离 rapidocr 3.10.0 的构造、调用与归一化返回。

调用点只依赖三件事：传一张图、取回 `[box, text, score]` 行、失败要抛出。
本层把 rapidocr 3.10.0 的差异收在内部，并把权重解析集中在一处：det/cls
缺省用包内官方默认模型（显式解析后传入），rec 必须由 config 显式给出，
缺失即报错，不回落。
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

# 封装内部的文本门槛置 0：保留全部识别行，由本层按 TEXT_SCORE 过滤。
_INNER_TEXT_SCORE = 0.0
# 与 config.yaml 的 Global.text_score 默认值一致。
TEXT_SCORE = 0.5


@dataclass
class OcrResult:
    """一次引擎调用的规范化结果；``lines`` 与旧版原生返回同构。"""

    lines: list = field(default_factory=list)
    det_sec: float = 0.0
    cls_sec: float = 0.0
    rec_sec: float = 0.0
    total_sec: float = 0.0
    n_images: int = 0
    n_lines: int = 0
    empty_det: bool = False
    engine: str = ""


def engine_label() -> str:
    """引擎标签（诊断元数据用）：固定包名加实际安装版本。"""
    package = "rapidocr"
    try:
        return f"{package}:{version(package)}"
    except PackageNotFoundError:
        return package


class RapidOcrEngine:
    """rapidocr 3.10.0 句柄；构造后权重锁定，不支持中途切换。"""

    def __init__(self, *, det_model_path, cls_model_path, rec_model_path,
                 rec_keys_path, text_score: float = TEXT_SCORE) -> None:
        self.det_model_path = str(det_model_path)
        self.cls_model_path = str(cls_model_path)
        self.rec_model_path = str(rec_model_path)
        self.rec_keys_path = None if rec_keys_path is None else str(rec_keys_path)
        self.text_score = float(text_score)
        self.engine_label = engine_label()
        self._engine = self._build_rapidocr()

    def _build_rapidocr(self):
        from rapidocr import RapidOCR

        params = {
            "Global.log_level": "error",
            "Global.text_score": _INNER_TEXT_SCORE,
        }
        # 3.10.0 的 Rec 默认档是 PP-OCRv6；三份路径在装配阶段都已解析，这里显式传给引擎。
        for key, value in (("Det.model_path", self.det_model_path),
                           ("Cls.model_path", self.cls_model_path),
                           ("Rec.model_path", self.rec_model_path)):
            if not value:
                raise RuntimeError(f"rapidocr 3.10.0 引擎必须显式指定 {key}，不沿用该包默认权重")
            params[key] = value
        if self.rec_keys_path is not None:
            # 给定时按文件解码；不给时依赖权重内嵌字典，缺字典由封装内抛错。
            params["Rec.rec_keys_path"] = self.rec_keys_path
        return RapidOCR(params=params)

    def __call__(self, image) -> OcrResult:
        return self._call_rapidocr(image)

    def _call_rapidocr(self, image) -> OcrResult:
        started = time.perf_counter()
        out = self._engine(image)
        total = time.perf_counter() - started
        det_sec, cls_sec, rec_sec = _split_elapse(getattr(out, "elapse_list", None))
        boxes = getattr(out, "boxes", None)
        txts = getattr(out, "txts", None)
        scores = getattr(out, "scores", None)
        lines = []
        if boxes is not None and txts is not None and scores is None:
            logging.getLogger(__name__).warning("RapidOCR 返回 boxes/txts 但 scores 为 None，本帧识别结果按空行处理")
        if boxes is not None and txts is not None and scores is not None:
            for box, text, score in zip(boxes, txts, scores):
                if float(score) < self.text_score:
                    continue
                box_list = box.tolist() if hasattr(box, "tolist") else list(box)
                lines.append([box_list, str(text), float(score)])
        n_images = 0 if boxes is None else len(boxes)
        # 3.10.0 无检测框时 boxes 为 None；有框但识别全空时 boxes 是空数组。
        empty_det = boxes is None
        return OcrResult(
            lines=lines, det_sec=det_sec, cls_sec=cls_sec, rec_sec=rec_sec,
            total_sec=total, n_images=n_images, n_lines=len(lines),
            empty_det=empty_det, engine=self.engine_label,
        )


def _split_elapse(elapse) -> tuple[float, float, float]:
    """把封装的逐阶段耗时拆成 (det, cls, rec)；缺失阶段记 0.0，不做估算。"""
    if not elapse:
        return 0.0, 0.0, 0.0
    values = [float(value) if isinstance(value, (int, float)) else 0.0 for value in elapse]
    while len(values) < 3:
        values.append(0.0)
    return values[0], values[1], values[2]


def build_engine(*, det_model_path=None, cls_model_path=None,
                 rec_model_path=None, rec_keys_path=None) -> RapidOcrEngine:
    """按配置装配引擎；det/cls 缺省用包内官方默认模型，rec 缺失即报错。"""
    if rec_model_path is None or not str(rec_model_path).strip():
        raise RuntimeError("rapidocr 3.10.0 引擎缺少显式权重路径：rec_model_path")
    if (det_model_path is None or not str(det_model_path).strip()) or (
            cls_model_path is None or not str(cls_model_path).strip()):
        import rapidocr

        models_dir = Path(rapidocr.__file__).resolve().parent / "models"
        if det_model_path is None or not str(det_model_path).strip():
            det_model_path = models_dir / "PP-OCRv6_det_small.onnx"
        if cls_model_path is None or not str(cls_model_path).strip():
            cls_model_path = models_dir / "ch_ppocr_mobile_v2.0_cls_mobile.onnx"
        for label, path in (("det", det_model_path), ("cls", cls_model_path)):
            if not Path(path).is_file():
                raise RuntimeError(f"rapidocr 3.10.0 包内官方 {label} 默认模型不存在：{path}")
    return RapidOcrEngine(
        det_model_path=det_model_path, cls_model_path=cls_model_path,
        rec_model_path=rec_model_path, rec_keys_path=rec_keys_path,
    )
