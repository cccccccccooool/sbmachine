"""补充读取来源：新 YOLO 大框 T 区 Round 直读。
本文件属自动线（实验性、不稳定），手工线不经过这里。

职责只有一件：给定一张真实源帧，用单独配置的检测模型找到**当帧** score_cluster
大框，按相对比例切出中区（T 区），把该子区交给生产读取函数读 Round 文字，并把
可追溯的几何、来源与调用证据一并返回。

本模块不决定身份、不改播放性质、不做回填、不维护跨帧状态：调度与 HUD 预算由
observer 管，身份资格由 aligner 的统一资格判。几何一律由当帧检出框现算，没有
任何固定像素框，也不回退写死坐标。
"""
from __future__ import annotations

from pathlib import Path

from vision_service.region_crops import clip_box

# 切区与阈值都从显式配置读；这里的默认值只在配置缺项时兜底，
# 不代表任何已核实的跨 UI 布局事实，也不是固定像素框。
# 默认检出标签按第二模型自身的类名写（best-v2.pt: 0=score_cluster）；写成
# 旧检测器的 score/score_area 会让这条来源永远找不到框、静默退化为 no_detection。
_DEFAULT_SCORE_LABELS = ("score_cluster",)
_DEFAULT_ZONE_CENTER_RATIO = 0.16


class ClusterRoundReader:
    """第二检测模型的按需读取器：懒加载，只有触发时才检测与 OCR。"""

    def __init__(self, config: dict | None, *, crop_padding: int = 4,
                 min_confidence: float = 0.35) -> None:
        config = dict(config or {})
        self.enabled = bool(config.get("enabled", False))
        self.model_path = str(config.get("model_path", "") or "").strip()
        self.conf_threshold = float(config.get("conf_threshold", 0.25))
        self.score_labels = tuple(str(item) for item in (
            config.get("score_labels") or _DEFAULT_SCORE_LABELS))
        self.zone_center_ratio = float(config.get("zone_center_ratio", _DEFAULT_ZONE_CENTER_RATIO))
        self.device = str(config.get("device", "cpu") or "cpu")
        self.crop_padding = int(crop_padding)
        self.min_confidence = float(min_confidence)
        self._model = None
        self._model_fingerprint: str | None = None
        self._load_error: str | None = None

    # ── 模型装载 ──
    def _ensure_model(self):
        """懒加载权重。配置错误按配置错误口径报出，不静默降级。"""
        if self._model is not None:
            return self._model
        if self._load_error is not None:
            raise RuntimeError(self._load_error)
        if not self.enabled:
            raise RuntimeError("cluster Round 读取未启用")
        if not self.model_path:
            raise ValueError("yolo.cluster_round_text.model_path 未配置")
        resolved = Path(self.model_path).expanduser()
        if not resolved.is_absolute():
            from sbmachine.common import PROJECT_ROOT
            resolved = PROJECT_ROOT / resolved
        if not resolved.is_file():
            raise FileNotFoundError(f"yolo.cluster_round_text.model_path 不存在：{resolved}")
        try:
            from ultralytics import YOLO
        except ImportError as exc:  # pragma: no cover - 依赖缺失时明确报错
            raise RuntimeError("缺少 ultralytics，无法加载 cluster Round 检测模型") from exc
        model = YOLO(str(resolved))
        self._place_model(model)
        self._model = model
        self.model_path = str(resolved)
        self._model_fingerprint = self._fingerprint_of(resolved)
        return model

    def _place_model(self, model) -> None:
        if self.device == "cpu":
            model.to("cpu")
            return
        if self.device in ("auto", ""):
            try:
                import torch

                if torch.cuda.is_available():
                    model.to("cuda")
                    return
            except Exception:
                pass
            model.to("cpu")
            return
        model.to(self.device)

    @staticmethod
    def _fingerprint_of(path: Path) -> str:
        """权重指纹按文件内容取一次，供留痕追到具体模型。"""
        import hashlib

        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    def weights_fingerprint(self) -> str | None:
        return self._model_fingerprint

    # ── 当帧检测与切区 ──
    def _detect(self, frame) -> tuple[list[dict], float]:
        import time

        model = self._ensure_model()
        started = time.perf_counter()
        result = model(frame, verbose=False, conf=self.conf_threshold)[0]
        elapsed = time.perf_counter() - started
        names = getattr(result, "names", {}) or {}
        detections: list[dict] = []
        for box in getattr(result, "boxes", []) or []:
            cls_id = int(box.cls[0])
            label = str(names.get(cls_id, cls_id))
            score = float(box.conf[0])
            if score < self.conf_threshold:
                continue
            detections.append({
                "label": label, "confidence": score,
                "box": [float(value) for value in box.xyxy[0].tolist()],
            })
        return detections, elapsed

    def _t_zone(self, detection: dict, shape) -> dict | None:
        """由当帧检出框现算 T 区子框；几何不成立就返回 None，绝不回退写死坐标。"""
        box = detection.get("box") or []
        if len(box) != 4:
            return None
        height, width = int(shape[0]), int(shape[1])
        x1, y1, x2, y2 = (float(value) for value in box)
        box_w = x2 - x1
        if box_w <= 1.0 or y2 - y1 <= 1.0:
            return None
        cx = (x1 + x2) / 2.0
        half = self.zone_center_ratio * box_w
        raw = [cx - half, y1, cx + half, y2]
        clipped = [float(value) for value in clip_box(raw, width, height)]
        if clipped[2] - clipped[0] <= 1.0 or clipped[3] - clipped[1] <= 1.0:
            return None
        return {
            "detection_box": [round(value, 3) for value in box],
            "detection_label": detection.get("label"),
            "detection_confidence": round(float(detection.get("confidence") or 0.0), 4),
            "t_zone_raw": [round(value, 3) for value in raw],
            "t_zone_box": [round(value, 3) for value in clipped],
            "t_zone_clipped_to_frame": clipped != [round(value, 3) for value in raw],
            "zone_center_ratio": self.zone_center_ratio,
            "frame_shape": [height, width],
        }

    # ── 主入口 ──
    def read(self, frame, *, frame_sec: float, hud_calls_remaining: int,
             trigger_reason: str, reuse: bool = False) -> dict:
        """读一次当帧 T 区 Round；返回结果与可追留痕。

        只做"有没有可用读数"这一件事：无框、多框、几何或预算不成立时如实返回
        原因，不猜、不择框、不重试。身份是否成立由 aligner 的资格判断决定。
        """
        base = {
            "channel": "cluster_round_text", "frame_sec": float(frame_sec),
            "trigger_reason": str(trigger_reason), "reused": bool(reuse),
            "model_path": self.model_path, "model_fingerprint": self._model_fingerprint,
            "conf_threshold": self.conf_threshold, "zone_center_ratio": self.zone_center_ratio,
            "mask_labels": list(self.score_labels),
            "hud_calls_allowed": max(0, int(hud_calls_remaining)),
            "line_coordinate_transform": {
                "line_box": "normalized_in_engine_input_image",
                "input_box": "frame_pixels_passed_region",
                "crop_box": "frame_pixels_actual_crop",
                "transform": "line_box_is_normalized_to_actual_crop_image",
            },
        }
        if not self.enabled:
            return {**base, "status": "disabled", "round_text_obs": None, "read_refs": [],
                    "variant_inference_calls": 0, "detection_elapsed_sec": 0.0}
        if frame is None:
            return {**base, "status": "no_frame", "round_text_obs": None, "read_refs": [],
                    "variant_inference_calls": 0, "detection_elapsed_sec": 0.0}
        if hud_calls_remaining <= 0:
            return {**base, "status": "budget_exhausted", "round_text_obs": None, "read_refs": [],
                    "variant_inference_calls": 0, "detection_elapsed_sec": 0.0}

        detections, elapsed = self._detect(frame)
        base["model_fingerprint"] = self._model_fingerprint
        clusters = [item for item in detections if item.get("label") in self.score_labels]
        base["detections"] = [
            {"label": item.get("label"), "confidence": round(float(item["confidence"]), 4),
             "box": [round(float(value), 2) for value in item["box"]]}
            for item in detections
        ]
        base["score_cluster_count"] = len(clusters)
        base["detection_elapsed_sec"] = round(elapsed, 4)
        if not clusters:
            return {**base, "status": "no_detection", "round_text_obs": None, "read_refs": [],
                    "variant_inference_calls": 0}
        if len(clusters) > 1:
            # 多检出时几何关联未决：有限弃权，绝不按"哪个能读出预期局号"择框。
            return {**base, "status": "geometry_unresolved", "round_text_obs": None,
                    "read_refs": [], "variant_inference_calls": 0,
                    "t_zone_candidates": [self._t_zone(item, frame.shape) for item in clusters]}
        zone = self._t_zone(clusters[0], frame.shape)
        if zone is None:
            return {**base, "status": "geometry_unresolved", "round_text_obs": None,
                    "read_refs": [], "variant_inference_calls": 0}
        base.update(zone)

        from sbmachine.perception.hud_ocr import parse_hud_observation
        from sbmachine.perception.ocr_core import read_ocr_text

        region = {
            "box": [int(round(value)) for value in zone["t_zone_box"]],
            "roi_source": "cluster_round_text",
            "label": "timer",
            "type": "timer",
            "confidence": float(clusters[0].get("confidence") or 0.0),
        }
        base["region"] = dict(region)
        base["ocr_input_box"] = [float(value) for value in clip_box(
            region["box"], frame.shape[1], frame.shape[0], padding=self.crop_padding)]
        raw = read_ocr_text(
            frame, region, padding=self.crop_padding,
            min_accept_confidence=self.min_confidence,
            keep_line_boxes=True,
            max_calls=max(0, int(hud_calls_remaining)),
        )
        calls = int(raw.get("variant_inference_calls", 0))
        hud = parse_hud_observation(
            raw, video_time=float(frame_sec), roi_source=region["roi_source"],
            variant=str(raw.get("variant", "none")), min_confidence=self.min_confidence,
        )
        parsed = hud["round_text_obs"]
        if parsed is not None:
            parsed["variant_inference_calls"] = calls
            parsed["engine"] = raw.get("engine", "")
        return {
            **base, "status": "read", "raw": raw, "region": region,
            "round_text_obs": parsed, "timer_obs": hud["timer_obs"],
            "variant_inference_calls": calls,
            "engine": raw.get("engine", ""),
        }
