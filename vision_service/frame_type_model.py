"""帧类型分类器（game/break）模型工具。

被 tools/slicing/run_frame_type_slicer.py 导入调用，提供模型构建、图像预处理、
checkpoint 加载和单帧/批量预测功能。
默认使用 MobileNetV3-Small：训练时迁移学习效果更强，推理仍足够轻量，适合本地低成本运行。
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


DEFAULT_FRAME_LABELS = ["game", "break"]

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype="float32")
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype="float32")


def resolve_device(value: str):
    """解析设备字符串为 torch.device；"auto" 或 None 时自动选择 cuda/cpu。"""
    import torch

    if value and value != "auto":
        return torch.device(value)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_frame_type_model(num_classes: int, pretrained: bool = False):
    """构建 MobileNetV3-Small 分类模型（替换分类头为 num_classes 类）。"""
    import torch.nn as nn
    from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

    weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
    model = mobilenet_v3_small(weights=weights)
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, num_classes)
    return model


def normalize_image_array(image: np.ndarray) -> np.ndarray:
    """对 RGB 图像数组（HWC）做 ImageNet 归一化并转置为 CHW。"""
    array = image.astype("float32") / 255.0
    array = (array - IMAGENET_MEAN) / IMAGENET_STD
    return np.transpose(array, (2, 0, 1))


def frame_to_tensor(frame_bgr: np.ndarray, img_size: int):
    """将 BGR 视频帧预处理为形状 (1, 3, img_size, img_size) 的模型输入 tensor。"""
    import cv2
    import torch

    image = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, (img_size, img_size), interpolation=cv2.INTER_AREA)
    array = normalize_image_array(image)
    return torch.from_numpy(array).unsqueeze(0)


def load_checkpoint(path: str | Path, device: Any):
    """加载训练好的 checkpoint，返回 (model, labels, img_size, checkpoint) 四元组。"""
    import torch

    try:
        checkpoint = torch.load(str(path), map_location=device, weights_only=True)
    except Exception:
        # checkpoint 含非 tensor 数据（labels/img_size 等）时回退，允许受信任的本地模型
        checkpoint = torch.load(str(path), map_location=device, weights_only=False)
    labels = list(checkpoint.get("labels") or DEFAULT_FRAME_LABELS)
    img_size = int(checkpoint.get("img_size", 224))
    model = build_frame_type_model(len(labels), pretrained=False).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, labels, img_size, checkpoint


def predict_frame(model, labels: list[str], frame_bgr: np.ndarray, img_size: int, device: Any) -> dict:
    """对单帧分类，返回含 label/confidence/probs 的预测结果。"""
    import torch

    tensor = frame_to_tensor(frame_bgr, img_size).to(device)
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)[0].detach().cpu().numpy()
    index = int(np.argmax(probs))
    return {
        "label": labels[index],
        "confidence": round(float(probs[index]), 6),
        "probs": {label: round(float(probs[i]), 6) for i, label in enumerate(labels)},
    }


def predict_frames_batch(
    model,
    labels: list[str],
    frames_bgr: list[np.ndarray],
    img_size: int,
    device: Any,
    batch_size: int = 32,
) -> list[dict]:
    """对多帧做分批推理，返回与 predict_frame 结构一致的结果列表。

    GPU 场景下单进程批推理吞吐远高于逐帧调用；CPU 场景批量亦可减少 Python
    层开销。输出顺序与输入 frames_bgr 一一对应。
    """
    import torch

    chunk_size = max(1, int(batch_size))
    outputs: list[dict] = []
    for start in range(0, len(frames_bgr), chunk_size):
        chunk = frames_bgr[start : start + chunk_size]
        tensors = torch.cat(
            [frame_to_tensor(frame, img_size) for frame in chunk],
            dim=0,
        ).to(device)
        with torch.no_grad():
            logits = model(tensors)
            probs = torch.softmax(logits, dim=1).detach().cpu().numpy()
        for row in probs:
            index = int(np.argmax(row))
            outputs.append(
                {
                    "label": labels[index],
                    "confidence": round(float(row[index]), 6),
                    "probs": {label: round(float(row[i]), 6) for i, label in enumerate(labels)},
                }
            )
    return outputs
