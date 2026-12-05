"""图像区域裁剪与遮罩工具函数。

被 sbmachine/perception 的检测、OCR、roster 等模块导入调用，
提供 UI 区域分类（region_type/screen_side_for_label）与坐标裁剪（clip_box/crop_frame）。
"""
from __future__ import annotations

from typing import Any, Iterable


PLAYER_HUD_REGION_LABELS = {
    "left_player_hud_group",
    "right_player_hud_group",
    "player_hud_group_unknown",
}

KILLFEED_REGION_LABELS = {"killfeed", "killfeed_area"}
TIMER_REGION_LABELS = {"timer", "timer_area", "round_timer"}
C4_REGION_LABELS = {"c4", "c4_area", "c4_status"}
MINIMAP_REGION_LABELS = {"minimap", "radar", "minimap_area"}
TOP_HUD_REGION_LABELS = {"top_hud", "top_ui", "score", "score_area"}
POV_NAME_REGION_LABELS = {"pov_name", "pov_name_area", "pov_player_bar", "pov_marker_bar"}


def region_type(label: str) -> str:
    """根据 YOLO 标签返回区域类型字符串（player_hud_group/killfeed/timer/c4/minimap/top_hud/pov_name/unknown）。"""
    text = str(label or "").strip()
    if text in PLAYER_HUD_REGION_LABELS:
        return "player_hud_group"
    if text in KILLFEED_REGION_LABELS:
        return "killfeed"
    if text in TIMER_REGION_LABELS:
        return "timer"
    if text in C4_REGION_LABELS:
        return "c4"
    if text in MINIMAP_REGION_LABELS:
        return "minimap"
    if text in TOP_HUD_REGION_LABELS:
        return "top_hud"
    if text in POV_NAME_REGION_LABELS:
        return "pov_name"
    return "unknown"


def screen_side_for_label(label: str) -> str:
    """根据标签前缀返回屏幕方位（left/right/unknown）。"""
    text = str(label or "").strip()
    if text.startswith("left_"):
        return "left"
    if text.startswith("right_"):
        return "right"
    return "unknown"


def clip_box(box: Iterable[float], width: int, height: int, *, padding: int = 0) -> list[int]:
    """将浮点坐标框 [x1, y1, x2, y2] 裁剪到画面边界内，padding 为向外扩展的像素数。

    Raises
    ------
    ValueError
        框不是 4 个数，或裁剪后为空（x2<=x1 或 y2<=y1）。
    """
    values = list(box)
    if len(values) != 4:
        raise ValueError(f"box must contain 4 numbers, got: {values}")
    x1, y1, x2, y2 = [float(v) for v in values]
    x1 = max(0, min(width, int(round(x1 - padding))))
    y1 = max(0, min(height, int(round(y1 - padding))))
    x2 = max(0, min(width, int(round(x2 + padding))))
    y2 = max(0, min(height, int(round(y2 + padding))))
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"invalid clipped box: {[x1, y1, x2, y2]}")
    return [x1, y1, x2, y2]


def crop_frame(frame: Any, box: Iterable[float], *, padding: int = 0) -> Any:
    """从帧中裁剪指定区域，返回裁剪后图像（numpy 数组的 copy）。"""
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = clip_box(box, width, height, padding=padding)
    return frame[y1:y2, x1:x2].copy()
