"""C 选项包消费侧使用的渲染时间基换算。

保留在历史 import 路径上；排程器本体已随 direct 内容选项链退役。
"""
from __future__ import annotations


def slot_ticks(start_sec: float, end_sec: float, fps: float) -> tuple[int, int]:
    """渲染时间基 tick：秒 × render_timebase_fps（不是 DEM tick）。"""
    from sbmachine.media.clock import round_half_even

    return round_half_even(float(start_sec) * float(fps)), round_half_even(float(end_sec) * float(fps))
