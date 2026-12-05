"""封存自动线的专属门禁配置；清单线不构造、不读取这里的参数。"""
from __future__ import annotations

from dataclasses import dataclass, fields

from sbmachine.perception.segment_alignment import AlignmentConfig


@dataclass
class AutoLineConfig(AlignmentConfig):
    """自动线 M1/M2/M3 门禁参数，仅由封存自动线使用。"""

    m2_enabled: bool = True
    m2_enforcement: bool = False
    m2_q_max: float = 1.0
    m2_display_err_sec: float = 1.0
    m2_tick_err_ticks: float = 1.0
    m2_min_conflict_reads: int = 1

    m3_enabled: bool = True
    m3_enforcement: bool = False
    m3_display_err_sec: float = 1.0
    m3_tick_err_ticks: float = 1.0
    m3_pair_slack_sec: float = 0.0

    m3q_enabled: bool = True
    m3q_min_independent: int = 2
    m3q_adjacent_gap_sec: float = 2.5
    m3q_edge_margin_sec: float = 1.0

    m1_enabled: bool = True
    m1_enforcement: bool = False
    m1_display_err_sec: float = 1.0
    m1_tick_err_ticks: float = 1.0
    m1_conflict_offset_sec: float = 5.0
    m1_extrapolation_growth_sec_per_sec: float = 0.0
    m1_supported_extrapolation_sec: float = 15.0
    m1_n_min: int = 1
    m1_d_min: float = 0.8
    m1_r_min: float = 0.2
    m1_w_min: float = 0.3
    m1_gap_sec: float = 8.0


def as_auto_line_config(config: AlignmentConfig) -> AutoLineConfig:
    """把共享配置投影成封存配置；已是封存配置时原样返回。"""
    if isinstance(config, AutoLineConfig):
        return config
    shared = {item.name: getattr(config, item.name) for item in fields(AlignmentConfig)}
    return AutoLineConfig(**shared)
