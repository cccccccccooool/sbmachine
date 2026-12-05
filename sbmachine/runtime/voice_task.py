"""统一解析 `voice_task` 配置，供 C 估时、speech measure 与 P4A 合成共用。

规范来源为 `semantic.voice_task`；旧 `phase4.voice_task` 仅作兼容回退。
两个来源同时存在且值不同时，向 stderr 提示并采用规范来源，不静默合并。
"""
from __future__ import annotations

import sys


def get_voice_task(config: dict) -> dict:
    """返回规范 voice_task 配置。

    规范来源 `semantic.voice_task` 存在时优先；否则回退读取旧
    `phase4.voice_task`（迁移兼容）。两个来源都存在且内容不同时，向
    stderr 记录迁移提示并选择规范来源值，不静默变更声音行为。
    """
    semantic = config.get("semantic") if isinstance(config.get("semantic"), dict) else {}
    phase4 = config.get("phase4") if isinstance(config.get("phase4"), dict) else {}
    canonical = semantic.get("voice_task")
    legacy = phase4.get("voice_task")
    canonical = canonical if isinstance(canonical, dict) else {}
    legacy = legacy if isinstance(legacy, dict) else {}

    if canonical and legacy and canonical != legacy:
        print(
            "[voice_task] semantic.voice_task 与 phase4.voice_task 同时存在且值不同；"
            "以 semantic.voice_task（规范来源）为准。请将 phase4.voice_task 迁移到 "
            "semantic.voice_task 后删除旧键。",
            file=sys.stderr,
        )
    return canonical or legacy

