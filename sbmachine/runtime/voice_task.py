"""`voice_task` 统一配置访问（sbmachine-reorganization-critical-patch-20260924.md P2-02）。

规范来源：`semantic.voice_task`。C 估时、speech measure 与 P4A 合成使用
相同解析语义。迁移期兼容读取旧的 `phase4.voice_task`：
- 规范来源存在时优先使用规范来源。
- 两个来源都存在且值不同时，记录（stderr 提示）并选择规范来源值——
  不静默合并、不因双源存在而失败。
- 新样例只写规范来源。
"""
from __future__ import annotations

import sys
from typing import Any


def get_voice_task(config: dict) -> dict:
    """返回规范 voice_task 配置。

    规范来源 `semantic.voice_task` 存在时优先；否则回退读取旧
    `phase4.voice_task`（迁移兼容）。两个来源都存在且内容不同时，向
    stderr 记录迁移提示并选择规范来源值（P2-02：不静默变更声音行为，
    也不因双源存在而失败）。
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


def get_voice_task_field(config: dict, key: str, default: Any = None) -> Any:
    """读取 voice_task 的单个字段（统一语义）。"""
    return get_voice_task(config).get(key, default)
