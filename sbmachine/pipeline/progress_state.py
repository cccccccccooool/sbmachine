"""纯标准库流水线阶段进度状态机与格式化工具。

终端 Rich TUI（`display.py`）与 Web 控制台（`workbench/pipeline_runner.py`）
共用这套阶段顺序、标签映射与 `on_stage_*` 状态收敛逻辑，避免终端与网页显示漂移，
且不把 `rich` 依赖带入纯 Web 进程。
"""
from __future__ import annotations

from pathlib import Path
import threading
import time
from typing import Any

STAGE_ORDER = (
    "demo_parse",
    "video_marking",
    "phase1",
    "phase2",
    "phase3a",
    "phase3b",
    "phase3c",
    "phase4a",
    "phase4b",
    "phase4",
)
KNOWN_STAGES = set(STAGE_ORDER)

# 同时覆盖回调短名与 config `phases:` 键名，保证两端查表一致。
STAGE_LABELS = {
    "demo_parse": "Demo 解析",
    "video_marking": "视频标记",
    "phase1": "预处理切片",
    "phase2": "Phase2 YOLO/OCR",
    "phase3a": "Phase3a 规则事实",
    "phase3b": "Phase3b 风格化",
    "phase3c": "Phase3c LLM-C 润色",
    "phase4a": "Phase4a TTS 合成",
    "phase4b": "Phase4b 混流出片",
    "phase4": "Phase4 TTS 合成",
    "preprocess_slice": "预处理切片",
    "phase1_slice": "预处理切片",
    "phase2_yolo": "Phase2 YOLO/OCR",
    "phase3a_semantic": "Phase3a 规则事实",
    "phase3b_semantic": "Phase3b 风格化",
    "phase3c_render": "Phase3c LLM-C 润色",
    "phase4a_synthesize": "Phase4a TTS 合成",
    "phase4b_mux": "Phase4b 混流出片",
}


def fmt_duration(seconds: float | None) -> str:
    """秒数格式化为 MM:SS，异常输入返回 --:--。"""
    try:
        total = int(max(0.0, float(seconds)))
    except (TypeError, ValueError):
        return "--:--"
    return f"{total // 60:02d}:{total % 60:02d}"


def fmt_size(num_bytes: int | None) -> str:
    """字节数格式化为人类可读大小。"""
    try:
        size = float(num_bytes)
    except (TypeError, ValueError):
        return "-"
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} GB"


def describe_path(path: Any) -> str | None:
    """产物路径描述：文件给大小，目录给文件数，不存在返回 None。"""
    try:
        target = Path(path)
        if target.is_file():
            return f"{target.name}  {fmt_size(target.stat().st_size)}"
        if target.is_dir():
            files = [item for item in target.iterdir() if item.is_file()]
            return f"{target.name}/  {len(files)} 个文件"
    except (OSError, ValueError, TypeError):
        return None
    return None


def stage_label(name: Any) -> str:
    """阶段名 → 显示名；未知名称原样返回。"""
    return STAGE_LABELS.get(str(name), str(name))


def join_stages(names: Any) -> str:
    """阶段名列表 → `Demo 解析 · 视频标记` 形式；空列表给占位符。"""
    try:
        labels = [stage_label(name) for name in list(names or [])]
    except TypeError:
        labels = []
    return " · ".join(labels) if labels else "（无）"


def enabled_stages(config: Any) -> list[str]:
    """从配置解析已启用阶段，并按展示顺序排列。"""
    from sbmachine.pipeline.preflight import enabled_phases

    try:
        active = set(enabled_phases(config if isinstance(config, dict) else {}))
    except Exception:
        return []
    return [name for name in STAGE_ORDER if name in active]


class PipelineProgressState:
    """纯状态机：接收 `run_all()` 的阶段回调，产出线程安全的进度与产物快照。

    所有回调方法都吞掉自身异常，确保展示状态不会打断流水线执行。
    """

    def __init__(self, stages: list[str], *, on_change: Any = None) -> None:
        self._lock = threading.RLock()
        self._on_change = on_change
        self.stages = list(stages)
        self.status: dict[str, str] = {stage: "pending" for stage in self.stages}
        self.started: dict[str, float] = {}
        self.elapsed: dict[str, float] = {}
        self.attempt: dict[str, int] = {stage: 0 for stage in self.stages}
        self.completed: dict[str, int | None] = {stage: None for stage in self.stages}
        self.total: dict[str, int | None] = {stage: None for stage in self.stages}
        self.unit: dict[str, str | None] = {stage: None for stage in self.stages}
        self.detail: dict[str, str | None] = {stage: None for stage in self.stages}
        self.artifacts: dict[str, list[str]] = {}
        self.artifact_paths: dict[str, list[str]] = {}
        self.error: tuple[str, str] | None = None
        self.run_started = time.monotonic()

    @property
    def total_elapsed(self) -> float:
        return time.monotonic() - self.run_started

    def _notify(self, event_kind: str, stage: str, message: str = "") -> None:
        if self._on_change is None:
            return
        try:
            self._on_change(event_kind, stage, message)
        except Exception:
            pass

    def _track(self, stage: str) -> None:
        if stage not in self.status:
            self.status[stage] = "pending"
            self.attempt[stage] = 0
            self.completed[stage] = None
            self.total[stage] = None
            self.unit[stage] = None
            self.detail[stage] = None
            self.stages.append(stage)
            self.stages.sort(key=lambda name: STAGE_ORDER.index(name) if name in STAGE_ORDER else 99)

    def on_stage_start(self, stage: Any) -> None:
        try:
            name = str(stage)
            if name not in KNOWN_STAGES:
                return
            with self._lock:
                self._track(name)
                self.attempt[name] += 1
                self.started[name] = time.monotonic()
                self.elapsed.pop(name, None)
                self.completed[name] = None
                self.total[name] = None
                self.unit[name] = None
                self.detail[name] = None
                self.status[name] = "running"
            self._notify("stage_start", name)
        except Exception:
            pass

    def on_stage_progress(
        self,
        stage: Any,
        completed: Any = None,
        total: Any = None,
        unit: Any = None,
        detail: Any = None,
    ) -> None:
        """接收真实工作单元计数；非法、乱序和终态后的事件全部忽略。"""
        try:
            name = str(stage)
            if name not in KNOWN_STAGES:
                return
            if completed is not None and (isinstance(completed, bool) or not isinstance(completed, int) or completed < 0):
                return
            if total is not None and (isinstance(total, bool) or not isinstance(total, int) or total < 0):
                return
            if total == 0 and completed not in (None, 0):
                return
            if completed is not None and total is not None and completed > total:
                return
            if unit is not None and (not isinstance(unit, str) or not unit):
                return
            if detail is not None and not isinstance(detail, str):
                return
            with self._lock:
                if self.status.get(name) != "running":
                    return
                prior_total = self.total.get(name)
                if total is not None and prior_total is not None and total != prior_total:
                    return
                prior_completed = self.completed.get(name)
                if completed is not None and prior_completed is not None and completed < prior_completed:
                    return
                if total is not None:
                    self.total[name] = total
                if completed is not None:
                    self.completed[name] = completed
                if unit is not None:
                    self.unit[name] = unit
                if detail is not None:
                    self.detail[name] = detail
            summary = f"{completed}/{total} {unit or ''}".strip() if total is not None and completed is not None else ""
            self._notify("stage_progress", name, summary or (detail or ""))
        except Exception:
            pass

    def on_stage_done(self, stage: Any, artifacts: Any = None) -> None:
        try:
            name = str(stage)
            if name not in KNOWN_STAGES:
                return
            with self._lock:
                self._track(name)
                started = self.started.get(name)
                self.elapsed[name] = (time.monotonic() - started) if started is not None else 0.0
                self.status[name] = "done"
                described = []
                paths = []
                for item in list(artifacts or []):
                    paths.append(str(item))
                    item_text = describe_path(item)
                    if item_text:
                        described.append(item_text)
                self.artifacts[name] = described
                self.artifact_paths[name] = paths
            self._notify("stage_done", name, " · ".join(described))
        except Exception:
            pass

    def on_error(self, stage: Any, message: Any = "") -> None:
        try:
            name = str(stage)
            if name not in KNOWN_STAGES:
                return
            text = str(message)
            with self._lock:
                self.error = (name, text)
                self._track(name)
                started = self.started.get(name)
                self.elapsed[name] = (time.monotonic() - started) if started is not None else 0.0
                self.status[name] = "failed"
            self._notify("error", name, text)
        except Exception:
            pass

    def on_stage_canceled(self, stage: Any, message: Any = "") -> None:
        try:
            name = str(stage)
            if name not in KNOWN_STAGES:
                return
            text = str(message)
            with self._lock:
                self._track(name)
                started = self.started.get(name)
                self.elapsed[name] = (time.monotonic() - started) if started is not None else 0.0
                self.detail[name] = text or self.detail.get(name)
                self.status[name] = "canceled"
            self._notify("stage_canceled", name, text)
        except Exception:
            pass

    def callbacks(self) -> dict:
        return {
            "on_stage_start": self.on_stage_start,
            "on_stage_progress": self.on_stage_progress,
            "on_stage_done": self.on_stage_done,
            "on_stage_canceled": self.on_stage_canceled,
            "on_error": self.on_error,
        }

    def snapshot(self) -> dict[str, Any]:
        """导出可 JSON 序列化的当前进度快照，供 Web 控制台渲染。"""
        with self._lock:
            now = time.monotonic()
            rows = []
            for name in self.stages:
                state = self.status.get(name, "pending")
                if state == "running":
                    started = self.started.get(name)
                    spent = (now - started) if started is not None else 0.0
                elif state in {"done", "failed", "canceled"}:
                    spent = self.elapsed.get(name, 0.0)
                else:
                    spent = 0.0
                rows.append({
                    "id": name,
                    "label": stage_label(name),
                    "status": state,
                    "elapsed_sec": round(spent, 1),
                    "elapsed_text": fmt_duration(spent) if state != "pending" else "--:--",
                    "completed": self.completed.get(name),
                    "total": self.total.get(name),
                    "unit": self.unit.get(name),
                    "detail": self.detail.get(name),
                    "artifacts": list(self.artifacts.get(name) or []),
                    "artifact_paths": list(self.artifact_paths.get(name) or []),
                })
            return {
                "total_elapsed_sec": round(now - self.run_started, 1),
                "total_elapsed_text": fmt_duration(now - self.run_started),
                "stages": rows,
                "error": {"stage": self.error[0], "message": self.error[1]} if self.error else None,
            }
