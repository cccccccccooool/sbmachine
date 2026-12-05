"""6657 风格离线录像解说 AI 项目
本文件功能：run_frame_type_slicer 的 PyQt5 调试界面（从主脚本拆出）。

启动方式：
  - 一般经主脚本进入：python tools/slicing/run_frame_type_slicer.py --gui
    （--gui 或未给 --video 时，主脚本延迟导入本模块的 run_gui）
输入数据流：界面收集的视频路径、模型权重、切段参数；点“开始切片”后以子进程调用主脚本 CLI。
输出数据流：子进程 stdout/stderr 回显到界面日志与进度条；切片产物由主脚本写出。
用法用途：人工调试切片参数，不参与 run_all 自动化链路（该链路只走 CLI）。

注意：本模块只承载 GUI，不含分类与切段构建逻辑；改动切段行为请改主脚本。
PyQt5 依赖在 SlicerWindow.__init__ 内 try-import，导入本模块本身不需要 PyQt5。
"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SLICER_SCRIPT = Path(__file__).resolve().with_name("run_frame_type_slicer.py")


class SlicerWindow:
    def __init__(self) -> None:
        try:
            from PyQt5 import QtCore, QtWidgets
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(f"Missing dependency: {exc}. Please run: pip install PyQt5") from exc

        self.QtCore = QtCore
        self.QtWidgets = QtWidgets
        self.process: QtCore.QProcess | None = None

        self.window = QtWidgets.QMainWindow()
        self.window.setWindowTitle("Frame Type Slicer")
        self.window.resize(980, 720)

        central = QtWidgets.QWidget()
        self.window.setCentralWidget(central)
        root = QtWidgets.QVBoxLayout(central)

        form = QtWidgets.QGridLayout()
        root.addLayout(form)
        self.video_edit = self._path_row(form, 0, "视频文件", "选择视频", self.choose_video)
        self.model_edit = self._path_row(form, 1, "game/break 模型", "选择模型", self.choose_model, "models/frame_type_game_break.pt")
        self.replay_model_edit = self._path_row(form, 2, "replay 标记模型", "选择模型", self.choose_replay_model, "")
        self.frame_output_edit = self._path_row(form, 3, "逐帧输出 JSONL", "选择输出", self.choose_frame_output, "output/frame_type_rows.jsonl")
        self.segment_output_edit = self._path_row(form, 4, "切片输出 JSON", "选择输出", self.choose_segment_output, "output/frame_type_segments.json")
        self.markers_edit = self._path_row(form, 5, "人工 markers", "选择JSON", self.choose_markers, "")

        params = QtWidgets.QGroupBox("参数")
        root.addWidget(params)
        params_layout = QtWidgets.QGridLayout(params)
        self.interval_spin = self._double_spin(params_layout, 0, "采样间隔秒", 1.0, 0.1, 60.0, 1)
        self.start_spin = self._double_spin(params_layout, 1, "开始秒", 0.0, 0.0, 999999.0, 1)
        self.end_spin = self._double_spin(params_layout, 2, "结束秒(0=不限制)", 0.0, 0.0, 999999.0, 1)
        self.smooth_spin = self._int_spin(params_layout, 3, "平滑窗口", 5, 1, 99)
        self.min_live_spin = self._double_spin(params_layout, 4, "最短 live 秒", 20.0, 0.0, 999999.0, 1)
        self.bridge_gap_spin = self._double_spin(params_layout, 5, "合并间隔秒", 3.0, 0.0, 999999.0, 1)
        self.live_label_edit = QtWidgets.QLineEdit("game")
        params_layout.addWidget(QtWidgets.QLabel("live 标签"), 6, 0)
        params_layout.addWidget(self.live_label_edit, 6, 1)
        self.device_edit = QtWidgets.QLineEdit("auto")
        params_layout.addWidget(QtWidgets.QLabel("设备"), 7, 0)
        params_layout.addWidget(self.device_edit, 7, 1)
        self.replay_roi_edit = QtWidgets.QLineEdit("0,0,0.32,0.18")
        params_layout.addWidget(QtWidgets.QLabel("replay ROI"), 8, 0)
        params_layout.addWidget(self.replay_roi_edit, 8, 1)
        self.replay_threshold_spin = self._double_spin(params_layout, 9, "replay 阈值", 0.65, 0.0, 1.0, 2)

        actions = QtWidgets.QHBoxLayout()
        root.addLayout(actions)
        self.run_button = QtWidgets.QPushButton("开始切片")
        self.stop_button = QtWidgets.QPushButton("停止")
        self.stop_button.setEnabled(False)
        self.command_button = QtWidgets.QPushButton("复制命令到日志")
        actions.addWidget(self.run_button)
        actions.addWidget(self.stop_button)
        actions.addWidget(self.command_button)
        actions.addStretch(1)

        self.log = QtWidgets.QPlainTextEdit()
        self.log.setReadOnly(True)
        self.progress_bar = QtWidgets.QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        root.addWidget(self.progress_bar)
        root.addWidget(self.log, 1)

        self.run_button.clicked.connect(self.start)
        self.stop_button.clicked.connect(self.stop)
        self.command_button.clicked.connect(lambda: self.append_log(" ".join(self.build_command())))

    def _path_row(self, form, row: int, label: str, button_text: str, handler, default: str = ""):
        edit = self.QtWidgets.QLineEdit(default)
        button = self.QtWidgets.QPushButton(button_text)
        button.clicked.connect(handler)
        form.addWidget(self.QtWidgets.QLabel(label), row, 0)
        form.addWidget(edit, row, 1)
        form.addWidget(button, row, 2)
        return edit

    def _double_spin(self, layout, row: int, label: str, value: float, minimum: float, maximum: float, decimals: int):
        spin = self.QtWidgets.QDoubleSpinBox()
        spin.setRange(minimum, maximum)
        spin.setDecimals(decimals)
        spin.setValue(value)
        layout.addWidget(self.QtWidgets.QLabel(label), row, 0)
        layout.addWidget(spin, row, 1)
        return spin

    def _int_spin(self, layout, row: int, label: str, value: int, minimum: int, maximum: int):
        spin = self.QtWidgets.QSpinBox()
        spin.setRange(minimum, maximum)
        spin.setValue(value)
        layout.addWidget(self.QtWidgets.QLabel(label), row, 0)
        layout.addWidget(spin, row, 1)
        return spin

    def choose_video(self) -> None:
        path, _ = self.QtWidgets.QFileDialog.getOpenFileName(self.window, "选择视频", str(PROJECT_ROOT), "Video (*.mp4 *.mkv *.avi *.mov *.flv *.webm);;All files (*)")
        if path:
            self.video_edit.setText(path)

    def choose_model(self) -> None:
        path, _ = self.QtWidgets.QFileDialog.getOpenFileName(self.window, "选择模型", str(PROJECT_ROOT), "PyTorch (*.pt *.pth);;All files (*)")
        if path:
            self.model_edit.setText(path)

    def choose_replay_model(self) -> None:
        path, _ = self.QtWidgets.QFileDialog.getOpenFileName(self.window, "选择 replay 标记模型", str(PROJECT_ROOT), "PyTorch (*.pt *.pth);;All files (*)")
        if path:
            self.replay_model_edit.setText(path)

    def choose_frame_output(self) -> None:
        path, _ = self.QtWidgets.QFileDialog.getSaveFileName(self.window, "选择逐帧输出", self.frame_output_edit.text(), "JSONL (*.jsonl);;All files (*)")
        if path:
            self.frame_output_edit.setText(path)

    def choose_segment_output(self) -> None:
        path, _ = self.QtWidgets.QFileDialog.getSaveFileName(self.window, "选择切片输出", self.segment_output_edit.text(), "JSON (*.json);;All files (*)")
        if path:
            self.segment_output_edit.setText(path)

    def choose_markers(self) -> None:
        path, _ = self.QtWidgets.QFileDialog.getOpenFileName(self.window, "选择人工 markers", str(PROJECT_ROOT), "JSON (*.json);;All files (*)")
        if path:
            self.markers_edit.setText(path)

    def build_command(self) -> list[str]:
        cmd = [
            sys.executable,
            str(SLICER_SCRIPT),
            "--video",
            self.video_edit.text(),
            "--model",
            self.model_edit.text(),
            "--replay-model",
            self.replay_model_edit.text(),
            "--replay-roi",
            self.replay_roi_edit.text(),
            "--replay-threshold",
            str(self.replay_threshold_spin.value()),
            "--frame-output",
            self.frame_output_edit.text(),
            "--segment-output",
            self.segment_output_edit.text(),
            "--markers",
            self.markers_edit.text(),
            "--interval-sec",
            str(self.interval_spin.value()),
            "--start-sec",
            str(self.start_spin.value()),
            "--smooth-window",
            str(self.smooth_spin.value()),
            "--live-label",
            self.live_label_edit.text(),
            "--min-live-sec",
            str(self.min_live_spin.value()),
            "--bridge-gap-sec",
            str(self.bridge_gap_spin.value()),
            "--device",
            self.device_edit.text(),
            "--progress-every",
            "5",
        ]
        if self.end_spin.value() > 0:
            cmd.extend(["--end-sec", str(self.end_spin.value())])
        return cmd

    def start(self) -> None:
        if not self.video_edit.text().strip():
            self.append_log("请先选择视频文件。")
            return
        if self.process is not None:
            self.append_log("已有任务正在运行。")
            return
        cmd = self.build_command()
        self.append_log("启动命令：")
        self.append_log(" ".join(cmd))
        self.progress_bar.setValue(0)
        self.process = self.QtCore.QProcess(self.window)
        self.process.setProgram(cmd[0])
        self.process.setArguments(cmd[1:])
        self.process.setWorkingDirectory(str(PROJECT_ROOT))
        self.process.readyReadStandardOutput.connect(self.read_stdout)
        self.process.readyReadStandardError.connect(self.read_stderr)
        self.process.finished.connect(self.finished)
        self.run_button.setEnabled(False)
        self.stop_button.setEnabled(True)
        self.process.start()

    def stop(self) -> None:
        if self.process is not None:
            self.process.kill()

    def read_stdout(self) -> None:
        if self.process is not None:
            text = bytes(self.process.readAllStandardOutput()).decode("utf-8", errors="replace").rstrip()
            self.update_progress_from_text(text)
            self.append_log(text)

    def read_stderr(self) -> None:
        if self.process is not None:
            self.append_log(bytes(self.process.readAllStandardError()).decode("utf-8", errors="replace").rstrip())

    def finished(self, exit_code: int, _status) -> None:
        if exit_code == 0:
            self.progress_bar.setValue(100)
        self.append_log(f"任务结束，exit_code={exit_code}")
        self.process = None
        self.run_button.setEnabled(True)
        self.stop_button.setEnabled(False)

    def append_log(self, text: str) -> None:
        if text:
            self.log.appendPlainText(text)

    def update_progress_from_text(self, text: str) -> None:
        for line in text.splitlines():
            if not line.startswith("progress:") or "%" not in line:
                continue
            try:
                percent_text = line.rsplit("(", 1)[1].split("%", 1)[0]
                self.progress_bar.setValue(max(0, min(100, int(float(percent_text)))))
            except (IndexError, ValueError):
                continue


def run_gui() -> int:
    try:
        from PyQt5 import QtWidgets
    except ImportError as exc:  # pragma: no cover
        print(f"Missing dependency: {exc}. Please run: pip install PyQt5")
        return 1
    app = QtWidgets.QApplication(sys.argv)
    ui = SlicerWindow()
    ui.window.show()
    return app.exec_()
