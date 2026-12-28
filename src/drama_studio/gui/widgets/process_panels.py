"""Views shown in place of empty editing tools or a locked timeline."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QSignalBlocker, Signal
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QPlainTextEdit,
    QProgressBar,
    QVBoxLayout,
    QWidget,
)

from drama_studio.gui.widgets.studio_controls import button, label, rule, set_role
from drama_studio.models import EpisodeTask, TaskMode


class EpisodeSetup(QWidget):
    """Explain which source wins before running the first job for the selected clip."""

    choose = Signal(str)
    bind = Signal(str)
    showLog = Signal()
    retry = Signal()

    def __init__(self):
        super().__init__()
        content = QVBoxLayout(self)
        content.setContentsMargins(16, 13, 16, 12)
        content.setSpacing(9)
        self.heading = label("本集字幕来源", "SectionTitle")
        content.addWidget(self.heading)
        self.note = label("", "MutedLabel")
        self.note.setWordWrap(True)
        content.addWidget(self.note)
        self.choices = QWidget()
        rows = QVBoxLayout(self.choices)
        rows.setContentsMargins(0, 2, 0, 0)
        rows.setSpacing(6)
        self.options = {}
        for mode, title, glyph in (
            (TaskMode.SCRIPT_MATCH, "匹配分集文稿", "file"),
            (TaskMode.SRT_FIX, "修正已有 SRT", "cc"),
            (TaskMode.ASR_GENERATE, "仅用原片识别", "mix"),
        ):
            row = QHBoxLayout()
            item = button(title, glyph, style="SourceChoice", size=17)
            item.setCheckable(True)
            item.setFixedWidth(151)
            item.clicked.connect(lambda _checked, key=mode: self._select(key))
            row.addWidget(item)
            source = label("", "MutedLabel", flexible=True)
            row.addWidget(source, 1)
            action = button("", "link", "绑定或更换本集文件", tone="muted", size=15)
            action.clicked.connect(lambda _checked, key=mode: self.bind.emit(key.value))
            action.setVisible(mode != TaskMode.ASR_GENERATE)
            row.addWidget(action)
            rows.addLayout(row)
            self.options[mode] = (item, source, action)
        content.addWidget(self.choices)
        self.message = QPlainTextEdit()
        self.message.setReadOnly(True)
        self.message.setObjectName("FailureDetail")
        self.message.setAccessibleName("本集失败原因")
        self.message.setMinimumHeight(74)
        self.message.hide()
        content.addWidget(self.message, 1)
        self.recovery = QWidget()
        bottom = QHBoxLayout(self.recovery)
        bottom.setContentsMargins(0, 0, 0, 0)
        logs = button("运行日志", "list", style="Slim")
        logs.clicked.connect(self.showLog.emit)
        again = button("重试本集", "refresh", style="PrimaryButton", tone="white")
        again.clicked.connect(self.retry.emit)
        bottom.addWidget(logs)
        bottom.addStretch()
        bottom.addWidget(again)
        content.addWidget(self.recovery)
        self.recovery.hide()
        self.help = label("", "SoftBanner")
        self.help.setWordWrap(True)
        content.addWidget(self.help)
        content.addStretch()

    def _select(self, key: TaskMode):
        self.options[key][0].setChecked(True)
        self.choose.emit(key.value)

    def display(self, task: EpisodeTask | None, *, strict: bool, busy: bool):
        self.choices.setVisible(bool(task and task.status != "error"))
        failed = bool(task and task.status == "error")
        self.message.setVisible(failed)
        self.help.setVisible(bool(task) and not failed)
        self.recovery.setVisible(failed)
        if not task:
            self.heading.setText("等待导入")
            self.note.setText("把粗剪视频拖到窗口，或点击剧集栏的「导入」。")
            return
        if failed:
            self.heading.setText(f"{task.episode_label}  ·  处理失败")
            self.note.setText(task.status_message)
            self.message.setPlainText(task.error_message or "请核对本集素材和运行日志。")
            return
        current = task.resolve_effective_mode()
        self.heading.setText(f"{task.episode_label}  ·  字幕来源")
        self.note.setText(
            "正在处理本批，完成后可以校对字幕。"
            if busy
            else "单击切换本集的处理方式。点击右上方「开始处理」后生成字幕。"
        )
        for mode, file in (
            (TaskMode.SCRIPT_MATCH, task.script_path),
            (TaskMode.SRT_FIX, task.srt_path),
            (TaskMode.ASR_GENERATE, task.video_path),
        ):
            item, source, change = self.options[mode]
            with QSignalBlocker(item):
                item.setChecked(mode == current)
            source.setText(Path(file).name if file else "未绑定")
            source.setToolTip(file or "点击右侧按钮选择文件")
            change.setToolTip("更换本集文件" if file else "绑定本集文件")
        missing = (current == TaskMode.SCRIPT_MATCH and not task.script_path) or (
            current == TaskMode.SRT_FIX and not task.srt_path
        )
        set_role(self.help, "WarningBanner" if missing else "SoftBanner")
        if missing:
            self.help.setText(
                "还缺少分集文稿，请先绑定文件。"
                if current == TaskMode.SCRIPT_MATCH
                else "还缺少 SRT 字幕，请先绑定文件。"
            )
        elif current == TaskMode.SCRIPT_MATCH:
            self.help.setText(
                "按分集文稿出字。原声只定时间，多说会被标注，缺音或调序时请先确认。"
                if strict
                else "当前保留实录增删，并按文稿校正同音和近音字。"
            )
        elif current == TaskMode.SRT_FIX:
            self.help.setText("已选用现有 SRT。要按分集文稿直接生成，请选择「匹配分集文稿」。")
        else:
            self.help.setText("识别原片里的对白并生成字幕。绑定分集文稿后，也可以按文稿出字。")


class RunProgress(QFrame):
    """Current episode and aggregate progress are different quantities."""

    def __init__(self):
        super().__init__()
        self.setObjectName("Timeline")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(21, 13, 21, 13)
        layout.setSpacing(7)
        top = QHBoxLayout()
        top.addWidget(label("处理进度", "PageTitle"))
        self.scope = label("", "QuietChip")
        top.addWidget(self.scope)
        top.addStretch()
        self.details = button("运行日志", "list", style="Slim", size=15)
        top.addWidget(self.details)
        layout.addLayout(top)
        layout.addWidget(rule())
        layout.addStretch()
        current = QHBoxLayout()
        self.current = label("正在准备", "SectionTitle", flexible=True)
        self.single = label("", "MutedLabel")
        current.addWidget(self.current, 1)
        current.addWidget(self.single)
        layout.addLayout(current)
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setTextVisible(False)
        self.progress.setObjectName("Aggregate")
        self.progress.setAccessibleName("整批处理进度")
        self.progress.setFixedHeight(9)
        layout.addWidget(self.progress)
        totals = QHBoxLayout()
        self.counts = label("", "MutedLabel", flexible=True)
        totals.addWidget(self.counts, 1)
        self.total = label("", "MetricsLabel")
        totals.addWidget(self.total)
        layout.addLayout(totals)
        layout.addStretch()

    def refresh(self, tasks: list[EpisodeTask], percent: int):
        self.scope.setText(f"本批 {len(tasks)} 集")
        running = next((t for t in tasks if t.status == "running"), None)
        self.current.setText(
            f"{running.episode_label}   ·   {running.status_message}" if running else "正在准备任务…"
        )
        self.current.setToolTip(self.current.text())
        self.single.setText(f"本集 {running.progress:.0%}" if running else "")
        waiting = sum(t.status == "done" and t.qc_status == "awaiting_confirmation" for t in tasks)
        done = sum(t.status == "done" for t in tasks) - waiting
        failed = sum(t.status == "error" for t in tasks)
        self.counts.setText(f"已完成 {done}    ·    待确认 {waiting}    ·    失败 {failed}")
        self.progress.setValue(percent)
        self.total.setText(f"总进度  {percent}%")
