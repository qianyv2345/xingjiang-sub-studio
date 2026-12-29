"""Focused video preview and time-range audio editing for the selected episode."""

from copy import deepcopy
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtMultimedia import QMediaPlayer
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QListWidget,
    QSpinBox,
    QSlider,
    QVBoxLayout,
    QWidget,
)
from drama_studio.gui.widgets.studio_controls import button as studio_button, label as studio_label
from drama_studio.gui.widgets.studio_monitor import StudioMonitor
from drama_studio.models import GainRange


class SentenceVolumeDialog(QDialog):
    """Adjust one selected interval without exposing gain nodes or timestamps to edit."""

    def __init__(self, cue, initial_db, parent=None):
        super().__init__(parent)
        self.setWindowTitle("本句音量")
        self.setFixedWidth(420)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 18, 22, 18)
        layout.setSpacing(14)
        layout.addWidget(studio_label(f"第 {cue.index} 条    {cue.start_ms/1000:.3f} – {cue.end_ms/1000:.3f} 秒"))
        line = studio_label(cue.effective_text, "SectionTitle")
        line.setTextFormat(Qt.TextFormat.PlainText)
        line.setWordWrap(True)
        layout.addWidget(line)
        self.value = studio_label("", "SectionTitle")
        self.value.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.value)
        adjust = QHBoxLayout()
        self.down = studio_button("小一点", "remove", "减小 2 dB", style="Outline")
        self.up = studio_button("大一点", "add", "增大 2 dB", style="Outline")
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setAccessibleName("本句音量调整（每格半分贝）")
        self.slider.setRange(-24, 24)
        self.slider.setValue(round(initial_db * 2))
        self.slider.valueChanged.connect(self._show_value)
        self.down.clicked.connect(lambda: self.slider.setValue(self.slider.value() - 4))
        self.up.clicked.connect(lambda: self.slider.setValue(self.slider.value() + 4))
        adjust.addWidget(self.down)
        adjust.addWidget(self.slider, 1)
        adjust.addWidget(self.up)
        layout.addLayout(adjust)
        self._show_value()
        note = studio_label("本句时间内的对白和音效一起调整。应用后自动试听，可撤销。")
        note.setWordWrap(True)
        layout.addWidget(note)
        actions = QHBoxLayout()
        self.reset = studio_button("恢复默认", "undo", style="Link")
        self.reset.clicked.connect(lambda: self.slider.setValue(0))
        cancel = studio_button("取消")
        cancel.clicked.connect(self.reject)
        self.apply = studio_button("应用并试听", "play", style="PrimaryButton")
        self.apply.clicked.connect(self.accept)
        self.apply.setDefault(True)
        self.slider.setFocus()
        actions.addWidget(self.reset)
        actions.addStretch()
        actions.addWidget(cancel)
        actions.addWidget(self.apply)
        layout.addLayout(actions)

    @property
    def db(self):
        return self.slider.value() / 2

    def _show_value(self):
        self.value.setText(f"{'调大' if self.db > 0 else '调小'} {abs(self.db):g} dB" if self.db else "保持均衡音量")
        self.down.setEnabled(self.slider.value() > self.slider.minimum())
        self.up.setEnabled(self.slider.value() < self.slider.maximum())


class _MonitorSurface(QWidget):
    """A second viewport shares the same decoded frame and subtitle timeline."""

    def __init__(self, source: StudioMonitor, parent):
        super().__init__(parent)
        self.source = source
        source.pictureChanged.connect(self.update)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setAccessibleName("独立原片预览")

    def videoSink(self):
        return self.source.sink

    def paintEvent(self, event):
        self.source.render_on(self)

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.source.toggleRequested.emit()
            event.accept()


class VideoPreview(QDialog):
    def __init__(self, audio_player, parent, *, monitor: StudioMonitor | None = None):
        super().__init__(parent)
        self.setWindowTitle("原片预览")
        self.setWindowFlag(Qt.WindowType.WindowMaximizeButtonHint, True)
        self.resize(854, 536)
        self.clock = audio_player
        self._standalone = monitor is None
        self.monitor = monitor or StudioMonitor(audio_player, self)
        if self._standalone:
            self.monitor.hide()
            self.monitor.toggleRequested.connect(self._toggle_local)
        self.player = self.monitor.player
        self.own_audio = self.monitor.audio
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.video = _MonitorSurface(self.monitor, self)
        layout.addWidget(self.video, 1)
        controls = QHBoxLayout()
        controls.setContentsMargins(14, 8, 14, 8)
        self.name = studio_label("", "SectionTitle", flexible=True)
        controls.addWidget(self.name, 1)
        self.play_button = studio_button("播放 / 暂停", "play", "播放 / 暂停  空格", style="Slim")
        self.play_button.clicked.connect(self.toggle_play)
        controls.addWidget(self.play_button)
        done = studio_button("返回工作区", "back", "关闭独立预览  Esc", style="Slim")
        done.clicked.connect(self.close)
        controls.addWidget(done)
        layout.addLayout(controls)

    def open_video(self, path):
        self.name.setText(Path(path).name)
        self.name.setToolTip(str(path))
        if self._standalone:
            self.monitor.set_clip(str(path))
        self.show()
        self.monitor.set_mirrored(True)
        self.raise_()

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Space:
            if not event.isAutoRepeat():
                self.toggle_play()
            event.accept()
        else:
            super().keyPressEvent(event)

    def _toggle_local(self):
        if self.clock.source().isEmpty():
            self.monitor.toggle_original()
        elif self.clock.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
            self.clock.pause()
        else:
            self.clock.play()

    def toggle_play(self):
        self.monitor.toggleRequested.emit()

    def hideEvent(self, event):
        if not event.spontaneous():
            self.monitor.set_mirrored(False)
        super().hideEvent(event)


class RangeEditor(QDialog):
    def __init__(self, cue, ranges, duration, parent=None):
        super().__init__(parent)
        self.setWindowTitle("本集局部音量")
        self.ranges = deepcopy(ranges)
        self.resize(438, 490)
        lay = QVBoxLayout(self)
        lay.setSpacing(10)
        lay.setContentsMargins(16, 16, 16, 16)
        lay.addWidget(studio_label("区间音量", "PageTitle"))
        source = cue.effective_text if cue else "可手动指定起点和终点。"
        context = studio_label(" ".join(source.split()), "SoftBanner")
        context.setWordWrap(True)
        context.setToolTip(source)
        lay.addWidget(context)
        form = QFormLayout()
        self.start, self.end = QSpinBox(), QSpinBox()
        for spin in (self.start, self.end):
            spin.setRange(0, duration)
            spin.setSuffix(" ms")
        self.start.setValue(cue.start_ms if cue else 0)
        self.end.setValue(cue.end_ms if cue else duration)
        self.words = QComboBox()
        if cue:
            self.words.addItem("整句", (cue.start_ms, cue.end_ms))
            # Boundaries are the actual stored character timings. Group contiguous
            # Latin characters using whitespace in the displayed sentence.
            import re

            timings = cue.char_timings
            units = re.findall(
                r"[A-Za-zÀ-ɏ0-9]+(?:['’.-][A-Za-zÀ-ɏ0-9]+)*|[\u4e00-\u9fff]",
                cue.raw_text,
            )
            i = 0
            for term in units:
                n = len(term)
                if (
                    i + n > len(timings)
                    or "".join(t.char for t in timings[i : i + n]).casefold()
                    != term.casefold()
                ):
                    break
                self.words.addItem(
                    f"{term} · {timings[i].start_ms} ms",
                    (timings[i].start_ms, timings[i + n - 1].end_ms),
                )
                i += n
            self.words.currentIndexChanged.connect(self._select_word)
            form.addRow("对白定位", self.words)
        form.addRow("起点", self.start)
        form.addRow("终点", self.end)
        self.gain = QDoubleSpinBox()
        self.gain.setRange(-36, 24)
        self.gain.setSuffix(" dB")
        form.addRow("区间增益", self.gain)
        lay.addLayout(form)
        self.gain.setSingleStep(0.5)
        self.gain.setDecimals(2)
        self.list = QListWidget()
        self.list.setObjectName("Jobs")
        self.list.setAccessibleName("本集调整区间")
        bar = QHBoxLayout()
        self.summary = studio_label("已添加 0 段", "MutedLabel", flexible=True)
        bar.addWidget(self.summary, 1)
        self.remove_button = studio_button("移除", "remove", style="Slim")
        self.remove_button.clicked.connect(self.remove)
        bar.addWidget(self.remove_button)
        self.add_button = studio_button("添加区间", "add", style="Outline")
        self.add_button.clicked.connect(self.add)
        bar.addWidget(self.add_button)
        lay.addLayout(bar)
        lay.addWidget(self.list, 1)
        self.notice = studio_label("添加区间并保存后，请在「音频」重新均衡本集。")
        self.notice.setWordWrap(True)
        lay.addWidget(self.notice)
        self.start.valueChanged.connect(self._validate)
        self.end.valueChanged.connect(self._validate)
        self.list.currentRowChanged.connect(lambda row: self.remove_button.setEnabled(row >= 0))
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText("保存区间")
        buttons.button(QDialogButtonBox.StandardButton.Ok).setObjectName("PrimaryButton")
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText("取消")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        lay.addWidget(buttons)
        self.refresh()
        self._validate()

    def _validate(self):
        valid = self.start.value() < self.end.value()
        self.add_button.setEnabled(valid)
        self.notice.setText(
            "添加区间并保存后，请在「音频」重新均衡本集。" if valid else "终点需要晚于起点。"
        )

    def _select_word(self):
        start, end = self.words.currentData()
        self.start.setValue(start)
        self.end.setValue(end)

    def refresh(self):
        self.list.clear()
        self.summary.setText(f"已添加 {len(self.ranges)} 段")
        self.remove_button.setEnabled(False)
        for item in self.ranges:
            self.list.addItem(
                f"{item.start_ms} – {item.end_ms} ms    {item.gain_db:+.2f} dB"
            )

    def add(self):
        if self.start.value() < self.end.value():
            self.ranges.append(
                GainRange(self.start.value(), self.end.value(), self.gain.value())
            )
            self.refresh()
            self.list.setCurrentRow(len(self.ranges) - 1)

    def remove(self):
        index = self.list.currentRow()
        if index >= 0:
            self.ranges.pop(index)
            self.refresh()
