"""Focused video preview and time-range audio editing for the selected episode."""

from copy import deepcopy
from pathlib import Path

from PySide6.QtCore import QUrl
from PySide6.QtMultimedia import QMediaPlayer, QAudioOutput
from PySide6.QtMultimediaWidgets import QVideoWidget
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
)
from drama_studio.models import GainRange


class VideoPreview(QDialog):
    def __init__(self, audio_player, parent):
        super().__init__(parent)
        self.setWindowTitle("粗剪视频预览")
        self.resize(720, 480)
        self.clock = audio_player
        self.player = QMediaPlayer(self)
        self.own_audio = QAudioOutput(self)
        self.player.setAudioOutput(self.own_audio)
        layout = QVBoxLayout(self)
        self.video = QVideoWidget()
        self.caption = QLabel()
        self.caption.setWordWrap(True)
        self.caption.setStyleSheet("font-size: 19px;")
        self.player.setVideoOutput(self.video)
        layout.addWidget(self.video, 1)
        layout.addWidget(self.caption)
        self.play_button = QPushButton("播放 / 暂停")
        self.play_button.clicked.connect(self.toggle_play)
        layout.addWidget(self.play_button)
        self.clock.sourceChanged.connect(
            lambda _: self.sync(self.clock.position(), force=True)
        )
        self.player.errorOccurred.connect(lambda error, msg: self.caption.setText(msg))
        self.clock.positionChanged.connect(self.sync)
        self.clock.playbackStateChanged.connect(
            lambda _: self.sync(self.clock.position())
        )
        self.player.mediaStatusChanged.connect(self._loaded)

    def _loaded(self, status):
        if status == QMediaPlayer.MediaStatus.LoadedMedia:
            self.sync(self.clock.position(), force=True)

    def open_video(self, path):
        self.show()
        self.raise_()
        url = QUrl.fromLocalFile(str(Path(path).resolve()))
        if self.player.source() != url:
            self.caption.clear()
            self.player.setSource(url)
        self.sync(self.clock.position(), force=True)

    def toggle_play(self):
        player = self.player if self.clock.source().isEmpty() else self.clock
        if player.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
            player.pause()
        else:
            player.play()

    def sync(self, ms, *, force=False):
        if not self.isVisible():
            return
        self.own_audio.setMuted(not self.clock.source().isEmpty())
        if self.clock.source().isEmpty():
            return
        playing = self.clock.playbackState() == QMediaPlayer.PlaybackState.PlayingState
        if force or abs(self.player.position() - ms) > (90 if playing else 8):
            self.player.setPosition(ms)
        if (
            playing
            and self.player.playbackState() != QMediaPlayer.PlaybackState.PlayingState
        ):
            self.player.play()
        elif (
            not playing
            and self.player.playbackState() == QMediaPlayer.PlaybackState.PlayingState
        ):
            self.player.pause()

    def hideEvent(self, event):
        self.player.stop()
        super().hideEvent(event)


class RangeEditor(QDialog):
    def __init__(self, cue, ranges, duration, parent=None):
        super().__init__(parent)
        self.setWindowTitle("本集局部音量")
        self.ranges = deepcopy(ranges)
        lay = QVBoxLayout(self)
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
        self.list = QListWidget()
        lay.addWidget(self.list)
        bar = QHBoxLayout()
        for label, fn in (("添加区间", self.add), ("移除选中", self.remove)):
            button = QPushButton(label)
            button.clicked.connect(fn)
            bar.addWidget(button)
        lay.addLayout(bar)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        lay.addWidget(buttons)
        self.refresh()

    def _select_word(self):
        start, end = self.words.currentData()
        self.start.setValue(start)
        self.end.setValue(end)

    def refresh(self):
        self.list.clear()
        for item in self.ranges:
            self.list.addItem(
                f"{item.start_ms} – {item.end_ms} ms    {item.gain_db:+.1f} dB"
            )

    def add(self):
        if self.start.value() < self.end.value():
            self.ranges.append(
                GainRange(self.start.value(), self.end.value(), self.gain.value())
            )
            self.refresh()

    def remove(self):
        index = self.list.currentRow()
        if index >= 0:
            self.ranges.pop(index)
            self.refresh()
