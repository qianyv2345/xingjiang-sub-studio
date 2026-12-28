"""Review a deferred queue item without changing the current desktop project's sources."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QUrl
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
from PySide6.QtWidgets import QDialog, QHBoxLayout, QLabel, QPushButton, QVBoxLayout

from drama_studio.bridge.job_review import load_review, save_review
from drama_studio.gui.widgets.script_review_panel import ScriptReviewPanel
from drama_studio.nlp.transcript_review import pending_checks


class JobReviewDialog(QDialog):
    def __init__(self, home: Path, review_id: str, parent=None):
        super().__init__(parent)
        self.home = home
        self.record = load_review(home, review_id)
        self.report = self.record["report"]
        wav = Path(self.record["wav"])
        if not wav.is_file():
            raise ValueError("原声音频缓存已清理，请点「重试」并执行队列以恢复试听。")
        self.setWindowTitle(f"文稿对照 · {self.record['episode']}")
        self.resize(850, 435)
        layout = QVBoxLayout(self)
        self.note = QLabel(
            "确认后保留文稿原句和当前时间。重新入队后，请点「执行队列」继续导出。"
        )
        self.note.setWordWrap(True)
        layout.addWidget(self.note)
        self.panel = ScriptReviewPanel()
        self.panel.edit.hide()
        self.panel.confirmationRequested.connect(self._confirm)
        self.panel.previewRequested.connect(self._audition)
        self.panel.locateRequested.connect(self._locate)
        layout.addWidget(self.panel, 1)
        bar = QHBoxLayout()
        stop = QPushButton("停止试听")
        bar.addWidget(stop)
        bar.addStretch()
        self.resume = QPushButton("确认完成，重新入队")
        self.resume.setObjectName("PrimaryButton")
        self.resume.clicked.connect(self._release)
        bar.addWidget(self.resume)
        layout.addLayout(bar)
        self.player = QMediaPlayer(self)
        self.audio = QAudioOutput(self)
        self.player.setAudioOutput(self.audio)
        self.end_ms = None
        self.player.positionChanged.connect(self._position)
        self.player.errorOccurred.connect(self._failed)
        self.player.mediaStatusChanged.connect(self._loaded)
        self.player.setSource(QUrl.fromLocalFile(str(wav)))
        self.finished.connect(self._release_audio)
        stop.clicked.connect(self._stop)
        self._refresh()

    def _release_audio(self, _result):
        self.end_ms = None
        self.player.stop()
        self.player.setSource(QUrl())

    def _failed(self, _, message):
        self.note.setText(f"原声播放失败，请重试任务。{message}")
        self.panel.setDisabled(True)
        self.resume.setEnabled(False)

    def _loaded(self, status):
        if status == QMediaPlayer.MediaStatus.LoadedMedia and self.end_ms is not None:
            self._audition(self.start_ms, self.end_ms)

    def _stop(self):
        self.end_ms = None
        self.player.pause()

    def _locate(self, ms, _cue):
        self._stop()
        self.player.setPosition(ms)

    def _position(self, ms):
        if self.end_ms is not None and ms >= self.end_ms:
            self._stop()

    def _audition(self, start_ms, end_ms):
        self.start_ms, self.end_ms = start_ms, end_ms
        if self.player.mediaStatus() != QMediaPlayer.MediaStatus.LoadingMedia:
            self.player.setPosition(start_ms)
            self.player.play()

    def _refresh(self):
        self.panel.set_report(self.report)
        self.resume.setEnabled(not pending_checks(self.report))

    def _confirm(self, row):
        self._stop()
        row["confirmed"] = not row.get("confirmed", False)
        try:
            save_review(self.home, self.record)
        except (ValueError, OSError) as exc:
            row["confirmed"] = not row["confirmed"]
            self.note.setText(f"本次确认未保存。{exc}")
        self._refresh()

    def _release(self):
        try:
            save_review(self.home, self.record, release=True)
        except (ValueError, OSError) as exc:
            self.note.setText(f"无法保存确认结果。{exc}")
            return
        self.accept()
