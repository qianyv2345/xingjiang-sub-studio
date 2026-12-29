"""Embedded video monitor. The selected WAV is the master clock after processing."""

from __future__ import annotations

from bisect import bisect_right
from pathlib import Path

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QImage, QPainter, QPainterPath, QPen
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer, QVideoFrame, QVideoSink
from PySide6.QtWidgets import QSizePolicy, QWidget

from drama_studio.gui.widgets.studio_controls import icon
from drama_studio.models import SubtitleCue

_PLAYING = QMediaPlayer.PlaybackState.PlayingState
_INVALID = QMediaPlayer.MediaStatus.InvalidMedia


class StudioMonitor(QWidget):
    """Keep one decoded frame while idle, never an open handle to the source movie."""

    pictureChanged = Signal()
    toggleRequested = Signal()
    popoutRequested = Signal()
    originalPosition = Signal(int)
    clockSampled = Signal(int)
    originalDuration = Signal(int)
    originalPlaying = Signal(bool)
    unavailable = Signal(str)

    def __init__(self, clock: QMediaPlayer, parent=None):
        super().__init__(parent)
        self.setMinimumSize(230, 130)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setAccessibleName("视频预览")
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.setToolTip("单击播放或暂停，双击独立预览，← / → 逐帧，Shift + ← / → 跳 2 秒")
        self.clock = clock
        self.player = QMediaPlayer(self)
        self.audio = QAudioOutput(self)
        self.audio.setVolume(0.95)
        self.audio.setMuted(True)
        self.player.setAudioOutput(self.audio)
        self.sink = QVideoSink(self)
        self.player.setVideoSink(self.sink)
        self.sink.videoFrameChanged.connect(self._frame)
        self.player.mediaStatusChanged.connect(self._status)
        self.player.positionChanged.connect(self._video_time)
        self.player.playbackStateChanged.connect(self._video_state)
        self.player.errorOccurred.connect(self._error)
        clock.positionChanged.connect(self._from_clock)
        clock.playbackStateChanged.connect(self._clock_state)
        clock.sourceChanged.connect(self._clock_source)
        self._url = QUrl()
        self._track = 0
        self._identity = ()
        self._mirrored = False
        self._position = 0
        self._duration = 0
        self._playing = False
        self._releasing = False
        self._ready = False
        self._muted = False
        self._suspended = False
        self._unavailable = ""
        self.image = QImage()
        self.captions_visible = True
        self._cues = []
        self._starts = []
        self.caption = ""
        self._open_timer = QTimer(self, singleShot=True, interval=65)
        self._open_timer.timeout.connect(self._open)
        self._idle = QTimer(self, singleShot=True, interval=2200)
        self._idle.timeout.connect(self._release_if_idle)
        self._click = QTimer(self, singleShot=True, interval=175)
        self._click.timeout.connect(self.toggleRequested.emit)

    @property
    def standalone(self) -> bool:
        return bool(self._url.isValid() and not self._suspended and self.clock.source().isEmpty())

    @property
    def position_ms(self) -> int:
        return self._position

    def set_cues(self, cues: list[SubtitleCue]) -> None:
        self._cues = cues
        self._starts = [cue.start_ms for cue in cues]
        self._caption_at(self._position)

    def set_captions_visible(self, shown: bool) -> None:
        self.captions_visible = shown
        self._invalidate_picture()

    def _caption_at(self, ms: int) -> None:
        i = bisect_right(self._starts, ms) - 1
        text = self._cues[i].effective_text if i >= 0 and ms < self._cues[i].end_ms else ""
        if self.caption != text:
            self.caption = text
            self._invalidate_picture()

    def set_clip(self, path: str, duration_ms: int = 0, audio_track: int = 0) -> None:
        try:
            file = Path(path) if path else None
            stat = file.stat() if file and file.is_file() else None
        except OSError:
            stat = None
        identity = (str(file), stat.st_size, stat.st_mtime_ns, audio_track) if stat else (path, None)
        if identity == self._identity:
            if duration_ms:
                self._duration = duration_ms
            return
        self.release()
        self._identity = identity
        self._url = QUrl.fromLocalFile(str(file.absolute())) if stat else QUrl()
        self._track = audio_track
        self._duration = duration_ms
        self._position = 0
        self._unavailable = "" if not path or stat else "找不到原片，请核对文件路径"
        self.image = QImage()
        self.set_cues([])
        self._schedule()
        self._invalidate_picture()

    def _invalidate_picture(self):
        self.update()
        if self._mirrored:
            self.pictureChanged.emit()

    def _presented(self) -> bool:
        return self.isVisible() or self._mirrored

    def set_mirrored(self, shown: bool):
        self._mirrored = shown
        if shown:
            self._open_timer.stop()
            self._open()
        elif not self.isVisible():
            self.release()

    def _schedule(self) -> None:
        if self._url.isValid() and self._presented() and not self._suspended and not self._unavailable:
            self._open_timer.start()

    def set_suspended(self, state: bool) -> None:
        if state == self._suspended:
            return
        self._suspended = state
        if state:
            self.release()
        else:
            self._schedule()
        self._invalidate_picture()

    def release(self) -> None:
        self._releasing = True
        self._idle.stop()
        self._click.stop()
        self._open_timer.stop()
        self._ready = self._playing = False
        self.player.stop()
        self.player.setSource(QUrl())
        self.audio.setMuted(True)
        self._releasing = False

    def _release_if_idle(self):
        if not self._playing:
            self.release()

    def _open(self) -> None:
        if not self._url.isValid() or self._suspended or not self._presented() or self._unavailable:
            return
        if self.player.source() != self._url:
            self._ready = False
            self.audio.setMuted(True)
            self.player.setSource(self._url)
        elif self._ready:
            self._apply_position(force=True)

    def _status(self, status):
        if self._releasing or self.player.source() != self._url:
            return
        if status == QMediaPlayer.MediaStatus.LoadedMedia and not self._ready:
            self._ready = True
            self._duration = self.player.duration() or self._duration
            self.originalDuration.emit(self._duration)
            if 0 <= self._track < len(self.player.audioTracks()):
                self.player.setActiveAudioTrack(self._track)
            self._apply_position(force=True)
        elif status == QMediaPlayer.MediaStatus.EndOfMedia:
            self._playing = False
            self._idle.start()
            if self.standalone:
                self.originalPlaying.emit(False)
        elif status == _INVALID:
            self._error(None, self.player.errorString())

    def _error(self, _code, message):
        if self._releasing or self.player.source() != self._url or self._unavailable:
            return
        self._unavailable = "无法预览这段视频，可继续处理或查看日志"
        self.unavailable.emit(f"视频预览失败 · {Path(self._url.toLocalFile()).name} · {message}")
        if self.standalone:
            self.originalPlaying.emit(False)
        self._playing = False
        self._idle.start()
        self._invalidate_picture()

    def _apply_position(self, *, force: bool):
        if self._suspended or not self._url.isValid() or not self._presented() or self._unavailable:
            return
        if self.player.source() != self._url:
            if self._playing:
                self._open()
            elif not self._open_timer.isActive():
                self._schedule()
            return
        if not self._ready:
            return
        self.audio.setMuted(self._muted or not self.standalone)
        drift = abs(self.player.position() - self._position)
        if force or drift > (80 if self._playing else 1):
            # Qt may return the preceding picture exactly on a rounded frame
            # boundary. Seek just inside it without shifting the audio clock.
            target = self._position
            if not self._playing and target and target + 1 < self._duration:
                target += 1
            self.player.setPosition(target)
        if self._playing:
            self._idle.stop()
            if self.player.playbackState() != _PLAYING:
                self.player.play()
        else:
            self.player.pause()
            self._idle.start()

    def _frame(self, frame: QVideoFrame):
        if self._releasing or not frame.isValid() or self.player.source() != self._url:
            return
        # Sample the master clock on presented frames between Qt's coarser
        # position notifications. Never drive audio from the video decoder.
        if self._playing and self._ready:
            if self.standalone:
                self._video_time(self.player.position())
            elif self.clock.playbackState() == _PLAYING:
                position = self.clock.position()
                if position != self._position:
                    self._position = position
                    self._caption_at(position)
                    self.clockSampled.emit(position)
        # Detach from the decoder before the idle timer releases the media file.
        picture = frame.toImage()
        if not picture.isNull():
            self.image = picture
            self._invalidate_picture()

    def _video_time(self, pos: int):
        if self.standalone and self._playing and not self._releasing and self._ready:
            self._position = pos
            self._caption_at(pos)
            self.originalPosition.emit(pos)

    def _video_state(self, state):
        if self.standalone and not self._releasing and self._ready:
            self.originalPlaying.emit(state == _PLAYING)

    def _clock_source(self, _url):
        if self._releasing:
            return
        # Never play the movie's own sound on an A/B track switch.
        self.audio.setMuted(True)
        self._playing = False
        if self._ready:
            self.player.pause()
            self._idle.start()

    def _clock_state(self, state):
        if self.clock.source().isEmpty() or self._releasing:
            return
        self._playing = state == _PLAYING
        self.seek(self.clock.position())

    def _from_clock(self, position):
        if self.clock.source().isEmpty() or self._releasing:
            return
        self._position = max(0, position)
        self._caption_at(self._position)
        self._apply_position(force=False)

    def seek(self, position: int):
        self._position = max(0, min(position, self._duration) if self._duration else position)
        self._caption_at(self._position)
        self._apply_position(force=True)

    def set_muted(self, muted: bool):
        self._muted = muted
        self.audio.setMuted(self._muted or not self.standalone)

    def play_from(self, start: int):
        if self.standalone:
            self._playing = True
            self.seek(start)

    def pause_original(self):
        self._click.stop()
        if self.standalone:
            self._playing = False
            self._apply_position(force=False)

    def toggle_original(self):
        if not self.standalone:
            return
        if self._unavailable:
            self.unavailable.emit(self._unavailable)
            return
        if self._duration and self._position >= self._duration - 5:
            self._position = 0
        self._playing = not self._playing
        self._apply_position(force=True)

    def stop_original(self):
        if self.standalone:
            self._playing = False
            self.seek(0)
            self.originalPosition.emit(0)
            self.originalPlaying.emit(False)

    def showEvent(self, event):
        super().showEvent(event)
        if not self.clock.source().isEmpty():
            self._position = self.clock.position()
            self._playing = self.clock.playbackState() == _PLAYING
        self._schedule()

    def hideEvent(self, event):
        if not self._mirrored:
            self.release()
        super().hideEvent(event)

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self._click.start()
            event.accept()
        else:
            super().mousePressEvent(event)

    def mouseDoubleClickEvent(self, event):
        self._click.stop()
        self.popoutRequested.emit()
        event.accept()

    def paintEvent(self, event):
        self.render_on(self)

    def render_on(self, surface: QWidget):
        painter = QPainter(surface)
        painter.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform)
        area = QRectF(surface.rect())
        painter.fillRect(area, QColor("#11131a"))
        if self.image.isNull() or self._unavailable:
            message = self._unavailable or (
                "正在处理" if self._suspended else "正在载入画面…" if self._url.isValid() else "等待导入视频"
            )
            icon("film", "#81879a", 34).paint(
                painter, surface.width() // 2 - 17, surface.height() // 2 - 35, 34, 34
            )
            painter.setPen(QColor("#c4c9d5"))
            painter.drawText(area.adjusted(8, 42, -8, 0), Qt.AlignmentFlag.AlignCenter, message)
        else:
            scale = min(surface.width() / self.image.width(), surface.height() / self.image.height())
            video = QRectF(0, 0, self.image.width() * scale, self.image.height() * scale)
            video.moveCenter(area.center())
            painter.drawImage(video, self.image)
            if self.captions_visible and self.caption:
                self._paint_caption(painter, video)
        painter.end()

    def _paint_caption(self, painter, video):
        lines = self.caption.splitlines() or [""]
        font = QFont("Microsoft YaHei UI")
        font.setWeight(QFont.Weight.DemiBold)
        pixels = max(14, min(34, round(video.height() * 0.062)))
        font.setPixelSize(pixels)
        metrics = QFontMetricsF(font)
        longest = max(1.0, max(metrics.horizontalAdvance(line) for line in lines))
        available = max(24, video.width() * 0.92)
        if longest > available:
            font.setPixelSize(max(9, int(pixels * available / longest)))
            metrics = QFontMetricsF(font)
        spacing = metrics.height() * 1.03
        baseline = video.bottom() - max(12, video.height() * 0.095) - spacing * (len(lines) - 1)
        path = QPainterPath()
        for i, line in enumerate(lines):
            line = metrics.elidedText(line, Qt.TextElideMode.ElideRight, available)
            x = video.center().x() - metrics.horizontalAdvance(line) / 2
            path.addText(QPointF(x, baseline + i * spacing), font, line)
        painter.setPen(
            QPen(
                QColor(0, 0, 0, 205),
                max(2.2, font.pixelSize() * 0.15),
                Qt.PenStyle.SolidLine,
                Qt.PenCapStyle.RoundCap,
                Qt.PenJoinStyle.RoundJoin,
            )
        )
        painter.drawPath(path)
        painter.fillPath(path, QColor("white"))
