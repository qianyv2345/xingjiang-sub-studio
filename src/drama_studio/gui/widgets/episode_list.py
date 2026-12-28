"""Visible-row thumbnails and painting for the episode library."""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path

from PySide6.QtCore import QObject, QPointF, QProcess, QRect, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QFontMetrics, QPainter, QPainterPath, QPixmap
from PySide6.QtWidgets import QStyle, QStyledItemDelegate

from drama_studio.gui.widgets.studio_controls import icon, palette
from drama_studio.media.ffmpeg_wrapper import find_ffmpeg_binaries

# The list retains smaller images, never live players or open handles to each movie.
_CACHE_SIZE = 100


class EpisodeThumbnails(QObject):
    changed = Signal()

    def __init__(self, table):
        super().__init__(table)
        self.table = table
        self.paused = False
        self.files: list[str] = []
        self.images: OrderedDict[str, QPixmap] = OrderedDict()
        self._keys: dict[str, tuple[int, int]] = {}
        self._pending: list[str] = []
        self._current = ""
        self._bin = ""
        self._refresh = QTimer(self, singleShot=True, interval=135)
        self._refresh.timeout.connect(self._visible)
        self._timeout = QTimer(self, singleShot=True, interval=5800)
        self.worker = QProcess(self)
        self.worker.setProcessChannelMode(QProcess.ProcessChannelMode.SeparateChannels)
        self.worker.setStandardErrorFile(QProcess.nullDevice())
        self.worker.finished.connect(self._finished)
        self.worker.errorOccurred.connect(self._error)
        self._timeout.timeout.connect(self.worker.kill)
        table.verticalScrollBar().valueChanged.connect(self.request)
        self.changed.connect(table.viewport().update)

    def set_files(self, files):
        self.files = list(files)
        self._pending.clear()
        if self._current and self._current not in self.files:
            self._cancel()
        self.request()

    def request(self, *_args):
        if not self.paused and self.files:
            self._refresh.start()

    def suspend(self, paused: bool):
        self.paused = paused
        if paused:
            self._pending.clear()
            self._refresh.stop()
            self._cancel()
        else:
            self.request()

    def _cancel(self):
        self._timeout.stop()
        self._current = ""
        if self.worker.state() != QProcess.ProcessState.NotRunning:
            self.worker.kill()
            self.worker.waitForFinished(600)

    def _visible(self):
        if self.paused or not self.table.isVisible():
            return
        first = self.table.rowAt(0)
        visible = self.table.viewport().height() // 60 + 2
        paths = []
        for row in range(max(0, first), len(self.files)):
            if self.table.isRowHidden(row):
                continue
            paths.append(self.files[row])
            if len(paths) >= visible:
                break
        self._pending.clear()
        for path in dict.fromkeys(paths):
            if not path or path == self._current:
                continue
            try:
                stat = Path(path).stat()
            except OSError:
                self.images.pop(path, None)
                self._keys.pop(path, None)
                continue
            key = stat.st_size, stat.st_mtime_ns
            if self._keys.get(path) == key and path in self.images:
                self.images.move_to_end(path)
                continue
            self.images.pop(path, None)
            self._keys[path] = key
            if stat.st_size:
                self._pending.append(path)
        self._next()

    def _next(self):
        if self.paused or not self._pending or self._current or not self.table.isVisible():
            return
        if not self._bin:
            try:
                self._bin = str(find_ffmpeg_binaries()[0])
            except (FileNotFoundError, OSError, RuntimeError):
                return
        self._current = self._pending.pop(0)
        self._timeout.start()
        self.worker.start(
            self._bin,
            [
                "-hide_banner",
                "-nostdin",
                "-v",
                "error",
                "-ss",
                "0.65",
                "-threads",
                "1",
                "-filter_threads",
                "1",
                "-i",
                self._current,
                "-an",
                "-sn",
                "-frames:v",
                "1",
                "-vf",
                "scale=144:92:force_original_aspect_ratio=increase,crop=144:92",
                "-f",
                "image2pipe",
                "-vcodec",
                "mjpeg",
                "-q:v",
                "4",
                "-",
            ],
        )

    def _error(self, error):
        if error == QProcess.ProcessError.FailedToStart:
            self._timeout.stop()
            self._current = ""
            self._pending.clear()

    def _finished(self, *_args):
        self._timeout.stop()
        path, self._current = self._current, ""
        data = self.worker.readAllStandardOutput()
        if not path:
            return
        if path in self.files:
            thumb = QPixmap()
            if not data.isEmpty():
                thumb.loadFromData(data, "JPEG")
            self.images[path] = thumb
            while len(self.images) > _CACHE_SIZE:
                removed, _ = self.images.popitem(last=False)
                self._keys.pop(removed, None)
            self.changed.emit()
        self._next()


def _text(painter, rect, text, color, size, bold=False, align=Qt.AlignmentFlag.AlignLeft):
    font = QFont(painter.font())
    font.setPixelSize(size)
    font.setWeight(QFont.Weight.DemiBold if bold else QFont.Weight.Normal)
    painter.setFont(font)
    painter.setPen(QColor(color))
    text = QFontMetrics(font).elidedText(text, Qt.TextElideMode.ElideRight, rect.width())
    painter.drawText(rect, align | Qt.AlignmentFlag.AlignVCenter, text)


class EpisodeDelegate(QStyledItemDelegate):
    def __init__(self, table, thumbnails):
        super().__init__(table)
        self.table = table
        self.thumbnails = thumbnails

    def paint(self, painter, option, index):
        row = index.row()
        state = self.table.item(row, 3)
        film = self.table.item(row, 1)
        if not state or not film:
            return
        pal = palette()
        selected = bool(option.state & QStyle.StateFlag.State_Selected)
        hover = bool(option.state & QStyle.StateFlag.State_MouseOver)
        rect = option.rect.adjusted(7, 2, -7, -2)
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        if selected or hover:
            painter.setBrush(QColor(pal.selection if selected else pal.surface_alt))
            painter.drawRoundedRect(rect, 7, 7)
        left, mid = rect.left() + 9, rect.center().y()
        box = QRect(left, mid - 20, 63 if rect.width() >= 224 else 49, 41)
        path = QPainterPath()
        path.addRoundedRect(QRectF(box), 5, 5)
        painter.fillPath(path, QColor(pal.track_bg))
        frame = self.thumbnails.images.get(film.toolTip())
        if frame and not frame.isNull():
            painter.save()
            painter.setClipPath(path)
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            central = frame.rect()
            central.setWidth(min(frame.width(), max(1, int(frame.height() * box.width() / box.height()))))
            central.moveCenter(frame.rect().center())
            painter.drawPixmap(box, frame, central)
            painter.restore()
        else:
            icon("film", pal.muted, 17).paint(painter, box)
        tx = box.right() + 11
        rx = rect.right() - 9
        status = state.text()
        status_width = max(28, len(status) * 12 + 1)
        title = index.data(Qt.ItemDataRole.DisplayRole) or ""
        _text(
            painter,
            QRect(tx, mid - 21, max(1, rx - tx - status_width - 13), 20),
            title,
            pal.accent if selected else pal.text,
            14,
            True,
        )
        status_color = state.foreground().color()
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(status_color)
        painter.drawEllipse(QPointF(rx - status_width - 6, mid - 10), 3, 3)
        _text(
            painter,
            QRect(rx - status_width, mid - 21, status_width, 20),
            status,
            status_color,
            12,
            False,
            Qt.AlignmentFlag.AlignRight,
        )
        extra = index.data(Qt.ItemDataRole.UserRole + 1) or ""
        _text(painter, QRect(tx, mid + 1, rx - tx, 20), extra, pal.muted, 12)
        painter.restore()
