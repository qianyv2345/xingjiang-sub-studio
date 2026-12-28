"""Interactive dual-waveform, AGC gain curve, manual gain nodes, and subtitle timeline editor."""

from __future__ import annotations

from copy import deepcopy
from bisect import bisect_left, bisect_right
from math import ceil, log10

from PySide6.QtCore import QLineF, QPointF, QRectF, QSignalBlocker, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QFont,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPen,
    QPolygonF,
    QWheelEvent,
)
from PySide6.QtWidgets import (
    QHBoxLayout,
    QFrame,
    QSlider,
    QScrollBar,
    QWidget,
)

from drama_studio.gui.theme import get_palette
from drama_studio.gui.widgets.studio_controls import button, label, rule
from drama_studio.gui.widgets.workbench import column
from drama_studio.models import AnomalyItem, ManualGainPoint, SubtitleCue


def _wave_color(dark: bool):
    return "#55D2C2" if dark else "#218F88"


def _curve_color(dark: bool):
    return "#F7BD69" if dark else "#CA7628"


def _marker_color(extra: bool, dark: bool):
    if extra:
        return "#B8A3FF" if dark else "#7B57BF"
    return "#F9BC60" if dark else "#D37C14"


def _tick_interval(pps: float) -> int:
    """Choose a 1/2/5 interval with enough space for a timestamp."""
    ms = max(1.0, 76000 / max(pps, 1e-6))
    unit = 10 ** int(log10(ms))
    return next(n * unit for n in (1, 2, 5, 10) if n * unit >= ms)


class TimelineCanvas(QWidget):
    """High-DPI QPainter canvas rendering audio waveform, gain curve, manual points, and subtitle blocks."""

    playheadSeeked = Signal(int)
    playheadScrubbed = Signal(int)
    playheadScrubEnded = Signal()
    cueSelected = Signal(int)
    cuesEdited = Signal(str, list, list)
    manualPointsEdited = Signal(str, list, list)
    viewChanged = Signal()
    markersChanged = Signal()
    markerActivated = Signal(object)
    themeChanged = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(110)
        self.setAccessibleName("人声波形与字幕时间轴")
        self._episode = ""
        self.fitted = False
        self.edit_gain = False
        self.show_original = True
        self.show_processed = True
        self.show_gain = True
        self.review_markers: list[dict] = []
        self.setMouseTracking(True)

        self.duration_ms: int = 0
        self.view_start_ms: int = 0
        self.px_per_sec: float = 95.0
        self.playhead_ms: int = 0

        self.wf_times_ms: list[int] = []
        self.wf_before: list[float] = []
        self.wf_after: list[float] = []
        self.gain_times_ms: list[int] = []
        self.gain_db: list[float] = []
        self.vad_spans_ms: list[tuple[int, int]] = []
        self.anomalies: list[AnomalyItem] = []

        self.cues: list[SubtitleCue] = []
        self._starts: list[int] = []
        self.selected_cue_idx: int = -1
        self.manual_points: list[ManualGainPoint] = []
        self.theme_mode: str = "light"

        self._drag_mode: str = ""
        self._drag_cue_idx: int = -1
        self._drag_pt_idx: int = -1
        self._drag_before_cues: list[SubtitleCue] = []
        self._drag_before_pts: list[ManualGainPoint] = []

    def set_theme(self, mode: str) -> None:
        self.theme_mode = mode
        self.themeChanged.emit()
        self.update()

    def set_episode(self, task_id: str):
        if task_id != self._episode:
            self._episode = task_id
            self.playhead_ms = self.view_start_ms = 0
            self.selected_cue_idx = -1
            self._drag_mode = ""
            self._drag_before_cues.clear()
            self._drag_before_pts.clear()
            self.review_markers.clear()

    def set_review(self, report: dict):
        self.review_markers = [
            r for r in report.get("differences", [])
            if (r.get("needs_confirmation") and not r.get("confirmed"))
            or r.get("action") in {"extra", "possible_extra"}
        ] if report.get("text_policy") == "strict" else []
        self.markersChanged.emit()
        self.update()

    def _marker_at(self, pos: QPointF):
        band = self._wave_rect()
        if not 0 <= band.bottom() - pos.y() <= 16:
            return None
        for row in self.review_markers:
            start = self._ms_to_x(row["start_ms"])
            end = max(start + 5, self._ms_to_x(row["end_ms"]))
            if start - 3 <= pos.x() <= end + 3:
                return row
        return None

    def update_duration(self, duration_ms: int):
        self.duration_ms = max(0, duration_ms)
        self.playhead_ms = min(self.duration_ms, self.playhead_ms)
        self._constrain()
        self.viewChanged.emit()
        self.update()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._constrain()
        self.viewChanged.emit()

    def _fit_scale(self):
        return max(0.0001, self.width() * 1000.0 / max(1, self.duration_ms))

    def _constrain(self):
        if self.fitted and self.duration_ms and self.width():
            self.px_per_sec = self._fit_scale()
        limit = max(0, self.duration_ms - self._visible_duration_ms())
        self.view_start_ms = min(limit, max(0, self.view_start_ms))

    def fit(self):
        self.fitted = True
        self._constrain()
        self.viewChanged.emit()
        self.update()

    def zoom(self, factor: float, x: float | None = None):
        if not self.duration_ms:
            return
        if x is None:
            x = self._ms_to_x(self.playhead_ms)
            if not 0 <= x <= self.width():
                x = self.width() / 2
        anchor = self._x_to_ms(x)
        minimum = min(18.0, self._fit_scale())
        self.px_per_sec = max(minimum, min(max(600.0, self._fit_scale() * 1.1), self.px_per_sec * factor))
        self.fitted = self.px_per_sec <= self._fit_scale() and self._fit_scale() <= 18.0
        self.view_start_ms = anchor - int(round(x * 1000.0 / self.px_per_sec))
        self._constrain()
        self.viewChanged.emit()
        self.update()

    def set_data(
        self,
        *,
        duration_ms: int,
        wf_times_ms: list[int],
        wf_before: list[float],
        wf_after: list[float],
        gain_times_ms: list[int],
        gain_db: list[float],
        vad_spans_ms: list[tuple[int, int]],
        cues: list[SubtitleCue],
        anomalies: list[AnomalyItem],
        manual_points: list[ManualGainPoint],
    ) -> None:
        self.update_duration(duration_ms)
        self.wf_times_ms = wf_times_ms
        self.wf_before = wf_before
        self.wf_after = wf_after
        self.gain_times_ms = gain_times_ms
        self.gain_db = gain_db
        self.vad_spans_ms = vad_spans_ms
        self.cues = deepcopy(cues)
        self._starts = [cue.start_ms for cue in cues]
        self.anomalies = list(anomalies)
        self.manual_points = deepcopy(manual_points)
        self.viewChanged.emit()
        self.update()

    def set_cues(self, cues: list[SubtitleCue]) -> None:
        self.cues = deepcopy(cues)
        self._starts = [cue.start_ms for cue in cues]
        self.update()

    def cue_at(self, ms):
        i = bisect_right(self._starts, ms) - 1
        if 0 <= i < len(self.cues) and self.cues[i].start_ms <= ms < self.cues[i].end_ms:
            return i
        return -1

    def set_manual_points(self, pts: list[ManualGainPoint]) -> None:
        self.manual_points = deepcopy(pts)
        self.viewChanged.emit()
        self.update()

    def set_playhead(self, ms: int) -> None:
        self.playhead_ms = max(0, min(self.duration_ms, ms))
        vis_ms = self._visible_duration_ms()
        if self.playhead_ms < self.view_start_ms or self.playhead_ms > self.view_start_ms + vis_ms:
            self.view_start_ms = max(0, min(max(0, self.duration_ms - vis_ms), self.playhead_ms - vis_ms // 4))
            self.viewChanged.emit()
        self.update()

    def set_selected_cue(self, idx: int) -> None:
        self.selected_cue_idx = idx
        self.update()

    def focus_time_ms(self, ms: int) -> None:
        vis_ms = self._visible_duration_ms()
        self.view_start_ms = max(0, min(max(0, self.duration_ms - vis_ms), ms - vis_ms // 3))
        self.playhead_ms = max(0, min(self.duration_ms, ms))
        self.viewChanged.emit()
        self.update()

    def _visible_duration_ms(self) -> int:
        if self.px_per_sec <= 0:
            return 10000
        return max(500, int(round(self.width() * 1000.0 / self.px_per_sec)))

    def _ms_to_x(self, ms: int) -> float:
        return (ms - self.view_start_ms) * self.px_per_sec / 1000.0

    def _x_to_ms(self, x: float) -> int:
        ms = self.view_start_ms + int(round(x * 1000.0 / max(0.0001, self.px_per_sec)))
        return max(0, min(self.duration_ms, ms))

    def _ruler_h(self) -> int:
        return 24

    def _wave_rect(self) -> QRectF:
        rh = self._ruler_h()
        avail = max(60.0, float(self.height() - rh - 4))
        sub_h = min(48.0, max(34.0, avail * 0.34))
        wh = max(36.0, avail - sub_h)
        return QRectF(0, rh, self.width(), wh)

    def _sub_rect(self) -> QRectF:
        wr = self._wave_rect()
        return QRectF(0, wr.bottom() + 2, self.width(), max(30.0, self.height() - wr.bottom() - 3))

    def _gain_db_to_y(self, db: float, wr: QRectF) -> float:
        norm = (db - (-18.0)) / (24.0 - (-18.0))
        norm = max(0.0, min(1.0, norm))
        return wr.bottom() - norm * (wr.height() - 12) - 6

    def _y_to_gain_db(self, y: float, wr: QRectF) -> float:
        norm = (wr.bottom() - 6 - y) / max(10.0, wr.height() - 12)
        db = -18.0 + max(0.0, min(1.0, norm)) * (24.0 - (-18.0))
        return round(max(-12.0, min(12.0, db)), 1)

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        w = self.width()
        h = self.height()

        pal = get_palette(self.theme_mode)
        bg_col = QColor(pal.surface)
        placeholder_col = QColor(pal.muted)
        outer_border_col = QColor(pal.line)
        ruler_bg = QColor(pal.surface_alt)
        ruler_line = QColor(pal.line)
        tick_col = QColor(pal.muted)
        tick_col.setAlpha(105)
        tick_txt = QColor(pal.muted)
        vad_col = QColor(_wave_color(pal.is_dark))
        vad_col.setAlpha(14 if not pal.is_dark else 19)
        before_wf_col = QColor(pal.muted)
        before_wf_col.setAlpha(110)
        after_wf_col = QColor(_wave_color(pal.is_dark))
        zero_guide_col = QColor(pal.muted)
        zero_guide_col.setAlpha(65)
        gain_curve_col = QColor(_curve_color(pal.is_dark))
        pt_ring_col = QColor(pal.surface)
        pt_text_col = QColor(pal.text)
        sub_bg_col = QColor(pal.surface_alt)
        playhead_col = QColor("#FC6582" if pal.is_dark else "#E22F5E")
        p.fillRect(0, 0, w, h, bg_col)
        if self.duration_ms <= 0:
            p.setPen(placeholder_col)
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "处理后可在此查看人声波形与字幕")
            p.end()
            return

        wr = self._wave_rect()
        sr = self._sub_rect()
        vis_end_ms = self.view_start_ms + self._visible_duration_ms()

        # Ruler
        p.fillRect(QRectF(0, 0, w, self._ruler_h()), ruler_bg)
        p.setPen(QPen(ruler_line, 1))
        p.drawLine(0, self._ruler_h(), w, self._ruler_h())

        step_ms = _tick_interval(self.px_per_sec)
        first_tick = (self.view_start_ms // step_ms) * step_ms
        font = QFont("Consolas")
        font.setPixelSize(11)
        p.setFont(font)
        for t in range(first_tick, min(self.duration_ms, vis_end_ms) + step_ms, step_ms):
            x = self._ms_to_x(t)
            p.setPen(tick_col)
            for i in range(5):
                xx = x + (step_ms * self.px_per_sec / 5000) * i
                p.drawLine(QPointF(xx, 15 if i == 0 else 20), QPointF(xx, self._ruler_h()))
            p.setPen(tick_txt)
            sec = t / 1000.0
            if 0 <= t <= self.duration_ms and x >= -2:
                number = (f"{int(sec // 60):02d}:{int(sec % 60):02d}" if step_ms >= 1000
                          else f"{int(sec // 60):02d}:{sec % 60:05.2f}")
                p.drawText(QPointF(x + 5, 14), number)
        if not self.wf_times_ms and not self.cues:
            p.setPen(placeholder_col)
            p.drawText(wr, Qt.AlignmentFlag.AlignCenter, "可以先预览原片，处理后显示人声波形和字幕")

        # VAD bands
        p.setPen(Qt.PenStyle.NoPen)
        for s_ms, e_ms in self.vad_spans_ms:
            if e_ms < self.view_start_ms or s_ms > vis_end_ms:
                continue
            x1 = max(0.0, self._ms_to_x(s_ms))
            x2 = min(float(w), self._ms_to_x(e_ms))
            p.fillRect(QRectF(x1, wr.top(), max(1.0, x2 - x1), wr.height()), vad_col)

        # Anomaly zones
        for anom in self.anomalies:
            if anom.end_ms < self.view_start_ms or anom.start_ms > vis_end_ms:
                continue
            x1 = max(0.0, self._ms_to_x(anom.start_ms))
            x2 = min(float(w), self._ms_to_x(anom.end_ms))
            col = QColor(239, 68, 68, 42) if anom.severity.value == "error" else QColor(245, 158, 11, 32)
            p.fillRect(QRectF(x1, wr.top(), max(3.0, x2 - x1), wr.height()), col)

        # Draw both layers in batches. At overview scale retain each pixel's loudest peak.
        mid_y = wr.center().y()
        half_h = wr.height() * 0.46
        if self.wf_times_ms:
            lo = bisect_left(self.wf_times_ms, self.view_start_ms - 40)
            hi = bisect_right(self.wf_times_ms, vis_end_ms + 40)
            step = max(1, ceil((hi - lo) / max(w, 1)))
            for series, color, shown in ((self.wf_before, before_wf_col, self.show_original),
                                         (self.wf_after, after_wf_col, self.show_processed)):
                if not shown or not series:
                    continue
                lines = []
                for idx in range(lo, min(hi, len(series)), step):
                    x = self._ms_to_x(self.wf_times_ms[idx])
                    amplitude = min(1.0, max(series[idx:min(hi, idx + step)])) * half_h
                    if amplitude > 0:
                        lines.append(QLineF(x, mid_y - amplitude, x, mid_y + amplitude))
                if lines:
                    p.setPen(QPen(color, 1.55))
                    p.drawLines(lines)

        # 0 dB guide line
        y_zero = self._gain_db_to_y(0.0, wr)
        p.setPen(QPen(zero_guide_col, 1, Qt.PenStyle.DashLine))
        p.drawLine(QPointF(0, y_zero), QPointF(w, y_zero))

        # Auto Gain Curve
        if self.show_gain and self.gain_times_ms:
            path = QPainterPath()
            started = False
            lo = bisect_left(self.gain_times_ms, self.view_start_ms - 80)
            hi = min(len(self.gain_db), bisect_right(self.gain_times_ms, vis_end_ms + 80))
            for idx in range(lo, hi, max(1, (hi-lo)//max(w, 1))):
                t = self.gain_times_ms[idx]
                x = self._ms_to_x(t)
                y = self._gain_db_to_y(self.gain_db[idx], wr)
                if not started:
                    path.moveTo(x, y)
                    started = True
                else:
                    path.lineTo(x, y)
            p.setPen(QPen(gain_curve_col, 1.7))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawPath(path)

        # Manual Gain Points
        for pt in self.manual_points:
            if pt.time_ms < self.view_start_ms - 50 or pt.time_ms > vis_end_ms + 50:
                continue
            x = self._ms_to_x(pt.time_ms)
            y = self._gain_db_to_y(pt.gain_db, wr)
            p.setPen(QPen(pt_ring_col, 1.8))
            p.setBrush(QColor(pal.accent if pal.mode == "pink" else pal.ok_start))
            p.drawEllipse(QPointF(x, y), 6.0, 6.0)
            tag_txt = f"{pt.gain_db:+.1f}dB"
            p.setFont(QFont("Microsoft YaHei UI", 8, QFont.Weight.DemiBold))
            tag_rect = QRectF(x + 8, y - 9, 44, 17)
            bg_pill = QColor(pal.surface)
            bg_pill.setAlpha(225)
            p.setPen(QPen(outer_border_col, 1.0))
            p.setBrush(bg_pill)
            p.drawRoundedRect(tag_rect, 4.0, 4.0)
            p.setPen(pt_text_col)
            p.drawText(tag_rect, Qt.AlignmentFlag.AlignCenter, tag_txt)

        # Review marks sit just above the subtitle lane and never change caption text.
        for row in self.review_markers:
            if row["end_ms"] < self.view_start_ms or row["start_ms"] > vis_end_ms:
                continue
            start, end = self._ms_to_x(row["start_ms"]), self._ms_to_x(row["end_ms"])
            col = QColor(_marker_color(row["action"] in {"extra", "possible_extra"}, pal.is_dark))
            shade = QColor(col)
            shade.setAlpha(32)
            p.fillRect(QRectF(start, wr.top(), max(6.0, end - start), wr.height()), shade)
            p.setBrush(col)
            p.setPen(Qt.PenStyle.NoPen)
            p.drawRoundedRect(QRectF(start, wr.bottom() - 7, max(6.0, end - start), 5), 2, 2)
            p.drawPolygon(QPolygonF([QPointF(start, wr.bottom() - 5),
                                     QPointF(start, wr.bottom() - 15), QPointF(start + 7, wr.bottom() - 10)]))

        # Subtitle Timeline Track
        p.fillRect(sr, sub_bg_col)
        p.setPen(QPen(outer_border_col, 1))
        p.drawLine(QPointF(0, sr.top()), QPointF(w, sr.top()))

        p.setFont(QFont("Microsoft YaHei UI", 9))
        for idx, cue in enumerate(self.cues):
            if cue.end_ms < self.view_start_ms or cue.start_ms > vis_end_ms:
                continue
            x1 = self._ms_to_x(cue.start_ms)
            x2 = self._ms_to_x(cue.end_ms)
            rect = QRectF(x1 + 0.5, sr.top() + 4, max(1.0, x2 - x1 - 1), max(16.0, sr.height() - 8))

            is_sel = idx == self.selected_cue_idx
            has_err = bool(cue.anomaly_flags)
            if is_sel:
                fill = QColor(pal.selection)
                border = QColor(pal.accent)
            elif has_err:
                fill = QColor("#452708" if pal.is_dark else pal.warn_bg)
                border = QColor("#FBBF24" if pal.is_dark else "#D97706")
            else:
                fill = QColor(pal.surface)
                border = QColor(pal.line)
            cue_txt_col = QColor(pal.text)

            p.setPen(QPen(border, 1.6 if is_sel else 1.0))
            p.setBrush(fill)
            p.drawRoundedRect(rect, 4.0, 4.0)

            txt = cue.effective_text.replace("\n", " / ")
            if rect.width() > 26:
                p.setPen(QColor(pal.accent) if is_sel else cue_txt_col)
                visible = rect.intersected(sr).adjusted(5, 1, -4, -1)
                clipped = p.fontMetrics().elidedText(txt, Qt.TextElideMode.ElideRight, max(0, int(visible.width())))
                p.drawText(visible, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, clipped)

        # Playhead with draggable NLE cap
        px = self._ms_to_x(self.playhead_ms)
        if -8 <= px <= w + 8:
            p.setPen(QPen(playhead_col, 2.2))
            p.drawLine(QPointF(px, 6), QPointF(px, h))
            cap = QPolygonF(
                [
                    QPointF(px - 6.0, 1.0),
                    QPointF(px + 6.0, 1.0),
                    QPointF(px + 6.0, 9.0),
                    QPointF(px, 16.0),
                    QPointF(px - 6.0, 9.0),
                ]
            )
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(playhead_col)
            p.drawPolygon(cap)

        p.end()

    def wheelEvent(self, event: QWheelEvent) -> None:
        if self.duration_ms <= 0:
            return
        # On Windows drivers, Alt+Wheel often populates angleDelta().x() instead of y()
        delta = event.angleDelta().y() or event.angleDelta().x()
        if delta == 0:
            return
        mods = event.modifiers()
        if mods & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.AltModifier):
            self.zoom(1.2 if delta > 0 else 1 / 1.2, event.position().x())
        else:
            vis = self._visible_duration_ms()
            shift = int(vis * 0.18) * (-1 if delta > 0 else 1)
            self.view_start_ms = max(0, min(max(0, self.duration_ms - vis), self.view_start_ms + shift))
            self.viewChanged.emit()
        self.update()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if self.duration_ms <= 0:
            return
        pos = event.position()
        wr = self._wave_rect()
        sr = self._sub_rect()
        px_playhead = self._ms_to_x(self.playhead_ms)

        marker = self._marker_at(pos)
        if marker and event.button() == Qt.MouseButton.LeftButton:
            self.markerActivated.emit(marker)
            return
        if event.button() == Qt.MouseButton.LeftButton and (
            pos.y() <= self._ruler_h() or (not sr.contains(pos) and abs(pos.x() - px_playhead) <= 7.0
                                         and not self.edit_gain)
        ):
            self._drag_mode = "playhead"
            ms = self._x_to_ms(pos.x())
            self.playhead_ms = ms
            self.playheadScrubbed.emit(ms)
            self.update()
            return

        if wr.contains(pos):
            for idx, pt in enumerate(self.manual_points):
                px = self._ms_to_x(pt.time_ms)
                py = self._gain_db_to_y(pt.gain_db, wr)
                if (pos.x() - px) ** 2 + (pos.y() - py) ** 2 <= 100.0:
                    if event.button() == Qt.MouseButton.RightButton:
                        before = deepcopy(self.manual_points)
                        after = deepcopy(self.manual_points)
                        after.pop(idx)
                        self.manual_points = after
                        self.manualPointsEdited.emit("删除局部音量点", before, after)
                        self.update()
                        return
                    self._drag_mode = "gain_pt"
                    self._drag_pt_idx = idx
                    self._drag_before_pts = deepcopy(self.manual_points)
                    return

            if event.button() == Qt.MouseButton.LeftButton:
                if self.edit_gain or event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
                    self._add_gain(pos)
                else:
                    self._drag_mode = "playhead"
                    self.playhead_ms = self._x_to_ms(pos.x())
                    self.playheadScrubbed.emit(self.playhead_ms)
                    self.update()
            return

        if sr.contains(pos) and event.button() == Qt.MouseButton.LeftButton:
            for idx, cue in enumerate(self.cues):
                x1 = self._ms_to_x(cue.start_ms)
                x2 = self._ms_to_x(cue.end_ms)
                if x1 - 1 <= pos.x() <= x2 + 1:
                    self.selected_cue_idx = idx
                    self.cueSelected.emit(idx)
                    handle = min(7.0, max(0.0, (x2 - x1 - 10.0) / 2))
                    if handle and abs(pos.x() - x1) <= handle:
                        self._drag_mode = "cue_left"
                        self._drag_cue_idx = idx
                        self._drag_before_cues = deepcopy(self.cues)
                    elif handle and abs(pos.x() - x2) <= handle:
                        self._drag_mode = "cue_right"
                        self._drag_cue_idx = idx
                        self._drag_before_cues = deepcopy(self.cues)
                    else:
                        self.playhead_ms = cue.start_ms
                        self.playheadSeeked.emit(cue.start_ms)
                    self.update()
                    return

    def _add_gain(self, pos: QPointF):
        if not self.wf_times_ms:
            return
        before = deepcopy(self.manual_points)
        t_ms = self._x_to_ms(pos.x())
        g_db = self._y_to_gain_db(pos.y(), self._wave_rect())
        new_pt = ManualGainPoint(time_ms=t_ms, gain_db=g_db, radius_ms=350)
        after = sorted(deepcopy(self.manual_points) + [new_pt], key=lambda p: p.time_ms)
        self.manual_points = after
        self.manualPointsEdited.emit(f"添加局部音量点 ({g_db:+.1f} dB)", before, after)
        self.viewChanged.emit()
        self.update()

    def mouseDoubleClickEvent(self, event):
        if (not self.edit_gain and self._wave_rect().contains(event.position())
                and event.button() == Qt.MouseButton.LeftButton and not self._marker_at(event.position())
                and not (event.modifiers() & Qt.KeyboardModifier.ShiftModifier)):
            self._add_gain(event.position())

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        pos = event.position()
        wr = self._wave_rect()
        sr = self._sub_rect()

        if self._drag_mode == "playhead":
            # Auto-pan smoothly if dragging near canvas edges
            vis = self._visible_duration_ms()
            if pos.x() > self.width() - 16 and self.view_start_ms + vis < self.duration_ms:
                self.view_start_ms = min(self.duration_ms - vis, self.view_start_ms + max(30, vis // 30))
            elif pos.x() < 16 and self.view_start_ms > 0:
                self.view_start_ms = max(0, self.view_start_ms - max(30, vis // 30))
            ms = self._x_to_ms(pos.x())
            self.playhead_ms = ms
            self.playheadScrubbed.emit(ms)
            self.viewChanged.emit()
            self.update()
            return
        if self._drag_mode == "gain_pt" and 0 <= self._drag_pt_idx < len(self.manual_points):
            self.manual_points[self._drag_pt_idx].time_ms = self._x_to_ms(pos.x())
            self.manual_points[self._drag_pt_idx].gain_db = self._y_to_gain_db(pos.y(), wr)
            self.update()
            return
        if self._drag_mode in {"cue_left", "cue_right"} and 0 <= self._drag_cue_idx < len(self.cues):
            ms = self._x_to_ms(pos.x())
            cue = self.cues[self._drag_cue_idx]
            if self._drag_mode == "cue_left":
                min_s = self.cues[self._drag_cue_idx - 1].end_ms + 10 if self._drag_cue_idx > 0 else 0
                cue.start_ms = max(min_s, min(cue.end_ms - 80, ms))
            else:
                max_e = self.cues[self._drag_cue_idx + 1].start_ms - 10 if self._drag_cue_idx + 1 < len(self.cues) else self.duration_ms
                cue.end_ms = min(max_e, max(cue.start_ms + 80, ms))
            self.update()
            return

        if marker := self._marker_at(pos):
            self.setCursor(Qt.CursorShape.PointingHandCursor)
            if marker["action"] in {"extra", "possible_extra"}:
                self.setToolTip(f"疑似多说　{marker.get('asr_text', '')}　·　点击对照")
            else:
                self.setToolTip(f"待确认　{marker.get('line_text', '')}　·　点击对照")
            return
        if sr.contains(pos):
            idx = self.cue_at(self._x_to_ms(pos.x()))
            self.setToolTip(self.cues[idx].effective_text if idx >= 0 else "")
        elif self.edit_gain:
            self.setToolTip("点击添加音量点，拖动调整，右键删除")
        else:
            self.setToolTip("")
        if self.duration_ms > 0 and (
            pos.y() <= self._ruler_h() or abs(pos.x() - self._ms_to_x(self.playhead_ms)) <= 9.0
        ):
            self.setCursor(Qt.CursorShape.SizeHorCursor)
            return

        if sr.contains(pos):
            for cue in self.cues:
                x1 = self._ms_to_x(cue.start_ms)
                x2 = self._ms_to_x(cue.end_ms)
                if abs(pos.x() - x1) <= 7 or abs(pos.x() - x2) <= 7:
                    self.setCursor(Qt.CursorShape.SizeHorCursor)
                    return
        self.setCursor(Qt.CursorShape.CrossCursor if self.edit_gain and wr.contains(pos)
                       else Qt.CursorShape.ArrowCursor)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._drag_mode == "playhead":
            self.playheadScrubEnded.emit()
            self.playheadSeeked.emit(self.playhead_ms)
        elif self._drag_mode in {"cue_left", "cue_right"} and self.cues != self._drag_before_cues:
            self._starts = [cue.start_ms for cue in self.cues]
            self.cuesEdited.emit("调整字幕时间轴", self._drag_before_cues, deepcopy(self.cues))
        elif self._drag_mode == "gain_pt" and self.manual_points != self._drag_before_pts:
            self.manual_points.sort(key=lambda p: p.time_ms)
            self.manualPointsEdited.emit("调整局部音量点", self._drag_before_pts, deepcopy(self.manual_points))
        self._drag_mode = ""
        self._drag_cue_idx = -1
        self._drag_pt_idx = -1


class WaveformTimelineWidget(QFrame):
    """Waveform toolbar with layer toggles and a playhead-anchored time scale."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("Timeline")
        layout = column(self)
        bar = QHBoxLayout()
        bar.setContentsMargins(14, 5, 12, 5)
        bar.setSpacing(4)
        self.canvas = TimelineCanvas()
        bar.addWidget(label("时间轴", "SectionTitle"))
        bar.addSpacing(8)
        self.layers = {}
        for key, text in (("original", "原声"), ("processed", "均衡"), ("gain", "增益")):
            toggle = button(text, "", f"显示或隐藏{text}图层", style="TrackKey")
            toggle.setCheckable(True)
            toggle.setChecked(True)
            toggle.toggled.connect(lambda on, name=key: self._show_layer(name, on))
            self.layers[key] = toggle
            bar.addWidget(toggle)
        self.waiting = button("待确认", "", "定位下一处待确认片段", style="TrackKey")
        self.extra = button("多说", "", "定位下一处疑似多说片段", style="TrackKey")
        self.waiting.clicked.connect(lambda: self._next_marker(False))
        self.extra.clicked.connect(lambda: self._next_marker(True))
        bar.addWidget(self.waiting)
        bar.addWidget(self.extra)
        bar.addStretch()
        self.btn_gain = button("编辑增益", "edit", "启用后单击添加音量点，拖动调整，右键删除", size=15)
        self.btn_gain.setCheckable(True)
        self.btn_gain.toggled.connect(self._set_gain_tool)
        self.btn_clear_pts = button("", "delete", "清空本集的手动增益节点，可撤销", size=16)
        bar.addWidget(self.btn_gain)
        bar.addWidget(self.btn_clear_pts)
        bar.addWidget(rule(True))
        self.btn_zoom_out = button("", "remove", "缩小时间轴  Alt + 滚轮向下", size=16)
        self.btn_zoom_in = button("", "add", "放大时间轴  Alt + 滚轮向上", size=16)
        self.btn_fit = button("", "fit", "显示完整剧集", size=18)
        self.zoom_slider = QSlider(Qt.Orientation.Horizontal)
        self.zoom_slider.setRange(0, 100)
        self.zoom_slider.setToolTip("缩放时间轴，滚轮可横向浏览")
        self.zoom_slider.setAccessibleName("缩放时间轴")
        self.zoom_slider.setFixedWidth(85)
        self.zoom_slider.valueChanged.connect(self._set_zoom)
        for item in (self.btn_zoom_out, self.zoom_slider, self.btn_zoom_in, self.btn_fit):
            bar.addWidget(item)
        layout.addLayout(bar)
        layout.addWidget(self.canvas, 1)
        self.hscroll = QScrollBar(Qt.Orientation.Horizontal)
        self.hscroll.valueChanged.connect(self._on_scroll)
        layout.addWidget(self.hscroll)
        self.btn_zoom_in.clicked.connect(lambda: self._zoom(1.35))
        self.btn_zoom_out.clicked.connect(lambda: self._zoom(1 / 1.35))
        self.btn_fit.clicked.connect(self.canvas.fit)
        self.btn_clear_pts.clicked.connect(self._clear_points)
        self.canvas.viewChanged.connect(self.sync_scrollbar)
        self.canvas.themeChanged.connect(self._colors)
        self.canvas.markersChanged.connect(self._markers)
        self._colors()
        self._markers()
        self.sync_scrollbar()

    def _colors(self):
        pal = get_palette(self.canvas.theme_mode)
        for target, color in (
            (self.layers["original"], pal.muted), (self.layers["processed"], _wave_color(pal.is_dark)),
            (self.layers["gain"], _curve_color(pal.is_dark)), (self.waiting, _marker_color(False, pal.is_dark)),
            (self.extra, _marker_color(True, pal.is_dark)),
        ):
            target.setStyleSheet(
                f"QPushButton#TrackKey {{ border: none; background: transparent; padding: 4px 6px;"
                f" font-size: 12px; color: {color}; }}"
                f"QPushButton#TrackKey:hover {{ background: {pal.surface_alt}; }}"
                f"QPushButton#TrackKey:unchecked {{ color: {pal.muted}; text-decoration: line-through; }}"
            )
        for toggle, name in zip(self.layers.values(), ("原声", "均衡", "增益")):
            toggle.setText(f"●  {name}")

    def _show_layer(self, name: str, on: bool):
        setattr(self.canvas, "show_" + name, on)
        self.canvas.update()

    def _set_gain_tool(self, enabled: bool):
        self.canvas.edit_gain = enabled

    def _markers(self):
        total = len(self.canvas.review_markers)
        pending = sum(row.get("needs_confirmation", False) for row in self.canvas.review_markers)
        self.waiting.setVisible(bool(pending))
        self.waiting.setText(f"▴ 待确认 {pending}")
        self.extra.setVisible(total > pending)
        self.extra.setText(f"▴ 多说 {total - pending}")

    def _next_marker(self, extra: bool):
        options = sorted((r for r in self.canvas.review_markers
                          if (r["action"] in {"extra", "possible_extra"}) == extra), key=lambda r: r["start_ms"])
        if options:
            target = next((r for r in options if r["start_ms"] > self.canvas.playhead_ms + 40), options[0])
            self.canvas.markerActivated.emit(target)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.zoom_slider.setVisible(self.width() >= 835)
        self.btn_gain.setText("编辑增益" if self.width() >= 780 else "")
        self.btn_gain.setMaximumWidth(114 if self.width() >= 780 else 30)

    def _zoom(self, factor: float) -> None:
        self.canvas.zoom(factor)

    def _scale_min(self):
        return min(18.0, self.canvas._fit_scale())

    def _set_zoom(self, value: int):
        minimum = self._scale_min()
        scale = minimum * (600.0 / minimum) ** (value / 100)
        self._zoom(scale / self.canvas.px_per_sec)

    def _on_scroll(self, val: int) -> None:
        self.canvas.view_start_ms = val
        self.canvas.update()

    def _clear_points(self) -> None:
        if not self.canvas.manual_points:
            return
        before = deepcopy(self.canvas.manual_points)
        self.canvas.manual_points = []
        self.canvas.manualPointsEdited.emit("清空局部人工音量点", before, [])
        self.canvas.update()

    def sync_scrollbar(self) -> None:
        vis = self.canvas._visible_duration_ms()
        max_start = max(0, self.canvas.duration_ms - vis)
        self.hscroll.blockSignals(True)
        self.hscroll.setRange(0, max_start)
        self.hscroll.setPageStep(vis)
        self.hscroll.setValue(min(max_start, self.canvas.view_start_ms))
        self.hscroll.blockSignals(False)
        has_audio = bool(self.canvas.wf_times_ms)
        self.btn_gain.setEnabled(has_audio)
        if not has_audio:
            self.btn_gain.setChecked(False)
        self.btn_clear_pts.setVisible(bool(self.canvas.manual_points))
        with QSignalBlocker(self.zoom_slider):
            minimum = self._scale_min()
            self.zoom_slider.setValue(round(100 * log10(self.canvas.px_per_sec / minimum) / log10(600 / minimum)))
        self.hscroll.setEnabled(bool(max_start))
        for button_item in (self.btn_fit, self.btn_zoom_in, self.btn_zoom_out, self.zoom_slider):
            button_item.setEnabled(bool(self.canvas.duration_ms))
