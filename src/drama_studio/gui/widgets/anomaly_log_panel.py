"""Anomaly review table (click to jump) and real-time processing log console."""

from __future__ import annotations

from PySide6.QtCore import QSignalBlocker, Qt, Signal
from PySide6.QtGui import QColor, QFont
from PySide6.QtWidgets import (
    QAbstractItemView,
    QHBoxLayout,
    QHeaderView,
    QPlainTextEdit,
    QLineEdit,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from drama_studio.gui.theme import get_palette
from drama_studio.gui.widgets.studio_controls import button, icon, label, rule
from drama_studio.models import AnomalyItem, AnomalySeverity
from drama_studio.nlp.srt_io import format_srt_time


class AnomalyAndLogPanel(QWidget):
    """Local issue list, actionable details and a searchable session log."""

    anomalyClicked = Signal(int, object)
    anomaliesCountChanged = Signal(int)
    recheckRequested = Signal()

    def __init__(self, parent: QWidget | None = None, *, embedded: bool = False) -> None:
        super().__init__(parent)
        self.setObjectName("TransparentContainer")
        self._embedded = embedded
        self._anomalies: list[AnomalyItem] = []
        self._theme_mode: str = "light"
        self._context = ""
        self._ignored = set()
        self._all_items = []
        self._build_ui()

    def set_theme(self, mode: str) -> None:
        self._theme_mode = mode
        self._loupe.setIcon(icon("search", get_palette(mode).muted, 15))
        if self._anomalies:
            self.set_anomalies(self._all_items)

    def _build_ui(self) -> None:
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.tabs: QTabWidget | None = None

        self.anom_page = QWidget()
        self.anom_page.setObjectName("TransparentContainer")
        a_lay = QVBoxLayout(self.anom_page)
        a_lay.setContentsMargins(0, 3, 0, 0)
        a_lay.setSpacing(1)
        self.table = QTableWidget(0, 5)
        self.table.setObjectName("Sheet")
        self.table.setAccessibleName("本集异常检查")
        self.table.setHorizontalHeaderLabels(["级别", "时间", "字幕", "异常说明", "处理建议"])
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.table.setShowGrid(False)
        self.table.setWordWrap(False)
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setDefaultSectionSize(39)
        hdr = self.table.horizontalHeader()
        hdr.setSectionResizeMode(QHeaderView.ResizeMode.Fixed)
        for col, width in enumerate((56, 86, 61)):
            self.table.setColumnWidth(col, width)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        self.table.setColumnHidden(4, True)
        self.table.currentCellChanged.connect(self._show_detail)
        self.table.cellClicked.connect(self._on_cell_clicked)
        self.table.cellActivated.connect(self._on_cell_clicked)
        a_lay.addWidget(self.table, 1)
        self.empty = label("暂时没有检查提示")
        self.empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        a_lay.addWidget(self.empty, 1)
        self.detail = QPlainTextEdit()
        self.detail.setObjectName("IssueDetails")
        self.detail.setAccessibleName("选中提示的原因与处理建议")
        self.detail.setFixedHeight(71)
        self.detail.setReadOnly(True)
        a_lay.addWidget(self.detail)
        a_lay.addWidget(rule())
        bar = QHBoxLayout()
        bar.setContentsMargins(10, 6, 10, 8)
        bar.setSpacing(3)
        self.btn_recheck = button("重新检查", "refresh", "按当前字幕和音轨重新检查", style="Slim", size=15)
        self.btn_recheck.clicked.connect(self.recheckRequested.emit)
        self.btn_ignore = button("忽略这条", "hidden", "隐藏提示，严重问题不能忽略", size=14)
        self.btn_ignore.clicked.connect(self.ignore_current)
        self.btn_restore = button("恢复显示", "visible", "恢复本集已忽略的提示", size=14)
        self.btn_restore.clicked.connect(self.restore_ignored)
        bar.addWidget(self.btn_recheck)
        bar.addStretch()
        bar.addWidget(self.btn_ignore)
        bar.addWidget(self.btn_restore)
        a_lay.addLayout(bar)

        self.log_page = QWidget()
        self.log_page.setObjectName("TransparentContainer")
        l_lay = QVBoxLayout(self.log_page)
        l_lay.setContentsMargins(10, 4, 10, 8)
        l_bar = QHBoxLayout()
        self.btn_open_logs = button("诊断目录", "folder", "查看本机保存的批次结果和错误记录", style="Slim")
        btn_clear = button("", "delete", "清空本次显示，保留已保存的日志", size=16)
        btn_clear.clicked.connect(lambda: self.log_edit.clear())
        self.search = QLineEdit()
        self.search.setPlaceholderText("查找日志，回车跳转")
        self.search.setClearButtonEnabled(True)
        self.search.setObjectName("Search")
        self._loupe = self.search.addAction(icon("search", size=15), QLineEdit.ActionPosition.LeadingPosition)
        self.search.returnPressed.connect(self._find_log)
        l_bar.addWidget(self.search, 1)
        l_bar.addWidget(self.btn_open_logs)
        l_bar.addWidget(btn_clear)
        self.log_edit = QPlainTextEdit()
        self.log_edit.setObjectName("RunLog")
        self.log_edit.setReadOnly(True)
        self.log_edit.setPlaceholderText("识别、对齐和导出的运行记录会显示在这里。")
        self.log_edit.setMaximumBlockCount(3000)
        l_lay.addLayout(l_bar)
        l_lay.addWidget(self.log_edit)

        if not self._embedded:
            self.tabs = QTabWidget()
            self.tabs.addTab(self.anom_page, "异常区间检查 (0)")
            self.tabs.addTab(self.log_page, "运行日志")
            lay.addWidget(self.tabs)

    def _key(self, a):
        return self._context, a.anomaly_type.value, a.start_ms, a.end_ms, a.message

    def ignore_current(self):
        i = self.table.currentRow()
        if 0 <= i < len(self._anomalies) and self._anomalies[i].severity != AnomalySeverity.ERROR:
            self._ignored.add(self._key(self._anomalies[i]))
            self.set_anomalies(self._all_items)

    def restore_ignored(self):
        self._ignored = {key for key in self._ignored if key[0] != self._context}
        self.set_anomalies(self._all_items)

    def set_anomalies(self, anomalies: list[AnomalyItem], *, context=None) -> None:
        if context is not None:
            self._context = context
        self._all_items = list(anomalies)
        anomalies = [a for a in self._all_items if self._key(a) not in self._ignored]
        self._anomalies = anomalies
        if self.tabs is not None:
            self.tabs.setTabText(0, f"异常区间检查 ({len(anomalies)})")
        self.anomaliesCountChanged.emit(len(anomalies))
        current_key = self.table.currentRow() if context is None else -1
        self.table.setRowCount(len(anomalies))
        self.table.setVisible(bool(anomalies))
        self.empty.setVisible(not anomalies)
        self.detail.setVisible(bool(anomalies))
        self.btn_restore.setEnabled(any(key[0] == self._context for key in self._ignored))

        pal = get_palette(self._theme_mode)
        sev_map = {
            AnomalySeverity.ERROR: ("严重", QColor(pal.err_text)),
            AnomalySeverity.WARNING: ("警告", QColor(pal.warn_text)),
            AnomalySeverity.INFO: ("提示", QColor(pal.accent)),
        }
        default_col = QColor(pal.muted)

        clock_font = QFont("Consolas")
        clock_font.setPixelSize(12)
        self.table.setColumnWidth(1, 106 if any(a.start_ms >= 3600000 for a in anomalies) else 86)
        for row, item in enumerate(anomalies):
            sev_txt, sev_col = sev_map.get(item.severity, ("提示", default_col))
            it_sev = QTableWidgetItem(sev_txt)
            it_sev.setForeground(sev_col)

            span_txt = f"{format_srt_time(item.start_ms)} → {format_srt_time(item.end_ms)}"
            cue_txt = f"#{item.cue_index}" if item.cue_index is not None else "整集"
            clock = format_srt_time(item.start_ms).replace(",", ".")
            clock = clock[3:] if clock.startswith("00:") else clock
            self.table.setItem(row, 0, it_sev)
            self.table.setItem(row, 1, QTableWidgetItem(clock))
            self.table.setItem(row, 2, QTableWidgetItem(cue_txt))
            self.table.setItem(row, 3, QTableWidgetItem(item.message))
            self.table.setItem(row, 4, QTableWidgetItem(item.suggestion))
            self.table.item(row, 1).setFont(clock_font)
            self.table.item(row, 1).setForeground(default_col)
            for col in range(4):
                cell = self.table.item(row, col)
                cell.setToolTip(f"{span_txt}\n{item.message}\n{item.suggestion}")
                if col < 3:
                    cell.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
        if anomalies:
            with QSignalBlocker(self.table):
                self.table.selectRow(min(len(anomalies) - 1, max(0, current_key)))
        self._show_detail(self.table.currentRow())

    def _show_detail(self, row: int, *_args):
        item = self._anomalies[row] if 0 <= row < len(self._anomalies) else None
        self.btn_ignore.setEnabled(bool(item and item.severity != AnomalySeverity.ERROR))
        self.detail.setPlainText("\n".join(filter(None, (item.message, item.suggestion))) if item else "")

    def _find_log(self):
        query = self.search.text().strip()
        if not query or self.log_edit.find(query):
            return
        cursor = self.log_edit.textCursor()
        cursor.setPosition(0)
        self.log_edit.setTextCursor(cursor)
        self.log_edit.find(query)

    def _on_cell_clicked(self, row: int, _col: int) -> None:
        if 0 <= row < len(self._anomalies):
            item = self._anomalies[row]
            self.anomalyClicked.emit(item.start_ms, item.cue_index)

    def append_log(self, msg: str) -> None:
        sb = self.log_edit.verticalScrollBar()
        follow = not self.log_edit.isVisible() or sb.value() >= sb.maximum() - 1
        self.log_edit.appendPlainText(msg)
        if follow:
            sb.setValue(sb.maximum())
