"""Anomaly review table (click to jump) and real-time processing log console."""

from __future__ import annotations

import json

from PySide6.QtCore import QEvent, QSignalBlocker, Qt, Signal
from PySide6.QtGui import QColor, QFont
from PySide6.QtWidgets import (
    QAbstractItemView,
    QBoxLayout,
    QHBoxLayout,
    QHeaderView,
    QPlainTextEdit,
    QLineEdit,
    QSizePolicy,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from drama_studio.gui.theme import get_palette
from drama_studio.gui.widgets.studio_controls import button, icon, label, rule
from drama_studio.models import AnomalyItem, AnomalySeverity, AnomalyType
from drama_studio.nlp.srt_io import format_srt_time


class _IssueActions(QWidget):
    """Wrap the two groups when a count, restored action or splitter changes their fit."""

    def __init__(self, recheck, restore, history, modified, ignore):
        super().__init__()
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.bar = QBoxLayout(QBoxLayout.Direction.LeftToRight, self)
        self.bar.setContentsMargins(10, 6, 10, 8)
        self.bar.setSpacing(3)
        self.tools = QHBoxLayout()
        self.tools.setSpacing(3)
        self.tools.addWidget(recheck)
        self.tools.addWidget(restore)
        self.tools.addStretch()
        self.actions = QHBoxLayout()
        self.actions.setSpacing(3)
        self.actions.addStretch()
        self.actions.addWidget(history)
        self.actions.addWidget(modified)
        self.actions.addWidget(ignore)
        self.bar.addLayout(self.tools)
        self.bar.addLayout(self.actions)

    def event(self, event):
        if event.type() in (QEvent.Type.Resize, QEvent.Type.LayoutRequest):
            available = self.bar.contentsRect().width()
            needed = self.tools.minimumSize().width() + self.bar.spacing() + self.actions.minimumSize().width()
            direction = QBoxLayout.Direction
            self.bar.setDirection(direction.TopToBottom if needed > available else direction.LeftToRight)
        return super().event(event)


class AnomalyAndLogPanel(QWidget):
    """Local issue list, actionable details and a searchable session log."""

    anomalyClicked = Signal(int, object)
    anomaliesCountChanged = Signal(int)
    recheckRequested = Signal()
    captionRequested = Signal(object)
    modifiedChanged = Signal(list)

    def __init__(self, parent: QWidget | None = None, *, embedded: bool = False) -> None:
        super().__init__(parent)
        self.setObjectName("TransparentContainer")
        self._embedded = embedded
        self._anomalies: list[AnomalyItem] = []
        self._theme_mode: str = "light"
        self._context = ""
        self._ignored = set()
        self._modified: set[str] = set()
        self._all_items = []
        self._allow_captions = False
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
        detail_row = QHBoxLayout()
        detail_row.addWidget(self.detail, 1)
        self.btn_caption = button("补成字幕", "edit", "试听并补入文稿外的有声弹幕或漏句", style="Slim", size=15)
        self.btn_caption.clicked.connect(self._request_caption)
        self.btn_caption.hide()
        detail_row.addWidget(self.btn_caption)
        a_lay.addLayout(detail_row)
        a_lay.addWidget(rule())
        self.btn_recheck = button("重新检查", "refresh", "按当前字幕和音轨重新检查", style="Slim", size=15)
        self.btn_recheck.clicked.connect(self.recheckRequested.emit)
        self.btn_modified = button("已修改", "check", "标记本条已修改，保留质检记录，严重问题需重新检查", style="Slim")
        self.btn_modified.clicked.connect(self.toggle_modified)
        self.btn_history = button("查看已修改", "visible", "查看本集标记为已修改的提示", size=14)
        self.btn_history.setCheckable(True)
        self.btn_history.clicked.connect(lambda: self.set_anomalies(self._all_items))
        self.btn_ignore = button("忽略这条", "hidden", "隐藏提示，严重问题不能忽略", size=14)
        self.btn_ignore.clicked.connect(self.ignore_current)
        self.btn_restore = button("恢复显示", "visible", "恢复本集已忽略的提示", size=14)
        self.btn_restore.clicked.connect(self.restore_ignored)
        a_lay.addWidget(_IssueActions(
            self.btn_recheck, self.btn_restore, self.btn_history, self.btn_modified, self.btn_ignore,
        ))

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
        return self._context, json.dumps(
            [a.anomaly_type.value, a.severity.value, a.cue_index, a.start_ms, a.end_ms, a.message],
            ensure_ascii=False,
        )

    def toggle_modified(self):
        i = self.table.currentRow()
        if not 0 <= i < len(self._anomalies) or self._anomalies[i].severity == AnomalySeverity.ERROR:
            return
        key = self._key(self._anomalies[i])[1]
        self._modified.symmetric_difference_update({key})
        self.modifiedChanged.emit(sorted(self._modified))
        self.set_anomalies(self._all_items)

    def ignore_current(self):
        i = self.table.currentRow()
        if 0 <= i < len(self._anomalies) and self._anomalies[i].severity != AnomalySeverity.ERROR:
            self._ignored.add(self._key(self._anomalies[i]))
            self.set_anomalies(self._all_items)

    def restore_ignored(self):
        self._ignored = {key for key in self._ignored if key[0] != self._context}
        self.set_anomalies(self._all_items)

    def set_anomalies(self, anomalies: list[AnomalyItem], *, context=None, modified=None) -> None:
        if context is not None and context != self._context:
            self._context = context
            self._modified.clear()
            self.btn_history.setChecked(False)
        if modified is not None:
            self._modified = set(modified)
        self._all_items = list(anomalies)
        pending, done = [], []
        for item in self._all_items:
            key = self._key(item)
            if item.severity == AnomalySeverity.ERROR:
                pending.append(item)
            elif key[1] in self._modified:
                done.append(item)
            elif key not in self._ignored:
                pending.append(item)
        if not done:
            self.btn_history.setChecked(False)
        history = self.btn_history.isChecked()
        self.btn_history.setVisible(bool(done))
        self.btn_history.setText(f"返回待处理 {len(pending)}" if history else f"查看已修改 {len(done)}")
        self.btn_history.setAccessibleName(self.btn_history.text())
        self.btn_history.setToolTip("返回待处理的提示" if history else "查看本集标记为已修改的提示")
        self.btn_modified.setText("撤销标记" if history else "已修改")
        self.btn_modified.setAccessibleName(self.btn_modified.text())
        self.btn_modified.setToolTip("恢复为待处理" if history else "标记本条已修改，保留质检记录，严重问题需重新检查")
        self.btn_ignore.setVisible(not history)
        self.empty.setText(f"待处理已清空，已修改 {len(done)} 条" if done else "暂时没有检查提示")
        anomalies = done if history else pending
        self._anomalies = anomalies
        if self.tabs is not None:
            self.tabs.setTabText(0, f"异常区间检查 ({len(pending)})")
        self.anomaliesCountChanged.emit(len(pending))
        current_key = self.table.currentRow() if context is None else -1
        self.table.setRowCount(len(anomalies))
        self.table.setVisible(bool(anomalies))
        self.empty.setVisible(not anomalies)
        self.detail.setVisible(bool(anomalies))
        self.btn_restore.setEnabled(any(key[0] == self._context for key in self._ignored))
        self.btn_restore.setVisible(not history and self.btn_restore.isEnabled())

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

    def set_caption_mode(self, enabled: bool):
        self._allow_captions = enabled
        self._show_detail(self.table.currentRow())

    def _request_caption(self):
        i = self.table.currentRow()
        if self._allow_captions and 0 <= i < len(self._anomalies):
            self.captionRequested.emit(self._anomalies[i])

    def _show_detail(self, row: int, *_args):
        item = self._anomalies[row] if 0 <= row < len(self._anomalies) else None
        self.btn_caption.setVisible(bool(
            self._allow_captions and item and not self.btn_history.isChecked()
            and item.anomaly_type in {AnomalyType.UNCOVERED_SPEECH, AnomalyType.SCRIPT_EXTRA_AUDIO}
        ))
        self.btn_modified.setEnabled(bool(item and item.severity != AnomalySeverity.ERROR))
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
