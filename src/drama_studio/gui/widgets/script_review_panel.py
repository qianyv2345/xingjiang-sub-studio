"""Clickable script comparison with bounded playback and reversible spelling edits."""

from __future__ import annotations

from PySide6.QtCore import QSignalBlocker, Qt, Signal
from PySide6.QtGui import QColor, QFont
from PySide6.QtWidgets import (
    QAbstractItemView,
    QHBoxLayout,
    QHeaderView,
    QFrame,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from drama_studio.gui.widgets.studio_controls import button, label as make_label, palette, rule, set_icon, set_role
from drama_studio.nlp.srt_io import format_srt_time
from drama_studio.nlp.transcript_review import pending_checks

_LABELS = {
    "homophone": "同音校正",
    "near": "近音校正",
    "recovered": "复听补正",
    "reordered": "顺序不同",
    "uncertain": "整集待核",
    "extra": "实录多说",
    "possible_extra": "疑似多说",
    "captioned": "已补字幕",
    "missing": "未听清",
    "different": "异词待核",
}


class ScriptReviewPanel(QWidget):
    locateRequested = Signal(int, object)
    previewRequested = Signal(int, int)
    editRequested = Signal(int, object)
    wordingRequested = Signal(object, bool)
    confirmationRequested = Signal(object)
    captionRequested = Signal(object)
    exportRequested = Signal()

    def __init__(self, parent=None, *, editable_timeline: bool = True):
        super().__init__(parent)
        self._editable_timeline = editable_timeline
        self._rows = []
        self._visible = []
        self._strict = False
        self._preview = False
        self._report = {}
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 1, 0, 0)
        layout.setSpacing(0)
        bar = QHBoxLayout()
        bar.setContentsMargins(10, 3, 10, 8)
        bar.setSpacing(4)
        self.all_rows = button("全部")
        self.only_review = button("待复核")
        self.only_review.setToolTip("只看初次对照时未能自动校正的增删和异词")
        self.only_extra = button("实录多说")
        for item in (self.all_rows, self.only_review, self.only_extra):
            item.setCheckable(True)
            item.setObjectName("FilterTab")
            bar.addWidget(item)
        self.all_rows.clicked.connect(self._clear_filters)
        bar.addStretch()
        self.policy = make_label("按文稿出字", "TinyLabel")
        bar.addWidget(self.policy)
        layout.addLayout(bar)
        self.only_extra.setToolTip("只看尚未补入的实录内容。请试听核对弹幕配音、临场加词或重复声。")
        self.only_review.toggled.connect(
            lambda checked: self._filter_changed(self.only_extra, checked)
        )
        self.only_extra.toggled.connect(
            lambda checked: self._filter_changed(self.only_review, checked)
        )
        self.play = button("试听原声", "ear", "播放这句及前后各 0.75 秒的原声", style="Slim", size=16)
        self.use_script = button("采用文稿", style="Slim")
        self.use_asr = button("采用识别", style="Slim")
        self.edit = button("去校对", "edit", "定位到字幕并调整时间", style="Slim", size=15)
        self.caption = button("补成字幕", "check", "试听后改字、预览断句并补入空隙，可撤销",
                              style="PrimaryButton", tone="white", size=15)
        self.caption.clicked.connect(lambda: self.captionRequested.emit(self._current()))
        self.confirm = button("确认此句", "check", style="PrimaryButton", tone="white", size=15)
        self.confirm.setToolTip(
            "确认保留文稿原句并接受当前时间。也可以先去校对调整时间。"
        )
        self.export = button("导出本集", "export", style="PrimaryButton", tone="white", size=15)
        self.confirm.clicked.connect(self._confirm)
        self.export.clicked.connect(lambda: self.exportRequested.emit())
        self.play.clicked.connect(self._play)
        self.edit.clicked.connect(self._edit)
        self.use_script.clicked.connect(lambda: self._apply(True))
        self.use_asr.clicked.connect(lambda: self._apply(False))
        self.table = QTableWidget(0, 5)
        self.table.setObjectName("Sheet")
        self.table.setHorizontalHeaderLabels(["时间", "差异", "语音识别", "分集文稿", "上下文"])
        self.table.setAccessibleName("原声与文稿差异")
        self.table.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setShowGrid(False)
        self.table.setWordWrap(False)
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setMinimumSectionSize(23)
        self.table.verticalHeader().setDefaultSectionSize(39)
        head = self.table.horizontalHeader()
        for i, width in enumerate((85, 82)):
            head.setSectionResizeMode(i, QHeaderView.ResizeMode.Fixed)
            self.table.setColumnWidth(i, width)
        for i in (2, 3, 4):
            head.setSectionResizeMode(i, QHeaderView.ResizeMode.Stretch)
        self.table.setColumnHidden(4, True)
        self.table.currentCellChanged.connect(self._selected)
        self.table.cellDoubleClicked.connect(self._play)
        layout.addWidget(self.table, 1)
        self.empty = make_label("暂无需要核对的内容")
        self.empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.empty, 1)
        self.empty.hide()
        layout.addWidget(rule())
        self.details = QFrame()
        side = QVBoxLayout(self.details)
        side.setContentsMargins(13, 8, 13, 8)
        side.setSpacing(5)
        self.context = make_label("", "ReviewContext")
        self.context.setTextFormat(Qt.TextFormat.PlainText)
        self.context.setWordWrap(True)
        self.context.setMaximumHeight(46)
        self.context.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        side.addWidget(self.context)
        self.hint = make_label("", "MutedLabel")
        self.hint.setMinimumWidth(0)
        self.hint.setWordWrap(True)
        self.hint.hide()
        side.addWidget(self.hint)
        actions = QHBoxLayout()
        actions.setSpacing(5)
        actions.addWidget(self.play)
        actions.addWidget(self.edit)
        actions.addStretch()
        for item in (self.use_script, self.use_asr, self.confirm, self.caption, self.export):
            actions.addWidget(item)
        side.addLayout(actions)
        layout.addWidget(self.details)
        self._buttons()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, "table"):
            self.table.setColumnHidden(4, self.width() < 720)
            self.policy.setVisible(self.width() >= 475 and self._strict)
            self.edit.setText("校对" if self.width() < 450 else "去校对")
            self._compact_actions()
            self._fit_context()

    def _fit_context(self):
        metrics = self.context.fontMetrics()
        self.context.setMaximumHeight(max(46, 2 * metrics.lineSpacing() + 4))
        self.context.setText(metrics.elidedText(
            " ".join(self.context.toolTip().splitlines()), Qt.TextElideMode.ElideMiddle,
            int(max(180, self.width() - 36) * 1.75),
        ))

    def _compact_actions(self):
        compact = self.width() < 455 and not self.caption.isHidden()
        self.play.setText("试听" if compact else "试听原声")
        self.export.setText("导出" if compact else "导出本集")
        self.edit.setVisible(self._editable_timeline and (not compact or self.export.isHidden()))

    def _clear_filters(self):
        with QSignalBlocker(self.only_review), QSignalBlocker(self.only_extra):
            self.only_review.setChecked(False)
            self.only_extra.setChecked(False)
        self._refresh()

    def _filter_changed(self, other, checked: bool):
        if checked:
            other.blockSignals(True)
            other.setChecked(False)
            other.blockSignals(False)
        self._refresh()

    def set_report(
        self, report: dict, *, can_export: bool = False, preview: bool = False, locate: bool = True
    ) -> None:
        self._preview = preview
        self._report = report
        self._strict = report.get("text_policy") == "strict"
        self._rows = report.get("differences", [])
        waiting = pending_checks(report)
        self.only_review.blockSignals(True)
        self.all_rows.setText(f"全部 {len(self._rows)}")
        self.only_review.setText(f"待确认 {len(waiting)}" if self._strict else "待复核")
        self.policy.setVisible(self.width() >= 475 and self._strict)
        self.only_review.setToolTip(
            "显示尚未确认的缺音或调序" if self._strict else "只看未自动校正的增删和异词"
        )
        self.only_review.setChecked(bool(waiting))
        self.only_review.blockSignals(False)
        extras = sum(row["action"] in {"extra", "possible_extra"} for row in self._rows)
        self.only_extra.blockSignals(True)
        self.only_extra.setChecked(
            bool(
                self._strict
                and extras
                and not waiting
                and not any(r.get("needs_confirmation") for r in self._rows)
            )
        )
        self.only_extra.setText(f"多说 {extras}")
        self.only_extra.setVisible(bool(self._strict and extras))
        self.only_extra.blockSignals(False)
        self.use_script.setVisible(not self._strict)
        self.use_asr.setVisible(not self._strict)
        self.export.setVisible(self._strict and not waiting and can_export)
        self._refresh(locate=locate)

    def _refresh(self, *, locate: bool = True):
        self.all_rows.setChecked(not (self.only_review.isChecked() or self.only_extra.isChecked()))
        previous = self._current()
        if self.only_extra.isChecked():
            self._visible = [
                r for r in self._rows if r["action"] in {"extra", "possible_extra"}
            ]
        elif self.only_review.isChecked():
            self._visible = (
                pending_checks(self._report)
                if self._strict
                else [r for r in self._rows if not r["applied"]]
            )
        else:
            self._visible = self._rows
        self.table.blockSignals(True)
        self.table.setRowCount(0)
        self.table.setRowCount(len(self._visible))
        self.table.setVisible(bool(self._visible))
        self.empty.setVisible(not self._visible)
        self.table.setColumnWidth(0, 100 if any(r["start_ms"] >= 3600000 for r in self._visible) else 85)
        pal = palette()
        clock_font = QFont("Consolas")
        clock_font.setPixelSize(12)
        for i, r in enumerate(self._visible):
            heard, script = r["asr_text"], r.get("caption_text") or r["script_text"]
            context = f"{r['before']}〔{heard or '…'}〕{r['after']}"
            tip = f"识别　{heard or '未识别'}\n文稿　{script or '未收录'}\n{context}"
            if r.get("retry_text"):
                tip += f"\n局部复听　{r['retry_text']}"
            label = _LABELS.get(r["action"], "待复核")
            if self._strict:
                label = {"different": "按文稿", "missing": "缺少语音"}.get(
                    r["action"], label
                )
                if r.get("confirmed"):
                    label = "已确认"
                tip += f"\n第 {r['line_number']} 句　{r['line_text']}"
                if r["action"] in {"extra", "possible_extra"}:
                    context = f"{r['before']}〔+〕{r['after']}"
                    tip += "\n尚未加入字幕。如为有声弹幕或漏句，可在工作台试听后补入。"
                    if r.get("uncertainty"):
                        tip += "\n" + r["uncertainty"]
                elif r["action"] == "captioned":
                    context = "已按核对文字补入，源文稿未变"
                else:
                    context = r["line_text"]
            timestamp = format_srt_time(r["start_ms"]).replace(",", ".")[:-1]
            values = [
                timestamp[3:] if timestamp.startswith("00:") else timestamp,
                label,
                heard or "—",
                script or "—",
                context,
            ]
            for col, value in enumerate(values):
                item = QTableWidgetItem(value)
                item.setToolTip(tip)
                if col == 0:
                    item.setForeground(QColor(pal.muted))
                    item.setFont(clock_font)
                elif col == 1:
                    color = pal.ok_text if r.get("confirmed") or r["action"] == "captioned" else (
                        pal.warn_text if r.get("needs_confirmation") else pal.accent
                        if r["action"] in {"extra", "possible_extra"} else pal.muted)
                    item.setForeground(QColor(color))
                if col in (0, 1):
                    item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.table.setItem(i, col, item)
        selected = next((i for i, r in enumerate(self._visible) if r is previous), 0)
        if self._visible:
            self.table.setCurrentCell(selected, 0)
        self.table.blockSignals(False)
        self._buttons()
        if locate and self._visible and (self.only_review.isChecked() or self.only_extra.isChecked()):
            self.locate_current()

    def focus_marker(self, marker: dict):
        if not any(r is marker for r in self._rows):
            return
        extra = marker["action"] in {"extra", "possible_extra"}
        with QSignalBlocker(self.only_review), QSignalBlocker(self.only_extra):
            self.only_extra.setChecked(extra)
            self.only_review.setChecked(not extra)
        self._refresh(locate=False)
        row = next((i for i, r in enumerate(self._visible) if r is marker), None)
        if row is not None:
            with QSignalBlocker(self.table):
                self.table.setCurrentCell(row, 0)
                self.table.scrollToItem(self.table.item(row, 0), QAbstractItemView.ScrollHint.PositionAtCenter)
            self._selected()

    def locate_current(self):
        if row := self._current():
            self.locateRequested.emit(row["start_ms"], row.get("cue_index"))

    def _current(self):
        i = self.table.currentRow()
        return self._visible[i] if 0 <= i < len(self._visible) else None

    def _buttons(self):
        row = self._current()
        self.play.setEnabled(bool(row))
        self.edit.setEnabled(bool(row))
        self.caption.setVisible(bool(
            self._editable_timeline and self._strict and row and row["action"] in {"extra", "possible_extra"}
        ))
        self.caption.setEnabled(not self._preview)
        self._compact_actions()
        self.confirm.setVisible(bool(self._strict and row and row.get("needs_confirmation")))
        self.confirm.setEnabled(not self._preview)
        confirmed = bool(row and row.get("confirmed"))
        self.confirm.setText("撤销确认" if confirmed else "确认此句")
        set_role(self.confirm, "Slim" if confirmed else "PrimaryButton")
        set_icon(self.confirm, "undo" if confirmed else "check", tone="text" if confirmed else "white", size=15)
        self._describe(row)
        editable = bool(
            row
            and row["asr_text"]
            and len(row["asr_text"]) == len(row["script_text"])
            and row.get("offset", -1) >= 0
        )
        for choice in (self.use_script, self.use_asr):
            choice.setEnabled(editable)
            choice.setToolTip("只替换选中的字词，可撤销。增删字请用「去校对」。")

    def _describe(self, row):
        self.context.setVisible(bool(row))
        self.hint.setVisible(bool(row))
        if not row:
            return
        extra = row["action"] in {"extra", "possible_extra"}
        if extra:
            heard = row.get("asr_text") or "…"
            text = f"{row['before']}〔{heard}〕{row['after']}"
            hint = ("尚未出字。弹幕配音或漏句可试听后补入，重复声和音效可跳过。"
                    if self._editable_timeline else "此处可试听。需要补字幕时，请在工作台打开该集。")
        elif row["action"] == "captioned":
            text = row["caption_text"]
            hint = "已加入本集字幕，保留源文稿。可在校对中微调时间。"
        else:
            text = row.get("line_text") or f"{row['before']}〔{row['script_text']}〕{row['after']}"
            if row.get("line_number"):
                text = f"第 {row['line_number']} 句　{text}"
            if row.get("confirmed"):
                hint = "已确认保留文稿原句和当前时间。需要调整时可撤销确认。"
            elif row.get("needs_confirmation"):
                hint = "请试听原声，核对时间后确认保留文稿原句。"
            elif self._strict:
                hint = "保留分集文稿的文字和顺序，识别只用于定时。"
            else:
                hint = "可选择采用文稿或识别结果，修改后可撤销。"
        self.context.setToolTip(text)
        self._fit_context()
        self.hint.setText("仅识别预览。请先完整处理，再确认时间。" if self._preview else hint)

    def _selected(self, *_):
        self._buttons()
        self.locate_current()

    def _play(self, *_):
        if row := self._current():
            start = row.get("audition_start_ms", row["start_ms"])
            end = row.get("audition_end_ms", row["end_ms"])
            self.previewRequested.emit(max(0, start - 750), end + 750)

    def _edit(self):
        if row := self._current():
            self.editRequested.emit(row["start_ms"], row.get("cue_index"))

    def _confirm(self):
        if (row := self._current()) and row.get("needs_confirmation"):
            self.confirmationRequested.emit(row)

    def _apply(self, use_script: bool):
        if row := self._current():
            self.wordingRequested.emit(row, use_script)
