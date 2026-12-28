"""Searchable cue sheet with frame nudging and text-integrity checks."""

from __future__ import annotations

from copy import deepcopy
from fractions import Fraction

from PySide6.QtCore import QEvent, QItemSelectionModel, QRect, QSignalBlocker, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QFontMetrics
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QHBoxLayout,
    QHeaderView,
    QMessageBox,
    QLineEdit,
    QPlainTextEdit,
    QStyledItemDelegate,
    QTableWidget,
    QTableWidgetItem,
    QWidget,
)

from drama_studio.gui.theme import get_palette
from drama_studio.gui.widgets.glass_card import GlassCard
from drama_studio.gui.widgets.process_panels import EpisodeSetup
from drama_studio.gui.widgets.workbench import scroll_page
from drama_studio.gui.widgets.studio_controls import button, icon, label, rule
from drama_studio.models import SubtitleCue, SubtitleTemplate
from drama_studio.nlp.punctuation import extract_canonical_spoken_sequence
from drama_studio.nlp.segmenter import measure_text_width, width_fits_limit
from drama_studio.nlp.srt_io import format_srt_time


class _CaptionDelegate(QStyledItemDelegate):
    """Keep explicit line breaks in both languages. Enter saves, Shift+Enter wraps."""

    def createEditor(self, parent, option, index):
        editor = QPlainTextEdit(parent)
        editor.setObjectName("CaptionInput")
        editor.setTabChangesFocus(True)
        editor.setToolTip("回车保存，Shift + 回车换行，Esc 取消")
        return editor

    def setEditorData(self, editor, index):
        editor.setPlainText(index.data(Qt.ItemDataRole.EditRole) or "")
        editor.selectAll()

    def setModelData(self, editor, model, index):
        model.setData(index, editor.toPlainText(), Qt.ItemDataRole.EditRole)

    def updateEditorGeometry(self, editor, option, index):
        rect = QRect(option.rect)
        h = min(max(68, rect.height()), editor.parentWidget().height())
        rect.setTop(max(0, min(rect.top(), editor.parentWidget().height() - h)))
        rect.setHeight(h)
        editor.setGeometry(rect)

    def eventFilter(self, editor, event):
        if event.type() == QEvent.Type.KeyPress and event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            if event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
                editor.insertPlainText("\n")
            else:
                self.commitData.emit(editor)
                self.closeEditor.emit(editor)
            return True
        return super().eventFilter(editor, event)


def _clock(ms: int) -> str:
    full = format_srt_time(ms).replace(",", ".")
    return full[3:] if full.startswith("00:") else full


def _searchable(text: str) -> str:
    return "".join(text.casefold().split())


class SubtitleEditorPanel(GlassCard):
    """Interactive table for inspecting and fine-tuning aligned & semantically segmented subtitles."""

    cueSelected = Signal(int)
    cuesEdited = Signal(str, list, list)
    relayoutRequested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent=parent)
        self._episode = ""
        self._display_row: dict[int, int] = {}
        self._wide = False
        self._height_timer = QTimer(self, interval=75, singleShot=True)
        self._height_timer.timeout.connect(self._measure_rows)
        self._cues: list[SubtitleCue] = []
        self._template: SubtitleTemplate = SubtitleTemplate.preset_portrait_9_16()
        self.frame_rate = Fraction(25)
        self._updating = False
        self._visible_indices: list[int] = []
        self._theme_mode: str = "light"
        self._build_ui()

    def set_theme(self, mode: str) -> None:
        self._theme_mode = mode
        self._loupe.setIcon(icon("search", get_palette(mode).muted, 15))
        if self._cues:
            self._refresh_table()

    def _build_ui(self) -> None:
        self.root_layout.setContentsMargins(0, 1, 0, 0)
        self.root_layout.setSpacing(0)
        self.readiness = EpisodeSetup()
        self.intro = scroll_page(self.readiness)
        self.body().addWidget(self.intro, 1)
        self.toolbar = QWidget()
        bar = QHBoxLayout(self.toolbar)
        bar.setContentsMargins(11, 3, 10, 8)
        bar.setSpacing(3)
        self.search = QLineEdit()
        self.search.setObjectName("Search")
        self.search.setClearButtonEnabled(True)
        self.search.setMinimumWidth(86)
        self.search.setPlaceholderText("查找台词")
        self.search.setToolTip("查找台词  Ctrl+F\n回车跳到下一个匹配位置")
        self._loupe = self.search.addAction(icon("search", size=15), QLineEdit.ActionPosition.LeadingPosition)
        self.search.textChanged.connect(self._refresh_table)
        self.search.returnPressed.connect(self._jump_match)
        self.chk_only_anomaly = QCheckBox("仅异常")
        self.chk_only_anomaly.setToolTip("仅显示带有异常标记的字幕")
        self.chk_only_anomaly.toggled.connect(self._refresh_table)
        self.btn_merge = button("", "merge", "合并相邻字幕  Ctrl 或 Shift 多选")
        self.btn_split = button("", "split", "拆分这一条字幕")
        self.btn_shift_back = button("", "back", "将所选字幕提前 1 帧")
        self.btn_shift_fwd = button("", "forward", "将所选字幕延后 1 帧")
        self.btn_relayout = button("重排", "refresh", "按当前排版模板重新断句", style="Link",
                                   size=15, tone="accent")
        self.btn_merge.clicked.connect(self._merge_selected)
        self.btn_split.clicked.connect(self._split_selected)
        self.btn_shift_back.clicked.connect(lambda: self._nudge_frames(-1))
        self.btn_shift_fwd.clicked.connect(lambda: self._nudge_frames(1))
        self.btn_relayout.clicked.connect(self.relayoutRequested.emit)
        bar.addWidget(self.search, 1)
        bar.addSpacing(5)
        bar.addWidget(self.chk_only_anomaly)
        bar.addSpacing(5)
        bar.addWidget(rule(True))
        for item in (self.btn_merge, self.btn_split, self.btn_shift_back, self.btn_shift_fwd):
            item.setFixedSize(27, 29)
            bar.addWidget(item)
        bar.addWidget(self.btn_relayout)
        self.body().addWidget(self.toolbar)

        self.table = QTableWidget(0, 7)
        self.table.setObjectName("Sheet")
        self.table.setAccessibleName("字幕时间与正文")
        self.table.setMinimumHeight(88)
        self.table.setHorizontalHeaderLabels(["#", "起止时间", "时长", "字宽 / 行", "语速", "置信度", "字幕正文"])
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.table.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.table.setShowGrid(False)
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setDefaultSectionSize(48)
        self.table.setWordWrap(True)
        self.table.setItemDelegateForColumn(6, _CaptionDelegate(self.table))
        hdr = self.table.horizontalHeader()
        hdr.setMinimumSectionSize(30)
        hdr.setSectionResizeMode(QHeaderView.ResizeMode.Fixed)
        hdr.setSectionResizeMode(6, QHeaderView.ResizeMode.Stretch)
        hdr.moveSection(6, 2)
        for i, width in enumerate((39, 86, 62, 102, 58, 64)):
            self.table.setColumnWidth(i, width)
        hdr.setDefaultAlignment(Qt.AlignmentFlag.AlignCenter)
        self.table.horizontalHeaderItem(6).setTextAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        self.table.itemSelectionChanged.connect(self._on_selection_changed)
        self.table.itemChanged.connect(self._on_item_changed)
        self.body().addWidget(self.table, 1)

        self.empty = label("", "MutedLabel")
        self.empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty.setWordWrap(True)
        self.body().addWidget(self.empty, 1)
        self.line = rule()
        self.body().addWidget(self.line)
        self.footer = QWidget()
        footer = QHBoxLayout(self.footer)
        footer.setContentsMargins(12, 5, 12, 6)
        self.badge_label = label("", "TinyLabel")
        self.hint = label("双击正文编辑", "TinyLabel", flexible=True)
        self.hint.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        footer.addWidget(self.badge_label)
        footer.addWidget(self.hint, 1)
        self.body().addWidget(self.footer)
        self._fit_columns()

    def set_episode(self, task_id: str):
        if self._episode != task_id:
            self._episode = task_id
            self.table.clearSelection()
            with QSignalBlocker(self.search), QSignalBlocker(self.chk_only_anomaly):
                self.search.clear()
                self.chk_only_anomaly.setChecked(False)
            self.table.verticalScrollBar().setValue(0)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, "table"):
            self._fit_columns()

    def _fit_columns(self):
        self.table.setColumnHidden(2, self.width() < 496)
        self.table.setColumnHidden(3, self.width() < 810)
        self.table.setColumnHidden(4, self.width() < 731)
        self.table.setColumnHidden(5, self.width() < 424)
        self._height_timer.start()

    def _measure_rows(self):
        width = max(75, self.table.columnWidth(6) - 19)
        for row in range(self.table.rowCount()):
            item = self.table.item(row, 6)
            if not item:
                continue
            metrics = QFontMetrics(item.font())
            size = metrics.boundingRect(QRect(0, 0, width, 5000),
                                        Qt.TextFlag.TextWordWrap | Qt.TextFlag.TextWrapAnywhere, item.text())
            height = max(48, size.height() + 12)
            if self.table.rowHeight(row) != height:
                self.table.setRowHeight(row, height)

    def _jump_match(self):
        if self._visible_indices:
            current = self.table.currentRow() if self.table.selectedItems() else -1
            row = (current + 1) % len(self._visible_indices)
            self.select_cue_index(self._visible_indices[row])
            self.cueSelected.emit(self._visible_indices[row])

    def set_data(self, cues: list[SubtitleCue], template: SubtitleTemplate) -> None:
        self._cues = deepcopy(cues)
        self._template = deepcopy(template)
        self._refresh_table()

    def select_cue_index(self, cue_idx: int, *, follow: bool = False) -> None:
        if follow and len(self.table.selectionModel().selectedRows()) > 1:
            return
        if cue_idx < 0 or cue_idx >= len(self._cues):
            return
        row = self._display_row.get(cue_idx)
        if row is not None and self.table.state() != QAbstractItemView.State.EditingState:
            with QSignalBlocker(self.table):
                self.table.selectRow(row)
                self.table.scrollToItem(self.table.item(row, 0))
            self._update_hint()

    def _refresh_table(self) -> None:
        selected = self._selected_cue_indices()
        self._updating = True
        self.table.setUpdatesEnabled(False)
        try:
            only_anom = self.chk_only_anomaly.isChecked()
            query = _searchable(self.search.text())
            self._visible_indices = [
                i for i, c in enumerate(self._cues)
                if (not only_anom or bool(c.anomaly_flags))
                and (not query or query in _searchable(c.effective_text) or query in _searchable(c.raw_text))
            ]
            self._display_row = {i: row for row, i in enumerate(self._visible_indices)}
            self.table.clearSelection()
            self.table.setRowCount(len(self._visible_indices))
            self.table.setVisible(bool(self._visible_indices))
            self.empty.setVisible(bool(self._cues) and not self._visible_indices)
            self.empty.setText("没有符合条件的台词，试试其他关键词。" if query else "没有标记异常的字幕。")
            self.intro.setVisible(not self._cues)
            for item in (self.toolbar, self.line, self.footer):
                item.setVisible(bool(self._cues))
            anom_count = sum(1 for c in self._cues if c.anomaly_flags)
            counts = f"共 {len(self._cues)} 条  ·  标记 {anom_count} 条"
            if query or only_anom:
                counts = f"找到 {len(self._visible_indices)} 条  /  共 {len(self._cues)} 条"
            self.badge_label.setText(counts)
            self.btn_relayout.setEnabled(bool(self._cues))
            self.table.setColumnWidth(1, 107 if self._cues and self._cues[-1].end_ms >= 3600000 else 86)
            time_font = QFont("Consolas")
            time_font.setPixelSize(12)
            body_font = QFont(self.font())
            body_font.setPixelSize(14)
            meta_font = QFont(self.font())
            meta_font.setPixelSize(12)
            pal = get_palette(self._theme_mode)
            c_warn = QColor(pal.warn_text)
            c_err = QColor(pal.err_text)
            secondary = QColor(pal.muted)

            for row, c_idx in enumerate(self._visible_indices):
                cue = self._cues[c_idx]
                dur_ms = cue.duration_ms
                text = cue.effective_text
                lines = cue.lines()
                max_w = measure_text_width(text, self._template.width_mode)
                flat_chars = len(extract_canonical_spoken_sequence(text))
                cps = flat_chars / max(0.1, dur_ms / 1000.0)

                it_idx = QTableWidgetItem(str(c_idx + 1))
                it_idx.setFlags(it_idx.flags() & ~Qt.ItemFlag.ItemIsEditable)
                it_idx.setData(Qt.ItemDataRole.UserRole, c_idx)

                time_str = f"{_clock(cue.start_ms)}\n{_clock(cue.end_ms)}"
                it_time = QTableWidgetItem(time_str)
                it_time.setFlags(it_time.flags() & ~Qt.ItemFlag.ItemIsEditable)

                it_dur = QTableWidgetItem(f"{dur_ms / 1000:.2f}s")
                it_dur.setForeground(secondary)
                it_dur.setFlags(it_dur.flags() & ~Qt.ItemFlag.ItemIsEditable)
                if dur_ms < self._template.min_duration_ms or dur_ms > self._template.max_duration_ms:
                    it_dur.setForeground(c_warn)

                it_dim = QTableWidgetItem(f"{max_w:.1f}/{self._template.max_chars_per_line} · {len(lines)}行")
                it_dim.setFlags(it_dim.flags() & ~Qt.ItemFlag.ItemIsEditable)
                if not width_fits_limit(max_w, self._template.max_chars_per_line) or len(lines) > self._template.max_lines:
                    it_dim.setForeground(c_err)

                it_cps = QTableWidgetItem(f"{cps:.1f}/s")
                it_cps.setFlags(it_cps.flags() & ~Qt.ItemFlag.ItemIsEditable)
                if cps > self._template.max_cps:
                    it_cps.setForeground(c_warn)

                it_conf = QTableWidgetItem(f"{int(round(cue.confidence * 100))}%")
                it_conf.setFlags(it_conf.flags() & ~Qt.ItemFlag.ItemIsEditable)
                if cue.confidence < 0.55:
                    it_conf.setForeground(c_err)
                elif cue.confidence < 0.78:
                    it_conf.setForeground(c_warn)
                else:
                    it_conf.setForeground(secondary)

                it_txt = QTableWidgetItem(text)
                it_txt.setFont(body_font)
                it_time.setForeground(secondary)
                it_time.setFont(time_font)
                it_time.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                it_idx.setForeground(c_warn if cue.anomaly_flags else secondary)
                for item in (it_idx, it_dur, it_dim, it_cps, it_conf):
                    item.setFont(meta_font)
                    item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                detail = (
                    f"{format_srt_time(cue.start_ms)} → {format_srt_time(cue.end_ms)}  ·  {dur_ms} ms\n"
                    f"字宽 {it_dim.text()}  ·  语速 {it_cps.text()}  ·  置信度 {it_conf.text()}"
                )
                if cue.anomaly_flags:
                    detail += "\n" + " · ".join(cue.anomaly_flags)
                it_txt.setToolTip(f"{text}\n{detail}\n双击编辑正文，Shift + 回车换行")
                it_time.setToolTip(detail)
                it_idx.setToolTip(detail)
                self.table.setItem(row, 0, it_idx)
                self.table.setItem(row, 1, it_time)
                self.table.setItem(row, 2, it_dur)
                self.table.setItem(row, 3, it_dim)
                self.table.setItem(row, 4, it_cps)
                self.table.setItem(row, 5, it_conf)
                self.table.setItem(row, 6, it_txt)
            visible = [idx for idx in selected if idx in self._display_row]
            if visible:
                self.select_cue_index(visible[0])
                flags = QItemSelectionModel.SelectionFlag
                for idx in visible[1:]:
                    index = self.table.model().index(self._display_row[idx], 0)
                    self.table.selectionModel().select(index, flags.Select | flags.Rows)
            self._update_hint()
            self._height_timer.start()
        finally:
            self.table.setUpdatesEnabled(True)
            self._updating = False

    def _selected_cue_indices(self) -> list[int]:
        rows = sorted({idx.row() for idx in self.table.selectionModel().selectedRows()})
        return [self._visible_indices[r] for r in rows if 0 <= r < len(self._visible_indices)]

    def _update_hint(self):
        sel = self._selected_cue_indices()
        self.btn_shift_back.setEnabled(bool(sel))
        self.btn_shift_fwd.setEnabled(bool(sel))
        self.btn_merge.setEnabled(len(sel) >= 2)
        self.btn_split.setEnabled(len(sel) == 1)
        if len(sel) == 1 and sel[0] < len(self._cues):
            row = self._display_row[sel[0]]
            self.hint.setText(f"{self.table.item(row, 3).text()}  ·  {self.table.item(row, 4).text()}  ·  双击正文编辑")
        else:
            self.hint.setText(f"已选 {len(sel)} 条" if sel else "单击定位，双击正文编辑")

    def _on_selection_changed(self) -> None:
        if self._updating:
            return
        self._update_hint()
        sel = self._selected_cue_indices()
        if len(sel) == 1:
            self.cueSelected.emit(sel[0])

    def _on_item_changed(self, item: QTableWidgetItem) -> None:
        if self._updating or item.column() != 6:
            return
        row = item.row()
        if row < 0 or row >= len(self._visible_indices):
            return
        c_idx = self._visible_indices[row]
        new_text = item.text().strip()
        old_cue = self._cues[c_idx]
        if new_text == old_cue.effective_text:
            return

        old_seq = extract_canonical_spoken_sequence(old_cue.effective_text)
        new_seq = extract_canonical_spoken_sequence(new_text)
        if old_seq != new_seq:
            ans = QMessageBox.warning(
                self,
                "台词文字变动提醒",
                "检测到您修改了台词文字本身（而不仅是调整换行或标点）。\n"
                "为保证不漏字不改词，建议仅修改换行。是否保留本次修改？",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if ans != QMessageBox.StandardButton.Yes:
                self._refresh_table()
                return

        before = deepcopy(self._cues)
        after = deepcopy(self._cues)
        after[c_idx].display_text = new_text
        self._cues = after
        self.cuesEdited.emit(f"编辑第 {c_idx + 1} 条字幕文本", before, after)
        self._refresh_table()

    def _merge_selected(self) -> None:
        sel = self._selected_cue_indices()
        if len(sel) < 2:
            QMessageBox.information(self, "提示", "请按住 Ctrl 或 Shift 选中两条及以上连续字幕再合并。")
            return
        if sel != list(range(sel[0], sel[-1] + 1)):
            QMessageBox.warning(self, "提示", "只能合并连续相邻的字幕条目。")
            return

        before = deepcopy(self._cues)
        after = deepcopy(self._cues)
        group = after[sel[0] : sel[-1] + 1]
        separator = " " if self._template.language == "en" else ""
        merged_raw = separator.join(c.raw_text.replace("\n", separator).strip() for c in group)
        merged_disp = separator.join(c.effective_text.replace("\n", separator).strip() for c in group)
        avg_conf = sum(c.confidence for c in group) / len(group)

        merged_cue = SubtitleCue(
            index=group[0].index,
            start_ms=group[0].start_ms,
            end_ms=group[-1].end_ms,
            raw_text=merged_raw,
            display_text=merged_disp,
            orig_start_ms=group[0].orig_start_ms,
            orig_end_ms=group[-1].orig_end_ms,
            confidence=avg_conf,
            char_timings=[ct for c in group for ct in c.char_timings],
            source_cue_indices=[idx for c in group for idx in c.source_cue_indices],
        )
        new_list = after[: sel[0]] + [merged_cue] + after[sel[-1] + 1 :]
        for i, c in enumerate(new_list, start=1):
            c.index = i
        self._cues = new_list
        self.cuesEdited.emit(f"合并第 {sel[0] + 1}~{sel[-1] + 1} 条字幕", before, new_list)
        self._refresh_table()

    def _split_selected(self) -> None:
        sel = self._selected_cue_indices()
        if len(sel) != 1:
            QMessageBox.information(self, "提示", "请选中 1 条字幕进行拆分。")
            return
        idx = sel[0]
        cue = self._cues[idx]
        import re
        english = self._template.language == "en"
        separator = " " if english else ""
        flat = cue.effective_text.replace("\n", separator).strip()
        if cue.duration_ms < 161:
            QMessageBox.information(self, "提示", "当前区间不足以容纳两条字幕。")
            return
        if len(flat) < 2:
            QMessageBox.information(self, "提示", "该字幕字数太少，无法继续拆分。")
            return

        before = deepcopy(self._cues)
        after = deepcopy(self._cues)
        lines = cue.lines()
        if len(lines) >= 2:
            t1 = lines[0]
            t2 = separator.join(lines[1:])
        elif english:
            breaks = [match.start() for match in re.finditer(r"\s+", flat)]
            if not breaks:
                QMessageBox.information(self, "提示", "单个英文单词应保留完整。")
                return
            split = min(breaks, key=lambda pos: abs(pos - len(flat) / 2))
            t1, t2 = flat[:split].rstrip(), flat[split:].lstrip()
        else:
            mid = len(flat) // 2
            t1 = flat[:mid]
            t2 = flat[mid:]

        split_ms = cue.start_ms + int(round(cue.duration_ms * (len(t1) / max(1, len(flat)))))
        cut = 0
        consumed = 0
        for timing in cue.char_timings:
            location = t1.casefold().find(timing.char.casefold(), consumed)
            if location < 0:
                break
            consumed = location + len(timing.char)
            cut += 1
        if 0 < cut < len(cue.char_timings):
            ct_idx = cut - 1
            cand_ms = cue.char_timings[ct_idx].end_ms
            if cue.start_ms + 80 <= cand_ms <= cue.end_ms - 80:
                split_ms = cand_ms

        gap = min(self._template.min_gap_ms, cue.duration_ms - 160, max(1, cue.duration_ms // 8))
        split_ms = max(cue.start_ms + 80 + gap // 2, min(cue.end_ms - 80 - gap + gap // 2, split_ms))
        c1 = SubtitleCue(
            index=cue.index,
            start_ms=cue.start_ms,
            end_ms=max(cue.start_ms + 80, split_ms - gap // 2),
            raw_text=t1,
            display_text=t1,
            confidence=cue.confidence,
        )
        c2 = SubtitleCue(
            index=cue.index + 1,
            start_ms=min(cue.end_ms - 80, c1.end_ms + gap),
            end_ms=cue.end_ms,
            raw_text=t2,
            display_text=t2,
            confidence=cue.confidence,
        )
        c1.char_timings = deepcopy(cue.char_timings[:cut])
        c2.char_timings = deepcopy(cue.char_timings[cut:])
        for part in (c1, c2):
            part.turn_id = cue.turn_id
            part.source_cue_indices = list(cue.source_cue_indices)
        new_list = after[:idx] + [c1, c2] + after[idx + 1 :]
        for i, c in enumerate(new_list, start=1):
            c.index = i
        self._cues = new_list
        self.cuesEdited.emit(f"拆分第 {idx + 1} 条字幕", before, new_list)
        self._refresh_table()

    def _nudge_frames(self, frames: int) -> None:
        sel = self._selected_cue_indices()
        if not sel:
            return
        before = deepcopy(self._cues)
        after = deepcopy(self._cues)
        for idx in sel:
            c = after[idx]
            frame = round(c.start_ms * self.frame_rate / 1000)
            target = max(0, round((frame + frames) * 1000 / self.frame_rate))
            delta_ms = target - c.start_ms
            c.start_ms, c.end_ms = target, c.end_ms + delta_ms
            for t in c.char_timings:
                t.start_ms, t.end_ms = max(0, t.start_ms + delta_ms), max(0, t.end_ms + delta_ms)
        self._cues = after
        self.cuesEdited.emit(f"微调选中字幕时间 ({frames:+d} 帧)", before, after)
        self._refresh_table()
