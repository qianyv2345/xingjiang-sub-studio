"""Video/SRT/Script drag-and-drop import, batch episode list, task mode selector, and media info inspector."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QSignalBlocker, Qt, Signal
from PySide6.QtGui import QColor, QDragEnterEvent, QDropEvent
from PySide6.QtWidgets import (
    QAbstractItemView,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLineEdit,
    QMenu,
    QSizePolicy,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from drama_studio.batch import task_status_label
from drama_studio.gui.theme import get_palette
from drama_studio.gui.widgets.episode_list import EpisodeDelegate, EpisodeThumbnails
from drama_studio.gui.widgets.studio_controls import button, icon, label, menu_button, rule, set_role
from drama_studio.gui.widgets.themed_controls import ThemedComboBox
from drama_studio.models import EpisodeTask, MediaInfo, TaskMode


class DropZoneFrame(QFrame):
    """Accept local movies, SRTs, scripts and folders."""

    filesDropped = Signal(list)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setAcceptDrops(True)
        self.setMinimumHeight(88)
        self._theme_mode: str = "light"
        self._hovered: bool = False

        lay = QVBoxLayout(self)
        lay.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.setContentsMargins(10, 8, 10, 8)
        lay.setSpacing(4)

        self.icon_lbl = label("剧集列表为空", "SectionTitle")
        self.icon_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.sub_lbl = label("拖入文件或文件夹")
        self.sub_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.sub_lbl.setWordWrap(True)
        lay.addWidget(self.icon_lbl)
        lay.addWidget(self.sub_lbl)
        self.set_theme("light")

    def set_theme(self, mode: str) -> None:
        self._theme_mode = mode
        self._set_hover(self._hovered)

    def _set_hover(self, hovered: bool) -> None:
        self._hovered = hovered
        pal = get_palette(self._theme_mode)
        self.setStyleSheet(f"DropZoneFrame {{ background: {pal.selection if hovered else pal.surface}; }}")

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
            self._set_hover(True)
        else:
            event.ignore()

    def dragLeaveEvent(self, event) -> None:
        self._set_hover(False)

    def dropEvent(self, event: QDropEvent) -> None:
        self._set_hover(False)
        urls = event.mimeData().urls()
        paths = [u.toLocalFile() for u in urls if u.isLocalFile()]
        if paths:
            self.filesDropped.emit(paths)
            event.acceptProposedAction()


class ImportBatchPanel(QFrame):
    """Episode library, source bindings and actions for the selected row."""

    filesImported = Signal(list)
    retryFailed = Signal()
    episodeSelected = Signal(str)
    audioTrackChanged = Signal(str, int)
    srtBound = Signal(str, str)
    scriptBound = Signal(str, str)
    taskModeChanged = Signal(str, str)  # task_id, mode_value
    removeEpisodeRequested = Signal(str)
    extractScriptRequested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("Library")
        self._busy = False
        self._filter = "all"
        self._tasks: list[EpisodeTask] = []
        self._rows: dict[str, int] = {}
        self._details_choice: bool | None = None
        self._current_task_id: str = ""
        self._loading_tracks = False
        self._loading_mode = False
        self._theme_mode: str = "light"
        self._build_ui()

    def _build_ui(self) -> None:
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        title = QHBoxLayout()
        title.setContentsMargins(14, 8, 10, 8)
        title.setSpacing(5)
        title.addWidget(label("剧集", "PageTitle"))
        self.queue_summary = label("0", "QuietChip")
        title.addWidget(self.queue_summary)
        title.addStretch()
        self.btn_add_files = button("导入", "add", "添加视频、文稿或 SRT", style="SoftAction",
                                    size=16, tone="accent")
        self.btn_add_folder = button("", "folder", "导入剧集文件夹")
        self.btn_add_files.clicked.connect(self._browse_files)
        self.btn_add_folder.clicked.connect(self._browse_folder)
        title.addWidget(self.btn_add_files)
        title.addWidget(self.btn_add_folder)
        lay.addLayout(title)

        self.filters = QWidget()
        filter_row = QHBoxLayout(self.filters)
        filter_row.setContentsMargins(12, 3, 10, 6)
        filter_row.setSpacing(5)
        self.search = QLineEdit()
        self.search.setObjectName("Search")
        self.search.setPlaceholderText("搜索剧集或文件名")
        self.search.setAccessibleName("搜索剧集或文件名")
        self.search.setClearButtonEnabled(True)
        self._loupe = self.search.addAction(icon("search", size=15), QLineEdit.ActionPosition.LeadingPosition)
        self.search.textChanged.connect(self._filter_rows)
        self.search.returnPressed.connect(self._select_match)
        self.btn_filter = menu_button("", "filter", "按处理状态筛选剧集")
        self.filter_menu = QMenu(self.btn_filter)
        self.filter_actions = {}
        for key, name in (("all", "全部剧集"), ("pending", "未处理"), ("waiting", "待确认"),
                          ("review", "需复核"), ("failed", "处理失败"), ("done", "已完成")):
            act = self.filter_menu.addAction(name)
            act.setCheckable(True)
            act.triggered.connect(lambda _checked, status=key: self._set_filter(status))
            self.filter_actions[key] = act
        self.filter_actions["all"].setChecked(True)
        self.btn_filter.setMenu(self.filter_menu)
        filter_row.addWidget(self.search, 1)
        filter_row.addWidget(self.btn_filter)
        lay.addWidget(self.filters)
        self.filter_info = button("", "", "点击清除筛选", style="Link")
        self.filter_info.setMinimumSize(0, 26)
        self.filter_info.setMaximumSize(16777215, 26)
        self.filter_info.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.filter_info.clicked.connect(self._clear_filters)
        self.filter_info.hide()
        lay.addWidget(self.filter_info)
        lay.addWidget(self._make_dropzone(), 1)

        self.table = QTableWidget(0, 4)
        self.table.setObjectName("Episodes")
        self.table.setAccessibleName("项目剧集")
        self.table.setHorizontalHeaderLabels(["剧集", "视频", "字幕 / 文稿", "状态"])
        self.table.setMinimumHeight(82)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.table.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.table.setShowGrid(False)
        self.table.setMouseTracking(True)
        self.table.setCursor(Qt.CursorShape.PointingHandCursor)
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setDefaultSectionSize(65)
        self.table.horizontalHeader().hide()
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for col in (1, 2, 3):
            self.table.setColumnHidden(col, True)
        self.thumbnails = EpisodeThumbnails(self.table)
        self.table.setItemDelegateForColumn(0, EpisodeDelegate(self.table, self.thumbnails))
        self.table.itemSelectionChanged.connect(self._on_selection_changed)
        lay.addWidget(self.table, 1)

        self.failure_bar = QWidget()
        actions = QHBoxLayout(self.failure_bar)
        actions.setContentsMargins(9, 3, 9, 5)
        actions.setSpacing(4)
        self.btn_next_confirmation = button("待确认", "", "定位下一集待确认文稿", style="Slim")
        self.btn_next_confirmation.clicked.connect(lambda: self._select_next_failure(waiting=True))
        self.btn_next_failure = button("定位失败", "", "定位下一集失败任务", style="Slim")
        self.btn_next_failure.clicked.connect(self._select_next_failure)
        self.btn_retry_failed = button("重试失败", "", "只重试处理失败的剧集", style="Slim")
        self.btn_retry_failed.clicked.connect(self.retryFailed.emit)
        for item in (self.btn_next_confirmation, self.btn_next_failure, self.btn_retry_failed):
            actions.addWidget(item, 1)
        lay.addWidget(self.failure_bar)
        self.error_detail = label("", "WarningBanner")
        self.error_detail.setWordWrap(True)
        self.error_detail.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.error_detail.hide()
        lay.addWidget(self.error_detail)

        self.tools = QWidget()
        quick = QHBoxLayout(self.tools)
        quick.setContentsMargins(9, 7, 9, 9)
        quick.setSpacing(2)
        self.btn_extract_script = button("全剧拆稿", "file", "导入或管理全剧剧本，拆分每集文稿", size=15)
        self.btn_extract_script.clicked.connect(self.extractScriptRequested.emit)
        self.btn_batch_mode = button("整批匹配", "list", "检查每集文稿，整批切换至文稿匹配", size=15)
        quick.addWidget(self.btn_extract_script, 1)
        quick.addWidget(self.btn_batch_mode, 1)
        lay.addWidget(self.tools)
        lay.addWidget(rule())
        self.binding = QWidget()
        body = QVBoxLayout(self.binding)
        body.setContentsMargins(13, 8, 12, 12)
        body.setSpacing(5)
        info_row = QHBoxLayout()
        info_row.setSpacing(3)
        self.episode_title = label("本集素材", "SectionTitle", flexible=True)
        info_row.addWidget(self.episode_title, 1)
        self.btn_details = button("详情", "down", "查看分辨率、编码、音轨和绑定状态", size=14)
        self.btn_details.setCheckable(True)
        self.btn_details.clicked.connect(self._choose_details)
        self.btn_remove = button("", "delete", "从队列移除本集，保留原始文件", size=16, tone="muted")
        self.btn_remove.clicked.connect(self._remove_selected)
        info_row.addWidget(self.btn_details)
        info_row.addWidget(self.btn_remove)
        body.addLayout(info_row)
        self.combo_task_mode = ThemedComboBox()
        self.combo_task_mode.setAccessibleName("本集处理模式")
        self.combo_task_mode.addItem("自动选择", TaskMode.AUTO.value)
        self.combo_task_mode.addItem("文稿匹配", TaskMode.SCRIPT_MATCH.value)
        self.combo_task_mode.addItem("仅视频识别", TaskMode.ASR_GENERATE.value)
        self.combo_task_mode.addItem("修正已有 SRT", TaskMode.SRT_FIX.value)
        self.combo_task_mode.currentIndexChanged.connect(self._on_mode_changed)
        self.combo_task_mode.setToolTip("自动选择优先使用已有 SRT。选文稿匹配时，按分集文稿出字，音频负责定时。")
        mode_row = QHBoxLayout()
        mode_row.addWidget(label("模式"))
        mode_row.addWidget(self.combo_task_mode, 1)
        body.addLayout(mode_row)
        self.btn_bind_script = button("", "link", "绑定或更换分集文稿", size=15, tone="muted")
        self.btn_bind_srt = button("", "link", "绑定或更换剪映 SRT", size=15, tone="muted")
        self.btn_bind_script.clicked.connect(self._browse_script_for_selected)
        self.btn_bind_srt.clicked.connect(self._browse_srt_for_selected)
        self.script_file = label("未绑定", "FileName", flexible=True)
        self.srt_file = label("未绑定", "FileName", flexible=True)
        for title, field, action in (("文稿", self.script_file, self.btn_bind_script), ("SRT", self.srt_file, self.btn_bind_srt)):
            row = QHBoxLayout()
            caption = label(title)
            caption.setFixedWidth(28)
            row.addWidget(caption)
            row.addWidget(field, 1)
            action.setFixedSize(26, 24)
            row.addWidget(action)
            body.addLayout(row)

        self.media_details = QWidget()
        details = QVBoxLayout(self.media_details)
        details.setContentsMargins(0, 1, 0, 0)
        details.setSpacing(5)
        badges = QHBoxLayout()
        badges.setSpacing(4)
        self.pill_res = label("—", "TinyLabel")
        self.pill_fps = label("—", "TinyLabel")
        self.pill_orient = label("—", "TinyLabel")
        for item in (self.pill_res, self.pill_fps, self.pill_orient):
            badges.addWidget(item)
        badges.addStretch()
        details.addLayout(badges)
        self.lbl_res_fps = label("", "TinyLabel")
        self.lbl_script_status = label("", "TinyLabel")
        self.lbl_master_script = label("", "TinyLabel")
        for item in (self.lbl_res_fps, self.lbl_script_status, self.lbl_master_script):
            item.setWordWrap(True)
            item.setMaximumHeight(38)
            details.addWidget(item)
        body.addWidget(self.media_details)
        tracks = QHBoxLayout()
        self.lbl_track = label("音轨")
        self.combo_track = ThemedComboBox()
        self.combo_track.setAccessibleName("目标音轨")
        self.combo_track.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.combo_track.currentIndexChanged.connect(self._on_track_changed)
        tracks.addWidget(self.lbl_track)
        tracks.addWidget(self.combo_track, 1)
        body.addLayout(tracks)
        self.lbl_warnings = label("", "WarningBanner")
        self.lbl_warnings.setWordWrap(True)
        self.lbl_warnings.hide()
        body.addWidget(self.lbl_warnings)
        lay.addWidget(self.binding)
        self._sync_details()

    def _set_filter(self, key: str):
        self._filter = key
        for name, action in self.filter_actions.items():
            action.setChecked(name == key)
        self._filter_rows()

    def _clear_filters(self):
        with QSignalBlocker(self.search):
            self.search.clear()
        self._set_filter("all")

    def _filter_rows(self, *_args):
        query = self.search.text().strip().casefold()
        hits = 0
        for i, t in enumerate(self._tasks):
            matched = self._filter == "all" or {
                "pending": t.status in ("pending", "cancelled"),
                "failed": t.status == "error",
                "waiting": t.qc_status == "awaiting_confirmation",
                "review": t.qc_status == "review",
                "done": t.status == "done" and t.qc_status not in ("awaiting_confirmation", "review", "preview", "pending"),
            }.get(self._filter, False)
            if query and matched:
                matched = any(query in name.casefold() for name in (
                    t.episode_label, Path(t.video_path).name, Path(t.srt_path).name, Path(t.script_path).name))
            self.table.setRowHidden(i, not matched)
            hits += int(matched)
        active = bool(query or self._filter != "all")
        self._update_removal()
        self.filter_info.setVisible(active and bool(self._tasks))
        self.filter_info.setText(f"{self.filter_actions[self._filter].text()}  {hits} 集   ·   清除筛选")
        self.filter_info.setToolTip("筛选仅影响列表，批量处理仍包含全部剧集。点击清除筛选。")
        self.thumbnails.request()

    def select_task(self, task_id: str):
        row = self._rows.get(task_id)
        if row is None:
            return
        if self.table.isRowHidden(row):
            self._clear_filters()
        if self._current_task_id == task_id:
            self.episodeSelected.emit(task_id)
        else:
            self.table.selectRow(row)
        self.table.scrollToItem(self.table.item(row, 0))

    def _select_match(self):
        for row in range(len(self._tasks)):
            if not self.table.isRowHidden(row):
                self.table.selectRow(row)
                self.table.scrollToItem(self.table.item(row, 0))
                return

    def showEvent(self, event):
        super().showEvent(event)
        self.thumbnails.suspend(self._busy)

    def hideEvent(self, event):
        self.thumbnails.suspend(True)
        super().hideEvent(event)

    def _choose_details(self, checked: bool) -> None:
        self._details_choice = checked
        self._sync_details()

    def _sync_details(self) -> None:
        expanded = bool(self._details_choice)
        self.btn_details.setChecked(expanded)
        self.btn_details.setText("收起" if expanded else "详情")
        self.media_details.setVisible(expanded)
        show_track = (expanded and self.combo_track.count() > 0) or self.combo_track.count() > 1
        self.lbl_track.setVisible(show_track)
        self.combo_track.setVisible(show_track)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self.thumbnails.request()

    def _make_dropzone(self) -> DropZoneFrame:
        self.dropzone = DropZoneFrame()
        self.dropzone.filesDropped.connect(self.filesImported.emit)
        return self.dropzone

    def _browse_files(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(
            self,
            "选择粗剪视频、剧本文稿与可选 SRT",
            "",
            "媒体·文稿·字幕 (*.mp4 *.mov *.mkv *.avi *.webm *.m4v *.ts *.srt *.md *.txt *.docx *.pdf *.doc *.fountain);;"
            "视频 (*.mp4 *.mov *.mkv *.avi *.webm *.m4v *.ts);;台词与全剧剧本 (*.docx *.pdf *.doc *.fountain *.md *.txt);;SRT 字幕 (*.srt)",
        )
        if files:
            self.filesImported.emit(files)

    def _browse_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "选择包含剧集视频、文稿与 SRT 的文件夹")
        if folder:
            self.filesImported.emit([folder])

    def _browse_srt_for_selected(self) -> None:
        if not self._current_task_id:
            return
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "为当前剧集绑定 SRT 字幕（不会覆盖已绑定的文稿）",
            "",
            "SRT 字幕 (*.srt)",
        )
        if file_path:
            self.srtBound.emit(self._current_task_id, file_path)

    def _browse_script_for_selected(self) -> None:
        if not self._current_task_id:
            return
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "为当前剧集绑定剧本文稿（不会覆盖已绑定的 SRT）",
            "",
            "剧本文稿 (*.md *.txt *.docx *.pdf *.doc *.fountain);;所有文件 (*.*)",
        )
        if file_path:
            self.scriptBound.emit(self._current_task_id, file_path)

    def set_master_script_status(self, script_path: str, auto_extract: bool = True) -> None:
        if script_path and Path(script_path).is_file():
            name = Path(script_path).name
            mode_txt = "自动拆集配对中" if auto_extract else "手动拆集"
            self.lbl_master_script.setText(f"项目主剧本: {name}（{mode_txt}）")
            self.lbl_master_script.setToolTip(script_path)
        else:
            self.lbl_master_script.setText("项目主剧本：未绑定")
            self.lbl_master_script.setToolTip("")

    def _update_removal(self) -> None:
        row = self._rows.get(self._current_task_id)
        visible = row is not None and not self.table.isRowHidden(row)
        self.btn_remove.setEnabled(not self._busy and visible)
        self.btn_remove.setToolTip("从队列移除本集，保留原始文件" if visible else "当前集已被筛选隐藏，请先选中要移除的剧集")

    def _remove_selected(self) -> None:
        if self._current_task_id and self.btn_remove.isEnabled():
            self.removeEpisodeRequested.emit(self._current_task_id)

    def set_theme(self, mode: str) -> None:
        self._theme_mode = mode
        if hasattr(self, "dropzone"):
            self.dropzone.set_theme(mode)
        self._loupe.setIcon(icon("search", get_palette(mode).muted, 15))
        for row, task in enumerate(self._tasks):
            self._set_status_cell(row, task)
        self.table.viewport().update()

    def set_busy(self, busy: bool) -> None:
        self._busy = busy
        self.thumbnails.suspend(busy or not self.isVisible())
        for control in (self.btn_batch_mode, self.btn_add_files, self.btn_add_folder, self.btn_bind_srt, self.btn_bind_script,
                        self.btn_extract_script, self.btn_remove, self.combo_task_mode, self.combo_track,
                        self.dropzone, self.btn_retry_failed):
            control.setEnabled(not busy)
        self._update_removal()

    def _select_next_failure(self, *, waiting: bool = False) -> None:
        rows = [i for i, t in enumerate(self._tasks)
                if (t.qc_status == "awaiting_confirmation" if waiting else t.status == "error")]
        if rows:
            row = next((r for r in rows if r > self.table.currentRow()), rows[0])
            if self.table.isRowHidden(row):
                self._clear_filters()
            already_selected = row == self.table.currentRow()
            self.table.selectRow(row)
            if already_selected and waiting:
                self.episodeSelected.emit(self._tasks[row].task_id)
            self.table.scrollToItem(self.table.item(row, 0))

    def _update_summary(self) -> None:
        failed = sum(t.status == "error" for t in self._tasks)
        review = sum(t.status == "done" and t.qc_status == "review" for t in self._tasks)
        labels = [f"{len(self._tasks)} 集"]
        if failed:
            labels.append(f"{failed} 失败")
        if review:
            labels.append(f"{review} 复核")
        waiting = sum(t.qc_status == "awaiting_confirmation" for t in self._tasks)
        if waiting:
            labels.append(f"{waiting} 待确认")
        self.queue_summary.setText(str(len(self._tasks)))
        self.queue_summary.setToolTip(" · ".join(labels))
        self.failure_bar.setVisible(bool(failed or waiting))
        self.btn_next_confirmation.setVisible(bool(waiting))
        self.btn_next_failure.setVisible(bool(failed))
        self.btn_retry_failed.setVisible(bool(failed))
        self.btn_next_confirmation.setText(f"待确认 {waiting}" if failed else f"查看待确认  ·  {waiting} 集")
        self.btn_next_failure.setText(f"失败 {failed}" if waiting else "定位失败")
        self.btn_retry_failed.setText("重试失败" if waiting else f"重试失败 {failed}")
        if self._filter != "all":
            self._filter_rows()
        self._show_failure()

    def _show_failure(self) -> None:
        row = self._rows.get(self._current_task_id)
        task = self._tasks[row] if row is not None else None
        message = task.error_message if task and task.status == "error" else ""
        if task and task.qc_status == "awaiting_confirmation":
            message = task.status_message + "。请在「文稿对照」里逐句试听确认。"
        self.error_detail.setToolTip(message)
        compact = " ".join(message.split())
        self.error_detail.setText(compact if len(compact) <= 48 else compact[:47] + "…")
        self.error_detail.setVisible(bool(message))

    def _set_status_cell(self, row: int, task: EpisodeTask) -> None:
        item = self.table.item(row, 3)
        if item is None:
            item = QTableWidgetItem()
            self.table.setItem(row, 3, item)
        pal = get_palette(self._theme_mode)
        color = {"done": pal.ok_text, "error": pal.err_text, "running": pal.accent}.get(task.status, pal.muted)
        if task.status == "done" and task.qc_status in {"review", "pending", "awaiting_confirmation"}:
            color = pal.warn_text
        item.setText(task_status_label(task))
        item.setToolTip(task.error_message or task.status_message)
        item.setForeground(QColor(color))
        self.table.viewport().update(self.table.visualRect(self.table.model().index(row, 0)))

    def set_tasks(self, tasks: list[EpisodeTask], select_task_id: str | None = None) -> None:
        if not set(self._rows).intersection(t.task_id for t in tasks):
            self._filter = "all"
            self.filter_actions["all"].setChecked(True)
            for key, action in self.filter_actions.items():
                action.setChecked(key == "all")
            with QSignalBlocker(self.search):
                self.search.clear()
        self._tasks = tasks
        self._rows = {t.task_id: row for row, t in enumerate(tasks)}
        self.dropzone.setVisible(not tasks)
        for item in (self.filters, self.tools, self.binding, self.table):
            item.setVisible(bool(tasks))
        self.table.blockSignals(True)
        self.table.setRowCount(len(tasks))
        for row, task in enumerate(tasks):
            ep = QTableWidgetItem(task.episode_label)
            ep.setData(Qt.ItemDataRole.UserRole, task.task_id)
            video = QTableWidgetItem(Path(task.video_path).name)
            video.setToolTip(task.video_path)
            mode = task.resolve_effective_mode()
            source = {
                TaskMode.SRT_FIX: Path(task.srt_path).name or "缺字幕",
                TaskMode.SCRIPT_MATCH: Path(task.script_path).name or "缺文稿",
                TaskMode.ASR_GENERATE: "自动识别",
            }[mode]
            compact = source
            if source.startswith("第") and "集." in source:
                number = source[1:source.index("集.")]
                if number.isdigit() and Path(source).suffix.lower() in {".md", ".txt", ".srt"}:
                    compact = f"{number} · {Path(source).suffix[1:].upper()}"
            asset = QTableWidgetItem(compact)
            asset.setToolTip(f"当前模式：{mode.label_zh}\n文稿：{task.script_path or '无'}\n字幕：{task.srt_path or '无'}")
            mode_tag = {TaskMode.SRT_FIX: "SRT 修正", TaskMode.SCRIPT_MATCH: "文稿匹配",
                        TaskMode.ASR_GENERATE: "语音识别"}[mode]
            ep.setData(Qt.ItemDataRole.UserRole + 1, f"{video.text()}  ·  {mode_tag}")
            ep.setToolTip(f"{task.video_path}\n{asset.toolTip()}\n{task.error_message or task.status_message}")
            ep.setData(Qt.ItemDataRole.AccessibleTextRole, f"{task.episode_label}  {mode_tag}  {task_status_label(task)}")
            self.table.setItem(row, 0, ep)
            self.table.setItem(row, 1, video)
            self.table.setItem(row, 2, asset)
            self._set_status_cell(row, task)
        selected = self._rows.get(select_task_id or self._current_task_id, 0)
        self._current_task_id = tasks[selected].task_id if tasks else ""
        if tasks:
            self.table.selectRow(selected)
        self.table.blockSignals(False)
        self.thumbnails.set_files(t.video_path for t in tasks)
        self._filter_rows()
        self.show_media_info(tasks[selected].media_info if tasks else None)
        self._update_summary()

    def update_task_progress(self, task_id: str, task: EpisodeTask) -> None:
        row = self._rows.get(task_id)
        if row is not None:
            self._set_status_cell(row, task)
            if task.status != "running":
                self._update_summary()

    def _on_selection_changed(self) -> None:
        rows = self.table.selectionModel().selectedRows()
        if not rows:
            return
        row = rows[0].row()
        item = self.table.item(row, 0)
        if item is None:
            return
        tid = item.data(Qt.ItemDataRole.UserRole)
        self._current_task_id = tid
        self._update_removal()
        self._show_failure()
        task = next((t for t in self._tasks if t.task_id == tid), None)
        self.show_media_info(task.media_info if task else None)
        self.episodeSelected.emit(tid)

    def show_media_info(self, info: MediaInfo | None, extra_risks: list[str] | None = None) -> None:
        self._loading_tracks = True
        self._loading_mode = True
        self.combo_track.clear()
        cur_task = next((t for t in self._tasks if t.task_id == self._current_task_id), None)
        if cur_task is not None:
            self.episode_title.setText(f"{cur_task.episode_label}素材")
            for name, path, action in ((self.script_file, cur_task.script_path, self.btn_bind_script),
                                       (self.srt_file, cur_task.srt_path, self.btn_bind_srt)):
                name.setText(Path(path).name if path else "未绑定")
                name.setToolTip(path or "点击右侧按钮绑定文件")
                set_role(name, "FileName" if path else "MutedLabel")
                action.setToolTip(f"更换 {Path(path).name}" if path else "选择文件进行绑定")
            m_idx = self.combo_task_mode.findData(cur_task.task_mode)
            self.combo_task_mode.setCurrentIndex(max(0, m_idx))
            scr_str = f"已绑定 {Path(cur_task.script_path).name}" if cur_task.script_path else "未绑定"
            srt_str = f"已绑定 {Path(cur_task.srt_path).name}" if cur_task.srt_path else "未绑定"
            self.lbl_script_status.setText(
                f"文稿: {scr_str} · SRT: {srt_str}"
            )
        else:
            self.combo_task_mode.setCurrentIndex(0)
            self.lbl_script_status.setText("台词文稿: 未绑定 · SRT: 未绑定")

        if info is None:
            self.pill_res.setText("分辨率: -")
            self.pill_fps.setText("帧率: -")
            self.pill_orient.setText("方向: -")
            self.lbl_res_fps.setText("等待导入视频或正在探测...")
            self.lbl_warnings.setVisible(False)
            self._sync_details()
            self._loading_tracks = False
            self._loading_mode = False
            return

        dur_s = info.duration_ms / 1000.0
        mm = int(dur_s // 60)
        ss = dur_s % 60
        self.pill_res.setText(f"{info.width}×{info.height}")
        self.pill_fps.setText(f"{info.fps:.3g} fps")
        self.pill_orient.setText(f"{info.aspect_ratio} {info.orientation.label_zh}")
        sel_tr = info.selected_track
        audio_desc = f"{sel_tr.sample_rate}Hz/{sel_tr.channels}ch" if sel_tr else "无音轨"
        self.lbl_res_fps.setText(
            f"时长 {mm:02d}:{ss:04.1f} · {info.video_codec.upper() or '-'} · {audio_desc} · 音画偏移 {info.av_offset_ms:+.1f}ms"
        )
        for tr in info.audio_tracks:
            self.combo_track.addItem(tr.display_label(), tr.audio_index)
        if info.audio_tracks:
            idx = max(0, min(info.selected_audio_index, len(info.audio_tracks) - 1))
            self.combo_track.setCurrentIndex(idx)

        all_warn = list(info.warnings)
        if extra_risks:
            for r in extra_risks:
                if r not in all_warn:
                    all_warn.append(r)

        if all_warn:
            self.lbl_warnings.setToolTip("\n".join(all_warn))
            self.lbl_warnings.setText(all_warn[0][:36] + ("…" if len(all_warn[0]) > 36 or len(all_warn) > 1 else ""))
            self.lbl_warnings.setVisible(True)
        else:
            self.lbl_warnings.setVisible(False)

        self._sync_details()
        self._loading_tracks = False
        self._loading_mode = False

    def _on_track_changed(self, idx: int) -> None:
        if self._loading_tracks or idx < 0 or not self._current_task_id:
            return
        audio_idx = self.combo_track.itemData(idx)
        if audio_idx is not None:
            self.audioTrackChanged.emit(self._current_task_id, int(audio_idx))

    def _on_mode_changed(self, idx: int) -> None:
        if self._loading_mode or idx < 0 or not self._current_task_id:
            return
        mode_val = self.combo_task_mode.itemData(idx)
        if isinstance(mode_val, str):
            self.taskModeChanged.emit(self._current_task_id, mode_val)
