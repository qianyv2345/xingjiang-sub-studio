"""Project, batch and editing coordinator for the desktop studio."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from fractions import Fraction
from drama_studio.gui.release_check import ReleaseChecker, RELEASES
from drama_studio.qc import verify_delivery, workbench_issues
from drama_studio.nlp.segmenter import verify_text_integrity
import threading
import time

from PySide6.QtCore import QEvent, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import (
    QAction,
    QDesktopServices,
    QDragEnterEvent,
    QDropEvent,
    QIcon,
    QKeyEvent,
    QKeySequence,
    QPixmap,
    QUndoStack,
)
from PySide6.QtWidgets import (
    QAbstractItemView,
    QAbstractSlider,
    QAbstractSpinBox,
    QApplication,
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QStackedWidget,
    QSizePolicy,
    QSplitter,
    QSystemTrayIcon,
    QTabWidget,
    QTextEdit,
    QWidget,
)

from drama_studio import __app_name__, __brand_name__, __version__
from drama_studio.align.engine import run_quality_checks
from drama_studio.align.model_manager import check_model_vram_risk
from drama_studio.audio.vad import to_16k_mono
from drama_studio.bridge.xiaolu_bridge import (
    XingJiangBridgeServer,
    discover_project_workspace_and_script,
    read_xiaolu_context,
    resolve_output_directory,
    xiaolu_context_file_path,
)
from drama_studio.batch import BatchRun, apply_result, mark_failed, reset_task, task_status_label
from drama_studio.config import ConfigStore, default_work_cache_dir
from drama_studio.media.inputs import source_stamp
from drama_studio.diagnostics import RunLog
from drama_studio.exporters.exporter import export_episode_outputs
from drama_studio.gui.theme import (
    THEME_ORDER,
    THEMES,
    build_studio_qss,
    get_palette,
    normalize_theme_mode,
    resolve_asset_path,
)
from drama_studio.gui.undo_commands import ReplaceCuesCommand, ReplaceManualGainCommand
from drama_studio.gui.widgets.anomaly_log_panel import AnomalyAndLogPanel
from drama_studio.gui.widgets.extra_caption_dialog import ExtraCaptionDialog
from drama_studio.gui.widgets.script_review_panel import ScriptReviewPanel
from drama_studio.nlp.extra_captions import apply_caption_decision, row_for_gap
from drama_studio.nlp.spoken_comments import legacy_comment_draft
from drama_studio.nlp.transcript_review import (
    bind_review_timeline, confirmation_status, pending_checks, replace_review_word, sync_review_issues,
)
from drama_studio.gui.widgets.audio_panel import AudioPanel
from drama_studio.gui.widgets.studio_controls import button, label, menu_button, refresh_icons, rule, set_role
from drama_studio.gui.studio_layout import StudioLayout
from drama_studio.gui.widgets.studio_monitor import StudioMonitor
from drama_studio.gui.widgets.process_panels import RunProgress
from drama_studio.gui.widgets.workbench import DeliveryPanel, Inspector, WelcomePanel, column
from drama_studio.gui.widgets.import_panel import ImportBatchPanel
from drama_studio.gui.widgets.model_manager_dialog import ModelManagerDialog
from drama_studio.gui.widgets.script_extract_dialog import ScriptExtractDialog
from drama_studio.gui.widgets.subtitle_editor import SubtitleEditorPanel
from drama_studio.gui.widgets.template_panel import TemplateSettingsPanel
from drama_studio.gui.widgets.themed_controls import StudioCanvas, ThemedComboBox, apply_win11_dwm_chrome
from drama_studio.gui.widgets.engine_settings import EngineExportSettingsDialog
from drama_studio.gui.widgets.waveform_timeline import WaveformTimelineWidget
from drama_studio.gui.workers import AudioRelevelWorker, MediaProbeWorker, ProcessingWorker, RelayoutWorker
from drama_studio.media.pairing import (
    assign_script_files_to_tasks,
    episode_conflict,
    import_media,
    extract_episode_number,
    pair_media_files,
    plan_script_batch,
)
from drama_studio.nlp.script_extractor import (
    export_extracted_episodes,
    extract_script_episodes,
)
from drama_studio.models import (
    AnomalyType,
    AudioLevelingConfig,
    EpisodeTask,
    ManualGainPoint,
    GainRange,
    MediaInfo,
    Orientation,
    PipelineResult,
    SubtitleCue,
    SubtitleTemplate,
)
from drama_studio.nlp.srt_io import normalize_cues_for_resolve


class MainWindow(QMainWindow):
    """Complete Windows desktop studio for AI short-drama audio leveling and subtitle alignment."""

    _xiaoluHandoffReceived = Signal(object)
    _xiaoluOutputNotifyDone = Signal(object, bool, str)
    _activateRequested = Signal()
    shutdownFinished = Signal()

    def __init__(self, store: ConfigStore | None = None, *, enable_bridge: bool | None = None) -> None:
        super().__init__()
        self.store = store or ConfigStore()
        use_bridge = (store is None) if enable_bridge is None else enable_bridge
        self.setWindowTitle(f"{__app_name__} v{__version__}")
        icon_p = resolve_asset_path("app_icon.ico") or resolve_asset_path("app_icon.png")
        if icon_p is not None:
            self.setWindowIcon(QIcon(str(icon_p)))
        bounds = self.screen().availableGeometry()
        self.setMinimumSize(970, 600)
        self.resize(min(1580, bounds.width() - 48), min(916, bounds.height() - 68))
        self.setAcceptDrops(True)

        self.undo_stack = QUndoStack(self)
        self._session_project = ""
        self.tasks: list[EpisodeTask] = []
        self.results: dict[str, PipelineResult] = {}
        self.current_task_id: str = ""

        self._probe_worker: MediaProbeWorker | None = None
        self._probe_workers: list[MediaProbeWorker] = []
        self._proc_worker: ProcessingWorker | None = None
        self._relevel_worker: AudioRelevelWorker | None = None
        self._relayout_worker: RelayoutWorker | None = None
        self._relevel_source: PipelineResult | None = None
        self._sentence_preview: tuple[int, int] | None = None
        self._mix_timer = QTimer(self, singleShot=True, interval=150)
        self._mix_timer.timeout.connect(self._render_sentence_volume)
        self._relayout_source: PipelineResult | None = None
        self._audio_16k_cache: dict[str, object] = {}
        self._last_scrub_cue_idx: int = -1
        self._last_prog_ui_ts: float = 0.0
        self._last_prog_pct: int = -1
        self._manual_aspect_tasks: set[str] = set()
        self._auto_switched_aspect: bool = False
        self._suppress_project_template_save: bool = False
        self._loading_project_ui: bool = False
        self.run_log = RunLog(self.store.base_dir)
        self._queue_save_blocked: set[str] = set()
        self._return_context = object()
        self._last_known_lang: str = "zh"
        self._last_xiaolu_ctx_mtime: float = -1.0
        self._last_synced_resolve_project: str = ""
        self._deferred_handoffs: list[dict] = []
        self._pending_resolve_sync: tuple[str, str, str] | None = None
        self._batch: BatchRun | None = None
        self._closing = False
        self._tray: QSystemTrayIcon | None = None
        self._tray_hint_shown = False
        self._batch_summary = ""
        self._run_project_id = ""
        self._run_resolve_id = ""
        self._run_completed_task_ids: list[str] = []
        self._master_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="master-script")
        self._master_future = None
        self._after_master = None
        self._master_timer = QTimer(self)
        self._master_timer.setInterval(100)
        self._master_timer.timeout.connect(self._finish_master_binding)

        self._save_prefs_timer = QTimer(self)
        self._save_prefs_timer.setSingleShot(True)
        self._save_prefs_timer.setInterval(250)
        self._save_prefs_timer.timeout.connect(self._save_project_settings)

        self._xiaoluHandoffReceived.connect(self._on_xiaolu_handoff, Qt.ConnectionType.QueuedConnection)
        self._xiaoluOutputNotifyDone.connect(self._on_xiaolu_output_notify_done, Qt.ConnectionType.QueuedConnection)
        self._activateRequested.connect(self.show_main_window, Qt.ConnectionType.QueuedConnection)
        from drama_studio.bridge.studio_control import StudioControl
        self.control = StudioControl(self)
        self._xiaolu_server: XingJiangBridgeServer | None = None
        if use_bridge:
            self._xiaolu_server = XingJiangBridgeServer(
                on_handoff=lambda payload: self._xiaoluHandoffReceived.emit(payload),
                on_activate=self._activateRequested.emit,
                control=self.control.request,
                profile_dir=self.store.base_dir,
                get_status=lambda: {
                    "activeProject": self.store.get_active_project().project_name,
                    "taskCount": len(self.tasks),
                    "busy": bool(self._proc_worker and self._proc_worker.isRunning()),
                },
            )
            self._xiaolu_server.start()
        self._xiaolu_poll_timer = QTimer(self)
        self._xiaolu_poll_timer.setInterval(2000)
        self._xiaolu_poll_timer.timeout.connect(self._poll_xiaolu_context)
        if use_bridge:
            self._xiaolu_poll_timer.start()
            QTimer.singleShot(400, self._poll_xiaolu_context)

        self._pending_preview_text: str = ""
        self._preview_sync_timer = QTimer(self)
        self._preview_sync_timer.setSingleShot(True)
        self._preview_sync_timer.setInterval(70)
        self._preview_sync_timer.timeout.connect(self._flush_preview_sample_text)

        self._engine_settings_dlg = EngineExportSettingsDialog(self)
        self._engine_settings_dlg.spellings.clicked.connect(self._edit_asr_spellings)
        self.combo_aligner = self._engine_settings_dlg.combo_aligner
        self.combo_device = self._engine_settings_dlg.combo_device
        self.combo_bit_depth = self._engine_settings_dlg.combo_bit_depth
        self.chk_mux_mp4 = self._engine_settings_dlg.chk_mux_mp4

        self._job_center = None
        self._model_manager: ModelManagerDialog | None = None
        self._video_preview = None
        self.release_checker = ReleaseChecker(self.store, __version__, self)
        self.release_checker.message.connect(lambda msg: self.lbl_status.setText(msg))
        self.release_checker.available.connect(self._show_update)
        self._build_central()
        self._build_statusbar()
        self._load_active_project_to_ui()
        self._connect_signals()
        self._refresh_engine_settings_summary()
        if self._xiaolu_server:
            self._enable_ai_control(self.act_ai.isChecked())
        self.apply_theme(self.store.preferences.get("theme_mode", "light"), save=False)

        app = QApplication.instance()
        if app is not None:
            app.installEventFilter(self)

    def _enable_ai_control(self, enabled):
        if self._xiaolu_server:
            try:
                self._xiaolu_server.enable_control(enabled)
                if self.store.preferences.get("local_ai_control", True) != enabled:
                    self.store.preferences["local_ai_control"] = enabled
                    self.store.save_prefs()
            except OSError as exc:
                self._storage_error(f"本机 AI 接口设置未保存 · {exc}")

    def _build_header_bar(self) -> QFrame:
        header = QFrame()
        header.setObjectName("StudioHeader")
        header.setFixedHeight(59)
        bar = QHBoxLayout(header)
        bar.setContentsMargins(16, 7, 14, 8)
        bar.setSpacing(5)
        avatar_path = resolve_asset_path("app_icon.png")
        if avatar_path:
            avatar = QLabel()
            avatar.setObjectName("BrandAvatar")
            pm = QPixmap(str(avatar_path)).scaled(
                68, 68, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
            )
            pm.setDevicePixelRatio(2.0)
            avatar.setPixmap(pm)
            bar.addWidget(avatar)
        self.brand = label(__brand_name__, "BrandTitle")
        bar.addWidget(self.brand)
        bar.addSpacing(11)
        bar.addWidget(rule(True))
        bar.addSpacing(5)
        self.btn_toggle_import = button("", "queue", "显示或收起剧集栏")
        self.btn_toggle_import.setCheckable(True)
        self.btn_toggle_import.setChecked(bool(self.store.preferences.get("show_import_panel", True)))
        self.combo_project = ThemedComboBox()
        self.combo_project.setObjectName("ProjectSelector")
        self.combo_project.setAccessibleName("当前项目")
        self.combo_project.setToolTip("切换项目")
        self.combo_project.setMinimumWidth(104)
        self.combo_project.setMaximumWidth(212)
        self.combo_project.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.project_actions = menu_button("", "more", "新建或删除项目")
        menu = QMenu(self.project_actions)
        self.btn_new_proj = menu.addAction("新建项目…")
        self.btn_del_proj = menu.addAction("删除当前项目…")
        self.project_actions.setMenu(menu)
        bar.addWidget(self.btn_toggle_import)
        bar.addWidget(self.combo_project, 3)
        bar.addWidget(self.project_actions)
        bar.addSpacing(5)
        bar.addWidget(rule(True))

        self.btn_undo = button("", "undo", "撤销上一步修改  Ctrl+Z")
        self.btn_undo.setShortcut(QKeySequence.StandardKey.Undo)
        self.btn_undo.setEnabled(False)
        self.btn_redo = button("", "redo", "重做修改  Ctrl+Y")
        self.btn_redo.setShortcut(QKeySequence.StandardKey.Redo)
        self.btn_redo.setEnabled(False)
        self.undo_stack.canUndoChanged.connect(self.btn_undo.setEnabled)
        self.undo_stack.canRedoChanged.connect(self.btn_redo.setEnabled)
        self.btn_undo.clicked.connect(self.undo_stack.undo)
        self.btn_redo.clicked.connect(self.undo_stack.redo)
        bar.addWidget(self.btn_undo)
        bar.addWidget(self.btn_redo)
        bar.addStretch(2)

        self.btn_jobs = button("任务中心", "list", "查看批量任务、失败原因和历史结果")
        self.btn_jobs.clicked.connect(self._open_job_center)
        self.btn_xiaolu_sync = menu_button("达芬奇联动", "link", "与小鹿工具箱和 DaVinci Resolve 联动")
        self.btn_xiaolu_sync.setMenu(self._build_xiaolu_menu())
        self.btn_settings = menu_button("", "gear", "项目设置、引擎、模型和界面主题")
        settings = QMenu(self.btn_settings)
        settings.addAction("项目设置与导出", lambda: self._select_workspace("delivery"))
        settings.addAction("引擎与导出设置…", self.btn_engine_settings.click)
        settings.addAction("模型与缓存…", self.btn_models.click)
        settings.addSeparator()
        themes = settings.addMenu("界面主题")
        self._theme_actions = {}
        for mode in THEME_ORDER:
            item = themes.addAction(THEMES[mode].display_name)
            item.setCheckable(True)
            item.triggered.connect(lambda _on, key=mode: self.apply_theme(key))
            self._theme_actions[mode] = item
        self.act_ai = settings.addAction("允许本机 AI 读取和控制星酱")
        self.act_ai.setCheckable(True)
        self.act_ai.setChecked(self.store.preferences.get("local_ai_control", True))
        self.act_ai.toggled.connect(self._enable_ai_control)
        self.act_reset_layout = settings.addAction("恢复默认布局", self._reset_studio_layout)
        settings.addSeparator()
        settings.addAction("检查软件更新", lambda: self.release_checker.check(True))
        settings.addSeparator()
        self.act_exit = settings.addAction(f"退出{__brand_name__}", self._request_exit)
        self.btn_settings.setMenu(settings)

        bar.addWidget(self.btn_jobs)
        bar.addWidget(self.btn_xiaolu_sync)
        bar.addWidget(self.btn_settings)
        bar.addSpacing(6)
        self.run_divider = rule(True)
        bar.addWidget(self.run_divider)
        bar.addSpacing(6)
        self.combo_run_scope = ThemedComboBox()
        self.combo_run_scope.setObjectName("CompactSelect")
        self.combo_run_scope.setAccessibleName("处理范围")
        self.combo_run_scope.addItem("当前集", "current")
        self.combo_run_scope.addItem("全部剧集", "batch")
        self.combo_run_scope.setToolTip("批量处理包含当前项目的全部剧集，包括筛选隐藏的剧集")
        self.combo_run_scope.setFixedWidth(106)
        self.btn_start = button("开始处理", "play", "按所选范围运行完整流程",
                                style="PrimaryButton", size=16, tone="white")
        self.btn_stage_actions = menu_button("分步处理", "sliders", "按步骤处理、恢复精修结果或调整时间轴")
        stage_menu = QMenu(self)
        self.act_asr_only = QAction("识别语音并预览字幕", self)
        self.act_script_match = QAction("用现有识别结果重新匹配文稿", self)
        self.act_align_only = QAction("重新对齐并排版", self)
        self.act_relayout_only = QAction("只重排字幕", self)
        self.act_relevel_only = QAction("只重新均衡音量", self)
        self.act_reexport = QAction("重新导出本集", self)
        self.act_force_full = QAction("忽略缓存，完整重跑", self)
        self.act_restore_edit = QAction("退出预览，恢复上次精修结果", self)
        self.act_restore_edit.setVisible(False)
        self.act_restore_edit.triggered.connect(self._restore_full_result)
        stage_menu.addSection("处理当前集")
        for act in (
            self.act_asr_only, self.act_script_match, self.act_align_only, self.act_relayout_only,
            self.act_relevel_only, self.act_reexport, self.act_restore_edit,
        ):
            stage_menu.addAction(act)
        stage_menu.addSection("精修工具")
        stage_menu.addAction("字幕整体偏移…", self._shift_all_cues)
        stage_menu.addAction("独立窗口预览", self._open_video_preview)
        stage_menu.addAction("区间音量与字词定位…", self._edit_gain_ranges)
        stage_menu.addAction("导入音频模板…", lambda: self._transfer_audio(False))
        stage_menu.addAction("导出音频模板…", lambda: self._transfer_audio(True))
        stage_menu.addSeparator()
        self.act_batch_script = stage_menu.addAction("整批切换到文稿匹配…", self._prepare_script_batch)
        stage_menu.addAction(self.act_force_full)
        stage_menu.aboutToShow.connect(self._prepare_stage_menu)
        self.btn_stage_actions.setMenu(stage_menu)

        self.btn_cancel = button("取消处理", "stop", "停止本批次，保留已完成的结果",
                                 style="DangerButton", size=16)
        self.btn_cancel.setEnabled(False)
        self.btn_cancel.hide()
        for action in (self.btn_start, self.btn_cancel):
            action.setFixedSize(112, 36)
        bar.addWidget(self.btn_stage_actions)
        bar.addWidget(self.combo_run_scope)
        bar.addSpacing(3)
        bar.addWidget(self.btn_start)
        bar.addWidget(self.btn_cancel)
        return header

    def _prepare_stage_menu(self) -> None:
        scope = f"全部 {len(self.tasks)} 集" if self.combo_run_scope.currentData() == "batch" else "本集"
        self.act_force_full.setText(f"忽略缓存，完整重跑{scope}")
        result = self.results.get(self.current_task_id)
        self.act_reexport.setEnabled(bool(result and result.processed_wav_path and not self._batch))

    def _build_review(self) -> QTabWidget:
        self.subtitle_editor = SubtitleEditorPanel()
        self.anomaly_log_panel = AnomalyAndLogPanel(embedded=True)
        self.anomaly_log_panel.anom_page.setParent(self)
        self.anomaly_log_panel.setParent(self)
        self.anomaly_log_panel.hide()
        self.anomaly_log_panel.recheckRequested.connect(self._recheck_current)
        self.anomaly_log_panel.captionRequested.connect(self._caption_issue)
        self.anomaly_log_panel.modifiedChanged.connect(self._save_modified_issues)
        self.anomaly_log_panel.btn_open_logs.clicked.connect(self._open_run_log)
        tabs = QTabWidget()
        tabs.setObjectName("ReviewTabs")
        tabs.tabBar().setExpanding(False)
        self.script_review = ScriptReviewPanel(tabs)
        self.script_review.hide()
        self.script_review.locateRequested.connect(self._on_anomaly_clicked)
        tabs.currentChanged.connect(self._on_review_tab)
        self.script_review.previewRequested.connect(self.audio_panel.play_interval)
        self.script_review.editRequested.connect(self._edit_review_cue)
        self.script_review.wordingRequested.connect(self._apply_review_word)
        self.script_review.confirmationRequested.connect(self._confirm_script_line)
        self.script_review.captionRequested.connect(self._caption_extra)
        self.script_review.exportRequested.connect(self._reexport_current)
        tabs.addTab(self.subtitle_editor, "字幕  0")
        tabs.addTab(self.anomaly_log_panel.anom_page, "异常  0")
        tabs.addTab(self.anomaly_log_panel.log_page, "日志")
        return tabs

    def _build_viewer(self) -> QWidget:
        viewer = QFrame()
        viewer.setObjectName("Workspace")
        viewer.setMinimumSize(280, 252)
        viewer.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Expanding)
        content = column(viewer)
        bar = QHBoxLayout()
        bar.setContentsMargins(13, 7, 9, 7)
        bar.setSpacing(7)
        self.lbl_stage1 = label("原片预览", "SectionTitle", flexible=True)
        self.lbl_stage2 = label("", "TinyLabel", flexible=True)
        self.lbl_stage3 = label("", "QuietChip")
        self.btn_cc = button("", "cc", "显示或隐藏预览字幕", size=19)
        self.btn_cc.setCheckable(True)
        self.btn_cc.setChecked(True)
        self.btn_popout = button("", "expand", "独立窗口预览")
        bar.addWidget(self.lbl_stage1, 3)
        bar.addWidget(self.lbl_stage2, 2)
        bar.addWidget(self.lbl_stage3)
        bar.addWidget(self.btn_cc)
        bar.addWidget(self.btn_popout)
        content.addLayout(bar)
        self.monitor = StudioMonitor(self.audio_panel.player)
        self.audio_panel.attach_monitor(self.monitor)
        self.btn_cc.toggled.connect(self.monitor.set_captions_visible)
        self.btn_popout.clicked.connect(self._open_video_preview)
        self.monitor.popoutRequested.connect(self._open_video_preview)
        self.monitor.unavailable.connect(self.anomaly_log_panel.append_log)
        self.monitor.originalDuration.connect(self._on_preview_duration)
        self.audio_panel.btn_prev.clicked.connect(lambda: self._step_cue(-1))
        self.audio_panel.btn_next.clicked.connect(lambda: self._step_cue(1))
        content.addWidget(self.monitor, 1)
        content.addWidget(self.audio_panel)
        return viewer

    def _build_central(self) -> None:
        self.central_canvas = StudioCanvas()
        layout = column(self.central_canvas)
        self.delivery = DeliveryPanel()
        self.combo_language = self.delivery.language
        self.combo_asr_model = self.delivery.model
        self.combo_theme = self.delivery.theme
        self.combo_export_scope = self.delivery.scope
        self.edit_out_dir = self.delivery.folder
        self.btn_open_out = self.delivery.open
        self.btn_browse_out = self.delivery.browse
        self.btn_engine_settings = self.delivery.engine
        self.btn_models = self.delivery.models
        self.delivery.export.clicked.connect(self._reexport_current)
        layout.addWidget(self._build_header_bar())
        self.import_panel = ImportBatchPanel()
        self.import_panel.setMinimumWidth(232)
        self.import_panel.setMaximumWidth(406)
        self.audio_panel = AudioPanel()
        self.waveform_widget = WaveformTimelineWidget()
        self.center_bottom_tabs = self._build_review()
        self.viewer = self._build_viewer()
        self.template_panel = TemplateSettingsPanel(self.store)
        self.inspector = Inspector(self.center_bottom_tabs, self.template_panel,
                                   self.audio_panel.settings_widget, self.delivery)
        self.btn_toggle_template = self.inspector.buttons["template"]
        self.editor_split = QSplitter(Qt.Orientation.Horizontal)
        self.editor_split.addWidget(self.viewer)
        self.editor_split.addWidget(self.inspector)
        self.editor_split.splitterMoved.connect(self._fit_viewer)
        self.center_split = QSplitter(Qt.Orientation.Vertical)
        self.center_split.addWidget(self.editor_split)
        self.run_progress = RunProgress()
        self.run_progress.details.clicked.connect(self._show_log)
        self.timeline_area = QStackedWidget()
        self.timeline_area.setMinimumHeight(162)
        self.timeline_area.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.timeline_area.addWidget(self.waveform_widget)
        self.timeline_area.addWidget(self.run_progress)
        self.center_split.addWidget(self.timeline_area)
        self.center_split.setStretchFactor(0, 1)
        self.center_split.setStretchFactor(1, 0)

        self.welcome = WelcomePanel()
        self.welcome.files.clicked.connect(self.import_panel.btn_add_files.click)
        self.welcome.folder.clicked.connect(self.import_panel.btn_add_folder.click)
        self.welcome.script.clicked.connect(self.import_panel.btn_extract_script.click)
        self.workspace = QStackedWidget()
        self.workspace.addWidget(self.welcome)
        self.workspace.addWidget(self.center_split)
        self.workspace.setMinimumWidth(688)
        self.workspace.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Expanding)
        self.main_split = QSplitter(Qt.Orientation.Horizontal)
        self.main_split.addWidget(self.import_panel)
        self.main_split.addWidget(self.workspace)
        self.main_split.setStretchFactor(0, 0)
        self.main_split.setStretchFactor(1, 1)
        self.main_split.splitterMoved.connect(self._fit_viewer)
        for split in (self.main_split, self.center_split, self.editor_split):
            split.setChildrenCollapsible(False)
            split.setHandleWidth(1)
        self.studio_layout = StudioLayout(self.store, self.main_split, self.editor_split, self.center_split)
        self.import_panel.setVisible(self.btn_toggle_import.isChecked())
        layout.addWidget(self.main_split, 1)
        self.setCentralWidget(self.central_canvas)

    def _reset_studio_layout(self) -> None:
        self.btn_toggle_import.setChecked(True)
        self.studio_layout.reset()
        self._fit_viewer()
        self.lbl_status.setText("已恢复剧集栏、预览和时间轴的默认布局")

    def _select_workspace(self, key: str) -> None:
        self.workspace.setCurrentWidget(self.center_split)
        self.inspector.select(key)

    def _build_statusbar(self) -> None:
        sb = self.statusBar()
        sb.setSizeGripEnabled(False)
        self.lbl_status = label("就绪", "MutedLabel", flexible=True)
        self.progress_bar = QProgressBar()
        self.progress_bar.setFixedWidth(176)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.hide()
        self.status_export = button("输出目录", "folder", "打开当前集的导出目录", size=14, tone="muted")
        self.status_export.clicked.connect(self._open_output_folder)
        self.status_export.setFixedHeight(26)
        self.lbl_session = label("", "TinyLabel")
        sb.addWidget(self.lbl_status, 1)
        sb.addPermanentWidget(self.progress_bar)
        sb.addPermanentWidget(self.lbl_session)
        sb.addPermanentWidget(self.status_export)

    def _connect_signals(self) -> None:
        self.combo_project.currentIndexChanged.connect(self._on_project_switched)
        self.btn_new_proj.triggered.connect(self._create_project)
        self.btn_del_proj.triggered.connect(self._delete_project)
        self.combo_language.currentIndexChanged.connect(self._on_language_changed)
        self.combo_asr_model.currentIndexChanged.connect(self._on_asr_model_changed)
        self.combo_aligner.currentIndexChanged.connect(self._save_project_settings)
        self.combo_device.currentIndexChanged.connect(self._save_project_settings)
        self.btn_engine_settings.clicked.connect(self._open_engine_settings)
        self.btn_models.clicked.connect(self._open_model_manager)
        self.combo_theme.currentIndexChanged.connect(self._on_theme_combo_changed)
        self.btn_toggle_import.toggled.connect(lambda checked: self._toggle_side_panel("import", checked))
        self.anomaly_log_panel.anomaliesCountChanged.connect(
            lambda count: self.center_bottom_tabs.setTabText(1, f"异常  {count}")
        )

        self.btn_start.clicked.connect(lambda: self._start_processing(stage_action="full"))
        self.act_asr_only.triggered.connect(lambda: self._start_processing(stage_action="asr_only"))
        self.act_script_match.triggered.connect(lambda: self._start_processing(stage_action="script_match_only"))
        self.act_align_only.triggered.connect(lambda: self._start_processing(stage_action="align_only"))
        self.act_relayout_only.triggered.connect(lambda: self._start_processing(stage_action="relayout_only"))
        self.act_relevel_only.triggered.connect(lambda: self._start_processing(stage_action="relevel_only"))
        self.act_reexport.triggered.connect(self._reexport_current)
        self.act_force_full.triggered.connect(lambda: self._start_processing(stage_action="full", force_recompute=True))

        self.btn_cancel.clicked.connect(self._cancel_processing)
        self.btn_open_out.clicked.connect(self._open_output_folder)

        self.btn_browse_out.clicked.connect(self._browse_output_dir)
        self.edit_out_dir.textChanged.connect(self._save_project_settings)
        self.combo_export_scope.currentIndexChanged.connect(self._save_project_settings)
        self.chk_mux_mp4.toggled.connect(self._save_project_settings)
        self.combo_bit_depth.currentIndexChanged.connect(self._save_project_settings)

        self.import_panel.btn_batch_mode.clicked.connect(self.act_batch_script.trigger)
        self.import_panel.retryFailed.connect(self._retry_failed)
        self.import_panel.filesImported.connect(self.import_paths)
        self.import_panel.episodeSelected.connect(self._on_episode_selected)
        self.import_panel.audioTrackChanged.connect(self._on_audio_track_changed)
        self.import_panel.srtBound.connect(self._on_srt_bound)
        self.import_panel.scriptBound.connect(self._on_script_bound)
        self.import_panel.taskModeChanged.connect(self._on_task_mode_changed)
        self.import_panel.removeEpisodeRequested.connect(self._on_remove_episode)
        self.import_panel.extractScriptRequested.connect(self._open_script_extractor)

        self.template_panel.btn_relayout.clicked.connect(self._relayout_current_subtitles)
        self.template_panel.templateChanged.connect(self._on_template_changed)
        self.template_panel.batchModeChanged.connect(self._on_batch_mode_changed)
        self.template_panel.btn_preset_916.clicked.connect(self._on_user_preset_clicked)
        self.template_panel.btn_preset_169.clicked.connect(self._on_user_preset_clicked)
        self.template_panel.tpl_combo.activated.connect(self._on_user_preset_clicked)

        self.audio_panel.configChanged.connect(self._on_audio_cfg_changed)
        self.audio_panel.relevelRequested.connect(self._relevel_current_audio)
        self.audio_panel.playheadUpdated.connect(self._on_playhead_moved)
        self.audio_panel.playheadScrubbed.connect(self._on_playhead_moved)

        timeline = self.waveform_widget
        timeline.btn_split.clicked.connect(self._split_at_playhead)
        timeline.merge_prev.triggered.connect(lambda: self._merge_neighbor(-1))
        timeline.merge_next.triggered.connect(lambda: self._merge_neighbor(1))
        timeline.btn_gain.clicked.connect(self._adjust_sentence_volume)
        timeline.range_action.triggered.connect(self._edit_gain_ranges)
        self.waveform_widget.canvas.markerActivated.connect(self._open_review_marker)
        self.waveform_widget.canvas.playheadSeeked.connect(self._on_canvas_playhead_seeked)
        self.waveform_widget.canvas.playheadScrubbed.connect(self._on_canvas_playhead_scrubbed)
        self.waveform_widget.canvas.playheadScrubEnded.connect(self._on_canvas_playhead_scrub_ended)
        self.waveform_widget.canvas.cueSelected.connect(self._on_canvas_cue_selected)
        self.waveform_widget.canvas.cuesEdited.connect(self._on_cues_edited)
        self.waveform_widget.canvas.manualPointsEdited.connect(self._on_manual_points_edited)

        self.audio_panel.btn_prev.setShortcut(QKeySequence("Alt+Up"))
        self.audio_panel.btn_next.setShortcut(QKeySequence("Alt+Down"))
        find_subtitle = QAction("查找字幕", self)
        find_subtitle.setShortcut(QKeySequence.StandardKey.Find)
        find_subtitle.triggered.connect(self._find_subtitle)
        self.addAction(find_subtitle)
        setup = self.subtitle_editor.readiness
        setup.choose.connect(lambda mode: self._on_task_mode_changed(self.current_task_id, mode))
        setup.bind.connect(lambda mode: (self.import_panel.btn_bind_script if mode == "script_match"
                                         else self.import_panel.btn_bind_srt).click())
        setup.showLog.connect(self._show_log)
        setup.retry.connect(lambda: self._start_processing(batch=False))
        self.subtitle_editor.cueSelected.connect(self._on_table_cue_selected)
        self.subtitle_editor.cuesEdited.connect(self._on_cues_edited)
        self.subtitle_editor.relayoutRequested.connect(self._relayout_current_subtitles)

        self.anomaly_log_panel.anomalyClicked.connect(self._on_anomaly_clicked)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if hasattr(self, "viewer"):
            compact = self.width() < 1180
            self.btn_xiaolu_sync.setText("" if compact else "达芬奇联动")
            self.btn_stage_actions.setText("" if self.width() < 1080 else "分步处理")
            self.btn_jobs.setText("" if self.width() < 1030 else "任务中心")
            self.combo_project.setMaximumWidth(154 if compact else 212)
            self._fit_viewer()

    def _fit_viewer(self, *_args) -> None:
        self.lbl_stage2.setVisible(self.viewer.width() >= 492)
        self.lbl_stage3.setVisible(self.viewer.width() >= 330)

    def _show_log(self):
        self._select_workspace("review")
        self.center_bottom_tabs.setCurrentWidget(self.anomaly_log_panel.log_page)

    def _find_subtitle(self) -> None:
        if self.anomaly_log_panel.log_page.isVisible():
            field = self.anomaly_log_panel.search
        elif self.current_task_id in self.results and self.results[self.current_task_id].processed_cues:
            self._select_workspace("review")
            self.center_bottom_tabs.setCurrentWidget(self.subtitle_editor)
            field = self.subtitle_editor.search
        elif self.tasks:
            self.btn_toggle_import.setChecked(True)
            field = self.import_panel.search
        else:
            return
        field.setFocus()
        field.selectAll()

    def _step_cue(self, delta: int) -> None:
        cues = self.waveform_widget.canvas.cues
        if not cues:
            return
        now = self.monitor.position_ms
        active = self.waveform_widget.canvas.cue_at(now)
        if active >= 0:
            index = max(0, min(len(cues) - 1, active + delta))
        elif delta < 0:
            index = next((i for i in reversed(range(len(cues))) if cues[i].start_ms < now), 0)
        else:
            index = next((i for i, cue in enumerate(cues) if cue.start_ms > now), len(cues) - 1)
        self.subtitle_editor.select_cue_index(index)
        self._on_table_cue_selected(index)

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            event.ignore()

    def dropEvent(self, event: QDropEvent) -> None:
        paths = [u.toLocalFile() for u in event.mimeData().urls() if u.isLocalFile()]
        if paths:
            self.import_paths(paths)
            event.acceptProposedAction()

    def _save_queue(self):
        if self._session_project and self._session_project not in self._queue_save_blocked:
            from drama_studio.queue_session import save_session
            try:
                save_session(self.store.base_dir, self._session_project, self.tasks, self.current_task_id)
            except (OSError, ValueError, TypeError) as exc:
                self._storage_error(f"队列暂未保存，请检查可用空间和写入权限。{exc}")

    def _storage_error(self, message: str) -> None:
        self.run_log.record(f"[{self._session_project}] {message}")
        self.anomaly_log_panel.append_log(message)
        self.lbl_status.setText(message)

    def _save_edit_state(self, tid):
        from drama_studio.queue_session import save_edit_state
        task = next((t for t in self.tasks if t.task_id == tid), None)
        res = self.results.get(tid)
        if task and res and self._session_project:
            if task.source_stamp and task.source_stamp != source_stamp(task):
                self._storage_error("源文件已变化，保留上次保存的编辑记录。请核对素材后重新处理。")
                return
            try:
                save_edit_state(self.store.base_dir, self._session_project, task, res)
            except (OSError, ValueError, TypeError) as exc:
                self._storage_error(f"当前编辑结果暂未保存 · {exc}")

    def _restore_queue(self):
        pid = self.store.active_project_id
        if self._session_project == pid:
            return
        self._save_queue()
        from drama_studio.queue_session import load_session
        try:
            self.tasks, self.current_task_id = load_session(self.store.base_dir, pid)
        except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
            from drama_studio.queue_session import preserve_unreadable_session
            self.tasks, self.current_task_id = [], ""
            try:
                backup = preserve_unreadable_session(self.store.base_dir, pid)
                self._storage_error(f"工作队列读取失败，原文件已备份至 {backup}。{exc}")
            except OSError as backup_error:
                self._queue_save_blocked.add(pid)
                self._storage_error(f"队列暂时不可读，已保留原文件并暂停写入。{backup_error}")
        self._session_project = pid
        self._batch_summary = ""
        self._return_context = object()
        self._audio_16k_cache.clear()
        self._manual_aspect_tasks.clear()
        self.audio_panel.release_sources()
        self.results.clear()
        for task in self.tasks:
            if task.source_stamp and task.source_stamp != source_stamp(task):
                reset_task(task, "源文件已更新，请重新处理")
                task.media_info = None
            if (task.srt_path and task.resolve_effective_mode().value == "srt_fix"
                    and task.confirmed_srt_path != task.srt_path
                    and episode_conflict(task.video_path, task.srt_path)):
                mark_failed(task, f"集号不一致：{Path(task.video_path).name} 配到了 {Path(task.srt_path).name}，请重新绑定。")
        self.undo_stack.clear()
        self.import_panel.set_tasks(self.tasks, self.current_task_id)
        if self.current_task_id:
            self._on_episode_selected(self.current_task_id)
        else:
            self._clear_episode_view()

    def _load_active_project_to_ui(self) -> None:
        self._loading_project_ui = True
        self._restore_queue()
        try:
            self.combo_project.blockSignals(True)
            self.combo_project.clear()
            for pid, proj in self.store.projects.items():
                self.combo_project.addItem(proj.project_name, pid)
            idx = self.combo_project.findData(self.store.active_project_id)
            if idx >= 0:
                self.combo_project.setCurrentIndex(idx)
            self.combo_project.blockSignals(False)

            proj = self.store.get_active_project()
            self.template_panel.set_template(proj.active_template, emit_signal=False)
            self.template_panel.chk_unified_batch.setChecked(proj.batch_use_unified_template)
            panel_cfg = deepcopy(proj.audio_config)
            current = next((task for task in self.tasks if task.task_id == self.current_task_id), None)
            if current and current.local_manual_points is not None:
                panel_cfg.manual_points = deepcopy(current.local_manual_points)
            self.audio_panel.set_config(panel_cfg, emit_signal=False)

            self.combo_language.blockSignals(True)
            l_idx = self.combo_language.findData(proj.alignment_config.language)
            self.combo_language.setCurrentIndex(max(0, l_idx))
            self.combo_language.blockSignals(False)
            self._last_known_lang = (
                proj.alignment_config.language
                if proj.alignment_config.language in {"zh", "en"}
                else proj.active_template.language
            )

            self.combo_asr_model.blockSignals(True)
            m_idx = self.combo_asr_model.findData(proj.alignment_config.asr_model)
            self.combo_asr_model.setCurrentIndex(max(0, m_idx))
            self.combo_asr_model.blockSignals(False)

            self._engine_settings_dlg.load_settings(proj.alignment_config, proj.export_config)

            self.edit_out_dir.blockSignals(True)
            self.edit_out_dir.setText(proj.export_config.output_dir)
            self.edit_out_dir.blockSignals(False)

            self.combo_export_scope.blockSignals(True)
            if proj.export_config.export_srt and not proj.export_config.export_wav:
                scope_val = "srt_only"
            elif proj.export_config.export_wav and not proj.export_config.export_srt:
                scope_val = "wav_only"
            else:
                scope_val = "both"
            s_idx = self.combo_export_scope.findData(scope_val)
            self.combo_export_scope.setCurrentIndex(max(0, s_idx))
            self.combo_export_scope.blockSignals(False)
        finally:
            self._loading_project_ui = False
        if hasattr(self, "btn_engine_settings"):
            self._refresh_engine_settings_summary()
        self._refresh_master_script_badge()
        self._update_stage_strip()

    def _sync_project_settings_to_memory(self) -> None:
        if self._loading_project_ui:
            return
        proj = self.store.get_active_project()
        if not self._suppress_project_template_save:
            cur_tpl = self.template_panel.current_template()
            proj.set_template_for_language(cur_tpl.language, cur_tpl)
        config = self.audio_panel.current_config()
        current = next((t for t in self.tasks if t.task_id == self.current_task_id), None)
        if current and current.local_manual_points is not None:
            config.manual_points = deepcopy(proj.audio_config.manual_points)
        proj.audio_config = config
        proj.alignment_config.language = self.combo_language.currentData() or "auto"
        proj.alignment_config.asr_model = self.combo_asr_model.currentData() or "auto"
        if not self._engine_settings_dlg.isVisible():
            self._engine_settings_dlg.apply_settings(proj.alignment_config, proj.export_config)
        proj.export_config.output_dir = self.edit_out_dir.text().strip()
        exp_scope = self.combo_export_scope.currentData() or "both"
        proj.export_config.export_srt = exp_scope in {"both", "srt_only"}
        proj.export_config.export_wav = exp_scope in {"both", "wav_only"}
        proj.batch_use_unified_template = self.template_panel.chk_unified_batch.isChecked()
        self._refresh_engine_settings_summary()

    def _save_project_settings(self) -> None:
        if self._loading_project_ui:
            return
        self._sync_project_settings_to_memory()
        self.store.save_projects()

    def _on_language_changed(self, _idx: int) -> None:
        if self._loading_project_ui:
            return
        lang_sel = self.combo_language.currentData() or "auto"
        proj = self.store.get_active_project()
        if lang_sel in {"zh", "en"} and lang_sel != self._last_known_lang:
            cur_tpl = self.template_panel.current_template()
            proj.set_template_for_language(cur_tpl.language, cur_tpl)
            target_tpl = self.store.for_language(proj, lang_sel, cur_tpl.aspect_preset)
            self._last_known_lang = lang_sel
            self._suppress_project_template_save = True
            try:
                self.template_panel.set_template(target_tpl, emit_signal=False)
            finally:
                self._suppress_project_template_save = False
        self._save_project_settings()
        self._update_stage_strip()

    def _on_asr_model_changed(self, _idx: int) -> None:
        if self._loading_project_ui:
            return
        model_id = self.combo_asr_model.currentData() or "auto"
        if model_id == "qwen3_asr_1.7b":
            warn = check_model_vram_risk("qwen3_asr_1.7b")
            if warn:
                self.lbl_status.setText(f"显存提醒 · {warn}")
                self.anomaly_log_panel.append_log(f"[显存提醒] {warn}")
        self._save_project_settings()
        self._update_stage_strip()

    def _on_project_switched(self, idx: int) -> None:
        if idx < 0:
            return
        pid = self.combo_project.itemData(idx)
        if pid:
            self._save_project_settings()
            self.store.switch_project(pid)
            self._load_active_project_to_ui()

    def _create_project(self) -> None:
        name, ok = QInputDialog.getText(self, "新建短剧项目", "请输入项目名称（每个项目将独立记住模板与处理设置）:")
        if ok and name.strip():
            self._save_project_settings()
            self.store.create_project(name.strip())
            self._load_active_project_to_ui()

    def _delete_project(self) -> None:
        pid = self.store.active_project_id
        if pid == "default":
            QMessageBox.information(self, "提示", "默认项目不可删除。")
            return
        ans = QMessageBox.question(self, "删除项目", "确认删除当前项目配置？")
        if ans == QMessageBox.StandardButton.Yes:
            self.store.delete_project(pid)
            self._load_active_project_to_ui()

    def _invalidate_inputs(self, ids: set[str], message: str) -> None:
        """Do not present or re-export results produced with a previous binding."""
        if not ids:
            return
        for task in self.tasks:
            if task.task_id not in ids:
                continue
            prior = self.results.pop(task.task_id, None)
            if prior:
                self._audio_16k_cache.pop(prior.extracted_wav_path, None)
            reset_task(task, message)
            task.modified_issues.clear()
            task.source_stamp = source_stamp(task)
        self.undo_stack.clear()
        self._batch_summary = ""
        if self.current_task_id in ids:
            self._on_episode_selected(self.current_task_id)

    def _refresh_bindings(self, changed: set[str], message: str) -> None:
        self._invalidate_inputs(changed, message)
        self.import_panel.set_tasks(self.tasks, self.current_task_id)
        self._update_stage_strip()
        self._save_queue()

    def import_paths(self, paths: list[str]) -> None:
        if self._batch is not None:
            self.lbl_status.setText("正在处理本批，请在批次结束后再导入或更换素材。")
            return
        # Intercept .docx master scripts (either dropped directly or found inside a dropped project root)
        docx_candidates = self._collect_docx_paths(paths)
        if docx_candidates:
            proj = self.store.get_active_project()
            try:
                saved = self.store.save_master_library(proj.project_id, docx_candidates)
                self._refresh_master_script_badge()
                self.anomaly_log_panel.append_log(
                    f"已保存 {len(docx_candidates)} 份项目剧本，主剧本为《{saved.name}》。"
                )
            except Exception as exc:
                self.anomaly_log_panel.append_log(f"[主剧本保存失败] {exc}")

        imported = import_media(self.tasks, paths)
        added = imported.added
        if not (imported.video_count or docx_candidates or imported.subtitle_count or imported.script_count
                or imported.unmatched_srts or imported.unmatched_scripts):
            QMessageBox.warning(self, "未识别到支持文件", "请导入粗剪视频、剧本文稿或 SRT 字幕。")
            return
        if added and not self.current_task_id:
            self.current_task_id = added[0].task_id
        for task in self.tasks:
            if task.source_stamp and task.source_stamp != source_stamp(task):
                imported.changed.add(task.task_id)
                task.media_info = None
        self._invalidate_inputs(imported.changed, "素材已更新，待处理")
        self.import_panel.set_tasks(self.tasks, self.current_task_id)
        self._update_stage_strip()
        if len(added) > 1:
            self.combo_run_scope.setCurrentIndex(self.combo_run_scope.findData("batch"))

        summary = []
        if imported.video_count:
            summary.append(f"新增 {len(added)} 集")
        if docx_candidates:
            summary.append(f"已保存 {len(docx_candidates)} 份剧本")
        if imported.subtitle_count:
            summary.append(f"匹配 {imported.subtitle_count} 份字幕")
        if imported.script_count:
            summary.append(f"匹配 {imported.script_count} 份文稿")
        unmatched = imported.unmatched_srts + imported.unmatched_scripts
        if unmatched:
            names = "、".join(p.name for p in unmatched)
            self.anomaly_log_panel.append_log(f"未找到唯一对应剧集，未绑定：{names}。请选中剧集后手动绑定。")
            summary.append(f"{len(unmatched)} 份未匹配，请查看运行日志并手动绑定")
        if summary:
            self.lbl_status.setText(" · ".join(summary))
            self.anomaly_log_panel.append_log(self.lbl_status.text())
        if imported.video_count or docx_candidates:
            previous = {t.task_id: t.script_path for t in self.tasks}
            bound = self._auto_extract_and_bind_master_script(self.tasks)
            if bound:
                changed = {t.task_id for t in self.tasks if t.script_path != previous[t.task_id]}
                self._invalidate_inputs(changed, "文稿已更新，待处理")
                self.import_panel.set_tasks(self.tasks, self.current_task_id)
                self._update_stage_strip()
                self.lbl_status.setText(f"{self.lbl_status.text()} · 自动拆集配对 {bound} 份文稿")
        self._save_queue()
        if added:
            script_cnt = sum(1 for t in added if t.script_path)
            extra_note = f"（已自动配对 {script_cnt} 份台词稿）" if script_cnt else ""
            self.anomaly_log_panel.append_log(
                f"导入 {len(added)} 个剧集任务{extra_note}，正在后台检测视频编码与音轨..."
            )
            worker = MediaProbeWorker(added)
            self._probe_worker = worker
            self._probe_workers.append(worker)
            worker.probed.connect(self._on_media_probed)
            worker.probeFailed.connect(self._on_probe_failed)
            worker.finished.connect(lambda w=worker: self._cleanup_probe_worker(w))
            worker.start()

    def _cleanup_probe_worker(self, worker: MediaProbeWorker) -> None:
        if worker in self._probe_workers:
            self._probe_workers.remove(worker)
        if self._probe_worker is worker:
            self._probe_worker = None
        worker.deleteLater()

    def _on_user_preset_clicked(self) -> None:
        if self.current_task_id:
            self._manual_aspect_tasks.add(self.current_task_id)
        self._auto_switched_aspect = False

    def _sync_template_to_video_orientation(self, task: EpisodeTask) -> None:
        info = task.media_info
        if info is None:
            return
        if task.task_id in self._manual_aspect_tasks or task.template_override is not None:
            return
        cur_tpl = self.template_panel.current_template()
        if not cur_tpl.is_builtin:
            return
        target_aspect = "16:9" if info.orientation == Orientation.LANDSCAPE else "9:16"
        if cur_tpl.aspect_preset != target_aspect:
            self._suppress_project_template_save = True
            try:
                self.template_panel.apply_aspect_preset(target_aspect)
            finally:
                self._suppress_project_template_save = False
            self._auto_switched_aspect = True
            orientation = "横屏" if target_aspect == "16:9" else "竖屏"
            limit = self.template_panel.current_template().max_chars_per_line
            label = f"{orientation} {target_aspect}（每行 {limit} 字）"
            self.lbl_status.setText(
                f"已根据导入视频 ({info.width}×{info.height} {info.aspect_ratio}) 自动切换为「{label}」字幕模板"
            )
            self.anomaly_log_panel.append_log(
                f"画面比例自适应：{task.episode_label} ({info.width}×{info.height}) → {label}"
            )

    def _on_media_probed(self, task_id: str, info: MediaInfo) -> None:
        task = next((t for t in self.tasks if t.task_id == task_id), None)
        if task is None:
            return
        task.media_info = info
        if task_id == self.current_task_id:
            res = self.results.get(task_id)
            risks = res.audio_report.risk_messages if res else None
            self.import_panel.show_media_info(info, risks)
            self.template_panel.set_video_fps(info.fps)
            self._sync_template_to_video_orientation(task)
            self._sync_clip(task)
            self._on_preview_duration(info.duration_ms)
            self._update_stage_strip()

    def _on_probe_failed(self, task_id: str, err: str) -> None:
        self.anomaly_log_panel.append_log(f"[检测失败] {err}")

    def _on_preview_duration(self, duration: int):
        if duration and self.current_task_id and self.current_task_id not in self.results:
            self.waveform_widget.canvas.update_duration(duration)

    def _set_frame_rate(self, info) -> None:
        rate = Fraction(0)
        if info:
            try:
                rate = Fraction(info.fps_str or "0")
            except (ValueError, ZeroDivisionError):
                pass
            if rate <= 0 and info.fps > 0:
                rate = Fraction(str(info.fps))
        self.subtitle_editor.frame_rate = rate if rate > 0 else Fraction(25)
        self.waveform_widget.canvas.fps = float(self.subtitle_editor.frame_rate)

    def _sync_clip(self, task: EpisodeTask | None) -> None:
        info = task.media_info if task else None
        duration = info.duration_ms if info else 0
        result = self.results.get(task.task_id) if task else None
        self._set_frame_rate(result.media_info if result else info)
        self.waveform_widget.canvas.set_episode(task.task_id if task else "")
        self.monitor.set_clip(task.video_path if task else "", duration, task.selected_audio_index if task else 0)
        self.audio_panel.set_video_duration(duration)

    def _on_episode_selected(self, task_id: str) -> None:
        if self.current_task_id != task_id:
            self._sentence_preview = None
            self._mix_timer.stop()
        self.current_task_id = task_id
        task = next((t for t in self.tasks if t.task_id == task_id), None)
        if task is None:
            return
        project_audio = self.store.get_active_project().audio_config
        panel_cfg = self.audio_panel.current_config()
        panel_cfg.manual_points = deepcopy(task.local_manual_points if task.local_manual_points is not None
                                           else project_audio.manual_points)
        self.audio_panel.set_config(panel_cfg, emit_signal=False)
        if (task_id not in self.results and self._session_project
                and (task.status == "done" or task.qc_status == "blocked")):
            from drama_studio.queue_session import load_edit_state
            try:
                saved = load_edit_state(self.store.base_dir, self._session_project, task, preview=task.qc_status == "preview")
                if saved:
                    self.results[task_id] = saved
                    task.source_stamp = source_stamp(task)
                    task.media_info = saved.media_info
                    if not Path(saved.processed_wav_path).is_file():
                        self.anomaly_log_panel.append_log("已恢复字幕编辑，音频缓存需重新生成。")
            except (OSError, ValueError, TypeError, KeyError) as exc:
                self.anomaly_log_panel.append_log(f"读取本集编辑状态失败 · {exc}")
        self.subtitle_editor.set_episode(task_id)
        self._last_scrub_cue_idx = -1
        self._pending_preview_text = ""
        self._preview_sync_timer.stop()
        self._sync_clip(task)
        if self._video_preview and self._video_preview.isVisible():
            self._video_preview.open_video(task.video_path)

        if not self.template_panel.chk_unified_batch.isChecked() and task.template_override:
            self.template_panel.set_template(task.template_override, emit_signal=False)
        else:
            self._sync_template_to_video_orientation(task)

        res = self.results.get(task_id)
        if res is not None:
            self._display_pipeline_result(res)
            if task.sentence_mix_pending and not self._batch:
                self._mix_timer.start()
            self.template_panel.set_video_fps(res.media_info.fps if res.media_info else 25.0)
        else:
            self._clear_episode_view(task.media_info)
        self._update_stage_strip()

    def _restore_full_result(self) -> None:
        from drama_studio.queue_session import load_edit_state

        task = next((t for t in self.tasks if t.task_id == self.current_task_id), None)
        if self._batch or not task or (task.qc_status != "preview" and task.task_id in self.results):
            return
        try:
            saved = load_edit_state(self.store.base_dir, self._session_project, task)
        except (OSError, ValueError, TypeError, KeyError) as exc:
            self._storage_error(f"无法恢复上次精修结果。{exc}")
            return
        if not saved or not saved.processed_wav_path:
            self.lbl_status.setText("没有与当前素材相符的精修记录，请完整处理本集。")
            return
        task.source_stamp = source_stamp(task)
        self.results[task.task_id] = saved
        self.undo_stack.clear()
        self._sync_edited_result(task.task_id)
        self._display_pipeline_result(saved)
        self.lbl_status.setText("已恢复本集上次精修结果。")

    def _on_audio_track_changed(self, task_id: str, audio_idx: int) -> None:
        task = next((t for t in self.tasks if t.task_id == task_id), None)
        if task and task.selected_audio_index != audio_idx:
            task.selected_audio_index = audio_idx
            if task.media_info:
                task.media_info.selected_audio_index = audio_idx
            self._refresh_bindings({task_id}, "音轨已切换，待处理")

    def _on_srt_bound(self, task_id: str, srt_path: str) -> None:
        task = next((t for t in self.tasks if t.task_id == task_id), None)
        if task:
            conflict = episode_conflict(task.video_path, srt_path)
            if conflict:
                answer = QMessageBox.question(
                    self, "字幕集号不一致",
                    f"{Path(task.video_path).name} 与 {Path(srt_path).name} 集号不同。确认使用这份字幕吗？",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No,
                )
                if answer != QMessageBox.StandardButton.Yes:
                    return
            task.srt_path = srt_path
            task.confirmed_srt_path = srt_path if conflict else ""
            self._refresh_bindings({task_id}, "字幕已绑定，待处理")
            self.anomaly_log_panel.append_log(f"已手动绑定 SRT：{Path(srt_path).name} -> {task.episode_label}（保留已有文稿）")

    def _on_script_bound(self, task_id: str, script_path: str) -> None:
        task = next((t for t in self.tasks if t.task_id == task_id), None)
        if not task:
            return
        p = Path(script_path)
        if p.suffix.lower() in {".docx", ".pdf", ".doc", ".fountain"}:
            proj = self.store.get_active_project()
            try:
                saved = self.store.save_project_master_script(proj.project_id, p)
                self._refresh_master_script_badge()
                ep = extract_episode_number(Path(task.video_path).stem)
                if ep is None:
                    QMessageBox.information(self, "提示", "该视频文件名中未包含集数，请使用「全剧拆稿」指定范围提取。")
                    return
                res = extract_script_episodes(saved, language=proj.script_extract_lang or "auto", episodes={ep},
                                              review_dir=self.store.project_scripts_dir(proj.project_id), excluded_voices=proj.excluded_script_voices)
                written = export_extracted_episodes(res, self.store.project_episodes_dir(proj.project_id), for_matching=True)
                if ep in written:
                    task.script_path = str(written[ep])
                    task.confirmed_script_path = ""
                    self._refresh_bindings({task_id}, "文稿已绑定，待处理")
                    self.anomaly_log_panel.append_log(
                        f"已从全剧剧本提取并绑定：{written[ep].name} -> {task.episode_label}"
                    )
                    return
                QMessageBox.information(self, "分集提取", "指定集未提取到所选语言的对白，请打开原文对照。")
                return
            except Exception as exc:
                QMessageBox.warning(self, "剧本读取失败", str(exc))
                return
        conflict = episode_conflict(task.video_path, p)
        if conflict:
            answer = QMessageBox.question(
                self, "文稿集号不一致",
                f"{Path(task.video_path).name} 与 {p.name} 集号不同。确认使用这份文稿吗？",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
        task.script_path = script_path
        task.confirmed_script_path = script_path if conflict else ""
        self._refresh_bindings({task_id}, "文稿已绑定，待处理")
        self.anomaly_log_panel.append_log(f"已手动绑定台词文稿：{p.name} -> {task.episode_label}（保留已有 SRT）")

    def _prepare_script_batch(self) -> None:
        """Explicitly opt into script timing even when edited SRTs are attached."""
        if self._batch is not None or self._master_future is not None:
            self.lbl_status.setText("请等本批处理或文稿提取结束后再切换。")
            return
        if not self.tasks:
            self.lbl_status.setText("请先导入粗剪和分集文稿。")
            return
        project = self._session_project
        try:
            folder = self.store.project_episodes_dir(project)
            paths, missing = plan_script_batch(self.tasks, folder)
        except OSError as exc:
            self._storage_error(f"项目分集目录暂不可用 · {exc}")
            return
        if missing:
            names = "、".join(missing)
            self.anomaly_log_panel.append_log(f"尚未找到唯一的同集文稿：{names}。已保留本批原有模式。")
            QMessageBox.information(
                self, "请先核对分集文稿",
                f"{'、'.join(missing[:8])}{' 等' if len(missing) > 8 else ''} 缺少可确认的同集文稿。\n"
                "请在素材区绑定文稿，或使用「全剧拆稿」后再切换。本批尚未更改。",
            )
            return
        snapshot = [(t.task_id, source_stamp(t)) for t in self.tasks]
        recovered = [t.episode_label for t in self.tasks if not t.script_path]
        note = f"\n将从当前项目补绑文稿：{'、'.join(recovered[:8])}。" if recovered else ""
        answer = QMessageBox.question(
            self, "整批切换到文稿匹配",
            f"对全部 {len(self.tasks)} 集严格按分集文稿出字，用原声定时间。"
            f"有声弹幕按原声匹配，其他多说可试听补入。缺音或调序等你确认。{note}\n\n"
            "保留已绑定的 SRT 和原有精修记录。切换后点击「开始处理」运行整批。",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        if (self._batch is not None or project != self._session_project
                or snapshot != [(t.task_id, source_stamp(t)) for t in self.tasks]):
            self.lbl_status.setText("项目或素材已变更，请重新核对本批。")
            return
        wording = self._engine_settings_dlg.combo_wording
        changed = set()
        for task in self.tasks:
            if (task.resolve_effective_mode().value != "script_match" or not task.script_path
                    or wording.currentData() != "strict"):
                changed.add(task.task_id)
            if not task.script_path:
                task.script_path = paths[task.task_id]
                task.confirmed_script_path = ""
            task.task_mode = "script_match"
        wording.setCurrentIndex(wording.findData("strict"))
        self.combo_run_scope.setCurrentIndex(self.combo_run_scope.findData("batch"))
        self._refresh_bindings(changed, "文稿匹配，待处理")
        self._save_project_settings()
        self.lbl_status.setText(f"已准备 {len(self.tasks)} 集文稿。点击「开始处理」按原文出字。")

    def _on_task_mode_changed(self, task_id: str, mode_val: str) -> None:
        task = next((t for t in self.tasks if t.task_id == task_id), None)
        if task and task.task_mode != mode_val:
            task.task_mode = mode_val  # type: ignore[assignment]
            self._refresh_bindings({task_id}, "处理模式已切换，待处理")
            self.anomaly_log_panel.append_log(
                f"已切换 {task.episode_label} 处理模式为：{task.resolve_effective_mode().label_zh}"
            )

    def _clear_episode_view(self, info=None) -> None:
        if not self.current_task_id:
            self.workspace.setCurrentWidget(self.welcome)
            self.inspector.select("review")
            if self._video_preview is not None:
                self._video_preview.close()
        self.import_panel.show_media_info(info)
        self.template_panel.set_video_fps(info.fps if info else 25.0)
        self.monitor.set_cues([])
        if not self.current_task_id:
            self._sync_clip(None)
        self.audio_panel.set_audio_sources("", "", None)
        self.waveform_widget.canvas.set_data(
            duration_ms=info.duration_ms if info else 0, wf_times_ms=[], wf_before=[], wf_after=[], gain_times_ms=[],
            gain_db=[], vad_spans_ms=[], cues=[], anomalies=[], manual_points=[],
        )
        self.waveform_widget.sync_scrollbar()
        self.subtitle_editor.set_data([], self.template_panel.current_template())
        self.center_bottom_tabs.setTabText(0, "字幕  0")
        self.anomaly_log_panel.set_anomalies([], context=self.current_task_id)
        self._show_script_review({})

    def _on_remove_episode(self, task_id: str) -> None:
        if self.current_task_id == task_id:
            self.audio_panel.release_sources()
        self.tasks = [t for t in self.tasks if t.task_id != task_id]
        self.results.pop(task_id, None)
        self._manual_aspect_tasks.discard(task_id)
        if self.current_task_id == task_id:
            self.current_task_id = self.tasks[0].task_id if self.tasks else ""
        self.import_panel.set_tasks(self.tasks, self.current_task_id)
        if self.current_task_id:
            self._on_episode_selected(self.current_task_id)
        else:
            self._clear_episode_view()
            if self._auto_switched_aspect:
                self._auto_switched_aspect = False
                self._suppress_project_template_save = True
                try:
                    self.template_panel.apply_aspect_preset("9:16")
                finally:
                    self._suppress_project_template_save = False
            self._update_stage_strip()

        self._save_queue()

    def _on_template_changed(self, tpl: SubtitleTemplate) -> None:
        self.subtitle_editor.set_template(tpl)
        if not self.template_panel.chk_unified_batch.isChecked() and self.current_task_id:
            task = next((t for t in self.tasks if t.task_id == self.current_task_id), None)
            if task:
                task.template_override = deepcopy(tpl)
        if not self._loading_project_ui:
            self._sync_project_settings_to_memory()
            self._save_prefs_timer.start()

    def _on_batch_mode_changed(self, unified: bool) -> None:
        self._save_project_settings()

    def _on_audio_cfg_changed(self, cfg: AudioLevelingConfig) -> None:
        self._save_project_settings()

    def _start_processing(
        self,
        *,
        batch: bool | None = None,
        stage_action: str = "full",
        force_recompute: bool = False,
        task_ids=None,
        local_ai: bool = False,
    ) -> None:
        if self._master_future is not None and self._master_project == self.store.active_project_id:
            self._after_master = (self.store.active_project_id, batch, stage_action, force_recompute, task_ids)
            self.lbl_status.setText("正在核对项目剧本，配对完成后开始处理。")
            return
        if self._batch is not None or any(w and w.isRunning() for w in (self._proc_worker, self._relayout_worker, self._relevel_worker)):
            QMessageBox.information(self, "处理中", "后台任务正在运行，请等待完成或点击取消。")
            return
        if not self.tasks:
            QMessageBox.information(self, "请先导入文件", "请先拖入或导入粗剪视频（MP4/MOV/MKV 等）、可选文稿或 SRT。")
            return

        # The stage menu and the editor buttons must operate on the same
        # timeline. Loading the pipeline cache here would undo manual changes.
        current = self.results.get(self.current_task_id)
        if (current is not None and not batch and task_ids is None
                and current.delivery_qc.get("status") != "preview"):
            if stage_action == "relayout_only":
                self._relayout_current_subtitles()
                return
            if stage_action == "relevel_only":
                self._relevel_current_audio()
                return

        self._save_project_settings()
        proj = self.store.get_active_project()

        if batch is None:
            use_batch = (self.combo_run_scope.currentData() == "batch") and (stage_action == "full")
        else:
            use_batch = batch

        if task_ids is not None:
            target_tasks = [t for t in self.tasks if t.task_id in task_ids]
            if not target_tasks:
                return
        elif use_batch:
            target_tasks = list(self.tasks)
        else:
            t = next((x for x in self.tasks if x.task_id == self.current_task_id), self.tasks[0])
            target_tasks = [t]

        unified = self.template_panel.chk_unified_batch.isChecked()
        global_tpl = self.template_panel.current_template()
        global_audio = deepcopy(self.store.get_active_project().audio_config)

        jobs: list[tuple[EpisodeTask, SubtitleTemplate, AudioLevelingConfig]] = []
        for t in target_tasks:
            if unified:
                if t.template_override is not None:
                    t = replace(t, template_override=None)
                tpl = global_tpl
            elif t.template_override:
                tpl = t.template_override
            elif global_tpl.is_builtin and t.media_info is not None:
                aspect = "16:9" if t.media_info.orientation == Orientation.LANDSCAPE else "9:16"
                tpl = self.store.for_language(proj, global_tpl.language, aspect)
            else:
                tpl = global_tpl
            acfg = deepcopy(t.audio_config_override or global_audio)
            acfg.gain_ranges = deepcopy(t.gain_ranges)
            if t.local_manual_points is not None:
                acfg.manual_points = deepcopy(t.local_manual_points)
            jobs.append((t, tpl, acfg))

        self.undo_stack.clear()
        self._batch = BatchRun.start(target_tasks)
        self._batch_summary = ""
        self._return_context = object()
        self._save_queue()
        self._run_project_id = proj.project_id
        self._run_resolve_id = proj.resolve_project_id
        self._run_completed_task_ids.clear()
        self._local_ai_batch = local_ai
        self._last_prog_ui_ts = 0.0
        self._last_prog_pct = -1
        self._save_prefs_timer.stop()
        self.audio_panel.release_sources()
        self.import_panel.set_tasks(self.tasks, self.current_task_id)
        self._set_batch_busy(True)
        self.progress_bar.setValue(0)

        cache_dir = Path(self.store.preferences["model_cache_dir"])
        work_root = Path(self.store.preferences.get("work_cache_dir") or default_work_cache_dir(self.store.base_dir))
        cache_max_mb = int(self.store.preferences.get("cache_max_size_mb", 4096))

        export_cfg = deepcopy(proj.export_config)
        if local_ai:
            export_cfg.overwrite_policy = "auto_rename"
        self._proc_worker = ProcessingWorker(
            jobs=jobs,
            alignment_cfg=proj.alignment_config,
            export_cfg=export_cfg,
            resolve_project_id=proj.resolve_project_id,
            cache_dir=cache_dir,
            work_root=work_root,
            stage_action=stage_action,  # type: ignore[arg-type]
            force_recompute=force_recompute or stage_action != "full",
            templates_by_lang={
                **proj.active_templates_by_lang,
                **{t.template_id: t for t in self.store.templates if t.is_builtin},
            },
            cache_max_size_mb=cache_max_mb,
        )
        self._proc_worker.taskProgress.connect(self._on_task_progress)
        self._proc_worker.taskCompleted.connect(self._on_worker_task_completed)
        self._proc_worker.missingModel.connect(self._on_missing_model)
        self._proc_worker.taskFailed.connect(self._on_task_failed)
        self._proc_worker.finished.connect(self._on_worker_finished)
        self._proc_worker.logMessage.connect(self._on_worker_log)
        self._proc_worker.start()

    def _set_batch_busy(self, busy: bool) -> None:
        self.import_panel.set_busy(busy)
        for widget in (
            self.btn_start, self.btn_stage_actions, self.combo_project, self.btn_new_proj,
            self.btn_del_proj, self.combo_run_scope, self.audio_panel.btn_relevel,
            self.btn_engine_settings, self.combo_language, self.combo_asr_model, self.combo_export_scope,
            self.edit_out_dir, self.btn_browse_out, self.btn_models,
            self.subtitle_editor, self.waveform_widget, self.script_review,
            self.anomaly_log_panel.anom_page,
        ):
            widget.setEnabled(not busy)
        self.btn_cancel.setEnabled(busy)
        self.btn_cancel.setVisible(busy)
        self.btn_start.setVisible(not busy and bool(self.tasks))
        self.progress_bar.setVisible(busy)
        self.timeline_area.setCurrentWidget(self.run_progress if busy else self.waveform_widget)
        if busy:
            self.run_progress.refresh(list(self._batch.tasks.values()) if self._batch else [], 0)
        self.audio_panel.setEnabled(not busy)
        self.audio_panel.settings_widget.setEnabled(not busy)
        self.template_panel.setEnabled(not busy)
        self.btn_popout.setEnabled(not busy)
        self.act_batch_script.setEnabled(not busy)
        if busy and self._video_preview:
            self._video_preview.close()
        self.monitor.set_suspended(busy or self._closing)
        self._update_stage_strip()
        self.btn_undo.setEnabled(not busy and self.undo_stack.canUndo())
        self.btn_redo.setEnabled(not busy and self.undo_stack.canRedo())

    def _on_worker_finished(self) -> None:
        worker = self._proc_worker
        if worker is not None:
            self._proc_worker = None
            self._on_all_finished(worker.cancelled)
            worker.deleteLater()

    def _on_worker_log(self, message: str) -> None:
        self.anomaly_log_panel.append_log(message)
        if "Traceback (most recent call last)" in message or message.startswith("=== 开始处理"):
            self.run_log.record(f"[{self._run_project_id}] {message}")

    def _open_run_log(self) -> None:
        self.run_log.record("打开本地诊断目录")
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.run_log.directory)))

    def _retry_failed(self) -> None:
        ids = {t.task_id for t in self.tasks if t.status == "error"}
        if ids and self._batch is None:
            self._start_processing(batch=True, task_ids=ids)

    def _cancel_processing(self) -> None:
        if self._proc_worker and self._proc_worker.isRunning():
            self._proc_worker.request_cancel()
            self.lbl_status.setText("正在取消后台任务...")

    def _on_task_progress(self, task_id: str, progress: float, msg: str) -> None:
        task = next((t for t in self.tasks if t.task_id == task_id), None)
        if task is None:
            return
        if self._batch is not None:
            if task_id not in self._batch.tasks or self._session_project != self._run_project_id:
                return
            pct = self._batch.progress(task_id, progress, msg)
        else:
            task.status = "running"
            task.progress = progress
            task.status_message = msg
            pct = int(progress * 100)
        now = time.monotonic()
        if pct != self._last_prog_pct or (now - self._last_prog_ui_ts) >= 0.08:
            self._last_prog_pct = pct
            self._last_prog_ui_ts = now
            self.lbl_status.setText(f"[{task.episode_label if task else ''}] {msg}")
            self.progress_bar.setValue(pct)
            if self._batch:
                self.run_progress.refresh(list(self._batch.tasks.values()), pct)
            if task_id == self.current_task_id:
                self.lbl_stage3.setText(task_status_label(task))
            if task is not None:
                self.import_panel.update_task_progress(task_id, task)

    def _on_worker_task_completed(self, task_id: str, result: PipelineResult) -> None:
        if self._session_project != self._run_project_id:
            return
        task = next((t for t in self.tasks if t.task_id == task_id), None)
        if task is None:
            return
        if result.input_stamp and result.input_stamp != source_stamp(task):
            self._on_task_failed(task_id, "处理期间源文件已变化，为避免误回传，请重新处理本集。")
            return
        if not result.exported_files and not result.delivery_qc:
            result.delivery_qc = {"status": "preview", "issues": []}
        if result.processed_wav_path and result.delivery_qc.get("status") != "preview":
            task.sentence_mix_pending = False
        self._on_task_completed(task_id, result)
        if result.exported_files and result.delivery_qc.get("status") not in {"blocked", "pending", "awaiting_confirmation"}:
            self._run_completed_task_ids.append(task_id)

    def _on_task_completed(self, task_id: str, result: PipelineResult) -> None:
        task = next((t for t in self.tasks if t.task_id == task_id), None)
        if task:
            apply_result(task, result)
            task.modified_issues.clear()
            task.source_stamp = result.input_stamp or source_stamp(task)
            self.run_log.record(
                f"[{self._session_project}][{task.episode_label}] {result.task_mode_used} "
                f"qc={task.qc_status} cues={len(result.processed_cues)} "
                f"waiting={len(pending_checks(result.script_match_report))} "
                f"extras={result.script_match_report.get('extra_audio_count', 0)} "
                f"cache={','.join(result.cache_hits)} timings_ms={result.stage_timings_ms}"
            )
            if task.status == "error":
                self._report_failure(task)
            self.import_panel.update_task_progress(task_id, task)
        self.results[task_id] = result
        self._save_edit_state(task_id)
        if task_id == self.current_task_id:
            self._display_pipeline_result(result)
        self._update_stage_strip()

        self._save_queue()

    def _on_missing_model(self, task_id: str, model_id: str, err: str) -> None:
        self.anomaly_log_panel.append_log(f"缺少模型 {model_id}，请打开「模型与缓存」安装后重试。")

    def _report_failure(self, task: EpisodeTask) -> None:
        message = f"[{task.episode_label}] {task.status_message} · {task.error_message}"
        self.anomaly_log_panel.append_log(message)
        self.run_log.record(f"[{self._session_project}] {message}")

    def _on_task_failed(self, task_id: str, err: str) -> None:
        task = next((t for t in self.tasks if t.task_id == task_id), None)
        if task is None or (self._batch and self._session_project != self._run_project_id):
            return
        mark_failed(task, err)
        self.results.pop(task_id, None)
        if task_id == self.current_task_id:
            self._clear_episode_view(task.media_info)
        self._report_failure(task)
        self.import_panel.update_task_progress(task_id, task)
        self._update_stage_strip()
        self._save_queue()

    def _on_all_finished(self, cancelled: bool) -> None:
        batch, self._batch = self._batch, None
        self._set_batch_busy(False)
        if batch is not None:
            self._batch_summary = batch.finish(cancelled)
            for t in batch.tasks.values():
                if t.status == "cancelled" or (t.status == "error" and t.qc_status != "blocked"):
                    self.results.pop(t.task_id, None)
                    if self.current_task_id == t.task_id:
                        self._clear_episode_view(t.media_info)
            # Starting a batch releases the current preview on Windows, even if the
            # selected episode is not part of a retry or a subset run.
            current = self.results.get(self.current_task_id)
            if current and not self._closing and self.audio_panel.player.source().isEmpty():
                self.audio_panel.set_audio_sources(
                    current.extracted_wav_path, current.processed_wav_path, current.audio_report
                )
            self.anomaly_log_panel.append_log(self._batch_summary)
            self.run_log.record(f"[{self._run_project_id}] {self._batch_summary}")
            self.import_panel.set_tasks(self.tasks, self.current_task_id)
            self._save_queue()
            self._update_stage_strip()
            self.lbl_status.setText(self._batch_summary)
        if not cancelled:
            self.progress_bar.setValue(100)
            proj = self.store.get_active_project()
            if (not self._closing and not getattr(self, "_local_ai_batch", False) and self._run_completed_task_ids and
                    (proj.project_id, proj.resolve_project_id) == (self._run_project_id, self._run_resolve_id)):
                self._maybe_push_outputs_to_xiaolu(list(self._run_completed_task_ids))
        if not self._closing:
            QTimer.singleShot(0, self._apply_pending_handoffs)

    def _apply_pending_handoffs(self):
        if self._closing or (not self._deferred_handoffs and self._pending_resolve_sync is None):
            return
        if self._proc_worker and self._proc_worker.isRunning():
            QTimer.singleShot(150, self._apply_pending_handoffs)
            return
        if self._pending_resolve_sync is not None:
            proj_name, proj_dir, resolve_id = self._pending_resolve_sync
            self._pending_resolve_sync = None
            self._sync_to_resolve_project(proj_name, proj_dir, resolve_id)
        if self._deferred_handoffs:
            self._on_xiaolu_handoff(self._deferred_handoffs.pop(0))
            if self._deferred_handoffs:
                QTimer.singleShot(500, self._apply_pending_handoffs)

    def _update_stage_strip(self) -> None:
        task = next((t for t in self.tasks if t.task_id == self.current_task_id), None)
        preview = bool(task and task.qc_status == "preview")
        self.act_restore_edit.setVisible(bool(task and (preview or task.task_id not in self.results)))
        self.act_restore_edit.setText("退出预览，恢复上次精修结果" if preview else "恢复本集当前模式的精修结果")
        available = bool(task)
        if self.workspace.currentWidget() is self.welcome and available:
            self.workspace.setCurrentWidget(self.center_split)
            self._fit_viewer()
        elif not available and self.inspector.current != "delivery":
            self.workspace.setCurrentWidget(self.welcome)
        self.combo_run_scope.setVisible(available)
        self.btn_stage_actions.setVisible(available)
        self.btn_start.setVisible(available and not self.btn_cancel.isEnabled())
        self.run_divider.setVisible(available)
        self.status_export.setVisible(available)
        res = self.results.get(task.task_id) if task else None
        report = res.script_match_report if res else {}
        busy = self.btn_cancel.isEnabled()
        self.timeline_area.setVisible(available and (busy or bool(res)))
        if not res or not res.processed_cues:
            self.subtitle_editor.readiness.display(
                task, strict=self._engine_settings_dlg.combo_wording.currentData() == "strict", busy=busy
            )
        waiting = len(pending_checks(report))
        can_export = bool(res and res.processed_wav_path and not preview and not self.btn_cancel.isEnabled())
        self.delivery.export.setEnabled(can_export)
        self.delivery.export.setText("去确认" if waiting else "重新导出")
        self.combo_project.setToolTip(self.combo_project.currentText() or "切换项目")
        self.audio_panel.btn_prev.setEnabled(bool(res and res.processed_cues))
        self.audio_panel.btn_next.setEnabled(bool(res and res.processed_cues))
        self.btn_cc.setEnabled(bool(res and res.processed_cues))
        self.template_panel.btn_relayout.setEnabled(bool(res and res.processed_cues))
        self.audio_panel.btn_relevel.setEnabled(bool(res and res.extracted_wav_path and not preview and not busy))
        self.audio_panel.btn_relevel.setToolTip(
            "用当前参数重新处理本集音频" if res and not preview else "完整处理本集后可以单独重新均衡"
        )
        if not task:
            self.lbl_stage1.setText("原片预览")
            self.lbl_stage2.clear()
            self.lbl_stage3.setText("待导入")
            self.delivery.summary.setText("导入视频后，可按所选范围批量导出。")
            set_role(self.lbl_stage3, "QuietChip")
            return
        mode = task.resolve_effective_mode().label_zh
        title = f"{task.episode_label}  ·  {mode}"
        self.lbl_stage1.setText(title)
        self.lbl_stage1.setToolTip("\n".join(s for s in (task.video_path, task.script_path, task.srt_path) if s))
        status = task_status_label(task)
        info = task.media_info
        metadata = f"{info.width} × {info.height}   {info.fps:g} fps" if info and info.width else ""
        detail = self.combo_asr_model.currentText()
        summary = f"{title}  ·  {status}"
        role = "QuietChip"
        if res:
            detail = (f"{res.asr_model_used or 'SRT'} · {res.aligner_used} · "
                      f"{res.audio_report.before_lufs:.1f} → {res.audio_report.after_lufs:.1f} LUFS"
                      f" · {len(res.anomalies)} 项提示 · 命中 {len(res.cache_hits)} 项缓存")
            if report.get("text_policy") == "strict":
                detail += f"\n严格按分集文稿出字 · 疑似多说 {report.get('extra_audio_count', 0)} 处"
                if report.get("spoken_comments"):
                    detail += f" · 已匹配有声弹幕 {len(report['spoken_comments'])} 条"
            if not metadata:
                metadata = f"{len(res.processed_cues)} 条字幕"
            if task.status == "done":
                role = "SuccessChip"
                sync = "音画同步" if res.sync_verified else f"偏移 {res.sync_diff_ms:+.0f} ms"
                summary += f"\n{len(res.processed_cues)} 条字幕  ·  {sync}  ·  {res.audio_report.after_lufs:.1f} LUFS"
                if task.qc_status in {"review", "pending", "preview"}:
                    role = "WarningChip"
            if waiting:
                role, status = "WarningChip", f"待确认 {waiting}"
                summary = f"{task.episode_label} 暂未导出。请先试听并确认 {waiting} 处文稿差异。"
            if preview:
                summary = f"{task.episode_label} 仅完成识别预览，请先完整处理。"
        if task.status == "error":
            role = "AlertChip"
            summary = f"{task.episode_label}  ·  {task.status_message or status}"
            detail = task.error_message or detail
        self.lbl_stage2.setText(metadata)
        self.lbl_stage2.setToolTip(detail)
        self.lbl_stage3.setText(status)
        self.lbl_stage3.setToolTip(detail)
        set_role(self.lbl_stage3, role)
        self.delivery.summary.setText(summary)
        self.delivery.summary.setToolTip(detail)
        set_role(self.delivery.summary, "WarningBanner" if role in {"WarningChip", "AlertChip"} else "SoftBanner")

    def _save_modified_issues(self, keys: list[str]) -> None:
        task = next((t for t in self.tasks if t.task_id == self.current_task_id), None)
        if task:
            task.modified_issues = keys
            self._save_queue()

    def _display_pipeline_result(self, res: PipelineResult) -> None:
        self.import_panel.show_media_info(res.media_info, res.audio_report.risk_messages)
        current_task = next((t for t in self.tasks if t.task_id == self.current_task_id), None)
        self._sync_clip(current_task)
        self.monitor.set_cues(res.processed_cues)
        self.audio_panel.set_audio_sources(res.extracted_wav_path, res.processed_wav_path, res.audio_report)

        audio_cfg = self.audio_panel.current_config()
        task = next((t for t in self.tasks if t.task_id == self.current_task_id), None)
        points = task.local_manual_points if task and task.local_manual_points is not None else audio_cfg.manual_points
        self.waveform_widget.canvas.set_data(
            duration_ms=res.audio_report.duration_ms,
            wf_times_ms=res.waveform_times_ms,
            wf_before=res.waveform_before_peaks,
            wf_after=res.waveform_after_peaks,
            gain_times_ms=res.gain_curve_times_ms,
            gain_db=res.gain_curve_db,
            vad_spans_ms=res.vad_spans_ms,
            cues=res.processed_cues,
            anomalies=res.anomalies,
            manual_points=points,
        )
        self.waveform_widget.sync_scrollbar()

        # Sync template language to processed result when auto-detected English/Chinese
        cur_tpl = self.template_panel.current_template()
        if res.detected_language != cur_tpl.language:
            proj = self.store.get_active_project()
            target_tpl = self.store.for_language(proj, res.detected_language, cur_tpl.aspect_preset)
            self._suppress_project_template_save = True
            try:
                self.template_panel.set_template(target_tpl, emit_signal=False)
            finally:
                self._suppress_project_template_save = False
            cur_tpl = target_tpl

        self.subtitle_editor.set_data(res.processed_cues, cur_tpl)
        self.center_bottom_tabs.setTabText(0, f"字幕  {len(res.processed_cues)}")
        self.anomaly_log_panel.set_anomalies(
            workbench_issues(res), context=self.current_task_id, modified=task.modified_issues if task else [],
        )
        if res.processed_cues:
            sample = " ".join(c.raw_text for c in res.processed_cues[:3]).strip()
            self.template_panel.set_preview_sample_text(sample)
        self._show_script_review(res.script_match_report)
        self._update_stage_strip()

    def _open_review_marker(self, marker: dict) -> None:
        if self.center_bottom_tabs.indexOf(self.script_review) == -1 or self._batch is not None:
            return
        self._select_workspace("review")
        self.center_bottom_tabs.setCurrentWidget(self.script_review)
        self.script_review.focus_marker(marker)

    def _on_review_tab(self, _index: int) -> None:
        if hasattr(self, "center_bottom_tabs") and self.center_bottom_tabs.currentWidget() is self.script_review:
            self.script_review.locate_current()

    def _show_script_review(self, report: dict, *, activate: bool = True) -> None:
        result = self.results.get(self.current_task_id)
        self.anomaly_log_panel.set_caption_mode(bool(
            result and result.processed_wav_path and report.get("text_policy") == "strict"
            and result.delivery_qc.get("status") != "preview"
        ))
        self.waveform_widget.canvas.set_review(report)
        tabs = self.center_bottom_tabs
        index = tabs.indexOf(self.script_review)
        if not report.get("differences"):
            if index >= 0:
                tabs.removeTab(index)
            self.script_review.set_report({})
            return
        if index < 0:
            index = tabs.addTab(self.script_review, "")
        waiting = len(pending_checks(report))
        can_export = bool(result and result.processed_wav_path and result.delivery_qc.get("status") == "pending")
        title = f"文稿对照 · 待确认 {waiting}" if waiting else f"文稿对照 ({len(report['differences'])})"
        if not waiting and report.get("text_policy") == "strict" and report.get("extra_audio_count"):
            title = f"文稿对照 · 多说 {report['extra_audio_count']}"
        tabs.setTabText(index, title)
        tabs.setTabToolTip(index, "单击定位，双击试听。多说可以补成字幕，缺音或调序请逐句确认。")
        preview = bool(result and not result.processed_wav_path)
        focus = activate and bool(waiting or tabs.currentWidget() is self.script_review)
        self.script_review.set_report(report, can_export=can_export, preview=preview, locate=focus)
        if activate and waiting and result and not preview:
            self._select_workspace("review")
            tabs.setCurrentWidget(self.script_review)

    def _confirm_script_line(self, row: dict) -> None:
        result = self.results.get(self.current_task_id)
        if not result or self._batch is not None or not row.get("needs_confirmation"):
            return
        report = result.script_match_report
        if not any(r is row for r in report.get("differences", [])):
            return
        if not result.processed_wav_path:
            self.lbl_status.setText("当前只是识别预览，请先运行完整处理，再确认精修后的时间。")
            return
        row["confirmed"] = not row.get("confirmed", False)
        waiting = len(pending_checks(report))
        sync_review_issues(report, result.anomalies)
        result.delivery_qc = confirmation_status(report)
        self.anomaly_log_panel.set_anomalies(workbench_issues(result), context=self.current_task_id)
        self._sync_edited_result(self.current_task_id)
        self._show_script_review(report)
        self.lbl_status.setText(f"还有 {waiting} 处待确认。" if waiting else "已核对全部待确认片段，可点「导出本集」。")

    def _edit_review_cue(self, start_ms: int, cue_index: object) -> None:
        self.subtitle_editor.search.clear()
        self.subtitle_editor.chk_only_anomaly.setChecked(False)
        self._select_workspace("review")
        self.center_bottom_tabs.setCurrentWidget(self.subtitle_editor)
        self._on_anomaly_clicked(start_ms, cue_index)

    def _caption_issue(self, issue) -> None:
        result = self.results.get(self.current_task_id)
        if result and any(a is issue for a in result.anomalies):
            self._caption_extra(row_for_gap(result, issue))

    def _comment_draft(self, result, row) -> list[dict]:
        """Use the local master copy for pre-1.2.7 dialogue-only projects."""
        project = self.store.get_active_project()
        if (not row.get("observed_offsets") or not project.master_script_saved_path
                or project.master_script_library or "danmu" in project.excluded_script_voices
                or result.script_match_report.get("spoken_comments")):
            return []
        number = extract_episode_number(Path(result.media_info.path).stem)
        if number is None:
            return []
        try:
            script = extract_script_episodes(
                project.master_script_saved_path, episodes={number}, language=project.script_extract_lang,
                review_dir=self.store.project_scripts_dir(project.project_id),
                excluded_voices=project.excluded_script_voices,
            )
            if number in script.episodes and number not in script.ambiguous_episodes:
                return legacy_comment_draft(result, row, script.episodes[number])
        except Exception as exc:
            self.anomaly_log_panel.append_log(f"弹幕文稿对照不可用，保留识别原文 · {exc}")
        return []

    def _caption_extra(self, row) -> None:
        tid = self.current_task_id
        result = self.results.get(tid)
        if not row or not result or self._batch is not None or not result.processed_wav_path:
            return
        if self._relayout_source or self._relevel_source or not self._edit_source_matches(tid):
            self.lbl_status.setText("请等当前处理完成，并确认素材没有变化后再补字幕。")
            return
        before = deepcopy(result.processed_cues)
        template = self.template_panel.current_template()
        try:
            dialog = ExtraCaptionDialog(result, row, template, self, draft=self._comment_draft(result, row))
        except ValueError as exc:
            QMessageBox.information(self, "补成字幕", str(exc))
            return
        dialog.previewRequested.connect(self.audio_panel.play_interval)
        try:
            if dialog.exec() != QDialog.DialogCode.Accepted or not dialog.addition:
                return
            if (self.current_task_id != tid or self.results.get(tid) is not result
                    or before != result.processed_cues or self._batch is not None
                    or not self._edit_source_matches(tid) or template != self.template_panel.current_template()):
                self.lbl_status.setText("核对期间字幕、模板或素材已更新，请重新选择。")
                return
            i = dialog.gap.index
            after = before[:i] + dialog.captions + before[i:]
            self._on_cues_edited("补成字幕", before, after, caption=(row, dialog.addition))
            if row.get("action") == "captioned":
                self._edit_review_cue(dialog.captions[0].start_ms, i + 1)
                self.lbl_status.setText(f"已补入 {len(dialog.captions)} 条字幕，可撤销。请重新导出本集。")
        finally:
            self.audio_panel.pause_preview()
            dialog.deleteLater()

    def _apply_review_word(self, row: dict, use_script: bool) -> None:
        result = self.results.get(self.current_task_id)
        if not result or self._batch is not None or result.script_match_report.get("text_policy") == "strict":
            return
        try:
            after = replace_review_word(result.processed_cues, row, use_script=use_script)
        except ValueError as exc:
            self.lbl_status.setText(str(exc))
            return
        word = row["script_text"] if use_script else row["asr_text"]
        self._on_cues_edited(f"文稿对照 · 采用「{word}」", result.processed_cues, after)
        self.lbl_status.setText(f"已采用「{word}」，可撤销。请到「导出」中重新导出当前集。")

    @staticmethod
    def _preserve_pipeline_issues(items):
        return [a for a in items if (a.cue_index is None and a.anomaly_type.value != "uncovered_speech")
                or a.anomaly_type.value.startswith("script_")
                or a.anomaly_type in {AnomalyType.TEXT_MISMATCH, AnomalyType.APPROVED_SPELLING}]

    def _sync_edited_result(self, tid: str) -> None:
        task = next((t for t in self.tasks if t.task_id == tid), None)
        if task and tid in self.results:
            apply_result(task, self.results[tid])
            self.import_panel.update_task_progress(tid, task)
            self._save_edit_state(tid)
            self._save_queue()
            self._update_stage_strip()

    def _recheck_current(self):
        res = self.results.get(self.current_task_id)
        if not res:
            return
        fresh = run_quality_checks(res.processed_cues, self.template_panel.current_template(), res.vad_spans_ms,
                                   self._get_cached_16k(res.extracted_wav_path), res.media_info.duration_ms)
        res.anomalies = self._preserve_pipeline_issues(res.anomalies) + fresh
        sync_review_issues(res.script_match_report, res.anomalies)
        if res.exported_files and res.delivery_qc.get("status") not in {"pending", "preview", "awaiting_confirmation"}:
            res.delivery_qc = verify_delivery(res, res.exported_files, self.store.get_active_project().export_config)
        self._sync_edited_result(self.current_task_id)
        self.waveform_widget.canvas.anomalies = res.anomalies
        self.waveform_widget.canvas.update()
        self.anomaly_log_panel.set_anomalies(workbench_issues(res), context=self.current_task_id)
        self.lbl_status.setText(f"已按当前字幕和音轨重新检查，共 {len(res.anomalies)} 项提示。")

    def _on_cues_edited(
        self, description: str, before: list[SubtitleCue], after: list[SubtitleCue], *, caption=None
    ) -> None:
        if self.current_task_id not in self.results:
            return
        tid = self.current_task_id
        previous = self.results[tid]
        report = getattr(previous, "script_match_report", {})
        strict = report.get("text_policy") == "strict"
        authorized = list(report.get("caption_additions", ()))
        if caption:
            authorized.append(caption[1])
        if strict and previous.text_integrity_ok and not verify_text_integrity(
            previous.raw_cues, after, additions=authorized
        )[0]:
            self.subtitle_editor.set_data(previous.processed_cues, self.template_panel.current_template())
            self.lbl_status.setText("严格模式保留文稿原字和顺序。要修改台词，请修订分集文稿后重新处理。")
            return
        check_source_order = not previous.text_integrity_ok or strict
        order_issues = [a for a in previous.anomalies if a.anomaly_type == AnomalyType.TEXT_MISMATCH]

        def _apply(cues_snapshot: list[SubtitleCue], *, undo=False) -> None:

            res = self.results.get(tid)
            if res is None:
                return
            tpl = self.template_panel.current_template()
            if res is not previous:
                return
            if caption:
                apply_caption_decision(report, *caption, undo=undo)
            cleaned = normalize_cues_for_resolve(deepcopy(cues_snapshot), min_gap_ms=1, preserve_order=strict)
            res.processed_cues = cleaned
            audio_16k = self._get_cached_16k(res.extracted_wav_path)
            sub_anom = run_quality_checks(
                cleaned,
                tpl,
                res.vad_spans_ms,
                audio_16k,
                res.audio_report.duration_ms,
            )
            audio_anom = self._preserve_pipeline_issues(res.anomalies)
            if check_source_order:
                res.text_integrity_ok, _ = verify_text_integrity(
                    res.raw_cues, cleaned, additions=report.get("caption_additions", ())
                )
                audio_anom = [a for a in audio_anom if a.anomaly_type != AnomalyType.TEXT_MISMATCH]
                if not res.text_integrity_ok:
                    audio_anom.extend(order_issues)
            res.anomalies = audio_anom + sub_anom
            if strict:
                bind_review_timeline(report, cleaned, res.anomalies)
            if res.delivery_qc.get("status") != "preview":
                res.delivery_qc = confirmation_status(report)
            self._sync_edited_result(tid)
            if tid == self.current_task_id:
                if report or caption:
                    self._show_script_review(report, activate=False)
                self.subtitle_editor.set_data(cleaned, tpl)
                self.center_bottom_tabs.setTabText(0, f"字幕  {len(cleaned)}")
                canvas = self.waveform_widget.canvas
                canvas.set_cues(cleaned)
                self._last_scrub_cue_idx = canvas.restore_selection()
                self.subtitle_editor.select_cue_index(canvas.selected_cue_idx, follow=True)
                self.waveform_widget.sync_scrollbar()
                self.monitor.set_cues(cleaned)
                self.waveform_widget.canvas.anomalies = res.anomalies
                self.waveform_widget.canvas.update()
                self.anomaly_log_panel.set_anomalies(workbench_issues(res), context=self.current_task_id)

        cmd = ReplaceCuesCommand(description, before, after, _apply, undo_fn=lambda cues: _apply(cues, undo=True))
        cmd.task_id = tid
        self.undo_stack.push(cmd)

    def _on_manual_points_edited(
        self,
        description: str,
        before: list[ManualGainPoint],
        after: list[ManualGainPoint],
    ) -> None:
        task = next((t for t in self.tasks if t.task_id == self.current_task_id), None)
        if not task:
            return
        def _apply(pts: list[ManualGainPoint]) -> None:
            task.local_manual_points = deepcopy(pts)
            self._save_queue()
            if task.task_id == self.current_task_id:
                cfg = self.audio_panel.current_config()
                cfg.manual_points = deepcopy(pts)
                self.audio_panel.set_config(cfg, emit_signal=False)
                self.waveform_widget.canvas.set_manual_points(pts)

        cmd = ReplaceManualGainCommand(description, before, after, _apply)
        self.undo_stack.push(cmd)

    def _get_cached_16k(self, wav_path: str):
        import numpy as np
        import soundfile as sf

        if wav_path in self._audio_16k_cache:
            return self._audio_16k_cache[wav_path]
        if not wav_path or not Path(wav_path).is_file():
            return np.zeros(0, dtype=np.float32)
        sig, sr = sf.read(wav_path, dtype="float32")
        a16 = to_16k_mono(sig, sr)
        if len(self._audio_16k_cache) >= 3:
            self._audio_16k_cache.pop(next(iter(self._audio_16k_cache)))
        self._audio_16k_cache[wav_path] = a16
        return a16

    def _edit_source_matches(self, task_id: str) -> bool:
        task = next((t for t in self.tasks if t.task_id == task_id), None)
        return bool(task and (not task.source_stamp or task.source_stamp == source_stamp(task)))

    def _on_edit_worker_failed(self, task_id: str, error: str) -> None:
        if self.sender() is self._relevel_worker:
            self._relevel_source = None
            self._sentence_preview = None
            action = "音量重算"
        else:
            self._relayout_source = None
            action = "字幕重排"
        self.run_log.record(f"[{task_id}] {action}失败 · {error}")
        if not self._closing:
            self.lbl_status.setText(f"{action}失败，已保留原有结果。")
            QMessageBox.warning(self, f"{action}失败", error)

    def _relayout_current_subtitles(self) -> None:
        if self._batch is not None or self._relayout_source is not None:
            return
        res = self.results.get(self.current_task_id)
        if res is None or not res.processed_cues:
            return
        if self._relayout_worker is not None and self._relayout_worker.isRunning():
            return
        if not self._edit_source_matches(self.current_task_id):
            self.lbl_status.setText("源文件已变化，请先重新处理本集。")
            return
        self._relayout_source = res
        tpl = self.template_panel.current_template()
        self.lbl_status.setText("正在按当前模板后台重新语义断句...")
        cached_16k = self._audio_16k_cache.get(res.extracted_wav_path)
        self._relayout_worker = RelayoutWorker(
            task_id=self.current_task_id,
            raw_cues=res.processed_cues,
            template=tpl,
            duration_ms=res.audio_report.duration_ms,
            vad_spans_ms=res.vad_spans_ms,
            wav_path=res.extracted_wav_path,
            cached_16k=cached_16k,
            extra_phrases=self.store.get_active_project().alignment_config.protected_terms,
            video_fps=res.media_info.fps if res.media_info else 25.0,
        )
        self._relayout_worker.finishedOk.connect(self._on_relayout_done)
        self._relayout_worker.failed.connect(self._on_edit_worker_failed)
        self._relayout_worker.start()

    def _on_relayout_done(self, task_id: str, before_cues: object, new_cues: object, a16: object) -> None:
        res = self.results.get(task_id)
        source, self._relayout_source = self._relayout_source, None
        if (res is None or res is not source or res.processed_cues != before_cues
                or not self._edit_source_matches(task_id) or self._closing):
            self.lbl_status.setText("重排期间字幕或素材已更改，已保留当前编辑。")
            return
        if res.extracted_wav_path and a16 is not None:
            self._audio_16k_cache[res.extracted_wav_path] = a16
        if task_id != self.current_task_id:
            return
        tpl = self.template_panel.current_template()
        if tpl != self._relayout_worker.template:
            self.lbl_status.setText("重排期间模板已更改，请按新模板重新排版。")
            return
        self._on_cues_edited("按当前模板重新语义断句", before_cues, new_cues)
        self.lbl_status.setText(
            f"已按当前模板 ({tpl.max_chars_per_line}字/{tpl.max_lines}行) 重新断句，共 {len(new_cues)} 条。"
        )

    def _current_mix_config(self) -> AudioLevelingConfig:
        cfg = self.audio_panel.current_config()
        task = next((t for t in self.tasks if t.task_id == self.current_task_id), None)
        if task:
            cfg.gain_ranges = deepcopy(task.gain_ranges)
            if task.local_manual_points is not None:
                cfg.manual_points = deepcopy(task.local_manual_points)
        return cfg

    def _relevel_current_audio(self) -> None:
        res = self.results.get(self.current_task_id)
        if res is None or not res.extracted_wav_path:
            QMessageBox.information(self, "提示", "请先点击「开始处理」提取音轨后再重新应用音量均衡。")
            return
        if self._relevel_source is not None or (self._relevel_worker and self._relevel_worker.isRunning()):
            return
        if self._batch is not None or res.delivery_qc.get("status") == "preview":
            self.lbl_status.setText("请先完成本集精修，再单独调整音量。")
            return
        if not self._edit_source_matches(self.current_task_id):
            self.lbl_status.setText("源文件已变化，请先重新处理本集。")
            return
        self.lbl_status.setText("正在按新参数与人工增益节点重新计算 48kHz 音频...")
        bit_depth = self.combo_bit_depth.currentData() or 24
        cfg = self._current_mix_config()
        from drama_studio.queue_session import result_directory
        from drama_studio.cache import compute_media_fingerprint
        folder = result_directory(self.store.base_dir, self._session_project, self.current_task_id)
        mode = next(t.resolve_effective_mode().value for t in self.tasks if t.task_id == self.current_task_id)
        edited_wav = folder / f"{compute_media_fingerprint(res.media_info.path)}_{mode}_人工混音.wav"
        self._relevel_worker = AudioRelevelWorker(
            task_id=self.current_task_id,
            extracted_wav_path=res.extracted_wav_path,
            output_wav_path=str(edited_wav),
            audio_cfg=cfg,
            cues=res.processed_cues,
            vad_spans_ms=res.vad_spans_ms,
            bit_depth=bit_depth,
        )
        self._relevel_source = res
        self._relevel_worker.finishedOk.connect(self._on_relevel_done)
        self._relevel_worker.failed.connect(self._on_edit_worker_failed)
        self._relevel_worker.start()

    def _on_relevel_done(self, task_id: str, out) -> None:
        res = self.results.get(task_id)
        worker = self._relevel_worker
        source, self._relevel_source = self._relevel_source, None
        if (self._closing or res is None or res is not source or task_id != self.current_task_id
                or worker.cues != res.processed_cues or not self._edit_source_matches(task_id)
                or worker.audio_cfg != self._current_mix_config()
                or worker.bit_depth != (self.combo_bit_depth.currentData() or 24)):
            try:
                worker.discard_mix()
            except OSError as exc:
                self.run_log.record(f"[{task_id}] 临时混音清理失败 · {exc}")
            if (not self._closing and res is source and task_id == self.current_task_id
                    and any(t.task_id == task_id and t.sentence_mix_pending for t in self.tasks)
                    and self._edit_source_matches(task_id)):
                self._mix_timer.start()
            self.lbl_status.setText("已切集或修改了字幕、音源或设置，保留原有混音。")
            return
        position = self.waveform_widget.canvas.playhead_ms
        preview, self._sentence_preview = self._sentence_preview, None
        self.audio_panel.release_sources()
        try:
            worker.commit_mix()
        except OSError as exc:
            self.audio_panel.set_audio_sources(res.extracted_wav_path, res.processed_wav_path, res.audio_report)
            self._storage_error(f"混音保存失败，已保留原有音频 · {exc}")
            return
        for task in self.tasks:
            if task.task_id == task_id:
                task.sentence_mix_pending = False
        res.processed_wav_path = worker.output_wav_path
        res.delivery_qc = confirmation_status(res.script_match_report)
        res.audio_report = out.report
        res.waveform_before_peaks = out.waveform_before_peaks
        res.waveform_after_peaks = out.waveform_after_peaks
        res.gain_curve_times_ms = out.gain_curve_times_ms
        res.gain_curve_db = out.gain_curve_db
        self._sync_edited_result(task_id)
        if task_id == self.current_task_id:
            self._display_pipeline_result(res)
            if preview:
                self.audio_panel.play_interval(*preview, processed=True)
            else:
                self.audio_panel.seek_to_ms(position)
        self.lbl_status.setText(f"音频均衡已更新：{out.report.before_lufs:.1f} → {out.report.after_lufs:.1f} LUFS")

    def _split_at_playhead(self):
        self.audio_panel.pause_preview()
        canvas = self.waveform_widget.canvas
        idx = canvas.cue_at(canvas.playhead_ms)
        if idx < 0:
            self.lbl_status.setText("请在时间轴上点击要切的位置，让红线落在字幕内。")
            return
        self.subtitle_editor.split_at(idx, canvas.playhead_ms)

    def _merge_neighbor(self, direction: int):
        canvas = self.waveform_widget.canvas
        idx = canvas.selected_cue_idx
        other = idx + direction
        if 0 <= idx < len(canvas.cues) and 0 <= other < len(canvas.cues):
            self.audio_panel.pause_preview()
            self.subtitle_editor.merge_range(min(idx, other), max(idx, other))

    def _on_canvas_cue_selected(self, idx: int) -> None:
        self.audio_panel.pause_preview()
        self._last_scrub_cue_idx = idx
        self.subtitle_editor.select_cue_index(idx)
        res = self.results.get(self.current_task_id)
        if res and 0 <= idx < len(res.processed_cues):
            self.template_panel.set_preview_sample_text(res.processed_cues[idx].raw_text)

    def _on_table_cue_selected(self, idx: int) -> None:
        self.waveform_widget.canvas.set_selected_cue(idx)
        res = self.results.get(self.current_task_id)
        if res and 0 <= idx < len(res.processed_cues):
            cue = res.processed_cues[idx]
            canvas = self.waveform_widget.canvas
            if canvas.cue_at(canvas.playhead_ms) != idx:
                canvas.focus_time_ms(cue.start_ms)
                self.audio_panel.seek_to_ms(cue.start_ms)
            self.template_panel.set_preview_sample_text(cue.raw_text)

    def _on_anomaly_clicked(self, start_ms: int, cue_index: object) -> None:
        if isinstance(cue_index, int) and cue_index >= 1:
            self.subtitle_editor.select_cue_index(cue_index - 1)
            self.waveform_widget.canvas.set_selected_cue(cue_index - 1)
        # Selecting the nearest subtitle may itself seek to its start. The
        # requested speech can be between two cues, especially for ad-libs.
        self.waveform_widget.canvas.focus_time_ms(start_ms)
        self.audio_panel.seek_to_ms(start_ms)

    def _reexport_current(self) -> None:
        if any(t.task_id == self.current_task_id and t.sentence_mix_pending for t in self.tasks):
            if self._relevel_source is None:
                self._mix_timer.start()
            self.lbl_status.setText("正在应用本句音量，完成后请重新导出。")
            return
        if self._mix_timer.isActive() or self._relevel_source is not None:
            self.lbl_status.setText("音量调整正在应用，请稍后再导出。")
            return
        res = self.results.get(self.current_task_id)
        if res is None:
            QMessageBox.information(self, "提示", "当前集尚未处理完成。")
            return
        if not res.processed_wav_path or res.delivery_qc.get("status") == "preview":
            self.lbl_status.setText("当前仅为识别预览，请先完整处理，再导出本集。")
            return
        if pending_checks(res.script_match_report):
            self._show_script_review(res.script_match_report)
            self.lbl_status.setText("请先试听并确认文稿中缺音或调序的句子。")
            return
        task = next((t for t in self.tasks if t.task_id == self.current_task_id), None)
        if task and task.source_stamp and task.source_stamp != source_stamp(task):
            self._refresh_bindings({task.task_id}, "源文件已更新，请重新处理")
            self.lbl_status.setText("源文件已经变化，请重新处理后再导出。")
            return
        self._save_project_settings()
        proj = self.store.get_active_project()
        cfg = deepcopy(proj.export_config)
        base = Path(cfg.output_dir) if cfg.output_dir else Path(res.media_info.path).parent / "智能修正输出"
        cfg.output_dir = str(resolve_output_directory(base, proj.resolve_project_id))
        try:
            exported = export_episode_outputs(
                res,
                cfg,
                progress_cb=lambda m: self.anomaly_log_panel.append_log(m),
            )
            res.exported_files = exported
            self._on_task_completed(self.current_task_id, res)
            if res.delivery_qc.get("status") == "blocked":
                QMessageBox.warning(self, "交付检查未通过", "请在异常列表中查看具体位置，修复后重新导出。")
                return
            # An earlier batch may still say this episode was waiting for review.
            self._batch_summary = ""
            self.lbl_status.setText(f"{res.episode_label} 已重新导出，共 {len(res.processed_cues)} 条字幕。")
            self._maybe_push_outputs_to_xiaolu([self.current_task_id], direct_exported=exported)
            files_list = "\n".join(f"• {k.upper()}: {v}" for k, v in exported.items())
            QMessageBox.information(self, "导出成功", f"已导出达芬奇可用文件：\n\n{files_list}")
        except Exception as exc:
            QMessageBox.warning(self, "导出失败", str(exc))

    def _browse_output_dir(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "选择导出输出文件夹", self.edit_out_dir.text())
        if folder:
            self.edit_out_dir.setText(folder)

    def _open_output_folder(self) -> None:
        res = self.results.get(self.current_task_id)
        target = self.edit_out_dir.text().strip()
        if res and res.exported_files:
            any_file = next(iter(res.exported_files.values()))
            target = str(Path(any_file).parent)
        elif not target and self.tasks:
            target = str(Path(self.tasks[0].video_path).parent / "智能修正输出")
        if target and not (res and res.exported_files):
            target = str(resolve_output_directory(Path(target), self.store.get_active_project().resolve_project_id))
        if target and Path(target).exists():
            QDesktopServices.openUrl(QUrl.fromLocalFile(target))
        else:
            QMessageBox.information(self, "提示", "输出目录尚未生成，请先执行一次处理导出。")

    def _on_canvas_playhead_scrubbed(self, ms: int) -> None:
        self.audio_panel.scrub_to_ms(ms)
        self._sync_live_preview_at_ms(ms)

    def _on_canvas_playhead_scrub_ended(self) -> None:
        self.audio_panel._scrubber.stop()
        self._preview_sync_timer.stop()
        self._flush_preview_sample_text()

    def _on_canvas_playhead_seeked(self, ms: int) -> None:
        self.audio_panel.seek_to_ms(ms)
        self._sync_live_preview_at_ms(ms, immediate=True)

    def _on_playhead_moved(self, ms: int) -> None:
        self.waveform_widget.canvas.set_playhead(ms)
        self._sync_live_preview_at_ms(ms)

    def _sync_live_preview_at_ms(self, ms: int, *, immediate: bool = False) -> None:
        cues = self.waveform_widget.canvas.cues
        if not cues:
            return
        hit_idx = self.waveform_widget.canvas.cue_at(ms)
        if hit_idx >= 0 and hit_idx != self._last_scrub_cue_idx:
            self._last_scrub_cue_idx = hit_idx
            self.waveform_widget.canvas.set_selected_cue(hit_idx)
            self.subtitle_editor.select_cue_index(hit_idx, follow=True)
            self._pending_preview_text = cues[hit_idx].raw_text
            if immediate:
                self._preview_sync_timer.stop()
                self._flush_preview_sample_text()
            else:
                self._preview_sync_timer.start()

    def _flush_preview_sample_text(self) -> None:
        if self._pending_preview_text:
            self.template_panel.set_preview_sample_text(self._pending_preview_text)

    def _step_video(self, direction: int, coarse: bool) -> None:
        canvas = self.waveform_widget.canvas
        duration = canvas.duration_ms or self.audio_panel.seek_slider.maximum()
        if not duration:
            return
        self.audio_panel.pause_preview()
        now = self.monitor.position_ms
        if coarse:
            target = max(0, min(duration, now + direction * 2000))
        else:
            fps = self.subtitle_editor.frame_rate
            # Compute absolute frame timestamps to avoid accumulating rounded
            # milliseconds at 24, 24000/1001 and 30000/1001 fps.
            count = max(1, round(duration * fps / 1000))
            current = ((2 * now + 1) * fps) // 2000
            frame = max(0, min(count - 1, current + direction))
            target = round(frame * 1000 / fps)
        self._on_canvas_playhead_seeked(target)
        canvas.set_playhead(target)

    def eventFilter(self, obj, event) -> bool:
        etype = event.type()
        if etype == QEvent.Type.Resize and obj is self.viewer:
            self._fit_viewer()
        if etype in (QEvent.Type.KeyPress, QEvent.Type.KeyRelease) and isinstance(event, QKeyEvent):
            key = event.key()
            if key in (Qt.Key.Key_Space, Qt.Key.Key_Left, Qt.Key.Key_Right):
                if self._closing or self._batch is not None or not self.audio_panel.isEnabled():
                    return False
                if isinstance(obj, QWidget) and obj.window() not in (self, self._video_preview):
                    return False
                if event.modifiers() & ~Qt.KeyboardModifier.ShiftModifier:
                    return False
                fw = QApplication.focusWidget()
                if fw is not None and fw.window() not in (self, self._video_preview):
                    return False
                if isinstance(fw, (QLineEdit, QPlainTextEdit, QTextEdit, QAbstractSpinBox, QComboBox)):
                    return False
                if isinstance(fw, QAbstractSlider) and fw is not self.audio_panel.seek_slider:
                    return False
                if self.subtitle_editor.table.state() == QAbstractItemView.State.EditingState:
                    return False

                if key == Qt.Key.Key_Space:
                    if etype == QEvent.Type.KeyPress and not event.isAutoRepeat():
                        self.audio_panel.toggle_play()
                    return True

                if key in (Qt.Key.Key_Left, Qt.Key.Key_Right):
                    if etype == QEvent.Type.KeyPress:
                        self._step_video(-1 if key == Qt.Key.Key_Left else 1,
                                         bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier))
                    return True
        return super().eventFilter(obj, event)

    def _on_theme_combo_changed(self, _idx: int) -> None:
        mode = self.combo_theme.currentData()
        if isinstance(mode, str):
            self.apply_theme(mode, save=True)

    def toggle_theme(self) -> None:
        cur = normalize_theme_mode(self.store.preferences.get("theme_mode", "light"))
        nxt = THEME_ORDER[(THEME_ORDER.index(cur) + 1) % len(THEME_ORDER)]
        self.apply_theme(nxt, save=True)

    def apply_theme(self, mode: str, *, save: bool = True) -> None:
        normalized = normalize_theme_mode(mode)
        pal = get_palette(normalized)
        app = QApplication.instance()
        if app is not None:
            app.setProperty("theme_mode", normalized)
            app.setStyleSheet(build_studio_qss(normalized))
        apply_win11_dwm_chrome(
            self,
            border_hex=pal.line,
            is_dark=pal.is_dark,
            round_corners=False,
            caption_hex=pal.header_bg,
            text_hex=pal.text,
        )
        refresh_icons(self)
        for key, item in self._theme_actions.items():
            item.setChecked(key == normalized)
        if hasattr(self, "central_canvas"):
            self.central_canvas.set_theme(normalized)
        if hasattr(self, "import_panel"):
            self.import_panel.set_theme(normalized)
        if hasattr(self, "template_panel"):
            self.template_panel.set_theme(normalized)
        if hasattr(self, "waveform_widget"):
            self.waveform_widget.canvas.set_theme(normalized)
        if hasattr(self, "subtitle_editor"):
            self.subtitle_editor.set_theme(normalized)
        if hasattr(self, "anomaly_log_panel"):
            self.anomaly_log_panel.set_theme(normalized)
        if hasattr(self, "combo_theme"):
            idx = self.combo_theme.findData(normalized)
            if idx >= 0 and self.combo_theme.currentIndex() != idx:
                self.combo_theme.blockSignals(True)
                self.combo_theme.setCurrentIndex(idx)
                self.combo_theme.blockSignals(False)
        if save:
            self.store.preferences["theme_mode"] = normalized
            self.store.save_prefs()

    def _open_model_manager(self, *, highlight_model_id: str = "") -> None:
        # A transfer may still be using the chosen directory after the dialog is hidden.
        # Keep a single owner so reopening does not launch a competing download.
        if self._model_manager is None:
            self._model_manager = ModelManagerDialog(self.store, self, highlight_model_id=highlight_model_id)
            self._model_manager.transferResult.connect(self.lbl_status.setText)
            self._model_manager.transferResult.connect(self.anomaly_log_panel.append_log)
        else:
            self._model_manager.prepare(highlight_model_id)
        self._model_manager.exec()
        if self._model_manager.active_download is not None:
            self.lbl_status.setText("模型正在后台下载，可在「模型与缓存」查看进度。")

    def _open_job_center(self):
        from drama_studio.gui.widgets.job_center import JobCenter
        if self._job_center is None:
            self._job_center = JobCenter(self)
        self._job_center.show()
        self._job_center.raise_()

    def _shift_all_cues(self):
        res = self.results.get(self.current_task_id)
        if not res or not res.processed_cues:
            return
        cues = res.processed_cues
        lo = -min(c.start_ms for c in cues)
        hi = res.media_info.duration_ms - max(c.end_ms for c in cues)
        if hi < lo:
            return
        ms, ok = QInputDialog.getInt(self, "字幕整体偏移", "移动毫秒数", 0, lo, hi)
        if ok and ms:
            shifted = deepcopy(cues)
            for c in shifted:
                c.start_ms += ms
                c.end_ms += ms
                for t in c.char_timings:
                    t.start_ms += ms
                    t.end_ms += ms
            self._on_cues_edited("字幕整体偏移", cues, shifted)

    def _open_video_preview(self):
        from drama_studio.gui.widgets.edit_tools import VideoPreview
        task = next((t for t in self.tasks if t.task_id == self.current_task_id), None)
        if not task:
            return
        if self._batch is not None:
            return
        self._sync_clip(task)
        if self._video_preview is None:
            self._video_preview = VideoPreview(self.audio_panel.player, self, monitor=self.monitor)
        self._video_preview.open_video(task.video_path)

    def _transfer_audio(self, save):
        from drama_studio.gui.presets import transfer
        cfg = transfer(self, "audio", self.audio_panel.current_config(), save=save)
        if cfg:
            self.audio_panel.set_config(cfg, emit_signal=True)

    def _render_sentence_volume(self):
        if self._closing or self._batch:
            return
        if self._relevel_source is not None or (self._relevel_worker and self._relevel_worker.isRunning()):
            self._mix_timer.start()
            return
        self._relevel_current_audio()

    def _adjust_sentence_volume(self):
        from drama_studio.gui.widgets.edit_tools import SentenceVolumeDialog
        timeline = self.waveform_widget
        if timeline.point_action.isChecked():
            timeline.point_action.setChecked(False)
            self.lbl_status.setText("已结束打点。在「音频」中重新均衡本集即可试听音量点。")
            return
        task = next((t for t in self.tasks if t.task_id == self.current_task_id), None)
        res = self.results.get(self.current_task_id)
        idx = timeline.canvas.selected_cue_idx
        if not task or not res or not 0 <= idx < len(res.processed_cues):
            self.lbl_status.setText("先单击时间轴上的一句字幕，再点「本句音量」。")
            return
        if res.delivery_qc.get("status") == "preview" or not self._edit_source_matches(task.task_id):
            self.lbl_status.setText("请先完成本集处理，再调整本句音量。")
            return
        self.audio_panel.pause_preview()
        cue = res.processed_cues[idx]
        bounds = (cue.start_ms, cue.end_ms)
        ranges = deepcopy(task.gain_ranges)
        old = next((r for r in reversed(ranges) if (r.start_ms, r.end_ms) == bounds
                    and r.sentence), None)
        initial = old.gain_db if old else 0
        dlg = SentenceVolumeDialog(cue, initial, self)
        accepted = dlg.exec() == QDialog.DialogCode.Accepted
        db = dlg.db
        dlg.deleteLater()
        if not accepted or db == initial or task.task_id != self.current_task_id:
            return
        self._set_sentence_volume(task, bounds, db, preview=True)

    def _set_sentence_volume(self, task, bounds, db, *, preview=False):
        ranges = deepcopy(task.gain_ranges)
        old = next((r for r in ranges if r.sentence and (r.start_ms, r.end_ms) == bounds), None)
        if (old.gain_db if old else 0) == db:
            return
        if old:
            ranges.remove(old)
        if db:
            ranges.append(GainRange(*bounds, db, sentence=True))

        def apply(values):
            task.gain_ranges = deepcopy(values)
            task.sentence_mix_pending = True
            task.qc_status = "pending"
            task.status_message = "本句音量待应用"
            self._save_queue()
            if self.current_task_id == task.task_id:
                self._sentence_preview = bounds if preview and values == ranges else None
                self._mix_timer.start()
                self.lbl_status.setText("正在应用本句音量…")

        cmd = ReplaceManualGainCommand("调整本句音量", task.gain_ranges, ranges, apply)
        cmd.task_id = task.task_id
        self.undo_stack.push(cmd)

    def _edit_gain_ranges(self):
        from drama_studio.gui.widgets.edit_tools import RangeEditor
        task = next((t for t in self.tasks if t.task_id == self.current_task_id), None)
        res = self.results.get(self.current_task_id)
        if not task or not res:
            self.lbl_status.setText("请先处理并选中一集。")
            return
        idx = self.waveform_widget.canvas.selected_cue_idx
        cue = res.processed_cues[idx] if 0 <= idx < len(res.processed_cues) else None
        dlg = RangeEditor(cue, task.gain_ranges, res.media_info.duration_ms, self)
        if dlg.exec() == QDialog.DialogCode.Accepted and task.gain_ranges != dlg.ranges:
            def apply(ranges):
                task.gain_ranges = deepcopy(ranges)
                self._save_queue()
                if self.current_task_id == task.task_id:
                    self.lbl_status.setText("已修改本集音量区间，在「音频」里点击「重新均衡本集」试听。")
            self.undo_stack.push(ReplaceManualGainCommand("修改本集音量区间", task.gain_ranges, dlg.ranges, apply))
        dlg.deleteLater()

    def _show_update(self, version):
        from PySide6.QtCore import QUrl
        from PySide6.QtGui import QDesktopServices
        if QMessageBox.question(self, "星酱更新", f"发现稳定版本 {version}，打开发布页面？") == QMessageBox.StandardButton.Yes:
            QDesktopServices.openUrl(QUrl(RELEASES))

    def _edit_asr_spellings(self):
        from drama_studio.nlp.asr_corrections import read_corrections
        project = self.store.get_active_project()
        current = "\n".join(f"{a} → {b}" for a,b in project.alignment_config.asr_corrections.items())
        while True:
            current, ok = QInputDialog.getMultiLineText(self, "项目无稿识别纠错词表",
                "每行填写 识别写法 → 正确写法。仅应用到本项目无剧本识别，报告会保留原识别。", current)
            if not ok:
                return
            try:
                project.alignment_config.asr_corrections = read_corrections(current)
            except ValueError as exc:
                QMessageBox.warning(self, "请检查纠错词表", str(exc))
                continue
            self.store.save_projects()
            return

    def _open_engine_settings(self) -> None:
        project = self.store.get_active_project()
        dialog = self._engine_settings_dlg
        accepted = dialog.exec() == QDialog.DialogCode.Accepted
        active = self.store.get_active_project()
        if accepted and project is active:
            self._save_project_settings()
        else:
            dialog.load_settings(active.alignment_config, active.export_config)
            self._refresh_engine_settings_summary()

    def _refresh_engine_settings_summary(self) -> None:
        self.btn_engine_settings.setToolTip(self._engine_settings_dlg.summary())
        self.delivery.details.setText(self._engine_settings_dlg.summary())
        self.lbl_session.setText(f"{self.combo_language.currentText()}   ·   {self.combo_export_scope.currentText()}")

    def _toggle_side_panel(self, which: str, visible: bool) -> None:
        if which == "import":
            self.import_panel.setVisible(visible)
            self.store.preferences["show_import_panel"] = visible
        elif which == "template":
            self._select_workspace("template" if visible else "review")
        self.store.save_prefs()

    def enable_system_tray(self) -> None:
        """Only the interactive desktop entry point opts into close-to-tray."""
        if self._tray is not None:
            return
        self._tray = QSystemTrayIcon(self.windowIcon(), self)
        self._tray.setToolTip(__brand_name__)
        menu = QMenu(self)
        menu.addAction("显示主窗口", self.show_main_window)
        menu.addSeparator()
        menu.addAction(self.act_exit)
        self._tray.setContextMenu(menu)
        self._tray.activated.connect(self._on_tray_activated)
        self._tray.messageClicked.connect(self.show_main_window)
        self._tray.show()

    def _on_tray_activated(self, reason: QSystemTrayIcon.ActivationReason) -> None:
        if reason in (QSystemTrayIcon.ActivationReason.Trigger, QSystemTrayIcon.ActivationReason.DoubleClick):
            self.show_main_window()

    def show_main_window(self) -> None:
        if self.isMinimized():
            self.setWindowState(self.windowState() & ~Qt.WindowState.WindowMinimized)
        self.show()
        target = QApplication.activeModalWidget() or self
        target.raise_()
        target.activateWindow()

    def _move_to_background(self) -> None:
        self.audio_panel.pause_preview()
        for dialog in (self._video_preview, self._job_center):
            if dialog is not None:
                dialog.hide()
        tray = self._tray
        if not tray or not tray.isVisible() or tray.icon().isNull() or not tray.isSystemTrayAvailable():
            # Keep a way back into the workbench while Explorer is unavailable.
            self.showMinimized()
            return
        self.hide()
        if not self._tray_hint_shown and tray.supportsMessages():
            self._tray_hint_shown = True
            tray.showMessage(
                f"{__brand_name__}正在后台运行",
                "单击托盘图标可恢复窗口，右键可退出。正在处理的任务会继续运行。",
                QSystemTrayIcon.MessageIcon.Information, 3500,
            )

    def _request_exit(self) -> None:
        if self._closing:
            return
        if QApplication.activeModalWidget() is not None:
            self.show_main_window()
            return
        self._closing = True
        self.close()

    def closeEvent(self, event) -> None:
        app = QApplication.instance()
        if self._tray is not None and not self._closing and app is not None and not app.isSavingSession():
            event.ignore()
            self._move_to_background()
            return

        from drama_studio.align.runtime import MODEL_POOL

        self._closing = True
        self.studio_layout.flush()
        self.monitor.set_suspended(True)
        self.import_panel.thumbnails.suspend(True)
        if self._save_prefs_timer.isActive():
            self._save_prefs_timer.stop()
            self._save_project_settings()
        self._preview_sync_timer.stop()
        self._xiaolu_poll_timer.stop()
        if self._xiaolu_server is not None:
            self._xiaolu_server.stop()

        workers = [self._proc_worker, *self._probe_workers, self._relevel_worker, self._relayout_worker]
        if self._model_manager is not None:
            workers.append(self._model_manager.active_download)
        running = [worker for worker in workers if worker is not None and worker.isRunning()]
        if running:
            for worker in running:
                if worker is self._proc_worker:
                    worker.request_cancel()
                else:
                    worker.requestInterruption()
            if self._model_manager is not None and self._model_manager.active_download:
                self.lbl_status.setText("正在等待模型下载结束，完成后自动退出…")
            else:
                self.lbl_status.setText("正在保存并等待后台任务退出…")
            event.ignore()
            QTimer.singleShot(250, self.close)
            return
        self._master_timer.stop()
        self._master_pool.shutdown(wait=False, cancel_futures=True)
        self._save_queue()
        if app is not None:
            app.removeEventFilter(self)
        if self._video_preview is not None:
            self._video_preview.close()
        if self._job_center is not None:
            self._job_center.close()
        if self._tray is not None:
            self._tray.hide()
        self.audio_panel.release_sources()
        MODEL_POOL.unload_all()
        self.run_log.close()
        super().closeEvent(event)
        self.shutdownFinished.emit()

    # ------------------------------------------------------------------
    # Master Script Extraction & 小鹿的妙妙工具箱 / DaVinci Resolve Linkage
    # ------------------------------------------------------------------

    @staticmethod
    def _collect_docx_paths(paths: list[str]) -> list[Path]:
        found = []
        extensions = {".docx", ".pdf", ".doc", ".fountain"}
        for raw in paths:
            path = Path(raw)
            candidates = [path]
            if path.is_dir():
                candidates = [p for folder in (path, path / "剧本", path / "文稿", path / "scripts")
                              if folder.is_dir() for p in sorted(folder.iterdir())]
            for item in candidates:
                if (item.is_file() and item.suffix.lower() in extensions
                        and not item.name.startswith("~$")):
                    found.append(item.resolve())
        return list(dict.fromkeys(found))

    def _build_xiaolu_menu(self) -> QMenu:
        menu = QMenu(self)
        prefs = self.store.preferences

        self._act_xiaolu_follow = QAction("跟随达芬奇切换项目（同名自动分区与载入剧本）", self, checkable=True)
        self._act_xiaolu_follow.setChecked(bool(prefs.get("xiaolu_sync_enabled", True)))
        self._act_xiaolu_follow.toggled.connect(self._on_xiaolu_pref_toggled)
        menu.addAction(self._act_xiaolu_follow)

        self._act_xiaolu_push = QAction("导出字幕/音频后自动导入达芬奇媒体池", self, checkable=True)
        self._act_xiaolu_push.setChecked(bool(prefs.get("xiaolu_auto_export_push", True)))
        self._act_xiaolu_push.toggled.connect(self._on_xiaolu_pref_toggled)
        menu.addAction(self._act_xiaolu_push)

        self._act_auto_extract = QAction("导入粗剪视频时自动按项目剧本拆集配对", self, checkable=True)
        self._act_auto_extract.setChecked(bool(prefs.get("auto_extract_on_import", True)))
        self._act_auto_extract.toggled.connect(self._on_xiaolu_pref_toggled)
        menu.addAction(self._act_auto_extract)

        menu.addSeparator()

        act_sync_now = QAction("立即读取达芬奇当前项目并同步", self)
        act_sync_now.triggered.connect(lambda: self._poll_xiaolu_context(force=True))
        menu.addAction(act_sync_now)

        act_import_rough = QAction("从当前项目「粗剪」目录导入视频", self)
        act_import_rough.triggered.connect(self._import_active_project_rough_cuts)
        menu.addAction(act_import_rough)

        act_extract = QAction("打开全剧剧本库与分集提取...", self)
        act_extract.triggered.connect(self._open_script_extractor)
        menu.addAction(act_extract)

        menu.addSeparator()

        act_root = QAction("设置短剧项目总目录...", self)
        act_root.triggered.connect(self._configure_projects_root)
        menu.addAction(act_root)
        return menu

    def _on_xiaolu_pref_toggled(self) -> None:
        self.store.preferences["xiaolu_sync_enabled"] = self._act_xiaolu_follow.isChecked()
        self.store.preferences["xiaolu_auto_export_push"] = self._act_xiaolu_push.isChecked()
        self.store.preferences["auto_extract_on_import"] = self._act_auto_extract.isChecked()
        self.store.save_prefs()
        self._refresh_master_script_badge()
        if self._act_xiaolu_follow.isChecked():
            self._poll_xiaolu_context(force=True)

    def _configure_projects_root(self) -> None:
        cur = str(self.store.preferences.get("xiaolu_projects_root", r"D:\2233bf"))
        folder = QFileDialog.getExistingDirectory(self, "选择短剧项目总目录（例如 D:\\2233bf）", cur)
        if not folder:
            return
        self.store.preferences["xiaolu_projects_root"] = folder
        self.store.save_prefs()
        self._refresh_master_script_badge()
        self.lbl_status.setText(f"已更新项目总目录：{folder}")

    def _refresh_master_script_badge(self) -> None:
        proj = self.store.get_active_project()
        saved = proj.master_script_saved_path
        src = proj.master_script_source
        chosen = saved if (saved and Path(saved).is_file()) else (src if (src and Path(src).is_file()) else "")
        if not chosen:
            root_hint = str(self.store.preferences.get("xiaolu_projects_root", r"D:\2233bf"))
            ws, found = discover_project_workspace_and_script(
                proj.resolve_project_name or proj.project_name,
                projects_root=root_hint,
                hint_dir=proj.workspace_dir,
            )
            if ws and not proj.workspace_dir:
                proj.workspace_dir = ws
            if found:
                try:
                    persisted = self.store.save_project_master_script(proj.project_id, found)
                    chosen = str(persisted)
                except Exception:
                    chosen = found
        auto_on = bool(self.store.preferences.get("auto_extract_on_import", True))
        if hasattr(self, "import_panel"):
            self.import_panel.set_master_script_status(chosen, auto_extract=auto_on)

    def _open_script_extractor(self) -> None:
        dlg = ScriptExtractDialog(self.store, self.tasks, self)
        if dlg.exec() == QDialog.DialogCode.Accepted and dlg.apply_binding_requested and dlg.exported_paths:
            md_files = [str(p) for p in dlg.exported_paths.values()]
            bound = self._assign_scripts(self.tasks, md_files)
            self.lbl_status.setText(f"已完成剧本拆集，自动配对 {bound} 集台词文稿")
        dlg.deleteLater()
        self._refresh_master_script_badge()

    def _assign_scripts(self, tasks, files) -> int:
        previous = {t.task_id: t.script_path for t in tasks}
        bound = assign_script_files_to_tasks(tasks, files)
        changed = {t.task_id for t in tasks if t.script_path != previous[t.task_id]}
        self._refresh_bindings(changed, "文稿已更新，待处理")
        return bound

    def _auto_extract_and_bind_master_script(self, target_tasks: list[EpisodeTask] | None = None) -> int:
        if not self.store.preferences.get("auto_extract_on_import", True):
            return 0
        self._refresh_master_script_badge()
        proj = self.store.get_active_project()
        masters = self.store.project_master_paths(proj)
        if not masters:
            return 0
        candidates = target_tasks if target_tasks is not None else self.tasks
        unbound = [t for t in candidates if not t.script_path and not t.srt_path]
        if not unbound:
            return 0
        ep_nums = {
            ep
            for t in unbound
            for ep in [extract_episode_number(Path(t.video_path).stem)]
            if ep is not None
        }
        if not ep_nums:
            return 0
        from drama_studio.nlp.script_extractor import prepare_project_scripts
        args = (tuple(masters), ep_nums, proj.script_extract_lang or "auto", tuple(proj.excluded_script_voices),
                self.store.project_scripts_dir(proj.project_id), self.store.project_episodes_dir(proj.project_id))
        if any(Path(p).is_file() and (Path(p).stat().st_size > 32768 or Path(p).suffix.lower() in {".pdf", ".doc"})
               for p in masters):
            if self._master_future:
                self._master_future.cancel()
            self._master_project = proj.project_id
            self._master_sources = tuple(masters)
            self._master_future = self._master_pool.submit(prepare_project_scripts, *args)
            self._master_timer.start()
            self.lbl_status.setText("正在后台按集核对项目剧本…")
            return 0
        files, notices = prepare_project_scripts(*args)
        for notice in notices:
            self.anomaly_log_panel.append_log(f"[剧本质检] {notice}")
        return assign_script_files_to_tasks(unbound, files) if files else 0

    def _finish_master_binding(self):
        future = self._master_future
        if future is None or not future.done():
            return
        self._master_timer.stop()
        self._master_future = None
        deferred, self._after_master = self._after_master, None
        project = self.store.get_active_project()
        if project.project_id != self._master_project or tuple(self.store.project_master_paths(project)) != self._master_sources:
            return
        try:
            files, notices = future.result()
            for notice in notices:
                self.anomaly_log_panel.append_log(f"[剧本质检] {notice}")
            free = [t for t in self.tasks if not t.script_path and not t.srt_path]
            bound = self._assign_scripts(free, files) if files else 0
            self.lbl_status.setText(f"剧本核对完成，本次配对 {bound} 集。")
        except Exception as exc:
            self.anomaly_log_panel.append_log(f"项目剧本配对失败 · {exc}")
            return
        if deferred and deferred[0] == project.project_id:
            self._start_processing(batch=deferred[1], stage_action=deferred[2], force_recompute=deferred[3], task_ids=deferred[4])

    def _poll_xiaolu_context(self, *, force: bool = False) -> None:
        if not force and not self.store.preferences.get("xiaolu_sync_enabled", True):
            return
        ctx_file = xiaolu_context_file_path()
        if not force:
            if not ctx_file.is_file():
                return
            try:
                mtime = ctx_file.stat().st_mtime
                if mtime == self._last_xiaolu_ctx_mtime:
                    return
                self._last_xiaolu_ctx_mtime = mtime
            except OSError:
                return

        ctx = read_xiaolu_context(query_live_http=force)
        if ctx is None:
            if force:
                self.lbl_status.setText("未检测到运行中的小鹿的妙妙工具箱（达芬奇上下文）")
            return
        if not ctx.resolve_connected or not ctx.project_name or not ctx.project_id:
            if hasattr(self, "btn_xiaolu_sync"):
                self.btn_xiaolu_sync.setText("🔗 达芬奇待机")
            if force:
                self.lbl_status.setText("小鹿已运行，但达芬奇暂未连接打开项目")
            return

        if hasattr(self, "btn_xiaolu_sync"):
            short_name = ctx.project_name if len(ctx.project_name) <= 10 else ctx.project_name[:9] + "…"
            self.btn_xiaolu_sync.setText(f"🔗 达芬奇: {short_name}")
            self.btn_xiaolu_sync.setToolTip(
                f"当前达芬奇项目：{ctx.project_name}\n目录：{ctx.project_dir or '(未创建)'}"
            )

        norm_ctx_name = ctx.project_name.strip().lower()
        if (not force and norm_ctx_name == self._last_synced_resolve_project.lower()
                and (not ctx.project_id or self.store.get_active_project().resolve_project_id == ctx.project_id)):
            return

        if self._batch is not None:
            self._pending_resolve_sync = (ctx.project_name, ctx.project_dir, ctx.project_id)
            self.lbl_status.setText(f"检测到达芬奇切换为「{ctx.project_name}」，将在当前任务完成后自动切换项目")
            return
        self._sync_to_resolve_project(ctx.project_name, ctx.project_dir, ctx.project_id)

    def _sync_to_resolve_project(self, project_name: str, project_dir: str, resolve_id: str) -> None:
        self._last_synced_resolve_project = project_name.strip()
        root_hint = str(self.store.preferences.get("xiaolu_projects_root", r"D:\2233bf"))
        ws, found_docx = discover_project_workspace_and_script(
            project_name,
            projects_root=root_hint,
            hint_dir=project_dir,
        )
        proj, created = self.store.get_or_create_project_by_name(project_name, workspace_dir=ws or project_dir,
                                                            resolve_id=resolve_id)
        if found_docx and not proj.master_script_saved_path:
            try:
                self.store.save_project_master_script(proj.project_id, found_docx)
            except Exception:
                pass
        # Switching project cleanly resets task queue if active project ID changed
        self._load_active_project_to_ui()
        action_word = "已新建并切换" if created else "已切换到"
        saved_name = Path(proj.master_script_saved_path).name if proj.master_script_saved_path else "无已存剧本"
        self.lbl_status.setText(f"{action_word}达芬奇同名项目「{proj.project_name}」（剧本：{saved_name}）")
        self.anomaly_log_panel.append_log(
            f"达芬奇项目同步：{action_word}「{proj.project_name}」· 工作区={proj.workspace_dir or '-'} · 主剧本={saved_name}"
        )

    def _import_active_project_rough_cuts(self) -> None:
        proj = self.store.get_active_project()
        root_hint = str(self.store.preferences.get("xiaolu_projects_root", r"D:\2233bf"))
        ws = proj.workspace_dir
        if not ws:
            ws, _ = discover_project_workspace_and_script(
                proj.resolve_project_name or proj.project_name,
                projects_root=root_hint,
            )
        rough_dir = Path(ws) / "粗剪" if ws else None
        if rough_dir is None or not rough_dir.is_dir():
            QMessageBox.information(
                self,
                "未找到粗剪目录",
                f"当前项目尚未发现「粗剪」目录：{rough_dir or root_hint}\n请先在达芬奇导出粗剪，或手动拖入视频。",
            )
            return
        self.import_paths([str(rough_dir)])

    def _on_xiaolu_handoff(self, payload: object) -> None:
        if not isinstance(payload, dict):
            return
        if payload.get("protocol", 1) != 1:
            self.anomaly_log_panel.append_log("无法识别工具箱交接协议版本。")
            return
        proj_name = str(payload.get("projectName", "") or "").strip()
        resolve_id = str(payload.get("projectId", "") or "").strip()
        ws_dir = str(payload.get("workspaceDir", "") or "")
        rough_dir = str(payload.get("roughCutDir", "") or "")
        aspect_hint = str(payload.get("aspectHint", "") or "").strip()
        files = [str(f) for f in (payload.get("files") or []) if f]
        auto_start = bool(payload.get("autoStart", False))

        if not proj_name or not resolve_id:
            self.anomaly_log_panel.append_log("已忽略未绑定达芬奇项目 ID 的粗剪请求。")
            return
        if self._closing:
            return
        if self._batch is not None:
            self._deferred_handoffs.append(dict(payload))
            self.lbl_status.setText(f"已暂存《{proj_name}》的联动请求，当前批次结束后接收。")
            return
        cur = self.store.get_active_project()
        if cur.resolve_project_id != resolve_id:
            self.audio_panel.release_sources()
            self._sync_to_resolve_project(proj_name, ws_dir, resolve_id)

        if aspect_hint in {"9:16", "16:9"}:
            cur_tpl = self.template_panel.current_template()
            if cur_tpl.is_builtin and cur_tpl.aspect_preset != aspect_hint:
                self._suppress_project_template_save = True
                try:
                    self.template_panel.apply_aspect_preset(aspect_hint)
                finally:
                    self._suppress_project_template_save = False

        import_targets = [f for f in files if Path(f).is_file()]
        if not import_targets and rough_dir and Path(rough_dir).is_dir():
            import_targets = [rough_dir]
        if import_targets:
            self.import_paths(import_targets)
            self.lbl_status.setText(f"已从小鹿接收 {len(import_targets)} 个粗剪/目录项（{proj_name or '当前项目'}）")

        self.show_main_window()

        if auto_start and import_targets:
            selected, _ = pair_media_files(import_targets)
            paths = {Path(task.video_path).resolve() for task in selected}
            ids = {task.task_id for task in self.tasks
                   if Path(task.video_path).resolve() in paths and task.status not in {"running", "done"}}
            if ids:
                if self._proc_worker and self._proc_worker.isRunning():
                    self._deferred_handoffs.append(dict(payload))
                else:
                    self._start_processing(batch=True, task_ids=ids)

    def _maybe_push_outputs_to_xiaolu(
        self,
        task_ids: list[str],
        *,
        direct_exported: dict[str, str] | None = None,
    ) -> None:
        if not self.store.preferences.get("xiaolu_auto_export_push", True):
            return
        blocked = {tid for tid in task_ids if tid in self.results
                   and self.results[tid].delivery_qc.get("status") in {"blocked", "pending", "awaiting_confirmation"}}
        if blocked:
            self.anomaly_log_panel.append_log(f"交付检查阻止 {len(blocked)} 个任务回传，请查看修正报告。")
        if direct_exported and blocked:
            return
        sync_files: list[str] = []
        if direct_exported:
            for k, p in direct_exported.items():
                if k in {"srt", "wav", "mp4"} and p and Path(p).is_file():
                    sync_files.append(p)
        else:
            for tid in task_ids:
                res = self.results.get(tid)
                if res is None or tid in blocked:
                    continue
                for k, p in res.exported_files.items():
                    if k in {"srt", "wav", "mp4"} and p and Path(p).is_file():
                        sync_files.append(p)
        if not sync_files:
            return
        proj = self.store.get_active_project()
        proj_name = proj.resolve_project_name or proj.project_name

        resolve_id = proj.resolve_project_id
        if not resolve_id:
            self.anomaly_log_panel.append_log("导出已保存；未绑定达芬奇项目 ID，不自动回导。")
            return
        folder_name = resolve_output_directory(Path(), resolve_id).name
        sync_files = [path for path in sync_files if Path(path).resolve().parent.name == folder_name]
        if not sync_files:
            self.anomaly_log_panel.append_log("未回导未分项目的历史文件；请在对应项目重新导出。")
            return
        context = self._return_context
        def _worker() -> None:
            from drama_studio.bridge.receipts import deliver_files
            try:
                ok, msg = deliver_files(self.store.base_dir / "bridge", proj_name, resolve_id, sync_files)
            except (OSError, RuntimeError, ValueError) as exc:
                ok, msg = False, str(exc)
            if not self._closing:
                self._xiaoluOutputNotifyDone.emit(context, ok, msg)

        threading.Thread(target=_worker, daemon=True, name="PushOutputsToXiaolu").start()

    def _on_xiaolu_output_notify_done(self, context: object, ok: bool, msg: str) -> None:
        prefix = "达芬奇回导成功" if ok else "达芬奇回导提示"
        self.anomaly_log_panel.append_log(f"[{prefix}] {msg}")
        if context is self._return_context and self._batch is None:
            self.lbl_status.setText(f"{self._batch_summary or prefix} · {msg}")
