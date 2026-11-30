"""Main application window with Light Neomorphism & Aurora Dark Glassmorphism themes."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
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
    QColor,
    QDesktopServices,
    QDragEnterEvent,
    QDropEvent,
    QIcon,
    QKeyEvent,
    QKeySequence,
    QLinearGradient,
    QPainter,
    QPixmap,
    QRadialGradient,
    QUndoStack,
)
from PySide6.QtWidgets import (
    QAbstractItemView,
    QAbstractSpinBox,
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QSplitter,
    QTabWidget,
    QTextEdit,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from drama_studio import __app_name__, __brand_name__, __version__
from drama_studio.align.engine import relayout_cues_with_template, run_quality_checks
from drama_studio.align.model_manager import check_model_vram_risk
from drama_studio.audio.vad import to_16k_mono
from drama_studio.bridge.xiaolu_bridge import (
    XingJiangBridgeServer,
    discover_project_workspace_and_script,
    read_xiaolu_context,
    resolve_output_directory,
    xiaolu_context_file_path,
)
from drama_studio.config import ConfigStore, default_work_cache_dir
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
from drama_studio.gui.widgets.audio_panel import AudioPanel
from drama_studio.gui.widgets.glass_card import FrostedHeaderBar
from drama_studio.gui.widgets.import_panel import ImportBatchPanel
from drama_studio.gui.widgets.model_manager_dialog import ModelManagerDialog
from drama_studio.gui.widgets.script_extract_dialog import ScriptExtractDialog
from drama_studio.gui.widgets.subtitle_editor import SubtitleEditorPanel
from drama_studio.gui.widgets.template_panel import TemplateSettingsPanel
from drama_studio.gui.widgets.themed_controls import ThemedComboBox, apply_win11_dwm_chrome
from drama_studio.gui.widgets.waveform_timeline import WaveformTimelineWidget
from drama_studio.gui.workers import AudioRelevelWorker, MediaProbeWorker, ProcessingWorker, RelayoutWorker
from drama_studio.media.pairing import (
    assign_script_files_to_tasks,
    disambiguate_episode_labels,
    extract_episode_number,
    pair_media_files,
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
    MediaInfo,
    Orientation,
    PipelineResult,
    SubtitleCue,
    SubtitleTemplate,
)
from drama_studio.nlp.srt_io import normalize_cues_for_resolve


class AuroraCanvasWidget(QWidget):
    """Paints a luminous pastel mesh canvas behind translucent frosted glass panels."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.theme_mode: str = "light"

    def set_theme(self, mode: str) -> None:
        self.theme_mode = normalize_theme_mode(mode)
        self.update()

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        w, h = float(self.width()), float(self.height())
        pal = get_palette(self.theme_mode)

        base = QLinearGradient(0, 0, w, h)
        if pal.is_dark:
            base.setColorAt(0.0, QColor("#12151C"))
            base.setColorAt(0.55, QColor("#181C25"))
            base.setColorAt(1.0, QColor("#13161E"))
            c1 = QColor(135, 157, 245, 42)
            c2 = QColor(56, 189, 248, 22)
            c3 = QColor(168, 85, 247, 24)
        elif pal.mode == "pink":
            base.setColorAt(0.0, QColor("#F8EDF3"))
            base.setColorAt(0.5, QColor("#FDF4F8"))
            base.setColorAt(1.0, QColor("#F2E4EC"))
            c1 = QColor(252, 108, 133, 44)
            c2 = QColor(251, 146, 175, 32)
            c3 = QColor(192, 132, 252, 26)
        else:
            base.setColorAt(0.0, QColor("#EBF0FA"))
            base.setColorAt(0.5, QColor("#F5F8FD"))
            base.setColorAt(1.0, QColor("#E9EFF9"))
            c1 = QColor(94, 118, 214, 42)
            c2 = QColor(56, 189, 248, 28)
            c3 = QColor(139, 92, 246, 26)

        p.fillRect(0, 0, int(w), int(h), base)

        span = max(w, h)
        g1 = QRadialGradient(w * 0.14, h * 0.12, span * 0.50)
        g1.setColorAt(0.0, c1)
        g1.setColorAt(1.0, QColor(0, 0, 0, 0))
        p.fillRect(0, 0, int(w), int(h), g1)

        g2 = QRadialGradient(w * 0.86, h * 0.18, span * 0.46)
        g2.setColorAt(0.0, c3)
        g2.setColorAt(1.0, QColor(0, 0, 0, 0))
        p.fillRect(0, 0, int(w), int(h), g2)

        g3 = QRadialGradient(w * 0.48, h * 0.88, span * 0.55)
        g3.setColorAt(0.0, c2)
        g3.setColorAt(1.0, QColor(0, 0, 0, 0))
        p.fillRect(0, 0, int(w), int(h), g3)


class EngineExportSettingsDialog(QDialog):
    """Secondary settings dialog hosting low-frequency AI backend, device, and export format controls."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("处理引擎与导出参数设置")
        self.setModal(True)
        self.resize(470, 320)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 14, 14, 14)
        lay.setSpacing(10)

        ai_box = QGroupBox("AI 强制对齐与硬件推理")
        ai_form = QFormLayout(ai_box)
        ai_form.setSpacing(8)
        self.combo_aligner = ThemedComboBox()
        self.combo_aligner.addItem("自动优选 (中文可选 FunASR / 双语推荐 Qwen3)", "auto")
        self.combo_aligner.addItem("Qwen3-ForcedAligner (中英通用精修)", "qwen3")
        self.combo_aligner.addItem("FunASR fa-zh (仅限中文快速模式)", "funasr")
        self.combo_aligner.addItem("仅 VAD 辅助 (无强制对齐模型时兜底)", "vad_fallback")
        self.combo_device = ThemedComboBox()
        self.combo_device.addItem("自动 (GPU 优先，显存不足自动降级)", "auto")
        self.combo_device.addItem("CUDA GPU 加速", "cuda")
        self.combo_device.addItem("CPU 安全模式", "cpu")
        self.combo_profile = ThemedComboBox()
        for text, key in (("低资源 · 单窗口推理", "low"), ("均衡", "balanced"), ("高精度 · 优先本地大模型", "precision")):
            self.combo_profile.addItem(text, key)
        self.combo_match = ThemedComboBox()
        for text, value in (("宽松", .43), ("标准", .54), ("严格", .75)):
            self.combo_match.addItem(text, value)
        self.terms = QLineEdit()
        self.terms.setPlaceholderText("角色、地名、固定短语，用逗号分隔")
        ai_form.addRow("资源模式", self.combo_profile)
        ai_form.addRow("文稿匹配", self.combo_match)
        ai_form.addRow("项目词库", self.terms)
        self.spellings = QPushButton("编辑无稿识别纠错词表…")
        ai_form.addRow("无稿纠错", self.spellings)
        ai_form.addRow("强制对齐引擎:", self.combo_aligner)
        ai_form.addRow("推理计算设备:", self.combo_device)
        lay.addWidget(ai_box)

        exp_box = QGroupBox("导出音频规格与防覆盖策略")
        exp_form = QFormLayout(exp_box)
        exp_form.setSpacing(8)
        self.combo_bit_depth = ThemedComboBox()
        self.combo_bit_depth.addItem("24-bit / 48 kHz PCM (广播与达芬奇推荐)", 24)
        self.combo_bit_depth.addItem("16-bit / 48 kHz PCM (兼容体积较小)", 16)
        self.chk_mux_mp4 = QCheckBox("同步封装导出参考 MP4 视频（自动嵌入新字幕与新音轨）")
        hint = QLabel("安全导出：同一目录下自动使用 _v2 / _v3 后缀，绝不覆盖原始粗剪或已有成品。")
        hint.setObjectName("MutedLabel")
        hint.setWordWrap(True)
        exp_form.addRow("WAV 音频位深:", self.combo_bit_depth)
        exp_form.addRow("视频封装选项:", self.chk_mux_mp4)
        exp_form.addRow("", hint)
        lay.addWidget(exp_box)

        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok)
        ok_btn = btns.button(QDialogButtonBox.StandardButton.Ok)
        if ok_btn is not None:
            ok_btn.setText("完成")
        btns.accepted.connect(self.accept)
        lay.addWidget(btns)


class MainWindow(QMainWindow):
    """Complete Windows desktop studio for AI short-drama audio leveling and subtitle alignment."""

    _xiaoluHandoffReceived = Signal(object)
    _xiaoluOutputNotifyDone = Signal(bool, str)

    def __init__(self, store: ConfigStore | None = None, *, enable_bridge: bool | None = None) -> None:
        super().__init__()
        self.store = store or ConfigStore()
        use_bridge = (store is None) if enable_bridge is None else enable_bridge
        self.setWindowTitle(f"{__app_name__} v{__version__}")
        icon_p = resolve_asset_path("app_icon.ico") or resolve_asset_path("app_icon.png")
        if icon_p is not None:
            self.setWindowIcon(QIcon(str(icon_p)))
        self.resize(1540, 920)
        self.setMinimumSize(1160, 720)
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
        self._audio_16k_cache: dict[str, object] = {}
        self._last_scrub_cue_idx: int = -1
        self._last_prog_ui_ts: float = 0.0
        self._last_prog_pct: int = -1
        self._manual_aspect_tasks: set[str] = set()
        self._auto_switched_aspect: bool = False
        self._suppress_project_template_save: bool = False
        self._loading_project_ui: bool = False
        self._handled_missing_model_tasks: set[str] = set()
        self._last_known_lang: str = "zh"
        self._last_xiaolu_ctx_mtime: float = -1.0
        self._last_synced_resolve_project: str = ""
        self._deferred_handoffs: list[dict] = []
        self._pending_resolve_sync: tuple[str, str, str] | None = None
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
        self._xiaolu_server: XingJiangBridgeServer | None = None
        if use_bridge:
            self._xiaolu_server = XingJiangBridgeServer(
                on_handoff=lambda payload: self._xiaoluHandoffReceived.emit(payload),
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
        self._video_preview = None
        self.release_checker = ReleaseChecker(self.store, __version__, self)
        self.release_checker.message.connect(lambda msg: self.lbl_status.setText(msg))
        self.release_checker.available.connect(self._show_update)
        self._build_central()
        self._build_statusbar()
        self._load_active_project_to_ui()
        self._connect_signals()
        self._refresh_engine_settings_summary()
        self.apply_theme(self.store.preferences.get("theme_mode", "light"), save=False)

        app = QApplication.instance()
        if app is not None:
            app.installEventFilter(self)

    def _build_header_bar(self) -> QFrame:
        header = FrostedHeaderBar()
        h_lay = QVBoxLayout(header)
        h_lay.setContentsMargins(14, 9, 14, 9)
        h_lay.setSpacing(7)

        # --- Row 1: Brand + Project + Language + ASR Model + Secondary Dialogs + Theme ---
        row1 = QHBoxLayout()
        row1.setSpacing(6)

        avatar_path = resolve_asset_path("app_icon.png")
        if avatar_path is not None:
            avatar_lbl = QLabel()
            avatar_lbl.setObjectName("BrandAvatar")
            avatar_lbl.setFixedSize(28, 28)
            pm = QPixmap(str(avatar_path))
            if not pm.isNull():
                pm = pm.scaled(
                    56,
                    56,
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
                pm.setDevicePixelRatio(2.0)
                avatar_lbl.setPixmap(pm)
            row1.addWidget(avatar_lbl)

        brand = QLabel(__brand_name__)
        brand.setObjectName("BrandTitle")
        row1.addWidget(brand)
        row1.addSpacing(8)

        row1.addWidget(QLabel("项目:"))
        self.combo_project = ThemedComboBox()
        self.combo_project.setMinimumWidth(100)
        self.btn_new_proj = QPushButton("＋")
        self.btn_new_proj.setFixedWidth(32)
        self.btn_new_proj.setToolTip("新建项目")
        self.btn_del_proj = QPushButton("－")
        self.btn_del_proj.setFixedWidth(32)
        self.btn_del_proj.setToolTip("删除当前项目")
        row1.addWidget(self.combo_project)
        row1.addWidget(self.btn_new_proj)
        row1.addWidget(self.btn_del_proj)
        row1.addSpacing(4)

        row1.addWidget(QLabel("语言:"))
        self.combo_language = ThemedComboBox()
        self.combo_language.addItem("自动检测", "auto")
        self.combo_language.addItem("中文", "zh")
        self.combo_language.addItem("English", "en")
        self.combo_language.setMinimumWidth(86)
        row1.addWidget(self.combo_language)

        row1.addWidget(QLabel("识别:"))
        self.combo_asr_model = ThemedComboBox()
        self.combo_asr_model.addItem("自动 (Qwen3-0.6B)", "auto")
        self.combo_asr_model.addItem("Qwen3-ASR-0.6B", "qwen3_asr_0.6b")
        self.combo_asr_model.addItem("Qwen3-ASR-1.7B", "qwen3_asr_1.7b")
        self.combo_asr_model.addItem("FunASR (仅中文)", "funasr_asr")
        self.combo_asr_model.setMinimumWidth(142)
        row1.addWidget(self.combo_asr_model)

        row1.addStretch()

        self.btn_undo = QPushButton("↶")
        self.btn_undo.setFixedWidth(36)
        self.btn_undo.setToolTip("撤销上一步修改 (Ctrl+Z)")
        self.btn_undo.setShortcut(QKeySequence.StandardKey.Undo)
        self.btn_undo.setEnabled(False)
        self.btn_redo = QPushButton("↷")
        self.btn_redo.setFixedWidth(36)
        self.btn_redo.setToolTip("重做修改 (Ctrl+Y)")
        self.btn_redo.setShortcut(QKeySequence.StandardKey.Redo)
        self.btn_redo.setEnabled(False)
        self.undo_stack.canUndoChanged.connect(self.btn_undo.setEnabled)
        self.undo_stack.canRedoChanged.connect(self.btn_redo.setEnabled)
        self.btn_undo.clicked.connect(self.undo_stack.undo)
        self.btn_redo.clicked.connect(self.undo_stack.redo)

        self.btn_engine_settings = QPushButton("⚙ 引擎与导出")
        self.btn_engine_settings.setToolTip("打开二级设置：配置强制对齐引擎、GPU/CPU 设备、WAV 位深与 MP4 封装")
        self.btn_models = QPushButton("模型与缓存")
        self.btn_xiaolu_sync = QToolButton()
        self.btn_xiaolu_sync.setText("🔗 达芬奇联动")
        self.btn_xiaolu_sync.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.btn_xiaolu_sync.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
        self.btn_xiaolu_sync.setMenu(self._build_xiaolu_menu())
        self.btn_xiaolu_sync.setToolTip("与小鹿的妙妙工具箱 / DaVinci Resolve 项目联动、剧本库与自动回导")
        self.combo_theme = ThemedComboBox()
        for t_mode in THEME_ORDER:
            self.combo_theme.addItem(THEMES[t_mode].display_name, t_mode)
        self.combo_theme.setMinimumWidth(112)
        self.combo_theme.setToolTip("切换 纯净白 (浅色) / 曜石黑 (深色) / 浅樱粉 (粉色) 主题")

        row1.addWidget(self.btn_undo)
        row1.addWidget(self.btn_redo)
        row1.addWidget(self.btn_engine_settings)
        row1.addWidget(self.btn_models)
        row1.addWidget(self.btn_xiaolu_sync)
        row1.addWidget(self.combo_theme)
        h_lay.addLayout(row1)

        # --- Row 2: Output Dir + Export Scope + Panel Toggles + Single Primary Start CTA ---
        row2 = QHBoxLayout()
        row2.setSpacing(6)

        row2.addWidget(QLabel("导出:"))
        self.edit_out_dir = QLineEdit()
        self.edit_out_dir.setMinimumWidth(140)
        self.edit_out_dir.setPlaceholderText("默认输出到原视频同级「智能修正输出」文件夹（绝不覆盖已有文件）")
        self.btn_browse_out = QPushButton("浏览")

        self.combo_export_scope = ThemedComboBox()
        self.combo_export_scope.addItem("字幕 + 音频", "both")
        self.combo_export_scope.addItem("仅字幕 (SRT)", "srt_only")
        self.combo_export_scope.addItem("仅音频 (WAV)", "wav_only")

        self.btn_toggle_import = QPushButton("◧ 素材栏")
        self.btn_toggle_import.setObjectName("TogglePill")
        self.btn_toggle_import.setCheckable(True)
        self.btn_toggle_import.setChecked(bool(self.store.preferences.get("show_import_panel", True)))
        self.btn_toggle_import.setToolTip("快速展开或收起左侧素材导入与队列栏，给波形和字幕留出更多空间")

        self.btn_toggle_template = QPushButton("◨ 排版栏")
        self.btn_toggle_template.setObjectName("TogglePill")
        self.btn_toggle_template.setCheckable(True)
        self.btn_toggle_template.setChecked(bool(self.store.preferences.get("show_template_panel", True)))
        self.btn_toggle_template.setToolTip("快速展开或收起右侧字幕模板与规则栏，切换专注精修视野")

        self.combo_run_scope = ThemedComboBox()
        self.combo_run_scope.addItem("当前集", "current")
        self.combo_run_scope.addItem("批量全部", "batch")

        self.btn_start = QPushButton("✦ 开始处理")
        self.btn_start.setObjectName("PrimaryButton")

        self.btn_stage_actions = QToolButton()
        self.btn_stage_actions.setText("高级单步 ▾")
        self.btn_stage_actions.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        stage_menu = QMenu(self)
        self.act_asr_only = QAction("1. 仅运行字幕识别 (Stage 2)", self)
        self.act_script_match = QAction("2. 仅重新文稿匹配 (复用 ASR)", self)
        self.act_align_only = QAction("3. 仅重新强制对齐与排版 (Stage 3)", self)
        self.act_relayout_only = QAction("4. 仅重新字幕排版 (复用对齐)", self)
        self.act_relevel_only = QAction("5. 仅重新音量均衡 (复用字幕)", self)
        self.act_reexport = QAction("6. 重新导出当前集结果", self)
        self.act_force_full = QAction("7. 忽略缓存强制完整重跑", self)
        for act in (
            self.act_asr_only,
            self.act_script_match,
            self.act_align_only,
            self.act_relayout_only,
            self.act_relevel_only,
            self.act_reexport,
            self.act_force_full,
        ):
            stage_menu.addAction(act)
        stage_menu.addSeparator()
        stage_menu.addAction("批量任务中心", self._open_job_center)
        stage_menu.addAction("字幕整体偏移", self._shift_all_cues)
        stage_menu.addAction("打开视频预览", self._open_video_preview)
        stage_menu.addAction("本集区间音量 / 字词定位", self._edit_gain_ranges)
        stage_menu.addAction("导入音频模板", lambda: self._transfer_audio(False))
        stage_menu.addAction("导出音频模板", lambda: self._transfer_audio(True))
        stage_menu.addAction("检查软件更新", lambda: self.release_checker.check(True))
        self.btn_stage_actions.setMenu(stage_menu)

        self.btn_cancel = QPushButton("取消")
        self.btn_cancel.setObjectName("DangerButton")
        self.btn_cancel.setEnabled(False)
        self.btn_open_out = QPushButton("打开目录")

        row2.addWidget(self.edit_out_dir, 1)
        row2.addWidget(self.btn_browse_out)
        row2.addWidget(self.combo_export_scope)
        row2.addWidget(self.btn_toggle_import)
        row2.addWidget(self.btn_toggle_template)
        row2.addWidget(self.combo_run_scope)
        row2.addWidget(self.btn_start)
        row2.addWidget(self.btn_stage_actions)
        row2.addWidget(self.btn_cancel)
        row2.addWidget(self.btn_open_out)
        h_lay.addLayout(row2)

        # --- Row 3: Compact 3-Stage Workflow Status Strip ---
        row3 = QHBoxLayout()
        row3.setSpacing(8)
        self.lbl_stage1 = QLabel("① 导入素材：等待导入粗剪视频")
        self.lbl_stage2 = QLabel("② 字幕识别：语言 - · 模型 - · 对白 0 条 · 异常 0 项")
        self.lbl_stage3 = QLabel("③ 精修导出：等待对齐、排版与音量均衡")
        for lbl in (self.lbl_stage1, self.lbl_stage2, self.lbl_stage3):
            lbl.setObjectName("PillBadge")
            lbl.setMinimumWidth(90)
            lbl.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
            row3.addWidget(lbl, 1)
        h_lay.addLayout(row3)

        return header

    def _build_central(self) -> None:
        self.central_canvas = AuroraCanvasWidget()
        root_lay = QVBoxLayout(self.central_canvas)
        root_lay.setContentsMargins(12, 10, 12, 8)
        root_lay.setSpacing(8)

        root_lay.addWidget(self._build_header_bar())

        # Main 3-column horizontal splitter (Left & Right can be toggled cleanly via header pills)
        self.main_split = QSplitter(Qt.Orientation.Horizontal)
        self.main_split.setChildrenCollapsible(False)

        self.import_panel = ImportBatchPanel()
        self.import_panel.setMinimumWidth(290)

        center_container = QWidget()
        center_container.setObjectName("TransparentContainer")
        center_lay = QVBoxLayout(center_container)
        center_lay.setContentsMargins(0, 0, 0, 0)
        center_lay.setSpacing(8)

        self.audio_panel = AudioPanel()
        self.center_split = QSplitter(Qt.Orientation.Vertical)
        self.center_split.setChildrenCollapsible(False)
        self.waveform_widget = WaveformTimelineWidget()
        self.subtitle_editor = SubtitleEditorPanel()
        self.anomaly_log_panel = AnomalyAndLogPanel(embedded=True)
        self.anomaly_log_panel.recheckRequested.connect(self._recheck_current)

        self.center_bottom_tabs = QTabWidget()
        self.center_bottom_tabs.addTab(self.subtitle_editor, "字幕校对编辑 (0)")
        self.center_bottom_tabs.addTab(self.anomaly_log_panel.anom_page, "异常检查 (0)")
        self.center_bottom_tabs.addTab(self.anomaly_log_panel.log_page, "运行日志")

        self.center_split.addWidget(self.waveform_widget)
        self.center_split.addWidget(self.center_bottom_tabs)
        self.center_split.setStretchFactor(0, 3)
        self.center_split.setStretchFactor(1, 5)
        self.center_split.setSizes([235, 395])

        center_lay.addWidget(self.audio_panel, 0)
        center_lay.addWidget(self.center_split, 1)

        self.template_panel = TemplateSettingsPanel(self.store)
        self.template_panel.setMinimumWidth(345)

        self.main_split.addWidget(self.import_panel)
        self.main_split.addWidget(center_container)
        self.main_split.addWidget(self.template_panel)
        self.main_split.setSizes([315, 860, 365])

        self.import_panel.setVisible(self.btn_toggle_import.isChecked())
        self.template_panel.setVisible(self.btn_toggle_template.isChecked())

        root_lay.addWidget(self.main_split, 1)
        self.setCentralWidget(self.central_canvas)

    def _build_statusbar(self) -> None:
        sb = self.statusBar()
        self.lbl_status = QLabel("就绪：拖入粗剪视频与剪映 SRT 字幕即可开始智能修正")
        self.progress_bar = QProgressBar()
        self.progress_bar.setMaximumWidth(280)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        sb.addWidget(self.lbl_status, 1)
        sb.addPermanentWidget(self.progress_bar)

    def _connect_signals(self) -> None:
        self.combo_project.currentIndexChanged.connect(self._on_project_switched)
        self.btn_new_proj.clicked.connect(self._create_project)
        self.btn_del_proj.clicked.connect(self._delete_project)
        self.combo_language.currentIndexChanged.connect(self._on_language_changed)
        self.combo_asr_model.currentIndexChanged.connect(self._on_asr_model_changed)
        self.combo_aligner.currentIndexChanged.connect(self._save_project_settings)
        self.combo_device.currentIndexChanged.connect(self._save_project_settings)
        self.btn_engine_settings.clicked.connect(self._open_engine_settings)
        self.btn_models.clicked.connect(self._open_model_manager)
        self.combo_theme.currentIndexChanged.connect(self._on_theme_combo_changed)
        self.btn_toggle_import.toggled.connect(lambda checked: self._toggle_side_panel("import", checked))
        self.btn_toggle_template.toggled.connect(lambda checked: self._toggle_side_panel("template", checked))
        self.anomaly_log_panel.anomaliesCountChanged.connect(
            lambda count: self.center_bottom_tabs.setTabText(1, f"异常检查 ({count})")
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

        self.import_panel.filesImported.connect(self.import_paths)
        self.import_panel.episodeSelected.connect(self._on_episode_selected)
        self.import_panel.audioTrackChanged.connect(self._on_audio_track_changed)
        self.import_panel.srtBound.connect(self._on_srt_bound)
        self.import_panel.scriptBound.connect(self._on_script_bound)
        self.import_panel.taskModeChanged.connect(self._on_task_mode_changed)
        self.import_panel.removeEpisodeRequested.connect(self._on_remove_episode)
        self.import_panel.extractScriptRequested.connect(self._open_script_extractor)

        self.template_panel.templateChanged.connect(self._on_template_changed)
        self.template_panel.batchModeChanged.connect(self._on_batch_mode_changed)
        self.template_panel.btn_preset_916.clicked.connect(self._on_user_preset_clicked)
        self.template_panel.btn_preset_169.clicked.connect(self._on_user_preset_clicked)
        self.template_panel.btn_preset_en.clicked.connect(self._on_user_preset_clicked)

        self.audio_panel.configChanged.connect(self._on_audio_cfg_changed)
        self.audio_panel.relevelRequested.connect(self._relevel_current_audio)
        self.audio_panel.playheadUpdated.connect(self._on_playhead_moved)
        self.audio_panel.playheadScrubbed.connect(self._on_playhead_moved)

        self.waveform_widget.canvas.playheadSeeked.connect(self._on_canvas_playhead_seeked)
        self.waveform_widget.canvas.playheadScrubbed.connect(self._on_canvas_playhead_scrubbed)
        self.waveform_widget.canvas.playheadScrubEnded.connect(self._on_canvas_playhead_scrub_ended)
        self.waveform_widget.canvas.cueSelected.connect(self._on_canvas_cue_selected)
        self.waveform_widget.canvas.cuesEdited.connect(self._on_cues_edited)
        self.waveform_widget.canvas.manualPointsEdited.connect(self._on_manual_points_edited)

        self.subtitle_editor.cueSelected.connect(self._on_table_cue_selected)
        self.subtitle_editor.cuesEdited.connect(self._on_cues_edited)
        self.subtitle_editor.relayoutRequested.connect(self._relayout_current_subtitles)

        self.anomaly_log_panel.anomalyClicked.connect(self._on_anomaly_clicked)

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
        if self._session_project:
            from drama_studio.queue_session import save_session
            save_session(self.store.base_dir, self._session_project, self.tasks, self.current_task_id)

    def _save_edit_state(self, tid):
        from drama_studio.queue_session import save_edit_state
        task = next((t for t in self.tasks if t.task_id == tid), None)
        res = self.results.get(tid)
        if task and res and self._session_project:
            try:
                save_edit_state(self.store.base_dir, self._session_project, task, res)
            except (OSError, ValueError, TypeError) as exc:
                self.anomaly_log_panel.append_log(f"当前编辑结果暂未保存 · {exc}")

    def _restore_queue(self):
        pid = self.store.active_project_id
        if self._session_project == pid:
            return
        self._save_queue()
        from drama_studio.queue_session import load_session
        try:
            self.tasks, self.current_task_id = load_session(self.store.base_dir, pid)
        except (OSError, ValueError, TypeError) as exc:
            self.anomaly_log_panel.append_log(f"工作队列读取失败：{exc}")
            self.tasks, self.current_task_id = [], ""
        self._session_project = pid
        self.results.clear()
        self.undo_stack.clear()
        self.import_panel.set_tasks(self.tasks, self.current_task_id)
        if self.current_task_id:
            self._on_episode_selected(self.current_task_id)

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

            settings = self._engine_settings_dlg
            settings.combo_profile.setCurrentIndex(max(0, settings.combo_profile.findData(proj.alignment_config.resource_mode)))
            threshold = proj.alignment_config.min_script_match_confidence
            if settings.combo_match.findData(threshold) < 0:
                settings.combo_match.addItem(f"自定义 {threshold:g}", threshold)
            settings.combo_match.setCurrentIndex(settings.combo_match.findData(threshold))
            settings.terms.setText("，".join(proj.alignment_config.protected_terms))
            a_idx = self.combo_aligner.findData(proj.alignment_config.backend)
            if a_idx >= 0:
                self.combo_aligner.setCurrentIndex(a_idx)
            d_idx = self.combo_device.findData(proj.alignment_config.device)
            if d_idx >= 0:
                self.combo_device.setCurrentIndex(d_idx)

            self.edit_out_dir.blockSignals(True)
            self.edit_out_dir.setText(proj.export_config.output_dir)
            self.edit_out_dir.blockSignals(False)
            self.chk_mux_mp4.blockSignals(True)
            self.chk_mux_mp4.setChecked(proj.export_config.export_muxed_mp4)
            self.chk_mux_mp4.blockSignals(False)
            b_idx = self.combo_bit_depth.findData(proj.export_config.wav_bit_depth)
            if b_idx >= 0:
                self.combo_bit_depth.setCurrentIndex(b_idx)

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
        proj.alignment_config.backend = self.combo_aligner.currentData() or "auto"
        proj.alignment_config.device = self.combo_device.currentData() or "auto"
        settings = self._engine_settings_dlg
        proj.alignment_config.resource_mode = settings.combo_profile.currentData() or "balanced"
        proj.alignment_config.min_script_match_confidence = settings.combo_match.currentData() or .54
        proj.alignment_config.protected_terms = [t.strip() for t in settings.terms.text().replace("，", ",").split(",") if t.strip()]
        proj.export_config.output_dir = self.edit_out_dir.text().strip()
        exp_scope = self.combo_export_scope.currentData() or "both"
        proj.export_config.export_srt = exp_scope in {"both", "srt_only"}
        proj.export_config.export_wav = exp_scope in {"both", "wav_only"}
        proj.export_config.export_muxed_mp4 = self.chk_mux_mp4.isChecked()
        proj.export_config.wav_bit_depth = self.combo_bit_depth.currentData() or 24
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
            target_tpl = proj.get_template_for_language(lang_sel)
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
                self.lbl_status.setText(f"⚠ {warn}")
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

    def import_paths(self, paths: list[str]) -> None:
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

        new_tasks, unmatched_srts = pair_media_files(paths)
        matched_scripts = assign_script_files_to_tasks(self.tasks, paths) if (not new_tasks and self.tasks) else 0

        if not new_tasks and docx_candidates:
            bound_cnt = self._auto_extract_and_bind_master_script(self.tasks) if self.tasks else 0
            if bound_cnt:
                self.import_panel.set_tasks(self.tasks, self.current_task_id)
                self._update_stage_strip()
                self.lbl_status.setText(f"已保存项目主剧本，并自动提取匹配 {bound_cnt} 集台词")
            else:
                self.lbl_status.setText(
                    f"已保存项目主剧本《{docx_candidates[0].name}》（拖入粗剪视频后自动拆集配对）"
                )
            self._save_queue()
            return

        if not new_tasks and (unmatched_srts or matched_scripts) and self.tasks:
            for srt_p in unmatched_srts:
                target = next((t for t in self.tasks if t.task_id == self.current_task_id), None)
                if target and not target.srt_path:
                    target.srt_path = srt_p
                    self.anomaly_log_panel.append_log(f"已将字幕 {Path(srt_p).name} 绑定到 {target.episode_label}")
                else:
                    unmatched = next((t for t in self.tasks if not t.srt_path), None)
                    if unmatched:
                        unmatched.srt_path = srt_p
            if matched_scripts:
                self.anomaly_log_panel.append_log(f"已自动匹配 {matched_scripts} 份台词文稿到剧集任务队列。")
            self.import_panel.set_tasks(self.tasks, self.current_task_id)
            self._save_queue()
            return

        if not new_tasks:
            QMessageBox.warning(
                self,
                "未识别到支持文件",
                "请拖入粗剪视频（MP4 / MOV / MKV 等）、剧本文稿 (.md/.txt) 或 SRT 字幕。",
            )
            return

        existing_videos = {Path(t.video_path).resolve() for t in self.tasks}
        added: list[EpisodeTask] = []
        for nt in new_tasks:
            rv = Path(nt.video_path).resolve()
            if rv not in existing_videos:
                self.tasks.append(nt)
                added.append(nt)
                existing_videos.add(rv)
            else:
                for ex in self.tasks:
                    if Path(ex.video_path).resolve() == rv:
                        if nt.srt_path and not ex.srt_path:
                            ex.srt_path = nt.srt_path
                        if nt.script_path and not ex.script_path:
                            ex.script_path = nt.script_path

        if added:
            disambiguate_episode_labels(self.tasks)
            if not self.current_task_id:
                self.current_task_id = added[0].task_id

        auto_bound = self._auto_extract_and_bind_master_script(self.tasks)
        self._save_queue()
        self.import_panel.set_tasks(self.tasks, self.current_task_id)
        if auto_bound:
            self.lbl_status.setText(f"已导入剧集，并自动从项目主剧本拆集配对 {auto_bound} 集台词")
        if len(self.tasks) > 1:
            idx_b = self.combo_run_scope.findData("batch")
            if idx_b >= 0 and len(added) > 1:
                self.combo_run_scope.setCurrentIndex(idx_b)
        self._update_stage_strip()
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
        if not cur_tpl.is_builtin or cur_tpl.language == "en":
            return
        target_aspect = "16:9" if info.orientation == Orientation.LANDSCAPE else "9:16"
        if cur_tpl.aspect_preset != target_aspect:
            self._suppress_project_template_save = True
            try:
                self.template_panel.apply_aspect_preset(target_aspect)
            finally:
                self._suppress_project_template_save = False
            self._auto_switched_aspect = True
            label = "横屏 16:9 (20字)" if target_aspect == "16:9" else "竖屏 9:16 (9字)"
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

    def _on_probe_failed(self, task_id: str, err: str) -> None:
        self.anomaly_log_panel.append_log(f"[检测失败] {err}")

    def _on_episode_selected(self, task_id: str) -> None:
        self.current_task_id = task_id
        task = next((t for t in self.tasks if t.task_id == task_id), None)
        if task is None:
            return
        project_audio = self.store.get_active_project().audio_config
        panel_cfg = self.audio_panel.current_config()
        panel_cfg.manual_points = deepcopy(task.local_manual_points if task.local_manual_points is not None
                                           else project_audio.manual_points)
        self.audio_panel.set_config(panel_cfg, emit_signal=False)
        if task_id not in self.results and self._session_project:
            from drama_studio.queue_session import load_edit_state
            try:
                saved = load_edit_state(self.store.base_dir, self._session_project, task)
                if saved:
                    self.results[task_id] = saved
                    task.media_info = saved.media_info
                    if not Path(saved.processed_wav_path).is_file():
                        self.anomaly_log_panel.append_log("已恢复字幕编辑，音频缓存需重新生成。")
            except (OSError, ValueError, TypeError, KeyError) as exc:
                self.anomaly_log_panel.append_log(f"读取本集编辑状态失败 · {exc}")
        if self._video_preview and self._video_preview.isVisible():
            self._video_preview.open_video(task.video_path)

        if not self.template_panel.chk_unified_batch.isChecked() and task.template_override:
            self.template_panel.set_template(task.template_override, emit_signal=False)
        else:
            self._sync_template_to_video_orientation(task)

        res = self.results.get(task_id)
        if res is not None:
            self._display_pipeline_result(res)
            self.template_panel.set_video_fps(res.media_info.fps if res.media_info else 25.0)
        else:
            self.import_panel.show_media_info(task.media_info)
            self.template_panel.set_video_fps(task.media_info.fps if task.media_info else 25.0)
            self.audio_panel.set_audio_sources("", "", None)
            self.waveform_widget.canvas.set_data(
                duration_ms=0,
                wf_times_ms=[],
                wf_before=[],
                wf_after=[],
                gain_times_ms=[],
                gain_db=[],
                vad_spans_ms=[],
                cues=[],
                anomalies=[],
                manual_points=[],
            )
            self.subtitle_editor.set_data([], self.template_panel.current_template())
            self.center_bottom_tabs.setTabText(0, "字幕校对编辑 (0)")
            self.anomaly_log_panel.set_anomalies([])
        self._update_stage_strip()

    def _on_audio_track_changed(self, task_id: str, audio_idx: int) -> None:
        task = next((t for t in self.tasks if t.task_id == task_id), None)
        if task:
            task.selected_audio_index = audio_idx
            if task.media_info:
                task.media_info.selected_audio_index = audio_idx

    def _on_srt_bound(self, task_id: str, srt_path: str) -> None:
        task = next((t for t in self.tasks if t.task_id == task_id), None)
        if task:
            task.srt_path = srt_path
            self.import_panel.set_tasks(self.tasks, task_id)
            self._update_stage_strip()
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
                    QMessageBox.information(self, "提示", "该视频文件名中未包含集数，请使用「全剧剧本/拆集」指定范围提取。")
                    return
                res = extract_script_episodes(saved, language=proj.script_extract_lang or "auto", episodes={ep},
                                              review_dir=self.store.project_scripts_dir(proj.project_id), excluded_voices=proj.excluded_script_voices)
                written = export_extracted_episodes(res, self.store.project_episodes_dir(proj.project_id))
                if ep in written:
                    task.script_path = str(written[ep])
                    self.import_panel.set_tasks(self.tasks, task_id)
                    self._update_stage_strip()
                    self.anomaly_log_panel.append_log(
                        f"已从全剧剧本提取并绑定：{written[ep].name} -> {task.episode_label}"
                    )
                    return
                QMessageBox.information(self, "分集提取", "指定集未提取到所选语言的对白，请打开原文对照。")
                return
            except Exception as exc:
                QMessageBox.warning(self, "剧本读取失败", str(exc))
                return
        task.script_path = script_path
        self.import_panel.set_tasks(self.tasks, task_id)
        self._update_stage_strip()
        self.anomaly_log_panel.append_log(f"已手动绑定台词文稿：{p.name} -> {task.episode_label}（保留已有 SRT）")

    def _on_task_mode_changed(self, task_id: str, mode_val: str) -> None:
        task = next((t for t in self.tasks if t.task_id == task_id), None)
        if task:
            task.task_mode = mode_val  # type: ignore[assignment]
            self.import_panel.set_tasks(self.tasks, task_id)
            self._update_stage_strip()
            self.anomaly_log_panel.append_log(
                f"已切换 {task.episode_label} 处理模式为：{task.resolve_effective_mode().label_zh}"
            )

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
            self.import_panel.show_media_info(None)
            self.template_panel.set_video_fps(25.0)
            self.audio_panel.set_audio_sources("", "", None)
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
    ) -> None:
        if self._master_future is not None and self._master_project == self.store.active_project_id:
            self._after_master = (self.store.active_project_id, batch, stage_action, force_recompute, task_ids)
            self.lbl_status.setText("正在核对项目剧本，配对完成后开始处理。")
            return
        if self._proc_worker is not None and self._proc_worker.isRunning():
            QMessageBox.information(self, "处理中", "后台任务正在运行，请等待完成或点击取消。")
            return
        if not self.tasks:
            QMessageBox.information(self, "请先导入文件", "请先拖入或导入粗剪视频（MP4/MOV/MKV 等）、可选文稿或 SRT。")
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
                tpl = global_tpl
            elif t.template_override:
                tpl = t.template_override
            elif global_tpl.is_builtin and global_tpl.language != "en" and t.media_info is not None:
                tpl = (
                    SubtitleTemplate.preset_landscape_16_9()
                    if t.media_info.orientation == Orientation.LANDSCAPE
                    else SubtitleTemplate.preset_portrait_9_16()
                )
            else:
                tpl = global_tpl
            acfg = deepcopy(t.audio_config_override or global_audio)
            acfg.gain_ranges = deepcopy(t.gain_ranges)
            if t.local_manual_points is not None:
                acfg.manual_points = deepcopy(t.local_manual_points)
            t.status = "pending"
            t.progress = 0.0
            jobs.append((t, deepcopy(tpl), deepcopy(acfg)))

        self._save_queue()
        self._run_project_id = proj.project_id
        self._run_resolve_id = proj.resolve_project_id
        self._run_completed_task_ids.clear()
        self._handled_missing_model_tasks.clear()
        self._last_prog_ui_ts = 0.0
        self._last_prog_pct = -1
        self._save_prefs_timer.stop()
        self.audio_panel.release_sources()
        self.import_panel.set_tasks(self.tasks, self.current_task_id)
        self.btn_start.setEnabled(False)
        self.btn_stage_actions.setEnabled(False)
        self.btn_cancel.setEnabled(True)
        self.progress_bar.setValue(0)

        cache_dir = Path(self.store.preferences["model_cache_dir"])
        work_root = Path(self.store.preferences.get("work_cache_dir") or default_work_cache_dir(self.store.base_dir))
        cache_max_mb = int(self.store.preferences.get("cache_max_size_mb", 4096))

        self._proc_worker = ProcessingWorker(
            jobs=jobs,
            alignment_cfg=proj.alignment_config,
            export_cfg=proj.export_config,
            resolve_project_id=proj.resolve_project_id,
            cache_dir=cache_dir,
            work_root=work_root,
            stage_action=stage_action,  # type: ignore[arg-type]
            force_recompute=force_recompute,
            templates_by_lang=proj.active_templates_by_lang,
            cache_max_size_mb=cache_max_mb,
        )
        self._proc_worker.taskProgress.connect(self._on_task_progress)
        self._proc_worker.taskCompleted.connect(self._on_worker_task_completed)
        self._proc_worker.missingModel.connect(self._on_missing_model)
        self._proc_worker.taskFailed.connect(self._on_task_failed)
        self._proc_worker.allFinished.connect(self._on_all_finished)
        self._proc_worker.logMessage.connect(self.anomaly_log_panel.append_log)
        self._proc_worker.start()

    def _cancel_processing(self) -> None:
        if self._proc_worker and self._proc_worker.isRunning():
            self._proc_worker.request_cancel()
            self.lbl_status.setText("正在取消后台任务...")

    def _on_task_progress(self, task_id: str, progress: float, msg: str) -> None:
        task = next((t for t in self.tasks if t.task_id == task_id), None)
        if task:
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
            if task is not None:
                self.import_panel.update_task_progress(task_id, task)

    def _on_worker_task_completed(self, task_id: str, result: PipelineResult) -> None:
        if self._session_project != self._run_project_id:
            return
        if not any(task.task_id == task_id for task in self.tasks):
            return
        self._on_task_completed(task_id, result)
        self._run_completed_task_ids.append(task_id)

    def _on_task_completed(self, task_id: str, result: PipelineResult) -> None:
        task = next((t for t in self.tasks if t.task_id == task_id), None)
        if task:
            blocked = result.delivery_qc.get("status") == "blocked"
            task.status = "error" if blocked else "done"
            task.status_message = "交付检查阻止，请检查本集质检报告" if blocked else "处理完成"
            task.error_message = task.status_message if blocked else ""
            task.progress = 1.0
            task.media_info = result.media_info
            self.import_panel.update_task_progress(task_id, task)
        self.results[task_id] = result
        self._save_edit_state(task_id)
        if task_id == self.current_task_id:
            self._display_pipeline_result(result)
        self._update_stage_strip()

        self._save_queue()

    def _on_missing_model(self, task_id: str, model_id: str, err: str) -> None:
        self._handled_missing_model_tasks.add(task_id)
        ans = QMessageBox.question(
            self,
            "需要下载 AI 语音/对齐模型",
            f"{err}\n\n是否立即打开「模型下载与缓存管理」下载 {model_id}？",
        )
        if ans == QMessageBox.StandardButton.Yes:
            self._open_model_manager(highlight_model_id=model_id)

    def _on_task_failed(self, task_id: str, err: str) -> None:
        task = next((t for t in self.tasks if t.task_id == task_id), None)
        if task:
            task.status = "error"
            task.error_message = err
            self.import_panel.update_task_progress(task_id, task)
        if task_id not in self._handled_missing_model_tasks:
            QMessageBox.warning(self, "处理异常", f"{task.episode_label if task else ''} 处理失败：\n{err}")

        self._save_queue()

    def _on_all_finished(self, cancelled: bool) -> None:
        self.btn_start.setEnabled(True)
        self.btn_stage_actions.setEnabled(True)
        self.btn_cancel.setEnabled(False)
        if cancelled:
            for t in self.tasks:
                if t.status in {"pending", "running"}:
                    t.status = "cancelled"
            self.import_panel.set_tasks(self.tasks, self.current_task_id)
            self.lbl_status.setText("任务已取消")
        else:
            self.progress_bar.setValue(100)
            self.lbl_status.setText("批次处理结束，请查看各集导出状态及质检结果")
            proj = self.store.get_active_project()
            if (proj.project_id, proj.resolve_project_id) == (self._run_project_id, self._run_resolve_id):
                self._maybe_push_outputs_to_xiaolu(self._run_completed_task_ids)
        QTimer.singleShot(0, self._apply_pending_handoffs)

    def _apply_pending_handoffs(self):
        if not self._deferred_handoffs and self._pending_resolve_sync is None:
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
        cur_task = next((t for t in self.tasks if t.task_id == self.current_task_id), None)
        if cur_task is None:
            self.lbl_stage1.setText("① 导入素材：等待导入粗剪视频")
            self.lbl_stage2.setText("② 字幕识别：语言 - · 模型 - · 对白 0 条 · 异常 0 项")
            self.lbl_stage3.setText("③ 精修导出：等待对齐、排版与音量均衡")
            return

        eff_mode = cur_task.resolve_effective_mode().label_zh
        assets = []
        if cur_task.script_path:
            assets.append("文稿")
        if cur_task.srt_path:
            assets.append("SRT")
        asset_note = "+".join(assets) if assets else "仅视频"
        self.lbl_stage1.setText(f"① 导入素材：{cur_task.episode_label} ({asset_note}) · 模式: {eff_mode}")

        res = self.results.get(cur_task.task_id)
        if res is None:
            lang_sel = self.combo_language.currentText()
            asr_sel = self.combo_asr_model.currentText()
            self.lbl_stage2.setText(f"② 字幕识别：预设语言 {lang_sel} · ASR {asr_sel} · 待执行")
            self.lbl_stage3.setText("③ 精修导出：自动对齐 · 排版 · 音量均衡 · 质检导出")
            return

        lang_disp = "English" if res.detected_language == "en" else "中文"
        asr_disp = res.asr_model_used or ("已有SRT" if res.task_mode_used == "srt_fix" else "-")
        match_part = ""
        if res.script_match_report:
            conf_pct = int(round(res.script_match_report.get("overall_confidence", 0.0) * 100))
            match_part = f" · 匹配 {conf_pct}%"
        self.lbl_stage2.setText(
            f"② 字幕识别：{lang_disp} · {asr_disp} · 对白 {len(res.processed_cues)} 条{match_part} · 异常 {len(res.anomalies)}"
        )

        sync_txt = "同步✓" if res.sync_verified else f"偏移{res.sync_diff_ms:+.0f}ms"
        cache_txt = f" · 缓存({len(res.cache_hits)})" if res.cache_hits else ""
        self.lbl_stage3.setText(
            f"③ 精修导出：{res.aligner_used} · {res.audio_report.before_lufs:.1f}→{res.audio_report.after_lufs:.1f} LUFS · {sync_txt}{cache_txt}"
        )

    def _display_pipeline_result(self, res: PipelineResult) -> None:
        self.import_panel.show_media_info(res.media_info, res.audio_report.risk_messages)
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
            target_tpl = proj.get_template_for_language(res.detected_language)
            self._suppress_project_template_save = True
            try:
                self.template_panel.set_template(target_tpl, emit_signal=False)
            finally:
                self._suppress_project_template_save = False
            cur_tpl = target_tpl

        if res.media_info.fps > 0:
            self.subtitle_editor.frame_rate = Fraction(res.media_info.fps_str or str(res.media_info.fps))
        self.subtitle_editor.set_data(res.processed_cues, cur_tpl)
        self.center_bottom_tabs.setTabText(0, f"字幕校对编辑 ({len(res.processed_cues)})")
        self.anomaly_log_panel.set_anomalies(workbench_issues(res), context=self.current_task_id)
        if res.processed_cues:
            sample = " ".join(c.raw_text for c in res.processed_cues[:3]).strip()
            self.template_panel.set_preview_sample_text(sample)
        self._update_stage_strip()

    @staticmethod
    def _preserve_pipeline_issues(items):
        return [a for a in items if (a.cue_index is None and a.anomaly_type.value != "uncovered_speech")
                or a.anomaly_type.value.startswith("script_")]

    def _recheck_current(self):
        res = self.results.get(self.current_task_id)
        if not res:
            return
        fresh = run_quality_checks(res.processed_cues, self.template_panel.current_template(), res.vad_spans_ms,
                                   self._get_cached_16k(res.extracted_wav_path), res.media_info.duration_ms)
        res.anomalies = self._preserve_pipeline_issues(res.anomalies) + fresh
        if res.exported_files and res.delivery_qc.get("status") != "pending":
            res.delivery_qc = verify_delivery(res, res.exported_files, self.store.get_active_project().export_config)
        self._save_edit_state(self.current_task_id)
        self.waveform_widget.canvas.anomalies = res.anomalies
        self.waveform_widget.canvas.update()
        self.anomaly_log_panel.set_anomalies(workbench_issues(res), context=self.current_task_id)
        self.lbl_status.setText(f"已按当前字幕和音轨重新检查，共 {len(res.anomalies)} 项提示。")

    def _on_cues_edited(self, description: str, before: list[SubtitleCue], after: list[SubtitleCue]) -> None:
        if self.current_task_id not in self.results:
            return
        tid = self.current_task_id
        previous = self.results[tid]
        check_source_order = not previous.text_integrity_ok
        order_issues = [a for a in previous.anomalies if a.anomaly_type == AnomalyType.TEXT_MISMATCH]

        def _apply(cues_snapshot: list[SubtitleCue]) -> None:

            res = self.results.get(tid)
            if res is None:
                return
            tpl = self.template_panel.current_template()
            cleaned = normalize_cues_for_resolve(deepcopy(cues_snapshot), min_gap_ms=1)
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
                res.text_integrity_ok, _ = verify_text_integrity(res.raw_cues, cleaned)
                audio_anom = [a for a in audio_anom if a.anomaly_type != AnomalyType.TEXT_MISMATCH]
                if not res.text_integrity_ok:
                    audio_anom.extend(order_issues)
            res.anomalies = audio_anom + sub_anom
            res.delivery_qc = {"status":"pending", "issues":[]}
            self._save_edit_state(tid)
            if tid == self.current_task_id:
                self.subtitle_editor.set_data(cleaned, tpl)
                self.center_bottom_tabs.setTabText(0, f"字幕校对编辑 ({len(cleaned)})")
                self.waveform_widget.canvas.set_cues(cleaned)
                self.waveform_widget.canvas.anomalies = res.anomalies
                self.waveform_widget.canvas.update()
                self.anomaly_log_panel.set_anomalies(workbench_issues(res), context=self.current_task_id)

        cmd = ReplaceCuesCommand(description, before, after, _apply)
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

    def _relayout_current_subtitles(self) -> None:
        res = self.results.get(self.current_task_id)
        if res is None or not res.processed_cues:
            return
        if self._relayout_worker is not None and self._relayout_worker.isRunning():
            return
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
        self._relayout_worker.failed.connect(lambda _tid, e: QMessageBox.warning(self, "重排失败", e))
        self._relayout_worker.start()

    def _on_relayout_done(self, task_id: str, before_cues: object, new_cues: object, a16: object) -> None:
        res = self.results.get(task_id)
        if res is None:
            return
        if res.extracted_wav_path and a16 is not None:
            self._audio_16k_cache[res.extracted_wav_path] = a16
        if task_id != self.current_task_id:
            return
        tpl = self.template_panel.current_template()
        self._on_cues_edited("按当前模板重新语义断句", before_cues, new_cues)
        self.lbl_status.setText(
            f"已按当前模板 ({tpl.max_chars_per_line}字/{tpl.max_lines}行) 重新断句，共 {len(new_cues)} 条。"
        )

    def _relevel_current_audio(self) -> None:
        res = self.results.get(self.current_task_id)
        if res is None or not res.extracted_wav_path:
            QMessageBox.information(self, "提示", "请先点击「开始处理」提取音轨后再重新应用音量均衡。")
            return
        if self._relevel_worker and self._relevel_worker.isRunning():
            return
        if not res.processed_wav_path:
            res.processed_wav_path = str(Path(res.extracted_wav_path).with_name(f"{res.episode_label}_relevel.wav"))

        self.audio_panel.release_sources()
        self.lbl_status.setText("正在按新参数与人工增益节点重新计算 48kHz 音频...")
        bit_depth = self.combo_bit_depth.currentData() or 24
        cfg = self.audio_panel.current_config()
        task = next((t for t in self.tasks if t.task_id == self.current_task_id), None)
        if task:
            cfg.gain_ranges = deepcopy(task.gain_ranges)
            if task.local_manual_points is not None:
                cfg.manual_points = deepcopy(task.local_manual_points)
        from drama_studio.queue_session import result_directory
        from drama_studio.cache import compute_media_fingerprint
        folder = result_directory(self.store.base_dir, self._session_project, self.current_task_id)
        edited_wav = folder / (compute_media_fingerprint(res.media_info.path) + "_人工混音.wav")
        self._relevel_worker = AudioRelevelWorker(
            task_id=self.current_task_id,
            extracted_wav_path=res.extracted_wav_path,
            output_wav_path=str(edited_wav),
            audio_cfg=cfg,
            cues=res.processed_cues,
            vad_spans_ms=res.vad_spans_ms,
            bit_depth=bit_depth,
        )
        self._relevel_worker.finishedOk.connect(self._on_relevel_done)
        self._relevel_worker.failed.connect(lambda _tid, e: QMessageBox.warning(self, "重算失败", e))
        self._relevel_worker.start()

    def _on_relevel_done(self, task_id: str, out) -> None:
        res = self.results.get(task_id)
        if res is None:
            return
        res.processed_wav_path = self._relevel_worker.output_wav_path
        res.delivery_qc = {"status":"pending", "issues":[]}
        res.audio_report = out.report
        res.waveform_before_peaks = out.waveform_before_peaks
        res.waveform_after_peaks = out.waveform_after_peaks
        res.gain_curve_times_ms = out.gain_curve_times_ms
        res.gain_curve_db = out.gain_curve_db
        self._save_edit_state(task_id)
        if task_id == self.current_task_id:
            self._display_pipeline_result(res)
        self.lbl_status.setText(f"音频均衡已更新：{out.report.before_lufs:.1f} → {out.report.after_lufs:.1f} LUFS")

    def _on_canvas_cue_selected(self, idx: int) -> None:
        self.subtitle_editor.select_cue_index(idx)
        res = self.results.get(self.current_task_id)
        if res and 0 <= idx < len(res.processed_cues):
            self.template_panel.set_preview_sample_text(res.processed_cues[idx].raw_text)

    def _on_table_cue_selected(self, idx: int) -> None:
        self.waveform_widget.canvas.set_selected_cue(idx)
        res = self.results.get(self.current_task_id)
        if res and 0 <= idx < len(res.processed_cues):
            cue = res.processed_cues[idx]
            self.waveform_widget.canvas.focus_time_ms(cue.start_ms)
            self.audio_panel.seek_to_ms(cue.start_ms)
            self.template_panel.set_preview_sample_text(cue.raw_text)

    def _on_anomaly_clicked(self, start_ms: int, cue_index: object) -> None:
        self.waveform_widget.canvas.focus_time_ms(start_ms)
        self.audio_panel.seek_to_ms(start_ms)
        if isinstance(cue_index, int) and cue_index >= 1:
            self.subtitle_editor.select_cue_index(cue_index - 1)
            self.waveform_widget.canvas.set_selected_cue(cue_index - 1)

    def _reexport_current(self) -> None:
        res = self.results.get(self.current_task_id)
        if res is None:
            QMessageBox.information(self, "提示", "当前集尚未处理完成。")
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
        if self._video_preview and self._video_preview.isVisible():
            self._video_preview.caption.setText(cues[hit_idx].effective_text if hit_idx >= 0 else "")
        if hit_idx >= 0 and hit_idx != self._last_scrub_cue_idx:
            self._last_scrub_cue_idx = hit_idx
            self.waveform_widget.canvas.set_selected_cue(hit_idx)
            self.subtitle_editor.select_cue_index(hit_idx)
            self._pending_preview_text = cues[hit_idx].raw_text
            if immediate:
                self._preview_sync_timer.stop()
                self._flush_preview_sample_text()
            else:
                self._preview_sync_timer.start()

    def _flush_preview_sample_text(self) -> None:
        if self._pending_preview_text:
            self.template_panel.set_preview_sample_text(self._pending_preview_text)

    def eventFilter(self, obj, event) -> bool:
        etype = event.type()
        if etype in (QEvent.Type.KeyPress, QEvent.Type.KeyRelease) and isinstance(event, QKeyEvent):
            key = event.key()
            if key in (Qt.Key.Key_Space, Qt.Key.Key_Left, Qt.Key.Key_Right):
                fw = QApplication.focusWidget()
                if fw is not None and fw.window() is not self:
                    return False
                if isinstance(fw, (QLineEdit, QPlainTextEdit, QTextEdit, QAbstractSpinBox)):
                    return False
                if self.subtitle_editor.table.state() == QAbstractItemView.State.EditingState:
                    return False
                if isinstance(fw, QComboBox) and fw.view() is not None and fw.view().isVisible():
                    return False

                if key == Qt.Key.Key_Space:
                    if etype == QEvent.Type.KeyPress and not event.isAutoRepeat():
                        self.audio_panel.toggle_play()
                    return True

                if key in (Qt.Key.Key_Left, Qt.Key.Key_Right) and not isinstance(fw, QComboBox):
                    if etype == QEvent.Type.KeyPress:
                        step = 2000 if (event.modifiers() & Qt.KeyboardModifier.ShiftModifier) else 500
                        delta = -step if key == Qt.Key.Key_Left else step
                        cur_ms = self.waveform_widget.canvas.playhead_ms
                        new_ms = max(0, cur_ms + delta)
                        self.audio_panel.scrub_to_ms(new_ms)
                        self.waveform_widget.canvas.focus_time_ms(new_ms)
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
        dlg = ModelManagerDialog(self.store, self, highlight_model_id=highlight_model_id)
        dlg.exec()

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
        if self._video_preview is None:
            self._video_preview = VideoPreview(self.audio_panel.player, self)
        self._video_preview.open_video(task.video_path)

    def _transfer_audio(self, save):
        from drama_studio.gui.presets import transfer
        cfg = transfer(self, "audio", self.audio_panel.current_config(), save=save)
        if cfg:
            self.audio_panel.set_config(cfg, emit_signal=True)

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
                    self.lbl_status.setText("已修改本集音量区间，点击「重新应用均衡曲线」试听。")
            self.undo_stack.push(ReplaceManualGainCommand("修改本集音量区间", task.gain_ranges, dlg.ranges, apply))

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
        self._engine_settings_dlg.exec()
        self._save_project_settings()

    def _refresh_engine_settings_summary(self) -> None:
        align_txt = self.combo_aligner.currentText().split("(")[0].strip()
        dev_txt = self.combo_device.currentText().split("(")[0].strip()
        bit_txt = f"{self.combo_bit_depth.currentData() or 24}-bit"
        mux_txt = " · 合成MP4" if self.chk_mux_mp4.isChecked() else ""
        self.btn_engine_settings.setToolTip(
            f"当前参数：对齐={align_txt} · 设备={dev_txt} · 音频={bit_txt}/48k{mux_txt}\n"
            "点击打开二级设置修改强制对齐引擎、计算设备与导出格式"
        )

    def _toggle_side_panel(self, which: str, visible: bool) -> None:
        if which == "import":
            self.import_panel.setVisible(visible)
            self.store.preferences["show_import_panel"] = visible
        elif which == "template":
            self.template_panel.setVisible(visible)
            self.store.preferences["show_template_panel"] = visible
        self.store.save_prefs()

    def closeEvent(self, event) -> None:
        from drama_studio.align.runtime import MODEL_POOL

        if self._save_prefs_timer.isActive():
            self._save_prefs_timer.stop()
            self._save_project_settings()
        self._preview_sync_timer.stop()
        self._xiaolu_poll_timer.stop()
        if self._xiaolu_server is not None:
            self._xiaolu_server.stop()

        workers = [self._proc_worker, *self._probe_workers, self._relevel_worker, self._relayout_worker]
        running = [worker for worker in workers if worker is not None and worker.isRunning()]
        if running:
            for worker in running:
                if worker is self._proc_worker:
                    worker.request_cancel()
                else:
                    worker.requestInterruption()
            self.lbl_status.setText("正在保存并等待后台任务退出…")
            event.ignore()
            QTimer.singleShot(250, self.close)
            return
        self._master_timer.stop()
        self._master_pool.shutdown(wait=False, cancel_futures=True)
        self._save_queue()
        app = QApplication.instance()
        if app is not None:
            app.removeEventFilter(self)
        self.audio_panel.release_sources()
        MODEL_POOL.unload_all()
        super().closeEvent(event)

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
        cur = str(self.store.preferences.get("xiaolu_projects_root", ""))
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
            root_hint = str(self.store.preferences.get("xiaolu_projects_root", ""))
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
            bound = assign_script_files_to_tasks(self.tasks, md_files)
            self.import_panel.set_tasks(self.tasks, self.current_task_id)
            self._update_stage_strip()
            self.lbl_status.setText(f"已完成剧本拆集，自动配对 {bound} 集台词文稿")
        self._refresh_master_script_badge()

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
        bound = assign_script_files_to_tasks(unbound, files) if files else 0
        if bound:
            self._save_queue()
        return bound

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
            bound = assign_script_files_to_tasks(free, files) if files else 0
            self.import_panel.set_tasks(self.tasks, self.current_task_id)
            self._save_queue()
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

        if self._proc_worker and self._proc_worker.isRunning():
            self._pending_resolve_sync = (ctx.project_name, ctx.project_dir, ctx.project_id)
            self.lbl_status.setText(f"检测到达芬奇切换为「{ctx.project_name}」，将在当前任务完成后自动切换项目")
            return
        self._sync_to_resolve_project(ctx.project_name, ctx.project_dir, ctx.project_id)

    def _sync_to_resolve_project(self, project_name: str, project_dir: str, resolve_id: str) -> None:
        self._last_synced_resolve_project = project_name.strip()
        root_hint = str(self.store.preferences.get("xiaolu_projects_root", ""))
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
        root_hint = str(self.store.preferences.get("xiaolu_projects_root", ""))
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
        cur = self.store.get_active_project()
        if cur.resolve_project_id != resolve_id:
            if self._proc_worker and self._proc_worker.isRunning():
                self._deferred_handoffs.append(dict(payload))
                self.lbl_status.setText(f"已暂存《{proj_name}》的联动请求，当前批次结束后接收。")
                return
            self.audio_panel.release_sources()
            self._sync_to_resolve_project(proj_name, ws_dir, resolve_id)

        if aspect_hint in {"9:16", "16:9"}:
            cur_tpl = self.template_panel.current_template()
            if cur_tpl.is_builtin and cur_tpl.language != "en" and cur_tpl.aspect_preset != aspect_hint:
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

        if self.isMinimized():
            self.showNormal()
        self.raise_()
        self.activateWindow()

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
                   and self.results[tid].delivery_qc.get("status") in {"blocked", "pending"}}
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
        def _worker() -> None:
            from drama_studio.bridge.receipts import deliver_files
            try:
                ok, msg = deliver_files(self.store.base_dir / "bridge", proj_name, resolve_id, sync_files)
            except (OSError, RuntimeError, ValueError) as exc:
                ok, msg = False, str(exc)
            self._xiaoluOutputNotifyDone.emit(ok, msg)

        threading.Thread(target=_worker, daemon=True, name="PushOutputsToXiaolu").start()

    def _on_xiaolu_output_notify_done(self, ok: bool, msg: str) -> None:
        prefix = "达芬奇回导成功" if ok else "达芬奇回导提示"
        self.anomaly_log_panel.append_log(f"[{prefix}] {msg}")
        if ok:
            self.lbl_status.setText(f"已完成处理与导出 · {msg}")
