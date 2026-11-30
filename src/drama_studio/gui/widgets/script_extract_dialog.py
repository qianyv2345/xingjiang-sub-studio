"""Master script library & episode extraction dialog (.docx/.md/.txt -> 第N集.md)."""

from __future__ import annotations

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from functools import partial

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QRadioButton,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from drama_studio.gui.widgets.script_review_dialog import ScriptReviewDialog
from drama_studio.bridge.xiaolu_bridge import discover_project_workspace_and_script
from drama_studio.config import ConfigStore
from drama_studio.gui.theme import get_palette
from drama_studio.gui.widgets.themed_controls import ThemedComboBox, apply_win11_dwm_chrome
from drama_studio.media.pairing import extract_episode_number
from drama_studio.models import EpisodeTask
from drama_studio.nlp.script_extractor import (
    ScriptExtractionResult,
    export_extracted_episodes,
    extract_script_episodes,
)


class ScriptExtractDialog(QDialog):
    """Persist per-project master script (.docx) and extract selected episode ranges."""

    def __init__(
        self,
        store: ConfigStore,
        tasks: list[EpisodeTask],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.store = store
        self.tasks = list(tasks)
        self.proj = store.get_active_project()
        self._last_result: ScriptExtractionResult | None = None
        self.exported_paths: dict[int, Path] = {}
        self.apply_binding_requested: bool = False

        self.setWindowTitle(f"全剧剧本库与分集提取 · {self.proj.project_name}")
        self.resize(1040, 660)
        self.setMinimumSize(860, 540)

        self._queue_episodes = sorted(
            {
                ep
                for t in self.tasks
                for ep in [extract_episode_number(Path(t.video_path).stem)]
                if ep is not None
            }
        )

        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="script-preview")
        self._future = None
        self._generation = 0
        self._timer = QTimer(self)
        self._timer.setInterval(70)
        self._timer.timeout.connect(self._poll_preview)
        self.finished.connect(lambda _: self._pool.shutdown(wait=False, cancel_futures=True))
        self._build_ui()
        pal = get_palette(self.store.preferences.get("theme_mode", "light"))
        apply_win11_dwm_chrome(
            self,
            border_hex=pal.line,
            is_dark=pal.is_dark,
            round_corners=True,
            caption_hex=pal.header_bg,
            text_hex=pal.text,
        )
        self._bootstrap_initial_script()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(10)

        info_card = QFrame()
        info_card.setObjectName("card")
        form = QFormLayout(info_card)
        form.setContentsMargins(14, 12, 14, 12)
        form.setSpacing(8)

        # Row 1: saved master script path
        script_row = QHBoxLayout()
        script_row.setSpacing(6)
        self.edit_script = QLineEdit()
        self.edit_script.setReadOnly(True)
        self.edit_script.setPlaceholderText("尚未绑定本项目主剧本 (.docx/.md/.txt)，点击右侧导入并永久保存...")
        btn_pick_script = QPushButton("选择/更换剧本 (.docx)")
        btn_pick_script.clicked.connect(self._browse_and_save_script)
        btn_auto_find = QPushButton("从项目目录查找")
        btn_auto_find.clicked.connect(self._auto_discover_script)
        script_row.addWidget(self.edit_script, 1)
        script_row.addWidget(btn_pick_script)
        script_row.addWidget(btn_auto_find)
        form.addRow("当前项目主剧本:", script_row)

        # Row 2: extraction language + output dir
        opt_row = QHBoxLayout()
        opt_row.setSpacing(10)
        self.combo_lang = ThemedComboBox()
        self.combo_lang.addItem("自动识别 (国内取中文 / 海外仅英文)", "auto")
        self.combo_lang.addItem("仅提取中文对白", "zh")
        self.combo_lang.addItem("仅提取英文对白 (海外剧本)", "en")
        lang_idx = self.combo_lang.findData(self.proj.script_extract_lang or "auto")
        self.combo_lang.setCurrentIndex(max(0, lang_idx))
        self.combo_lang.currentIndexChanged.connect(self._on_options_changed)

        self.edit_out_dir = QLineEdit(str(self.store.project_episodes_dir(self.proj.project_id)))
        btn_out_dir = QPushButton("浏览...")
        btn_out_dir.clicked.connect(self._browse_out_dir)

        opt_row.addWidget(self.combo_lang)
        opt_row.addWidget(QLabel("输出目录:"))
        opt_row.addWidget(self.edit_out_dir, 1)
        opt_row.addWidget(btn_out_dir)
        form.addRow("提取模式与目录:", opt_row)

        # Row 3: episode range mode
        range_row = QHBoxLayout()
        range_row.setSpacing(10)
        self.mode_group = QButtonGroup(self)

        self.rb_queue = QRadioButton()
        if self._queue_episodes:
            preview_txt = (
                f"第{self._queue_episodes[0]}~{self._queue_episodes[-1]}集"
                if len(self._queue_episodes) > 1
                else f"第{self._queue_episodes[0]}集"
            )
            self.rb_queue.setText(f"仅当前队列所需 ({preview_txt}, 共{len(self._queue_episodes)}集)")
        else:
            self.rb_queue.setText("仅当前队列所需 (暂无视频)")
            self.rb_queue.setEnabled(False)

        self.rb_range = QRadioButton("指定集数范围:")
        self.spin_from = QSpinBox()
        self.spin_from.setRange(1, 9999)
        self.spin_from.setValue(self._queue_episodes[0] if self._queue_episodes else 1)
        self.spin_from.setPrefix("第")
        self.spin_from.setSuffix("集")

        self.spin_to = QSpinBox()
        self.spin_to.setRange(1, 9999)
        self.spin_to.setValue(self._queue_episodes[-1] if self._queue_episodes else 10)
        self.spin_to.setPrefix("至 第")
        self.spin_to.setSuffix("集")

        self.rb_all = QRadioButton("全部集数")

        self.mode_group.addButton(self.rb_queue)
        self.mode_group.addButton(self.rb_range)
        self.mode_group.addButton(self.rb_all)
        if self._queue_episodes:
            self.rb_queue.setChecked(True)
        else:
            self.rb_range.setChecked(True)

        for rb in (self.rb_queue, self.rb_range, self.rb_all):
            rb.toggled.connect(self._on_range_mode_changed)
        self.spin_from.valueChanged.connect(self._on_options_changed)
        self.spin_to.valueChanged.connect(self._on_options_changed)

        btn_refresh = QPushButton("刷新预览")
        btn_refresh.clicked.connect(self._run_preview)

        range_row.addWidget(self.rb_queue)
        range_row.addWidget(self.rb_range)
        range_row.addWidget(self.spin_from)
        range_row.addWidget(self.spin_to)
        range_row.addWidget(self.rb_all)
        range_row.addStretch(1)
        range_row.addWidget(btn_refresh)
        form.addRow("提取集数范围:", range_row)

        options = QHBoxLayout()
        self.voice_boxes = {}
        for key, text in (("narration", "旁白"), ("inner", "内心独白 / OS"), ("offscreen", "电话 / 画外音")):
            box = QCheckBox(text)
            box.setChecked(key not in self.proj.excluded_script_voices)
            box.toggled.connect(self._on_options_changed)
            self.voice_boxes[key] = box
            options.addWidget(box)
        self.review_button = QPushButton("原文对照与校订")
        self.review_button.clicked.connect(self._open_review)
        options.addWidget(self.review_button)
        form.addRow("提取声音类型", options)
        root.addWidget(info_card)

        self.lbl_summary = QLabel("请选择或导入全剧剧本 (.docx)，同一项目下次打开会自动记忆。")
        self.lbl_summary.setWordWrap(True)
        root.addWidget(self.lbl_summary)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        self.ep_list = QListWidget()
        self.ep_list.setMinimumWidth(230)
        self.ep_list.currentRowChanged.connect(self._on_episode_row_changed)

        self.preview_edit = QPlainTextEdit()
        self.preview_edit.setReadOnly(True)
        self.preview_edit.setPlaceholderText("此处预览清理后的纯净台词（已去除说话人、△动作、纯标点与舞台提示）...")

        splitter.addWidget(self.ep_list)
        splitter.addWidget(self.preview_edit)
        splitter.setStretchFactor(0, 2)
        splitter.setStretchFactor(1, 5)
        root.addWidget(splitter, 1)

        self.lbl_warnings = QLabel("")
        self.lbl_warnings.setWordWrap(True)
        self.lbl_warnings.setVisible(False)
        root.addWidget(self.lbl_warnings)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        btn_row.addStretch(1)
        self.btn_export_only = QPushButton("仅导出 .md 文件")
        self.btn_export_only.clicked.connect(lambda: self._execute_export(bind_to_tasks=False))
        self.btn_export_bind = QPushButton("提取并自动配对到当前队列")
        self.btn_export_bind.setObjectName("primaryButton")
        self.btn_export_bind.setEnabled(bool(self.tasks))
        self.btn_export_bind.clicked.connect(lambda: self._execute_export(bind_to_tasks=True))
        btn_close = QPushButton("关闭")
        btn_close.clicked.connect(self.reject)
        btn_row.addWidget(self.btn_export_only)
        btn_row.addWidget(self.btn_export_bind)
        btn_row.addWidget(btn_close)
        root.addLayout(btn_row)

        self._on_range_mode_changed()

    def _on_range_mode_changed(self) -> None:
        is_range = self.rb_range.isChecked()
        self.spin_from.setEnabled(is_range)
        self.spin_to.setEnabled(is_range)
        self._on_options_changed()

    def _on_options_changed(self) -> None:
        if self.edit_script.text().strip():
            self._run_preview()

    def _bootstrap_initial_script(self) -> None:
        saved = self.proj.master_script_saved_path
        src = self.proj.master_script_source
        chosen = ""
        if src and Path(src).is_file():
            chosen = src
        elif saved and Path(saved).is_file():
            chosen = saved
        else:
            root_hint = str(self.store.preferences.get("xiaolu_projects_root", ""))
            ws, found = discover_project_workspace_and_script(
                self.proj.resolve_project_name or self.proj.project_name,
                projects_root=root_hint,
                hint_dir=self.proj.workspace_dir,
            )
            if ws and not self.proj.workspace_dir:
                self.proj.workspace_dir = ws
            if found:
                persisted = self.store.save_project_master_script(self.proj.project_id, found)
                chosen = str(persisted)

        if chosen:
            self.edit_script.setText(chosen)
            self._run_preview(initial=True)

    def _browse_and_save_script(self) -> None:
        start_dir = self.proj.workspace_dir or str(self.store.preferences.get("xiaolu_projects_root", ""))
        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择项目全剧剧本 (Word / PDF / 文本)",
            start_dir,
            "剧本文件 (*.docx *.doc *.pdf *.md *.txt *.fountain);;Word 剧本 (*.docx);;所有文件 (*.*)",
        )
        if not path:
            return
        try:
            persisted = self.store.save_project_master_script(self.proj.project_id, path)
            self.edit_script.setText(self.store.current_master_script(self.proj))
            self._run_preview(initial=True)
        except Exception as exc:
            QMessageBox.warning(self, "保存剧本失败", str(exc))

    def _auto_discover_script(self) -> None:
        root_hint = str(self.store.preferences.get("xiaolu_projects_root", ""))
        ws, found = discover_project_workspace_and_script(
            self.proj.resolve_project_name or self.proj.project_name,
            projects_root=root_hint,
            hint_dir=self.proj.workspace_dir,
        )
        if not found:
            QMessageBox.information(
                self,
                "未自动找到剧本",
                f"未在「{ws or root_hint}」找到匹配的 .docx 剧本文件，请点击「选择/更换剧本」手动导入。",
            )
            return
        persisted = self.store.save_project_master_script(self.proj.project_id, found)
        self.edit_script.setText(self.store.current_master_script(self.proj))
        self._run_preview(initial=True)

    def _browse_out_dir(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "选择拆集 .md 输出目录", self.edit_out_dir.text())
        if folder:
            self.edit_out_dir.setText(folder)

    def _run_preview(self, *, initial: bool = False) -> None:
        script_path = self.edit_script.text().strip()
        self._generation += 1
        self._last_result = None
        self.ep_list.clear()
        self.preview_edit.clear()
        self.lbl_warnings.hide()
        if not script_path or not Path(script_path).is_file():
            self.lbl_summary.setText("请选择可读取的剧本文件。")
            return
        lang_mode = str(self.combo_lang.currentData() or "auto")
        start_ep: int | None = None
        end_ep: int | None = None
        ep_set: list[int] | None = None

        if self.rb_queue.isChecked() and self._queue_episodes:
            ep_set = list(self._queue_episodes)
        elif self.rb_range.isChecked() and not initial:
            lo = min(self.spin_from.value(), self.spin_to.value())
            hi = max(self.spin_from.value(), self.spin_to.value())
            start_ep, end_ep = lo, hi

        excluded = [k for k, box in self.voice_boxes.items() if not box.isChecked()]
        call = partial(extract_script_episodes, script_path, language=lang_mode, start_episode=start_ep,
                       end_episode=end_ep, episodes=ep_set, excluded_voices=excluded,
                       review_dir=self.store.project_scripts_dir(self.proj.project_id))
        if self._future is not None:
            self._future.cancel()
        if Path(script_path).stat().st_size >= 32768 or Path(script_path).suffix.lower() in {".doc", ".pdf"}:
            self.lbl_summary.setText("正在读取剧本并核对原文…")
            self._future = self._pool.submit(call)
            self._pending = self._generation, initial
            self._timer.start()
            return
        try:
            self._display_preview(call(), initial)
        except Exception as exc:
            self.lbl_summary.setText(f"解析剧本失败：{exc}")

    def _poll_preview(self):
        future = self._future
        if future is None or not future.done():
            return
        self._timer.stop()
        self._future = None
        generation, initial = self._pending
        if generation != self._generation:
            return
        try:
            self._display_preview(future.result(), initial)
        except Exception as exc:
            self.lbl_summary.setText(f"解析剧本失败：{exc}")

    def _display_preview(self, res, initial):
        if initial and res.available_episodes:
            min_ep, max_ep = res.available_episodes[0], res.available_episodes[-1]
            self.spin_from.blockSignals(True)
            self.spin_to.blockSignals(True)
            self.spin_from.setRange(min_ep, max_ep)
            self.spin_to.setRange(min_ep, max_ep)
            if self._queue_episodes:
                self.spin_from.setValue(max(min_ep, self._queue_episodes[0]))
                self.spin_to.setValue(min(max_ep, self._queue_episodes[-1]))
            else:
                self.spin_from.setValue(min_ep)
                self.spin_to.setValue(min(max_ep, min_ep + 9))
            self.spin_from.blockSignals(False)
            self.spin_to.blockSignals(False)
            if self.rb_range.isChecked():
                lo, hi = self.spin_from.value(), self.spin_to.value()
                res.episodes = {ep: v for ep, v in res.episodes.items() if lo <= ep <= hi}

        self._last_result = res
        self.ep_list.clear()
        self.preview_edit.clear()

        fmt_label = {"domestic": "国内中文剧本", "bilingual": "海外双语(已过滤中文)", "english": "纯英文剧本"}.get(
            res.detected_format, res.detected_format
        )
        lang_label = "英文 (English)" if res.output_language == "en" else "中文"
        avail_span = (
            f"第{res.available_episodes[0]}~{res.available_episodes[-1]}集 (共{len(res.available_episodes)}集)"
            if res.available_episodes
            else "0集"
        )
        self.lbl_summary.setText(
            f"已持久化保存于当前项目 · 剧本覆盖 {avail_span} · 类型：{fmt_label} · 输出语言：{lang_label} · 本次待提取 {len(res.episodes)} 集"
        )

        for ep in sorted(res.episodes.keys()):
            ep_obj = res.episodes[ep]
            warn_prefix = "⚠ " if ep_obj.warnings else ""
            item = QListWidgetItem(f"{warn_prefix}第{ep}集  ({len(ep_obj.lines)} 句)")
            item.setData(Qt.ItemDataRole.UserRole, ep)
            self.ep_list.addItem(item)

        if self.ep_list.count() > 0:
            self.ep_list.setCurrentRow(0)

        if res.warnings:
            shown = res.warnings[:6]
            more = f"\n…另有 {len(res.warnings) - 6} 条提示" if len(res.warnings) > 6 else ""
            self.lbl_warnings.setText("质检提示：\n" + "\n".join(f"• {w}" for w in shown) + more)
            self.lbl_warnings.setVisible(True)
        else:
            self.lbl_warnings.setVisible(False)

        self._restore_review_selection()

    def _on_episode_row_changed(self, row: int) -> None:
        if row < 0 or self._last_result is None:
            return
        item = self.ep_list.item(row)
        ep = item.data(Qt.ItemDataRole.UserRole)
        ep_obj = self._last_result.episodes.get(ep)
        if ep_obj is None:
            self.preview_edit.clear()
            return
        self.preview_edit.setPlainText(ep_obj.markdown_text)

    def _open_review(self):
        item = self.ep_list.currentItem()
        if not item or not self._last_result:
            return
        ep = self._last_result.episodes[item.data(Qt.ItemDataRole.UserRole)]
        excluded = [k for k, box in self.voice_boxes.items() if not box.isChecked()]
        ScriptReviewDialog(self._last_result, ep, self.store.project_scripts_dir(self.proj.project_id), excluded, self).exec()
        selected_ep = ep.episode
        self._run_preview()
        # The asynchronous completion restores the same episode after a large document reload.
        self._review_return_episode = selected_ep
        if self._last_result:
            self._restore_review_selection()

    def _restore_review_selection(self):
        wanted = getattr(self, "_review_return_episode", None)
        if wanted is not None:
            for i in range(self.ep_list.count()):
                if self.ep_list.item(i).data(Qt.ItemDataRole.UserRole) == wanted:
                    self.ep_list.setCurrentRow(i)
                    break
            self._review_return_episode = None

    def _execute_export(self, *, bind_to_tasks: bool) -> None:
        if self._last_result is None or not self._last_result.episodes:
            QMessageBox.information(self, "提示", "当前没有可导出的集数结果，请先检查剧本文件与集数范围。")
            return
        out_dir = Path(self.edit_out_dir.text().strip() or self.store.project_episodes_dir(self.proj.project_id))
        try:
            import hashlib
            with Path(self._last_result.source_path).open("rb") as stream:
                current_hash = hashlib.file_digest(stream, "sha256").hexdigest()
            if current_hash != self._last_result.fingerprint:
                self._run_preview()
                self.lbl_warnings.setText("源剧本已经更新，正在重新解析。请核对新预览后导出。")
                self.lbl_warnings.show()
                return
            written = export_extracted_episodes(self._last_result, out_dir)
        except Exception as exc:
            QMessageBox.warning(self, "导出失败", str(exc))
            return

        self.proj.excluded_script_voices = [k for k, box in self.voice_boxes.items() if not box.isChecked()]
        self.proj.script_extract_lang = str(self.combo_lang.currentData() or "auto")
        self.proj.extracted_scripts_dir = str(out_dir)
        self.store.save_projects()

        self.exported_paths = written
        self.apply_binding_requested = bind_to_tasks
        if not bind_to_tasks:
            QMessageBox.information(
                self,
                "提取完成",
                f"已成功导出 {len(written)} 集干净台词文稿到：\n{out_dir}",
            )
        self.accept()
