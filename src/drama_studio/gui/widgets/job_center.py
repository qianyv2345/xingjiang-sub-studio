"""Inspect and operate the durable CLI queue without running inference on the GUI thread."""

from contextlib import closing
import shutil
import sqlite3
import psutil
import sys

from PySide6.QtCore import QProcess, QProcessEnvironment, QSignalBlocker, Qt, QTimer
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QHeaderView,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QWidget,
    QVBoxLayout,
)
from drama_studio.batch import task_status_label
from drama_studio.bridge.jobs import JobQueue
from drama_studio.gui.widgets.studio_controls import button, label, palette


class CurrentQueue(QWidget):
    """Snapshot of the in-app project, kept separate from persistent worker jobs."""

    def __init__(self, center):
        super().__init__()
        self.center = center
        self.window = center.window
        self._last = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 10, 12, 12)
        bar = QHBoxLayout()
        self.summary = label("", "SectionTitle", flexible=True)
        self.retry = button("重试失败集", "refresh", style="Slim")
        self.retry.clicked.connect(self._retry)
        self.logs = button("诊断目录", "folder", style="Slim")
        self.logs.clicked.connect(self.window._open_run_log)
        bar.addWidget(self.summary, 1)
        bar.addWidget(self.logs)
        bar.addWidget(self.retry)
        layout.addLayout(bar)
        self.table = QTableWidget(0, 4)
        self.table.setObjectName("Sheet")
        self.table.setAccessibleName("当前项目的处理任务")
        self.table.setHorizontalHeaderLabels(["剧集", "模式", "处理状态", "详情"])
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setWordWrap(False)
        self.table.setShowGrid(False)
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setDefaultSectionSize(42)
        self.table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        for col, width in enumerate((100, 125, 100)):
            self.table.setColumnWidth(col, width)
        self.table.currentCellChanged.connect(self._details)
        self.table.cellDoubleClicked.connect(self._locate)
        layout.addWidget(self.table, 1)
        self.none = label("当前项目还没有剧集。导入后可在这里查看处理进度与失败记录。")
        self.none.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.none, 1)
        info = QHBoxLayout()
        self.details = label("", "MutedLabel")
        self.details.setWordWrap(True)
        self.details.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.details.setMaximumHeight(82)
        self.locate = button("定位本集", "open", "返回工作区并打开选中的剧集",
                             style="PrimaryButton", tone="white")
        self.locate.clicked.connect(self._locate)
        info.addWidget(self.details, 1)
        info.addWidget(self.locate)
        layout.addLayout(info)

    def _retry(self):
        self.center.close()
        self.window._retry_failed()

    def _id(self):
        item = self.table.item(self.table.currentRow(), 0)
        return item.data(Qt.ItemDataRole.UserRole) if item else None

    def _locate(self, *_args):
        task_id = self._id()
        if task_id:
            self.center.close()
            self.window.import_panel.select_task(task_id)

    def _details(self, *_args):
        item = self.table.item(self.table.currentRow(), 3)
        self.details.setText(item.text() if item else "")
        self.details.setToolTip(self.details.text())
        self.locate.setEnabled(bool(item))

    def refresh(self):
        tasks = self.window.tasks
        project = self.window.store.get_active_project()
        rows = [(t.task_id, t.episode_label, t.resolve_effective_mode().label_zh, task_status_label(t),
                 t.error_message or t.status_message) for t in tasks]
        self.retry.setEnabled(self.window._batch is None and any(t.status == "error" for t in tasks))
        key = project.project_id, rows, palette().mode
        if key == self._last:
            return
        self._last = key
        chosen = self._id()
        counts = f"{len(rows)} 集   ·   失败 {sum(t.status == 'error' for t in tasks)}   ·   待确认 {sum(t.qc_status == 'awaiting_confirmation' for t in tasks)}"
        self.summary.setText(f"{project.project_name}    {counts}")
        self.summary.setToolTip(self.summary.text())
        self.table.setVisible(bool(rows))
        self.none.setVisible(not rows)
        self.locate.setVisible(bool(rows))
        pal = palette()
        with QSignalBlocker(self.table):
            self.table.setRowCount(len(rows))
            chosen_row = 0
            for i, (tid, name, mode, status, detail) in enumerate(rows):
                values = (name, mode, status, detail)
                for j, value in enumerate(values):
                    item = QTableWidgetItem(value)
                    item.setToolTip(value)
                    if j == 0:
                        item.setData(Qt.ItemDataRole.UserRole, tid)
                    elif j == 2:
                        item.setForeground(QColor(
                            pal.err_text if tasks[i].status == "error" else pal.ok_text if status == "已完成"
                            else pal.warn_text if status in {"待确认", "需复核"} else pal.muted
                        ))
                    self.table.setItem(i, j, item)
                if tid == (chosen or self.window.current_task_id):
                    chosen_row = i
            if rows:
                self.table.selectRow(chosen_row)
        self._details()


class JobCenter(QDialog):
    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self.store = window.store
        self.root = self.store.base_dir / "jobs"
        self.setWindowTitle("批量任务中心")
        self.resize(885, 528)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(14, 13, 14, 15)
        outer.setSpacing(9)
        header = QHBoxLayout()
        header.addWidget(label("任务中心", "BrandTitle"))
        header.addStretch()
        self.resources = label("", "MutedLabel")
        header.addWidget(self.resources)
        outer.addLayout(header)
        self.tabs = QTabWidget()
        self.current_queue = CurrentQueue(self)
        self.tabs.addTab(self.current_queue, "当前项目")
        self.background = QWidget()
        self.tabs.addTab(self.background, "后台队列")
        outer.addWidget(self.tabs, 1)
        layout = QVBoxLayout(self.background)
        layout.setContentsMargins(12, 10, 12, 12)
        top = QHBoxLayout()
        self.background_summary = label("独立后台任务", "SectionTitle", flexible=True)
        top.addWidget(self.background_summary, 1)
        self.submit_btn = button("加入当前项目", "add", "将当前项目的整批剧集加入后台队列", style="Slim")
        self.submit_btn.clicked.connect(lambda: self.operate("submit"))
        self.drain_btn = button("执行队列", "play", "执行所有项目中已排队的后台任务",
                                style="PrimaryButton", tone="white")
        self.drain_btn.clicked.connect(lambda: self.operate("run"))
        top.addWidget(self.submit_btn)
        top.addWidget(self.drain_btn)
        layout.addLayout(top)
        self.smi = shutil.which("nvidia-smi")
        self.gpu_sample = "GPU 计数器未就绪"
        self.gpu_query = QProcess(self)
        self.gpu_query.finished.connect(self._read_gpu)
        self.resource_timer = QTimer(self)
        self.resource_timer.setInterval(3000)
        self.resource_timer.timeout.connect(self.refresh_resources)
        self._last_rows = None
        self.list = QListWidget()
        self.list.setObjectName("Jobs")
        self.label = QLabel()
        self.label.setObjectName("MutedLabel")
        self.label.setTextFormat(Qt.TextFormat.PlainText)
        self.label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.label.setWordWrap(True)
        self.label.setMaximumHeight(92)
        layout.addWidget(self.list, 1)
        self.empty = label("后台队列为空。可以把当前项目加入队列，在后台独立处理。")
        self.empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty.hide()
        layout.addWidget(self.empty, 1)
        bar = QHBoxLayout()
        self.controls = {}
        for caption, action, glyph in (
            ("暂停", "pause", "pause"), ("恢复", "resume", "play"), ("取消", "cancel", "close"),
            ("优先级", "priority", "sliders"), ("重试", "retry", "refresh"), ("试听确认", "review", "ear"),
        ):
            if action == "retry":
                bar.addStretch()
            control = button(caption, glyph, style="SoftAction" if action == "review" else "Slim", size=15)
            control.setEnabled(False)
            control.clicked.connect(lambda _, a=action: self.operate(a))
            self.controls[action] = control
            bar.addWidget(control)
        self.review_button = self.controls["review"]
        layout.addWidget(self.label)
        layout.addLayout(bar)
        self.list.currentItemChanged.connect(self.detail)
        self.timer = QTimer(self)
        self.timer.setInterval(750)
        self.timer.timeout.connect(self.refresh)
        self.worker = None

    def showEvent(self, event):
        self.refresh()
        self.refresh_resources()
        self.resource_timer.start()
        self.timer.start()
        super().showEvent(event)

    def hideEvent(self, event):
        self.timer.stop()
        self.resource_timer.stop()
        if self.gpu_query.state() != QProcess.ProcessState.NotRunning:
            self.gpu_query.kill()
            self.gpu_query.waitForFinished(350)
        super().hideEvent(event)

    def refresh_resources(self):
        ram = psutil.virtual_memory()
        self.resources.setText(
            f"整机 CPU {psutil.cpu_percent():.0f}%   ·   内存 {ram.percent:.0f}%   ·   {self.gpu_sample}"
        )
        if self.smi and self.gpu_query.state() == QProcess.ProcessState.NotRunning:
            self.gpu_query.start(
                self.smi,
                [
                    "--query-gpu=utilization.gpu,memory.used,memory.total",
                    "--format=csv,noheader,nounits",
                    "--id=0",
                ],
            )

    def _read_gpu(self, exit_code, status):
        fields = (
            bytes(self.gpu_query.readAllStandardOutput())
            .decode(errors="replace")
            .strip()
            .split(",")
        )
        if not exit_code and len(fields) == 3:
            used, memory, total = [s.strip() for s in fields]
            self.gpu_sample = f"GPU {used}%   ·   显存 {memory} / {total} MiB"

    def refresh(self):
        self.current_queue.refresh()
        self.submit_btn.setEnabled(bool(self.window.tasks) and self.window._batch is None)
        current = self.list.currentItem()
        ident = current.data(Qt.ItemDataRole.UserRole)["id"] if current else None
        try:
            with closing(JobQueue(self.root)) as queue:
                rows = queue.history(with_titles=True)
        except (sqlite3.Error, OSError) as exc:
            self.label.setText(f"后台队列暂时无法读取 · {exc}")
            return
        if rows == self._last_rows:
            return
        self._last_rows = rows
        self.empty.setVisible(not rows)
        self.list.setVisible(bool(rows))
        queued = sum(r["state"] == "queued" for r in rows)
        self.drain_btn.setEnabled(bool(queued))
        self.background_summary.setText(f"全部项目  ·  {len(rows)} 条后台任务  ·  {queued} 条等待执行")
        self.list.blockSignals(True)
        self.list.clear()
        labels = {
            "done": "完成",
            "running": "处理中",
            "queued": "等待",
            "failed": "失败",
            "cancelled": "已取消",
            "paused": "已暂停",
            "blocked": "质检阻止",
            "publishing": "交付中",
        }
        for row in rows:
            waiting = row["state"] == "blocked" and row["phase"] == "等待文稿确认"
            state = "待确认" if waiting else labels.get(row["state"], row["state"])
            phase = "" if row["phase"] == row["state"] or waiting else row["phase"]
            title = (f"{row['project_name']}  ·  第{row['episode']}集" if row.get("project_name")
                     and row.get("episode") is not None else row["id"])
            item = QListWidgetItem(
                f"{title}     {state}  {row['progress']:.0%}     优先级 {row['priority']}     {phase}"
            )
            item.setToolTip(f"{row['id']}\n{row['error'] or phase or state}")
            item.setData(Qt.ItemDataRole.UserRole, row)
            self.list.addItem(item)
            if row["id"] == ident:
                self.list.setCurrentItem(item)
        self.list.blockSignals(False)
        if self.list.currentItem():
            self.detail(self.list.currentItem(), None)
        else:
            for control in self.controls.values():
                control.setEnabled(False)

    def detail(self, item, previous):
        for control in self.controls.values():
            control.setEnabled(False)
        if item:
            row = item.data(Qt.ItemDataRole.UserRole)
            state = row["state"]
            self.controls["pause"].setEnabled(state in {"queued", "running"})
            self.controls["resume"].setEnabled(state == "paused")
            self.controls["priority"].setEnabled(state in {"queued", "paused"})
            self.controls["cancel"].setEnabled(state in {"queued", "running", "paused"})
            self.controls["retry"].setEnabled(state in {"failed", "cancelled", "blocked"})
            try:
                with closing(JobQueue(self.root)) as queue:
                    item_data = queue.status(row["id"])
            except (KeyError, sqlite3.Error, OSError, ValueError) as exc:
                self.label.setText(f"后台记录已变化 · {exc}")
                return
            result = item_data.get("result") or {}
            details = [row["error"] or row["phase"], f"尝试 {row['attempts']} 次"]
            if row["state"] == "blocked" and result.get("review_id"):
                self.review_button.setEnabled(True)
                details.append("请点「试听确认」，核对后可继续处理。")
                details.extend(i["message"] for i in result["qc"].get("issues", [])[:3] if i.get("message"))
            elif result and row["state"] in {"blocked", "done"}:
                details.append(f"处理 {result.get('elapsed_seconds', 0):.1f} 秒")
                qc = result.get("qc", {})
                label = {"blocked": "未通过", "review": "需复核", "pass": "通过"}.get(qc.get("status"), "")
                details.append(f"质检{label}")
                details.extend(i["message"] for i in qc.get("issues", [])[:2] if i.get("message"))
                details.extend(
                    f"{step} {ms / 1000:.1f}s"
                    for step, ms in result.get("stage_timings_ms", {}).items()
                )
            self.label.setText("  ·  ".join(filter(None, details)))
            self.label.setToolTip(self.label.text())

    def _submit(self, queue):
        proj = self.store.get_active_project()
        from drama_studio.bridge.desktop_jobs import build_desktop_job

        template = self.window.template_panel.current_template()
        count, errors = 0, []
        for task in self.window.tasks:
            try:
                queue.submit(build_desktop_job(task, proj, template, store=self.store))
                count += 1
            except (ValueError, OSError) as exc:
                errors.append(f"{task.episode_label} · {exc}")
        summary = f"已核对 {count} 集任务，同一输入和参数复用任务 ID。"
        if errors:
            summary += f" {len(errors)} 集未入队，{errors[0]}"
            for error in errors:
                self.window.anomaly_log_panel.append_log(error)
                self.window.run_log.record(f"批量任务未入队 · {error}")
        self.label.setText(summary)

    def operate(self, action):
        try:
            if action == "review" and self.list.currentItem():
                from drama_studio.gui.widgets.job_review_dialog import JobReviewDialog

                ident = self.list.currentItem().data(Qt.ItemDataRole.UserRole)["id"]
                with closing(JobQueue(self.root)) as queue:
                    status = queue.status(ident)
                review_id = (status.get("result") or {}).get("review_id")
                if not review_id or status["state"] != "blocked":
                    raise ValueError("任务状态已变化，请重新选择待确认任务。")
                self.window.audio_panel.stop_audio()
                dialog = JobReviewDialog(self.store.base_dir, review_id, self)
                accepted = dialog.exec() == QDialog.DialogCode.Accepted
                dialog.deleteLater()
                if accepted:
                    with closing(JobQueue(self.root)) as queue:
                        queue.control(ident, "retry")
                    self.refresh()
                    self.label.setText("已重新入队。点击「执行队列」继续处理。")
                return
            if action == "run":
                program = sys.executable
                args = (
                    [] if getattr(sys, "frozen", False) else ["-m", "drama_studio.app"]
                )
                args += ["--jobs", "--state-dir", str(self.root), "drain"]
                proc = QProcess()
                env = QProcessEnvironment.systemEnvironment()
                env.insert("DRAMA_STUDIO_HOME", str(self.store.base_dir))
                proc.setProcessEnvironment(env)
                proc.setProgram(program)
                proc.setArguments(args)
                proc.setStandardOutputFile(
                    str(self.root / "worker.log"), QProcess.OpenModeFlag.Append
                )
                proc.setStandardErrorFile(
                    str(self.root / "worker.log"), QProcess.OpenModeFlag.Append
                )
                ok, _ = proc.startDetached()
                if not ok:
                    raise OSError("无法启动队列进程")
                self.label.setText("后台工作进程已启动。")
                return
            with closing(JobQueue(self.root)) as queue:
                if action == "submit":
                    self.window._save_project_settings()
                    self._submit(queue)
                elif self.list.currentItem():
                    ident = self.list.currentItem().data(Qt.ItemDataRole.UserRole)["id"]
                    value = None
                    if action == "priority":
                        value, ok = QInputDialog.getInt(
                            self, "优先级", "较大值优先", 0, -100, 100
                        )
                        if not ok:
                            return
                    queue.control(ident, action, value)
            self.refresh()
        except (ValueError, OSError, KeyError, RuntimeError, sqlite3.Error) as exc:
            self.label.setText(str(exc))
