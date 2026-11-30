"""Inspect and operate the durable CLI queue without running inference on the GUI thread."""

from contextlib import closing
import hashlib
import json
import shutil
import psutil
from pathlib import Path
import sys

from PySide6.QtCore import QProcess, QProcessEnvironment, Qt, QTimer
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QVBoxLayout,
)
from drama_studio.bridge.jobs import JobQueue
from drama_studio.cache import compute_media_fingerprint, compute_file_hash
from drama_studio.media.pairing import extract_episode_number


class JobCenter(QDialog):
    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self.store = window.store
        self.root = self.store.base_dir / "jobs"
        self.setWindowTitle("批量任务中心")
        self.resize(820, 430)
        layout = QVBoxLayout(self)
        self.resources = QLabel()
        layout.addWidget(self.resources)
        self.smi = shutil.which("nvidia-smi")
        self.gpu_sample = "GPU 计数器未就绪"
        self.gpu_query = QProcess(self)
        self.gpu_query.finished.connect(self._read_gpu)
        self.resource_timer = QTimer(self)
        self.resource_timer.setInterval(3000)
        self.resource_timer.timeout.connect(self.refresh_resources)
        self._last_rows = None
        self.list = QListWidget()
        self.label = QLabel()
        self.label.setWordWrap(True)
        layout.addWidget(self.list)
        bar = QHBoxLayout()
        for label, action in (
            ("加入当前队列", "submit"),
            ("执行队列", "run"),
            ("暂停", "pause"),
            ("恢复", "resume"),
            ("取消", "cancel"),
            ("重试", "retry"),
            ("优先级", "priority"),
        ):
            button = QPushButton(label)
            button.clicked.connect(lambda _, a=action: self.operate(a))
            bar.addWidget(button)
        layout.addLayout(bar)
        layout.addWidget(self.label)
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
        current = self.list.currentItem()
        ident = current.data(Qt.ItemDataRole.UserRole)["id"] if current else None
        with closing(JobQueue(self.root)) as queue:
            rows = queue.history()
        if rows == self._last_rows:
            return
        self._last_rows = rows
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
            item = QListWidgetItem(
                f"{row['id']}   ·   {labels.get(row['state'], row['state'])}   {row['progress']:.0%}   ·   优先级 {row['priority']}   {row['phase']}"
            )
            item.setData(Qt.ItemDataRole.UserRole, row)
            self.list.addItem(item)
            if row["id"] == ident:
                self.list.setCurrentItem(item)
        self.list.blockSignals(False)

    def detail(self, item, previous):
        if item:
            row = item.data(Qt.ItemDataRole.UserRole)
            with closing(JobQueue(self.root)) as queue:
                item_data = queue.status(row["id"])
            result = item_data.get("result") or {}
            details = [row["error"] or row["phase"], f"尝试 {row['attempts']} 次"]
            if result:
                details.append(f"处理 {result.get('elapsed_seconds', 0):.1f} 秒")
                details.append(f"质检 {result.get('qc', {}).get('status', '')}")
                details.extend(
                    f"{step} {ms / 1000:.1f}s"
                    for step, ms in result.get("stage_timings_ms", {}).items()
                )
            self.label.setText("  ·  ".join(filter(None, details)))

    def _submit(self, queue):
        proj = self.store.get_active_project()
        count = 0
        for task in self.window.tasks:
            ep = extract_episode_number(Path(task.video_path).stem)
            if ep is None:
                raise ValueError(f"{Path(task.video_path).name} 缺少可验证集号")
            tpl = (
                task.template_override or self.window.template_panel.current_template()
            )
            if tpl.is_builtin and task.media_info and tpl.language == "zh":
                from drama_studio.models import SubtitleTemplate

                tpl = (
                    SubtitleTemplate.preset_landscape_16_9()
                    if task.media_info.width >= task.media_info.height
                    else SubtitleTemplate.preset_portrait_9_16()
                )
            audio = (task.audio_config_override or proj.audio_config).to_dict()
            from dataclasses import asdict

            audio["gain_ranges"] = [asdict(r) for r in task.gain_ranges]
            if task.local_manual_points is not None:
                audio["manual_points"] = [asdict(p) for p in task.local_manual_points]
            output = proj.export_config.output_dir or str(
                Path(task.video_path).parent / "智能修正输出"
            )
            body = {
                "protocol": 2,
                "project_id": proj.project_id,
                "project_name": proj.project_name,
                "resolve_project_id": proj.resolve_project_id,
                "episode": ep,
                "timeline_id": task.episode_label,
                "video": str(Path(task.video_path).resolve()),
                "mode": task.task_mode,
                "language": task.language_override
                if task.language_override != "auto"
                else proj.alignment_config.language,
                "script": task.script_path,
                "srt": task.srt_path,
                "audio_track": task.selected_audio_index,
                "output_dir": str(Path(output).resolve()),
                "subtitle_template": tpl.to_dict(),
                "audio_template": audio,
                "alignment": asdict(proj.alignment_config),
                "export": asdict(proj.export_config),
            }
            fingerprint = [
                compute_media_fingerprint(task.video_path),
                compute_file_hash(task.script_path),
                compute_file_hash(task.srt_path),
            ]
            slug = hashlib.sha256(
                json.dumps(
                    [body, fingerprint], ensure_ascii=False, sort_keys=True
                ).encode()
            ).hexdigest()[:12]
            body["job_id"] = f"ep{ep}-{slug}"
            queue.submit(body)
            count += 1
        self.label.setText(f"已核对 {count} 集任务，同一输入和参数复用任务 ID。")

    def operate(self, action):
        try:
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
        except (ValueError, OSError, KeyError, RuntimeError) as exc:
            self.label.setText(str(exc))
