"""Authenticated local command dispatcher. All workbench access stays on Qt's owner thread."""

import hashlib
import itertools
import json
import math
from concurrent.futures import Future, TimeoutError
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from uuid import uuid4

from PySide6.QtCore import QObject, Qt, Signal, Slot
from PySide6.QtWidgets import QAbstractItemView, QApplication

from drama_studio import __version__
from drama_studio.bridge.xiaolu_bridge import resolve_output_directory
from drama_studio.exporters.exporter import export_episode_outputs
from drama_studio.nlp.segmenter import enforce_sentence_breaks, verify_text_integrity
from drama_studio.nlp.transcript_review import pending_checks

READS = {"status", "snapshot", "capabilities"}
FIELDS = {
    "status": "",
    "snapshot": "offset limit timings",
    "capabilities": "",
    "select": "task_id",
    "seek": "ms",
    "pause": "",
    "preview": "cue processed",
    "split": "cue ms",
    "merge": "first last",
    "edit": "changes",
    "volume": "cue db",
    "undo": "",
    "redo": "",
    "recheck": "",
    "relayout": "",
    "single_sentence": "enabled",
    "process": "task_ids",
    "export": "",
    "cancel": "",
}


def integer(value, low, high):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"需要 {low}–{high} 之间的整数")
    return value


def boolean(value):
    if type(value) is not bool:
        raise ValueError("需要布尔值 true 或 false")
    return value


def edit_cues(cues, changes, template, duration):
    """Validate an entire patch before creating a single undo entry."""
    if not isinstance(changes, list) or not 1 <= len(changes) <= 500:
        raise ValueError("changes 需要包含 1 到 500 处修改")
    edited = deepcopy(cues)
    seen = set()
    for change in changes:
        if (
            not isinstance(change, dict)
            or len(change) < 2
            or set(change) - {"cue", "text", "start_ms", "end_ms"}
        ):
            raise ValueError("每项需要 cue 和 text、start_ms、end_ms 中的至少一项")
        number = integer(change.get("cue"), 1, len(cues))
        item = edited[number - 1]
        if item.locked or number in seen:
            raise ValueError("字幕已锁定或重复指定")
        seen.add(number)
        if "text" in change:
            text = change["text"]
            if (
                not isinstance(text, str)
                or not text.strip()
                or len(text) > 4096
                or "\x00" in text
                or "\n\n" in text
                or "-->" in text
                or "\r" in text
            ):
                raise ValueError("字幕正文无效")
            item.display_text = text.strip()
            if not verify_text_integrity([cues[number - 1]], [item])[0]:
                item.char_timings.clear()
            item.raw_text = item.display_text
        start = integer(change.get("start_ms", item.start_ms), 0, duration)
        end = integer(change.get("end_ms", item.end_ms), start + 80, duration)
        for stamp in item.char_timings:
            for key in ("start_ms", "end_ms"):
                ratio = (getattr(stamp, key) - item.start_ms) / max(1, item.duration_ms)
                setattr(
                    stamp,
                    key,
                    max(start, min(end, start + round(ratio * (end - start)))),
                )
        item.start_ms, item.end_ms = start, end
    if any(a.end_ms >= b.start_ms for a, b in itertools.pairwise(edited)):
        raise ValueError("相邻字幕需要至少间隔 1 毫秒")
    out = []
    for cue in edited:
        if cue.index in seen:
            out.extend(enforce_sentence_breaks([cue], template))
        else:
            out.append(cue)
    for i, cue in enumerate(out, 1):
        cue.index = i
    return out


class StudioControl(QObject):
    dispatch = Signal(object, object)

    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self.session = uuid4().hex
        self.serial = 0
        self.running = False
        self.dispatch.connect(self._run, Qt.ConnectionType.QueuedConnection)

    def request(self, payload):
        """HTTP worker threads never access a Qt widget directly."""
        reply = Future()
        self.dispatch.emit(payload, reply)
        try:
            return reply.result(timeout=45)
        except TimeoutError:
            return {
                "ok": False,
                "error": "timeout" if reply.cancel() else "outcome_unknown_read_status",
            }

    @Slot(object, object)
    def _run(self, payload, reply):
        if not reply.set_running_or_notify_cancel():
            return
        if self.running or self.window._closing or not self.window.act_ai.isChecked():
            reply.set_result({"ok": False, "error": "unavailable"})
            return
        self.running = True
        try:
            reply.set_result(self.execute(payload))
        except (ValueError, TypeError, OSError, RuntimeError) as exc:
            reply.set_result({"ok": False, "error": str(exc)})
        except Exception as exc:  # noqa: BLE001 - always resolve the waiting HTTP request
            self.window.run_log.record(
                f"本机 AI 操作异常 · {type(exc).__name__}: {exc}"
            )
            reply.set_result(
                {"ok": False, "error": "操作异常，请读取当前状态并查看日志"}
            )
        finally:
            self.running = False

    def _busy(self):
        w = self.window
        return bool(
            w._batch
            or w._master_future
            or w._mix_timer.isActive()
            or w._relevel_source
            or w._relayout_source
            or any(
                worker and worker.isRunning()
                for worker in (w._proc_worker, w._relevel_worker, w._relayout_worker)
            )
        )

    def _state(self):
        w = self.window
        project = w.store.get_active_project()
        canvas = w.waveform_widget.canvas
        result = w.results.get(w.current_task_id)
        cues = result.processed_cues if result else []
        tasks = [
            {
                "task_id": t.task_id,
                "episode": t.episode_label,
                "status": t.status,
                "progress": t.progress,
                "message": t.status_message,
                "qc": t.qc_status,
                "error": t.error_message,
                "volume_pending": t.sentence_mix_pending,
            }
            for t in w.tasks
        ]
        signature = [
            self.session,
            self.serial,
            project.project_id,
            w.current_task_id,
            w.undo_stack.index(),
            [(t.task_id, t.source_stamp, t.status, t.qc_status) for t in w.tasks],
            [(c.start_ms, c.end_ms, c.effective_text, c.locked) for c in cues],
            w.template_panel.current_template().to_dict(),
            w._current_mix_config().to_dict(),
        ]
        revision = hashlib.sha256(
            json.dumps(signature, sort_keys=True).encode()
        ).hexdigest()[:24]
        return {
            "ok": True,
            "version": __version__,
            "project": project.project_name,
            "project_id": project.project_id,
            "task_id": w.current_task_id,
            "revision": revision,
            "busy": self._busy(),
            "tasks": tasks,
            "playhead_ms": canvas.playhead_ms,
            "selected_cue": canvas.selected_cue_idx + 1 or None,
            "cue_count": len(cues),
            "duration_ms": canvas.duration_ms,
            "message": w.lbl_status.text(),
            "can_undo": w.undo_stack.canUndo(),
            "can_redo": w.undo_stack.canRedo(),
            "single_sentence": w.template_panel.current_template().single_sentence,
            "outputs": dict(result.exported_files) if result else {},
            "qc": result.delivery_qc.get("status") if result else None,
        }

    def execute(self, data):
        w = self.window
        op = data.get("op")
        if not isinstance(op, str) or op not in FIELDS:
            raise ValueError("未知操作，请查询 capabilities")
        if set(data) - {"op", "revision"} - set(FIELDS[op].split()):
            raise ValueError("不支持的参数")
        if op == "capabilities":
            return {
                "ok": True,
                "protocol": 1,
                "version": __version__,
                "fields": FIELDS,
                "reads": sorted(READS),
                "write_requires": "revision from status/snapshot",
                "cue_base": 1,
                "time_unit": "ms",
            }
        state = self._state()
        if "revision" in data and data["revision"] != state["revision"]:
            raise ValueError("stale_revision")
        if op == "status":
            return state
        task = next((t for t in w.tasks if t.task_id == w.current_task_id), None)
        result = w.results.get(w.current_task_id)
        cues = result.processed_cues if result else []
        tpl = w.template_panel.current_template()
        if op == "snapshot":
            start = integer(data.get("offset", 0), 0, len(cues))
            count = integer(data.get("limit", 200), 1, 500)
            timings = boolean(data.get("timings", False))
            state["template"] = tpl.to_dict()
            state["cues"] = []
            if task:
                state["sources"] = {
                    "video": task.video_path,
                    "srt": task.srt_path,
                    "script": task.script_path,
                }
                state["gain_ranges"] = [asdict(r) for r in task.gain_ranges]
            if result:
                state["issues"] = [issue.to_dict() for issue in result.anomalies]
                state["audio"] = {
                    k: None if isinstance(v, float) and not math.isfinite(v) else v
                    for k, v in asdict(result.audio_report).items()
                }
                state["audio"].update(
                    original=result.extracted_wav_path, mix=result.processed_wav_path
                )
                for cue in cues[start : start + count]:
                    item = {
                        "cue": cue.index,
                        "text": cue.effective_text,
                        "raw": cue.raw_text,
                        "start_ms": cue.start_ms,
                        "end_ms": cue.end_ms,
                        "locked": cue.locked,
                        "flags": list(cue.anomaly_flags),
                        "confidence": cue.confidence,
                    }
                    if timings:
                        item["timings"] = [asdict(t) for t in cue.char_timings]
                    state["cues"].append(item)
            return state

        if "revision" not in data:
            raise ValueError("请先读取 status 并提供 revision")
        if (
            QApplication.activeModalWidget()
            or w.waveform_widget.canvas._drag_mode
            or w.subtitle_editor.table.state() == QAbstractItemView.State.EditingState
        ):
            raise ValueError("正在手动编辑或有弹窗")
        if state["busy"] and op != "cancel":
            raise ValueError("busy")
        if op == "select":
            target = data.get("task_id")
            if not any(t.task_id == target for t in w.tasks):
                raise ValueError("找不到目标剧集")
            w.import_panel.select_task(target)
            if w.current_task_id != target:
                raise ValueError("切集失败")
        elif op == "cancel":
            if not w._batch:
                raise ValueError("没有正在处理的批次")
            w._cancel_processing()
        elif not task:
            raise ValueError("当前没有剧集")
        elif op == "process":
            ids = data.get("task_ids", [task.task_id])
            if (
                not isinstance(ids, list)
                or not ids
                or any(not isinstance(i, str) for i in ids)
                or len(set(ids)) != len(ids)
                or set(ids) - {t.task_id for t in w.tasks}
            ):
                raise ValueError("请指定当前项目中的 task_ids")
            w._start_processing(task_ids=ids, local_ai=True)
            if not w._batch:
                raise ValueError("未启动处理")
        elif op == "single_sentence":
            w.template_panel.chk_sentence.setChecked(boolean(data.get("enabled")))
        elif op == "pause":
            w.audio_panel.pause_preview()
        elif op == "seek":
            ms = integer(data.get("ms"), 0, state["duration_ms"])
            w.audio_panel.pause_preview()
            w.waveform_widget.canvas.set_playhead(ms)
            w._on_canvas_playhead_seeked(ms)
        elif not result or not w._edit_source_matches(task.task_id):
            raise ValueError("需先处理当前集或重新确认素材")
        elif op in {"undo", "redo"}:
            if not state["can_" + op]:
                raise ValueError("没有可撤销或重做的操作")
            command = w.undo_stack.command(w.undo_stack.index() - int(op == "undo"))
            if getattr(command, "task_id", None) != task.task_id:
                raise ValueError("操作不属于当前集")
            if op == "undo":
                w.undo_stack.undo()
            else:
                w.undo_stack.redo()
        elif op == "recheck":
            w._recheck_current()
        elif op == "relayout":
            if not cues:
                raise ValueError("当前没有字幕")
            w._relayout_current_subtitles()
        elif op == "export":
            if (
                task.sentence_mix_pending
                or not result.processed_wav_path
                or state["qc"] == "preview"
                or pending_checks(result.script_match_report)
            ):
                raise ValueError("请先完成精修、混音或文稿确认")
            w._sync_project_settings_to_memory()
            project = w.store.get_active_project()
            cfg = deepcopy(project.export_config)
            base = (
                Path(cfg.output_dir)
                if cfg.output_dir
                else Path(task.video_path).parent / "智能修正输出"
            )
            cfg.output_dir = str(
                resolve_output_directory(base, project.resolve_project_id)
            )
            cfg.overwrite_policy = "auto_rename"
            result.exported_files = export_episode_outputs(result, cfg)
            w._sync_edited_result(task.task_id)
            if (
                not result.exported_files
                or result.delivery_qc.get("status") == "blocked"
            ):
                raise ValueError("交付检查未通过")
        elif op == "edit":
            after = edit_cues(
                cues, data.get("changes"), tpl, result.media_info.duration_ms
            )
            if (
                result.script_match_report.get("text_policy") == "strict"
                and not verify_text_integrity(
                    result.raw_cues, after, additions=result.script_match_report.get("caption_additions", ())
                )[0]
            ):
                raise ValueError("严格模式需保留原文")
            if after != cues:
                w._on_cues_edited("AI 调整字幕", cues, after)
        elif op == "merge":
            first = integer(data.get("first"), 1, len(cues))
            last = integer(data.get("last"), first + 1, len(cues))
            if any(c.locked for c in cues[first - 1 : last]):
                raise ValueError("字幕已锁定")
            w.subtitle_editor.merge_range(first - 1, last - 1)
            if len(result.processed_cues) != len(cues) - (last - first):
                raise ValueError("合并未生效")
        else:
            idx = integer(data.get("cue"), 1, len(cues)) - 1
            cue = cues[idx]
            if op == "preview":
                w.audio_panel.play_interval(
                    cue.start_ms,
                    cue.end_ms,
                    processed=boolean(data.get("processed", False)),
                )
            elif op == "split":
                if cue.locked:
                    raise ValueError("字幕已锁定")
                ms = integer(data.get("ms"), cue.start_ms + 81, cue.end_ms - 80)
                w.subtitle_editor.split_at(idx, ms, interactive=False)
                if len(result.processed_cues) != len(cues) + 1:
                    raise ValueError("分割未生效")
            elif op == "volume":
                db = data.get("db")
                if (
                    type(db) not in (int, float)
                    or not -12 <= db <= 12
                    or state["qc"] == "preview"
                ):
                    raise ValueError("请完整处理后指定 -12 至 +12 dB")
                if (
                    not result.extracted_wav_path
                    or not Path(result.extracted_wav_path).is_file()
                ):
                    raise ValueError("原音轨缓存失效，请重新处理")
                w._set_sentence_volume(task, (cue.start_ms, cue.end_ms), db)
        self.serial += 1
        w.run_log.record(f"[本机 AI] {op} · {w.current_task_id}")
        return self._state()
