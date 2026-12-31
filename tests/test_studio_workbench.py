"""Regressions for the Qt workbench. Use isolated sessions, a local test clip and muted playback."""

from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
import os
from pathlib import Path
import shutil
from time import monotonic

import numpy as np
import pytest
import soundfile as sf

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QEvent, QItemSelectionModel, QPoint, QProcess, Qt
from PySide6.QtGui import QKeyEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QPlainTextEdit, QSystemTrayIcon

from drama_studio.batch import BatchRun
from drama_studio.config import ConfigStore
from drama_studio.gui.main_window import MainWindow
from drama_studio.gui.widgets.audio_panel import _fmt_ms
from drama_studio.gui.widgets.edit_tools import VideoPreview
from drama_studio.models import (
    AudioAnalysisReport,
    EpisodeTask,
    MediaInfo,
    Orientation,
    PipelineResult,
    SubtitleCue,
)

CLIP = Path(__file__).parent / "fixtures" / "第01集_粗剪.mp4"


def _wait_for(check, timeout=5):
    deadline = monotonic() + timeout
    while not check() and monotonic() < deadline:
        QTest.qWait(20)
    assert check()


@contextmanager
def _desktop(root):
    app = QApplication.instance() or QApplication([])
    store = ConfigStore(root / "cfg")
    store.preferences.update(
        auto_extract_on_import=False,
        xiaolu_auto_export_push=False,
        xiaolu_projects_root="",
        xiaolu_sync_enabled=False,
    )
    win = MainWindow(store, enable_bridge=False)
    win.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
    win.audio_panel.audio_out.setVolume(0)
    win.monitor.audio.setVolume(0)
    win.audio_panel.btn_mute.setChecked(True)
    win.resize(1500, 900)
    win.show()
    app.processEvents()
    try:
        yield win
    finally:
        assert win.close()
        assert win.monitor.player.source().isEmpty()
        assert win.audio_panel.player.source().isEmpty()
        assert win.import_panel.thumbnails.worker.state() == QProcess.ProcessState.NotRunning
        win.deleteLater()
        app.sendPostedEvents(None, QEvent.Type.DeferredDelete)


@pytest.fixture
def desktop(tmp_path):
    with _desktop(tmp_path) as win:
        yield win


@pytest.fixture
def tray_window(desktop, monkeypatch):
    monkeypatch.setattr(QSystemTrayIcon, "isSystemTrayAvailable", staticmethod(lambda: True))
    monkeypatch.setattr(QSystemTrayIcon, "supportsMessages", staticmethod(lambda: False))
    desktop.enable_system_tray()
    try:
        yield desktop
    finally:
        desktop._request_exit()


def _select(win, tasks, index=0):
    win.tasks = tasks
    tid = tasks[index].task_id
    win.import_panel.set_tasks(tasks, tid)
    win._on_episode_selected(tid)
    QApplication.processEvents()


def _result(win, tmp_path, *, duration=6000):
    task = EpisodeTask("one", "第01集", str(tmp_path / "one.mp4"))
    info = task.media_info = MediaInfo(
        task.video_path, "one.mp4", "mp4", duration, 1280, 720, 25.0, "25/1", "16:9", Orientation.LANDSCAPE
    )
    raw, mixed = tmp_path / "a.wav", tmp_path / "b.wav"
    for path in (raw, mixed):
        sf.write(str(path), np.zeros(16000 * 6, dtype=np.float32), 16000)
    cues = [
        SubtitleCue(1, 200, 1450, "第一个测试"),
        SubtitleCue(2, 1600, 2700, "第二个测试"),
        SubtitleCue(3, 3000, 4900, "最后一句"),
    ]
    report = AudioAnalysisReport(16000, 1, duration, 0.8, *([0.0] * 16))
    item = PipelineResult(
        task.episode_label,
        info,
        cues,
        deepcopy(cues),
        [],
        report,
        str(raw),
        str(mixed),
        delivery_qc={"status": "pending", "issues": []},
    )
    win.results[task.task_id] = item
    _select(win, [task])
    _wait_for(lambda: win.audio_panel.player.duration() == 6000)
    return item


def test_tray_hides_pauses_and_restores_the_same_workbench(tray_window, tmp_path, monkeypatch):
    from PySide6.QtMultimedia import QMediaPlayer
    from drama_studio.gui.widgets.job_center import JobCenter

    win = tray_window
    result = _result(win, tmp_path)
    tray = win._tray
    assert tray.isVisible() and not tray.icon().isNull()
    monkeypatch.setattr(JobCenter, "refresh_resources", lambda self: None)
    win.showMaximized()
    win._open_job_center()
    win._open_video_preview()
    panel = win.audio_panel
    panel.seek_to_ms(1400)
    panel.toggle_play()
    _wait_for(lambda: panel.player.playbackState() == QMediaPlayer.PlaybackState.PlayingState)
    assert not win.close()
    assert not win.isVisible() and not win._closing and tray.isVisible()
    assert not win._video_preview.isVisible() and not win._job_center.isVisible()
    assert panel.player.playbackState() == QMediaPlayer.PlaybackState.PausedState
    assert panel.player.position() >= 1300
    tray.activated.emit(QSystemTrayIcon.ActivationReason.Context)
    assert not win.isVisible()
    tray.activated.emit(QSystemTrayIcon.ActivationReason.Trigger)
    assert win.isVisible() and win.isMaximized()
    assert win.results[win.current_task_id] is result
    assert not win.close()
    tray.activated.emit(QSystemTrayIcon.ActivationReason.DoubleClick)
    assert win.isVisible()
    assert not win.close()
    show, _, leave = tray.contextMenu().actions()
    show.trigger()
    assert win.isVisible()
    assert not win.close()
    assert leave is win.act_exit and leave in win.btn_settings.menu().actions()
    finished = []
    win.shutdownFinished.connect(lambda: finished.append(True))
    leave.trigger()
    assert win._closing and not tray.isVisible() and finished == [True]
    assert panel.player.source().isEmpty()


def test_tray_keeps_real_worker_and_bridge_alive(tray_window, tmp_path, monkeypatch):
    from threading import Event
    from drama_studio.bridge import xiaolu_bridge
    from drama_studio.gui import workers

    win = tray_window
    result = _result(win, tmp_path)
    entered, release = Event(), Event()

    def pipeline(**kwargs):
        entered.set()
        if not release.wait(7):
            raise RuntimeError("timed out")
        kwargs["progress_cb"](0.9, "后台处理")
        return result

    monkeypatch.setattr(workers, "process_single_episode", pipeline)
    monkeypatch.setattr(xiaolu_bridge, "xingjiang_bridge_file_path", lambda: tmp_path / "bridge.json")
    win._xiaolu_server = xiaolu_bridge.XingJiangBridgeServer(
        on_handoff=lambda payload: None, get_status=dict,
        on_activate=win._activateRequested.emit, profile_dir=win.store.base_dir,
    )
    assert win._xiaolu_server.start()
    win._xiaolu_poll_timer.start(60_000)
    win._start_processing()
    worker = win._proc_worker
    try:
        _wait_for(entered.is_set)
        assert not win.close() and not win.isVisible()
        assert not win._closing and not worker.cancel_token.is_cancelled
        assert win._xiaolu_poll_timer.isActive()
        assert not xiaolu_bridge.activate_running_studio(tmp_path / "other")
    finally:
        release.set()
        assert worker.wait(5000)
    _wait_for(lambda: win._proc_worker is None)
    assert not win.isVisible() and win.tasks[0].status == "done"
    assert xiaolu_bridge.activate_running_studio(win.store.base_dir)
    _wait_for(win.isVisible)
    assert not win.close()
    win.act_exit.trigger()
    assert not win._xiaolu_poll_timer.isActive()
    assert not (tmp_path / "bridge.json").exists()
    assert not xiaolu_bridge.activate_running_studio(win.store.base_dir)


def test_missing_tray_minimizes_and_allows_settings_exit(tray_window, monkeypatch):
    monkeypatch.setattr(QSystemTrayIcon, "isSystemTrayAvailable", staticmethod(lambda: False))
    assert not tray_window.close()
    assert tray_window.isMinimized() and not tray_window._closing
    tray_window.show_main_window()
    assert tray_window.isVisible() and not tray_window.isMinimized()
    tray_window.act_exit.trigger()
    assert not tray_window.isVisible() and not tray_window._tray.isVisible()


def test_library_filters_and_empty_project_navigation(desktop, tmp_path):
    win = desktop
    assert win.welcome.isVisible() and not win.btn_start.isVisible()
    tasks = [EpisodeTask(str(n), f"第{n}集", str(tmp_path / f"{n}.mp4")) for n in (57, 58, 59)]
    tasks[1].status, tasks[1].qc_status = "done", "awaiting_confirmation"
    tasks[2].status, tasks[2].error_message = "error", "找不到音轨"
    _select(win, tasks)
    library = win.import_panel
    assert win.subtitle_editor.readiness.isVisible() and not win.timeline_area.isVisible()
    library.search.setText("59.mp4")
    assert library.table.isRowHidden(0) and not library.btn_remove.isEnabled()
    library.btn_remove.click()
    assert len(win.tasks) == 3
    QTest.keyClick(library.search, Qt.Key.Key_Return)
    assert win.current_task_id == "59" and library.btn_remove.isEnabled()
    library._select_next_failure(waiting=True)
    assert win.current_task_id == "58" and not library.table.isRowHidden(1)
    assert not library.search.text()
    library.filter_actions["waiting"].trigger()
    assert library.table.isRowHidden(2) and not library.table.isRowHidden(1)
    library._select_next_failure()
    assert win.current_task_id == "59" and not library.table.isRowHidden(2)
    win._select_workspace("delivery")
    win.store.create_project("空项目")
    win._load_active_project_to_ui()
    assert win.welcome.isVisible() and not win.btn_start.isVisible()
    assert win.inspector.current == "review" and not win.tasks


def test_workspace_widths_survive_reopen_and_reset(tmp_path):
    def sizes(w):
        return [w.main_split.sizes()[0], w.editor_split.sizes()[0], w.center_split.sizes()[1]]

    with _desktop(tmp_path) as w:
        _result(w, tmp_path)
        initial = sizes(w)
        w.main_split.moveSplitter(318, 1)
        w.editor_split.moveSplitter(516, 1)
        w.center_split.moveSplitter(w.center_split.height() - 264, 1)
        chosen = sizes(w)
        assert chosen != initial
    with _desktop(tmp_path) as w:
        _result(w, tmp_path)
        assert sizes(w) == pytest.approx(chosen, abs=2)
        w.btn_toggle_import.click()
        assert not w.import_panel.isVisible()
        w.act_reset_layout.trigger()
        assert sizes(w) == pytest.approx(initial, abs=2)
        assert "workspace_layout" not in ConfigStore(tmp_path / "cfg").preferences
        for width, height, mode in [(970, 600, "dark"), (1280, 720, "light"), (1580, 916, "pink")]:
            w.apply_theme(mode, save=False)
            w.resize(width, height)
            QApplication.processEvents()
            assert w.width() == width and w.btn_start.isVisible()
            assert w.btn_start.mapTo(w, w.btn_start.rect().topRight()).x() < width
            assert w.viewer.width() >= 280 and w.inspector.width() >= 405
            assert w.timeline_area.height() >= 162
            for page in ("template", "audio", "delivery", "review"):
                w.inspector.buttons[page].click()
                assert w.inspector.pages[page].isVisible() and w.monitor.isVisible()


def test_seek_slider_and_rapid_ab_preserve_pending_position(desktop, tmp_path):
    result = _result(desktop, tmp_path)
    panel = desktop.audio_panel
    seek = panel.seek_slider
    monitor = desktop.monitor
    assert panel.btn_mode_b.isChecked()
    QTest.mouseClick(
        seek,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
        QPoint(seek.width() * 3 // 4, seek.height() // 2),
    )
    pos = panel.player.position()
    assert abs(pos - 4500) < 180
    assert monitor.position_ms == desktop.waveform_widget.canvas.playhead_ms == pos
    QTest.keyClick(seek, Qt.Key.Key_Left)
    assert panel.player.position() < pos
    panel.seek_to_ms(3100)
    for channel in ("A", "B", "A", "B", "A"):
        panel.switch_ab(channel)
    _wait_for(lambda: panel._pending_seek_ms is None)
    assert abs(panel.player.position() - 3100) < 30 and panel.btn_mode_a.isChecked()
    panel.switch_ab("B")
    panel.set_audio_sources("", "", None)
    panel.setEnabled(False)
    panel.set_audio_sources(result.extracted_wav_path, result.processed_wav_path, result.audio_report)
    panel.setEnabled(True)
    assert panel.btn_mode_b.isChecked() and panel.btn_mode_b.isEnabled()
    assert Path(panel.player.source().toLocalFile()) == Path(result.processed_wav_path)
    panel.set_audio_sources(result.extracted_wav_path, "", None)
    panel.switch_ab("B")
    assert panel._active_channel == "A" and panel.btn_mode_a.isChecked()
    assert _fmt_ms(59_999) == "00:59.999"


def test_text_editor_retains_line_breaks_and_multiselect_during_playback(desktop, tmp_path):
    result = _result(desktop, tmp_path)
    sheet = desktop.subtitle_editor
    table = sheet.table
    desktop._find_subtitle()
    sheet.search.setText("测 试")
    assert table.rowCount() == 2
    sheet.search.returnPressed.emit()
    assert desktop.monitor.position_ms == result.processed_cues[0].start_ms
    sheet.search.returnPressed.emit()
    assert desktop.monitor.position_ms == result.processed_cues[1].start_ms
    sheet.search.clear()
    sheet.select_cue_index(0)
    flags = QItemSelectionModel.SelectionFlag
    table.selectionModel().select(table.model().index(1, 0), flags.Select | flags.Rows)
    before = [0, 1]
    assert sheet._selected_cue_indices() == before
    desktop._sync_live_preview_at_ms(3500)
    sheet._refresh_table()
    assert sheet._selected_cue_indices() == before and sheet.btn_merge.isEnabled()
    sheet.select_cue_index(0)
    table.editItem(table.item(0, 6))
    editor = table.findChild(QPlainTextEdit, "CaptionInput")
    editor.setPlainText("第一个")
    QTest.keyClick(editor, Qt.Key.Key_End)
    QTest.keyClick(editor, Qt.Key.Key_Return, Qt.KeyboardModifier.ShiftModifier)
    editor.insertPlainText("测试")
    QTest.keyClick(editor, Qt.Key.Key_Return)
    QApplication.processEvents()
    cue = result.processed_cues[0]
    assert cue.effective_text == "第一个\n测试" and cue.raw_text == "第一个测试"
    assert (cue.start_ms, cue.end_ms) == (200, 1450)
    desktop.undo_stack.undo()
    assert result.processed_cues[0].effective_text == "第一个测试"
    desktop.undo_stack.redo()
    assert result.processed_cues[0].effective_text == "第一个\n测试"
    desktop._show_log()
    desktop._find_subtitle()
    assert desktop.center_bottom_tabs.currentWidget() is desktop.anomaly_log_panel.log_page


def test_waveform_marker_finds_extra_between_cues_without_editing_script(desktop, tmp_path):
    result = _result(desktop, tmp_path)
    common = dict(line_number=1, line_text="第一个测试", before="前", after="后", cue_index=1)
    missing = dict(
        common,
        action="missing",
        needs_confirmation=True,
        start_ms=200,
        end_ms=800,
        asr_text="",
        script_text="第一个",
    )
    extra = dict(common, action="possible_extra", start_ms=2780, end_ms=2870, asr_text="诶", script_text="")
    report = dict(text_policy="strict", differences=[missing, extra], extra_audio_count=1)
    result.script_match_report = report
    desktop._show_script_review(report)
    canvas = desktop.waveform_widget.canvas
    toolbar = desktop.waveform_widget
    assert toolbar.waiting.isVisible() and toolbar.extra.isVisible()
    assert desktop.script_review._current() is missing
    canvas.fit()
    QApplication.processEvents()
    target = QPoint(round(canvas._ms_to_x(2780)) + 2, int(canvas._wave_rect().bottom()) - 4)
    QTest.mouseClick(canvas, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, target)
    assert desktop.script_review._current() is extra
    assert desktop.monitor.position_ms == 2780 and desktop.monitor.caption == ""
    assert desktop.script_review.only_extra.isChecked()
    assert not desktop.script_review.confirm.isVisible()
    assert result.raw_cues == result.processed_cues and not canvas.manual_points
    assert canvas.cue_at(1449) == 0 and canvas.cue_at(1450) == -1
    canvas.update_duration(603_150)
    canvas.fit()
    assert toolbar.hscroll.maximum() == 0
    assert abs(canvas._ms_to_x(603_150) - canvas.width()) < 1
    canvas.zoom(4)
    canvas.focus_time_ms(602_000)
    assert 0 <= canvas._ms_to_x(602_000) <= canvas.width()
    assert toolbar.hscroll.value() > 0
    QTest.mouseClick(
        canvas,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
        canvas._wave_rect().center().toPoint(),
    )
    assert not canvas.manual_points


def test_review_caption_preview_cancel_undo_and_approved_export(desktop, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QDialog

    from drama_studio.exporters.exporter import export_episode_outputs
    from drama_studio.gui.widgets.extra_caption_dialog import ExtraCaptionDialog
    from drama_studio.models import AnomalyItem, AnomalySeverity, AnomalyType, ExportConfig
    from drama_studio.nlp.srt_io import load_srt

    result = _result(desktop, tmp_path)
    extra = dict(
        action="extra", line_number=3, line_text="最后一句", before="第二个测试", after="最后一句",
        start_ms=2750, end_ms=2950, asr_text="走呀", script_text="", offset=9, observed_offsets=[9, 11],
        cue_index=2, applied=False, needs_confirmation=False,
    )
    item = AnomalyItem(AnomalyType.SCRIPT_EXTRA_AUDIO, AnomalySeverity.INFO, 2750, 2950, 2, "实录多说")
    result.anomalies = [item]
    result.script_match_report = dict(text_policy="strict", differences=[extra], extra_audio_count=1)
    original = deepcopy(result.raw_cues)
    desktop._display_pipeline_result(result)
    desktop._open_review_marker(extra)
    panel = desktop.script_review
    assert panel.caption.isVisible() and panel.caption.isEnabled()
    monkeypatch.setattr(ExtraCaptionDialog, "exec", lambda self: QDialog.DialogCode.Rejected)
    panel.caption.click()
    assert result.processed_cues == original and not desktop.undo_stack.canUndo()
    seen = []

    def accept(self):
        self.wording.setPlainText("走啊")
        self._accept_preview()
        seen.append(self.preview.toPlainText())
        return self.result()

    monkeypatch.setattr(ExtraCaptionDialog, "exec", accept)
    desktop.center_bottom_tabs.setCurrentWidget(desktop.anomaly_log_panel.anom_page)
    assert desktop.anomaly_log_panel.btn_caption.isVisible()
    desktop.anomaly_log_panel.btn_caption.click()
    assert len(seen) == 1 and "走啊" in seen[0]
    assert result.raw_cues == original and result.processed_cues[2].effective_text == "走啊"
    assert not desktop.waveform_widget.canvas.review_markers
    assert result.text_integrity_ok and result.delivery_qc["status"] == "pending"
    assert extra["action"] == "captioned"
    desktop.undo_stack.undo()
    assert [c.effective_text for c in result.processed_cues] == [c.effective_text for c in original]
    assert desktop.waveform_widget.canvas.review_markers == [extra]
    assert extra["action"] == "extra" and "caption_additions" not in result.script_match_report
    desktop.undo_stack.redo()
    assert len(result.processed_cues) == 4 and result.text_integrity_ok
    altered = deepcopy(result.processed_cues)
    altered[1].display_text = "偷偷改词"
    desktop._on_cues_edited("改词", result.processed_cues, altered)
    assert result.processed_cues[1].effective_text == original[1].effective_text
    saved = export_episode_outputs(result, ExportConfig(output_dir=str(tmp_path / "out"), export_wav=False))
    assert load_srt(saved["srt"])[2].effective_text == "走啊"


def test_uncovered_gap_with_no_asr_can_be_captioned_from_anomalies(desktop, tmp_path, monkeypatch):
    from drama_studio.gui.widgets.extra_caption_dialog import ExtraCaptionDialog
    from drama_studio.models import AnomalyItem, AnomalySeverity, AnomalyType

    result = _result(desktop, tmp_path)
    item = AnomalyItem(AnomalyType.UNCOVERED_SPEECH, AnomalySeverity.WARNING, 4950, 5860, None, "未覆盖")
    result.anomalies = [item]
    result.vad_spans_ms = [(4950, 5860)]
    result.script_match_report = {"text_policy": "strict", "differences": []}
    desktop._display_pipeline_result(result)
    desktop.center_bottom_tabs.setCurrentWidget(desktop.anomaly_log_panel.anom_page)
    assert desktop.anomaly_log_panel.btn_caption.isVisible()
    assert desktop.center_bottom_tabs.indexOf(desktop.script_review) < 0

    def fill(dialog):
        assert not dialog.apply.isEnabled() and not dialog.wording.toPlainText()
        dialog.wording.setPlainText("好厉害啊")
        dialog._accept_preview()
        return dialog.result()

    monkeypatch.setattr(ExtraCaptionDialog, "exec", fill)
    desktop.anomaly_log_panel.btn_caption.click()
    assert [c.effective_text for c in result.processed_cues][-1] == "好厉害啊"
    assert result.text_integrity_ok and desktop.center_bottom_tabs.indexOf(desktop.script_review) >= 0
    assert result.script_match_report["extra_audio_count"] == 0
    desktop.undo_stack.undo()
    assert len(result.processed_cues) == 3 and result.script_match_report["differences"] == []
    assert desktop.center_bottom_tabs.indexOf(desktop.script_review) < 0
    desktop.undo_stack.redo()
    assert result.text_integrity_ok and len(result.processed_cues) == 4


def test_readonly_queue_review_hides_timeline_only_actions(desktop):
    from drama_studio.gui.widgets.script_review_panel import ScriptReviewPanel

    panel = ScriptReviewPanel(desktop, editable_timeline=False)
    panel.set_report({"text_policy": "strict", "differences": [
        dict(action="extra", line_number=1, line_text="", asr_text="突然说话", before="", after="",
             start_ms=500, end_ms=2200, script_text="", applied=False)
    ]})
    panel.resize(650, 300)
    panel.show()
    QApplication.processEvents()
    assert panel.caption.isHidden() and panel.edit.isHidden() and panel.play.isEnabled()


def test_retry_does_not_leave_unrelated_episode_without_audio(desktop, tmp_path):
    result = _result(desktop, tmp_path)
    task = EpisodeTask("two", "第02集", str(tmp_path / "two.mp4"))
    desktop.tasks.append(task)
    desktop.import_panel.set_tasks(desktop.tasks, "one")
    desktop._batch = BatchRun.start([task])
    desktop._run_project_id = desktop._session_project
    desktop.audio_panel.release_sources()
    desktop._set_batch_busy(True)
    assert desktop.run_progress.isVisible() and not desktop.btn_start.isVisible()
    assert not desktop.audio_panel.isEnabled() and not desktop.btn_popout.isEnabled()
    event = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Space, Qt.KeyboardModifier.NoModifier)
    assert not desktop.eventFilter(desktop.viewer, event)
    desktop._on_task_progress("two", 0.35, "音量均衡")
    assert desktop.run_progress.progress.value() == 35
    assert "第02集" in desktop.run_progress.current.text()
    desktop._on_all_finished(cancelled=True)
    assert task.status == "cancelled" and desktop.current_task_id == "one"
    assert desktop.btn_start.isVisible() and desktop.waveform_widget.isVisible()
    assert desktop.audio_panel.isEnabled() and not desktop.run_progress.isVisible()
    assert Path(desktop.audio_panel.player.source().toLocalFile()) == Path(result.processed_wav_path)


def test_monitor_shares_decoded_frames_and_closes_media(desktop, tmp_path):
    video = tmp_path / "01.mp4"
    shutil.copyfile(CLIP, video)
    _select(desktop, [EpisodeTask("clip", "第01集", str(video))])
    monitor = desktop.monitor
    thumbs = desktop.import_panel.thumbnails
    _wait_for(lambda: not monitor.image.isNull() and str(video) in thumbs.images, timeout=8)
    assert monitor.standalone and monitor.audio.isMuted()
    monitor.set_cues([SubtitleCue(1, 100, 300, "只在区间内出现")])
    monitor.seek(299)
    assert monitor.caption == "只在区间内出现"
    monitor.seek(300)
    assert not monitor.caption
    dialog = VideoPreview(desktop.audio_panel.player, desktop, monitor=monitor)
    dialog.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
    desktop._video_preview = dialog
    desktop.btn_popout.click()
    assert dialog.isVisible() and dialog.player is monitor.player
    assert dialog.video.videoSink() is monitor.sink
    dialog.close()
    monitor._release_if_idle()
    assert monitor.player.source().isEmpty() and not monitor.image.isNull()
    desktop.audio_panel.toggle_play()
    _wait_for(lambda: monitor.position_ms > 330)
    desktop.audio_panel.stop_audio()
    desktop._on_remove_episode("clip")
    assert not desktop.tasks and desktop.welcome.isVisible()
    assert monitor.player.source().isEmpty() and monitor.image.isNull()
    assert thumbs.worker.state() == QProcess.ProcessState.NotRunning
    video.rename(tmp_path / "released.mp4")


def test_script_notices_prioritize_queue_and_open_correct_preview(desktop, tmp_path, monkeypatch):
    from drama_studio.gui.widgets import script_extract_dialog as script_ui
    from drama_studio.nlp.script_review import ExtractedEpisode, ScriptExtractionResult

    monkeypatch.setattr(script_ui.ScriptExtractDialog, "_bootstrap_initial_script", lambda self: None)
    tasks = [EpisodeTask(str(n), f"第{n}集", str(tmp_path / f"{n}.mp4")) for n in (3, 4, 7)]
    panel = script_ui.ScriptExtractDialog(desktop.store, tasks, desktop)
    panel.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
    panel.show()
    data = ScriptExtractionResult(
        "master.txt",
        "domestic",
        "zh",
        [1, 3, 4, 9],
        {3: ExtractedEpisode(3, "第3集", ["第一段"]), 4: ExtractedEpisode(4, "第4集", ["第二段"])},
        ["第 1 集请复核。", "第 4 集请复核。", "全剧提醒", "第 9 集请复核。"],
    )
    panel._display_preview(data, False)
    assert panel.ep_list.count() == 2 and panel.btn_export_bind.isEnabled()
    assert "第 7 集" in panel.lbl_warnings.text()
    assert panel.notice_list.count() == 5 and "需复核" in panel.ep_list.item(1).text()
    panel.notices_button.click()
    assert panel.notice_list.isVisible()
    assert "本批" in panel.notice_list.item(0).text()
    assert "其他集" in panel.notice_list.item(4).text()
    panel.notice_list.itemClicked.emit(panel.notice_list.item(1))
    assert panel.ep_list.currentRow() == 1 and panel.ep_list.isVisible()
    assert panel.preview_edit.toPlainText().strip() == "第二段"
    assert "第 4 集" in panel.lbl_warnings.text()
    panel._run_preview()
    assert not panel.btn_export_only.isEnabled() and not panel.btn_export_bind.isEnabled()
    panel.reject()


def test_gain_editor_shows_context_and_validates_interval(desktop):
    from drama_studio.gui.widgets.edit_tools import RangeEditor

    cue = SubtitleCue(1, 500, 1100, "单句校对")
    panel = RangeEditor(cue, [], 5000, desktop)
    panel.start.setValue(1300)
    assert not panel.add_button.isEnabled()
    panel.end.setValue(2300)
    panel.gain.setValue(1.25)
    panel.add_button.click()
    assert len(panel.ranges) == 1 and panel.ranges[0].gain_db == 1.25
    assert panel.remove_button.isEnabled()
    panel.remove_button.click()
    assert not panel.ranges and not panel.remove_button.isEnabled()
    panel.reject()


@pytest.mark.parametrize("window_fixture", ["desktop", "tray_window"])
def test_background_model_download_has_one_owner_and_defers_shutdown(request, window_fixture, monkeypatch):
    from threading import Event
    from drama_studio.gui.widgets import model_manager_dialog as models

    desktop = request.getfixturevalue(window_fixture)
    entered, release = Event(), Event()
    finished = []
    desktop.shutdownFinished.connect(lambda: finished.append(True))

    def fake_download(model, folder, **kwargs):
        kwargs["percent_cb"](35)
        entered.set()
        if not release.wait(timeout=7):
            raise RuntimeError("timed out")

    monkeypatch.setattr(models, "download_model", fake_download)
    monkeypatch.setattr(models, "check_model_vram_risk", lambda _: None)
    monkeypatch.setattr(models.ModelManagerDialog, "exec", lambda self: 0)
    desktop._open_model_manager()
    panel = desktop._model_manager
    try:
        panel._download_model("funasr_fa")
        _wait_for(lambda: entered.is_set() and panel.dl_progress.value() == 35)
        first = panel.active_download
        assert first is not None and not panel.model_dir_button.isEnabled()
        desktop._open_model_manager()
        assert desktop._model_manager is panel and panel.active_download is first
        if window_fixture == "tray_window":
            assert not desktop.close() and not desktop.isVisible()
            assert first.isRunning() and not first.isInterruptionRequested()
            desktop.act_exit.trigger()
            assert desktop._tray.isVisible() and first.isInterruptionRequested()
        else:
            assert not desktop.close() and desktop.isVisible()
        assert not finished
        assert "模型" in desktop.lbl_status.text()
    finally:
        release.set()
        if panel.active_download:
            panel.active_download.wait(5000)
    _wait_for(lambda: finished == [True])
    assert not desktop.isVisible()
    assert desktop._tray is None or not desktop._tray.isVisible()
    assert not panel.active_download and panel.model_dir_button.isEnabled()


def test_frame_keys_millisecond_slider_and_fine_drag(desktop, tmp_path):
    result = _result(desktop, tmp_path)
    panel = desktop.audio_panel
    slider = panel.seek_slider
    assert slider.maximum() == 6000
    slider.setFocus()
    for rate, frames, expected in (("24/1", 24, 1000), ("30000/1001", 30, 1001)):
        result.media_info.fps_str = rate
        desktop._set_frame_rate(result.media_info)
        panel.seek_to_ms(0)
        for _ in range(frames):
            QTest.keyClick(slider, Qt.Key.Key_Right)
        assert desktop.monitor.position_ms == slider.value() == expected
        assert desktop.waveform_widget.canvas.playhead_ms == expected
        for _ in range(frames):
            QTest.keyClick(slider, Qt.Key.Key_Left)
        assert slider.value() == 0
    panel.seek_to_ms(2345)
    origin = slider.rect().center()
    QTest.mousePress(slider, Qt.LeftButton, Qt.ShiftModifier, origin)
    QTest.mouseMove(slider, origin + QPoint(11, 0))
    QTest.mouseRelease(slider, Qt.LeftButton, Qt.ShiftModifier, origin + QPoint(11, 0))
    assert slider.value() == desktop.monitor.position_ms == 2356
    assert panel.lbl_time.text() == "00:02.356 / 00:06.000"
    QTest.keyClick(slider, Qt.Key.Key_Right, Qt.ShiftModifier)
    assert slider.value() == 4356


def test_move_whole_cue_keeps_duration_characters_and_undo(desktop, tmp_path):
    from drama_studio.models import CharTimestamp

    result = _result(desktop, tmp_path)
    result.processed_cues[1].char_timings = [CharTimestamp("第", 1610, 1650)]
    canvas = desktop.waveform_widget.canvas
    canvas.set_cues(result.processed_cues)
    canvas.px_per_sec = 200
    canvas.view_start_ms = 0
    y = round(canvas._sub_rect().center().y())

    def drag(ms, dx):
        point = QPoint(round(canvas._ms_to_x(ms)), y)
        QTest.mousePress(canvas, Qt.LeftButton, pos=point)
        QTest.mouseMove(canvas, point + QPoint(dx, 0))
        QTest.mouseRelease(canvas, Qt.LeftButton, pos=point + QPoint(dx, 0))

    drag(2000, 1)
    assert desktop.undo_stack.count() == 0
    drag(2000, 40)
    moved = result.processed_cues[1]
    assert (moved.start_ms, moved.end_ms) == (1800, 2900)
    assert moved.char_timings[0].start_ms == 1810
    assert canvas.playhead_ms == desktop.monitor.position_ms == 1800
    desktop.undo_stack.undo()
    assert result.processed_cues[1].start_ms == 1600
    desktop.undo_stack.redo()
    drag(2000, -160)
    moved = result.processed_cues[1]
    assert moved.start_ms == 1451 and moved.end_ms == 2551
    drag(2551, 20)
    assert result.processed_cues[1].end_ms == 2651


def test_modified_review_is_persistent_reversible_and_separate(desktop, tmp_path):
    from drama_studio.models import AnomalyItem, AnomalySeverity, AnomalyType
    from drama_studio.queue_session import load_session

    _result(desktop, tmp_path)
    issues = [AnomalyItem(AnomalyType.LOW_CONFIDENCE, severity, 200, 500, i, "检查")
              for i, severity in enumerate((AnomalySeverity.INFO, AnomalySeverity.WARNING, AnomalySeverity.ERROR), 1)]
    panel = desktop.anomaly_log_panel
    panel.set_anomalies(issues, context="one")
    panel.btn_modified.click()
    assert panel._anomalies == issues[1:]
    tasks, _ = load_session(desktop.store.base_dir, desktop._session_project)
    assert len(tasks[0].modified_issues) == 1
    panel.btn_ignore.click()
    assert panel._anomalies == [issues[-1]]
    assert not panel.btn_modified.isEnabled()
    panel.btn_restore.click()
    assert panel._anomalies == issues[1:]
    panel.set_anomalies(issues, context="two")
    assert panel._anomalies == issues
    panel.set_anomalies(issues, context="one", modified=tasks[0].modified_issues)
    assert panel._anomalies == issues[1:]
    panel.btn_history.click()
    assert panel._anomalies == issues[:1]
    panel.btn_modified.click()
    assert panel._anomalies == issues
    assert not desktop.tasks[0].modified_issues


def test_review_counts_fit_and_actions_wrap_in_narrow_inspector(desktop, tmp_path):
    from drama_studio.models import AnomalyItem, AnomalySeverity, AnomalyType

    _result(desktop, tmp_path)
    desktop.inspector.select("review")
    panel = desktop.anomaly_log_panel
    desktop.center_bottom_tabs.setCurrentWidget(panel.anom_page)
    issues = [AnomalyItem(AnomalyType.TOO_SHORT, AnomalySeverity.INFO, 20, 100, i, "提示")
              for i in range(1, 137)]
    panel.set_anomalies(issues, context="one")
    keys = [panel._key(a)[1] for a in issues[:12]]
    panel.set_anomalies(issues, modified=keys)
    panel.btn_ignore.click()

    def check_fit(width):
        desktop.inspector.setFixedWidth(width)
        for _ in range(4):
            QApplication.processEvents()
        bar = panel.btn_history.parentWidget()
        buttons = [panel.btn_recheck, panel.btn_history, panel.btn_modified, panel.btn_ignore, panel.btn_restore]
        rects = []
        for button in buttons:
            if button.isVisible():
                assert button.width() >= button.sizeHint().width()
                assert bar.rect().contains(button.geometry())
                assert not any(r.intersects(button.geometry()) for r in rects)
                rects.append(button.geometry())
        assert panel.btn_history.isVisible()
        assert panel.btn_history.accessibleName() == panel.btn_history.text()

    for mode in ("pink", "dark", "light"):
        desktop.apply_theme(mode, save=False)
        check_fit(405)
        assert panel.btn_history.text() == "查看已修改 12"
        assert panel.btn_recheck.geometry().bottom() < panel.btn_history.y()
        check_fit(700)
        assert abs(panel.btn_recheck.geometry().center().y() - panel.btn_history.geometry().center().y()) <= 1
        panel.btn_history.click()
        check_fit(405)
        assert panel.btn_history.text() == "返回待处理 123"
        assert panel.btn_modified.text() == "撤销标记"
        panel.btn_history.click()


def test_relayout_action_centred_in_tab_header_and_pause_setting_saved(desktop, tmp_path):
    _result(desktop, tmp_path)
    desktop.inspector.select("template")
    panel = desktop.template_panel
    button = panel.btn_relayout
    for width in (405, 700):
        desktop.inspector.setFixedWidth(width)
        for idx in (0, 1):
            panel.tabs.setCurrentIndex(idx)
            QApplication.processEvents()
            centre = button.mapTo(panel.tabs, button.rect().center())
            tab_bar = panel.tabs.tabBar()
            assert not panel.tabs.documentMode()
            assert abs(centre.y() - tab_bar.geometry().center().y()) <= 2
            assert button.width() >= button.sizeHint().width()
            assert button.mapTo(panel.tabs, QPoint()).x() > tab_bar.tabRect(1).right()
            assert button.mapTo(panel.tabs, button.rect().topRight()).x() < panel.tabs.width() - 4
    desktop.inspector.select("audio")
    audio = desktop.audio_panel
    assert audio.spin_pause_gain.isVisible() and audio.spin_pause_gain.value() == 0
    audio.spin_pause_gain.setValue(-3)
    audio.btn_light.click()
    assert desktop._current_mix_config().pause_gain_db == -3
    desktop._save_project_settings()
    saved = ConfigStore(desktop.store.base_dir).get_active_project()
    assert saved.audio_config.pause_gain_db == -3


def test_frame_keys_present_adjacent_video_frames_in_popout(desktop, tmp_path):
    video = tmp_path / "clip.mp4"
    shutil.copyfile(CLIP, video)
    task = EpisodeTask("clip", "第01集", str(video))
    task.media_info = MediaInfo(str(video), video.name, "mp4", 21500, 320, 180, 30, "30/1", "16:9", Orientation.LANDSCAPE)
    _select(desktop, [task])
    monitor = desktop.monitor
    _wait_for(lambda: monitor.sink.videoFrame().isValid())
    desktop._open_video_preview()
    dialog = desktop._video_preview
    dialog.play_button.setFocus()
    for frame, key in [(1, Qt.Key_Right), (2, Qt.Key_Right), (3, Qt.Key_Right), (2, Qt.Key_Left)]:
        QTest.keyClick(dialog.play_button, key)
        _wait_for(lambda frame=frame: round(monitor.sink.videoFrame().startTime() * 30 / 1_000_000) == frame)
        assert monitor.position_ms == desktop.waveform_widget.canvas.playhead_ms == round(1000 * frame / 30)
    dialog.close()


def test_timeline_point_cut_merge_and_undo(desktop, tmp_path):
    result = _result(desktop, tmp_path)
    timeline = desktop.waveform_widget
    canvas = timeline.canvas
    canvas.px_per_sec = 200
    canvas.view_start_ms = 0
    point = QPoint(round(canvas._ms_to_x(2040)), round(canvas._sub_rect().center().y()))
    QTest.mouseClick(canvas, Qt.LeftButton, pos=point)
    assert canvas.playhead_ms == desktop.monitor.position_ms == 2040
    desktop._on_table_cue_selected(1)
    assert canvas.playhead_ms == 2040
    timeline.btn_split.click()
    cues = result.processed_cues
    assert [(c.start_ms, c.end_ms) for c in cues[1:3]] == [(1600, 2039), (2040, 2700)]
    assert canvas.selected_cue_idx == 2
    assert canvas.playhead_ms == 2040
    timeline._update_merge_menu()
    timeline.merge_prev.trigger()
    assert [c.effective_text for c in result.processed_cues] == [c.raw_text for c in result.raw_cues]
    assert canvas.selected_cue_idx == 1
    desktop.undo_stack.undo()
    assert len(result.processed_cues) == 4
    desktop.undo_stack.undo()
    assert len(result.processed_cues) == 3
    desktop.undo_stack.redo()
    assert result.processed_cues[2].start_ms == 2040
    timeline.canvas.set_selected_cue(0)
    timeline._update_merge_menu()
    assert not timeline.merge_prev.isEnabled()
    assert timeline.merge_next.isEnabled()


def test_sentence_volume_applies_and_undo_rebuilds_mix(desktop, tmp_path, monkeypatch):
    from drama_studio.gui.widgets.edit_tools import SentenceVolumeDialog
    from drama_studio.models import GainRange

    _result(desktop, tmp_path)
    task = desktop.tasks[0]
    task.gain_ranges = [GainRange(1600, 2700, 1.5)]
    desktop.waveform_widget.canvas.set_selected_cue(1)
    calls = []
    monkeypatch.setattr(desktop, "_relevel_current_audio",
                        lambda: calls.append(deepcopy(desktop._current_mix_config().gain_ranges)))

    def adjust(dialog):
        dialog.up.click()
        dialog.reset.click()
        assert dialog.db == 0
        dialog.down.click()
        assert dialog.db == -2
        return dialog.DialogCode.Accepted

    monkeypatch.setattr(SentenceVolumeDialog, "exec", adjust)
    desktop._adjust_sentence_volume()
    _wait_for(lambda: len(calls) == 1)
    assert calls[0] == [GainRange(1600, 2700, 1.5), GainRange(1600, 2700, -2, sentence=True)]
    desktop.undo_stack.undo()
    _wait_for(lambda: len(calls) == 2)
    assert calls[-1] == [GainRange(1600, 2700, 1.5)]


def test_single_sentence_option_roundtrip(desktop):
    from drama_studio.models import SubtitleTemplate

    panel = desktop.template_panel
    panel.set_template(SubtitleTemplate.preset_english_portrait())
    assert panel.chk_sentence.isChecked()
    panel.chk_sentence.click()
    assert not panel.current_template().single_sentence
    assert not SubtitleTemplate.from_dict(panel.current_template().to_dict()).single_sentence
    panel.set_template(SubtitleTemplate.preset_portrait_9_16())
    assert not panel.chk_sentence.isChecked()


def test_ai_control_live_bridge_and_stale_writes(desktop, tmp_path, monkeypatch):
    import json
    from concurrent.futures import ThreadPoolExecutor
    from http.client import HTTPConnection
    from drama_studio.bridge.ai_client import call
    from drama_studio.bridge.xiaolu_bridge import XingJiangBridgeServer

    res = _result(desktop, tmp_path)
    win = desktop
    monkeypatch.setenv("DRAMA_STUDIO_HOME", str(win.store.base_dir))
    discovery = win.store.base_dir / "bridge" / "ai-control.json"
    server = XingJiangBridgeServer(
        on_handoff=lambda _: None, get_status=lambda: {}, bridge_file=tmp_path / "bridge.json",
        profile_dir=win.store.base_dir, control=win.control.request,
    )
    win._xiaolu_server = server
    assert server.start() > 0
    server.enable_control(True)
    try:
        conn = HTTPConnection("127.0.0.1", server.port, timeout=2)
        conn.request("POST", "/api/ai/v1", b"{}", {"Content-Type": "application/json"})
        assert conn.getresponse().status == 403
        conn.close()
        with ThreadPoolExecutor(1) as pool:
            def send(op, **params):
                job = pool.submit(call, {"op": op, **params})
                _wait_for(job.done, 8)
                return job.result()

            first = send("snapshot", timings=True)
            assert first["cue_count"] == 3 and first["cues"][1]["text"] == "第二个测试"
            assert "token" not in json.dumps(first)
            assert not send("edit", changes=[])["ok"]
            assert not send("edit", revision=first["revision"], changes=[
                {"cue": 1, "text": "改动"}, {"cue": 2, "start_ms": 999}
            ])["ok"]
            assert res.processed_cues[0].effective_text == "第一个测试"
            cut = send("split", cue=2, ms=2023, revision=first["revision"])
            assert cut["ok"] and cut["cue_count"] == 4
            assert res.processed_cues[2].start_ms == 2023
            assert send("undo", revision=first["revision"])["error"] == "stale_revision"
            merged = send("merge", first=2, last=3, revision=cut["revision"])
            assert merged["ok"] and merged["cue_count"] == 3
            undone = send("undo", revision=merged["revision"])
            assert undone["ok"] and undone["cue_count"] == 4
            done = send("redo", revision=undone["revision"])
            assert done["ok"] and done["cue_count"] == 3
            updated = send("edit", revision=done["revision"], changes=[{"cue": 2, "text": "测试正文", "end_ms": 2500}])
            assert updated["ok"] and res.processed_cues[1].effective_text == "测试正文"
            assert res.processed_cues[1].end_ms == 2500
            assert not send("split", cue=2, ms=1601, revision=updated["revision"])["ok"]
            assert send("seek", ms=1789, revision=updated["revision"])["playhead_ms"] == 1789
            assert not send("arbitrary_action")["ok"]
            original = discovery.read_text(encoding="utf8")
            win.act_ai.setChecked(False)
            assert not discovery.exists()
            win.act_ai.setChecked(True)
            assert discovery.read_text(encoding="utf8") != original
            assert send("status")["ok"]
    finally:
        server.stop()
        win._xiaolu_server = None
    assert not discovery.exists()
