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
from PySide6.QtWidgets import QApplication, QPlainTextEdit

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
    assert _fmt_ms(59_999) == "01:00.0"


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


def test_background_model_download_has_one_owner_and_defers_shutdown(desktop, monkeypatch):
    from threading import Event
    from drama_studio.gui.widgets import model_manager_dialog as models

    entered, release = Event(), Event()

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
        assert not desktop.close() and desktop.isVisible()
        assert "模型" in desktop.lbl_status.text()
    finally:
        release.set()
        if panel.active_download:
            panel.active_download.wait(5000)
    _wait_for(lambda: not desktop.isVisible())
    assert not panel.active_download and panel.model_dir_button.isEnabled()
