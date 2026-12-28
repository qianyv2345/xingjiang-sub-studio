"""Regressions for multi-file drops, source-order timing and batch recovery."""

from __future__ import annotations

from itertools import permutations
import json
import os
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QEvent
from PySide6.QtWidgets import QApplication, QMessageBox

from drama_studio.align.engine import _apply_padding_and_merge, _group_cues_into_windows
from drama_studio.batch import BatchRun, mark_failed
from drama_studio.cache import (
    load_leveling_meta_cache,
    load_vad_cache,
    valid_cached_wav,
)
from drama_studio.config import ConfigStore
from drama_studio.gui.main_window import MainWindow
from drama_studio.media.inputs import check_episode_inputs, source_stamp
from drama_studio.media.pairing import import_media, pair_media_files
from drama_studio.models import EpisodeTask, SubtitleCue, SubtitleTemplate
from drama_studio.nlp.segmenter import verify_text_integrity
from drama_studio.nlp.srt_io import load_srt, save_srt
from drama_studio.queue_session import load_session, save_session


def _file(root, name):
    path = root / name
    path.parent.mkdir(exist_ok=True, parents=True)
    path.touch()
    return path


def _batch(root):
    videos = [_file(root / "粗剪", f"{ep}.mp4") for ep in range(57, 62)]
    srts = [_file(root / "字幕", f"{ep}.srt") for ep in range(57, 62)]
    return videos, srts


@pytest.fixture
def desktop(tmp_path):
    app = QApplication.instance() or QApplication([])
    store = ConfigStore(tmp_path / "cfg")
    store.preferences.update(
        auto_extract_on_import=False,
        xiaolu_auto_export_push=False,
        xiaolu_projects_root="",
    )
    win = MainWindow(store, enable_bridge=False)
    try:
        yield win
    finally:
        for worker in [win._proc_worker, *win._probe_workers, win._relayout_worker, win._relevel_worker]:
            if worker and worker.isRunning():
                assert worker.wait(5000)
        app.processEvents()
        assert win.close()
        win.deleteLater()
        app.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def test_last_episode_removal_releases_the_video_preview(desktop):
    video = Path(__file__).parent / "fixtures" / "第01集_粗剪.mp4"
    task = EpisodeTask("preview", "第01集", str(video))
    desktop.tasks = [task]
    desktop.current_task_id = task.task_id
    desktop._open_video_preview()
    preview = desktop._video_preview
    assert preview.isVisible() and not preview.player.source().isEmpty()
    desktop._on_remove_episode(task.task_id)
    assert not desktop.tasks and not desktop.current_task_id
    assert not preview.isVisible() and preview.player.source().isEmpty()


def test_batch_pairing_independent_of_order(tmp_path):
    videos, srts = _batch(tmp_path)
    for order in permutations(srts):
        tasks, _ = pair_media_files(videos[::-1])
        result = import_media(tasks, list(order))
        assert not result.unmatched_srts and result.subtitle_count == 5
        assert [t.srt_path for t in tasks] == list(map(str, srts))


def test_late_drop_from_selected_fourth_row_and_queue_restore(tmp_path, desktop):
    videos, srts = _batch(tmp_path)
    desktop.tasks, _ = pair_media_files(videos)
    desktop.current_task_id = desktop.tasks[3].task_id
    desktop.import_panel.set_tasks(desktop.tasks, desktop.current_task_id)
    for task in desktop.tasks:
        task.status = "done"
    desktop.import_paths(list(map(str, srts)))
    assert [t.srt_path for t in desktop.tasks] == list(map(str, srts))
    assert desktop.current_task_id == desktop.tasks[3].task_id
    assert all(t.status == "pending" for t in desktop.tasks)
    assert "60.srt" in desktop.import_panel.lbl_script_status.text()
    restored, current = load_session(desktop.store.base_dir, "default")
    assert current == desktop.current_task_id
    assert [t.srt_path for t in restored] == list(map(str, srts))


def test_conflicting_single_number_and_duplicate_takes_are_not_guessed(tmp_path):
    a = _file(tmp_path / "A", "第11集.mp4")
    b = _file(tmp_path / "B", "第11集.mp4")
    wrong = _file(tmp_path, "12.srt")
    ambiguous = _file(tmp_path, "11.srt")
    tasks, unused = pair_media_files([a, wrong])
    assert not tasks[0].srt_path and unused == [str(wrong)]
    tasks, unused = pair_media_files([a, b, ambiguous])
    assert not any(t.srt_path for t in tasks) and unused == [str(ambiguous)]
    local = _file(a.parent, "第11集.srt")
    tasks, unused = pair_media_files([b, a, local, ambiguous])
    assert {t.video_path: t.srt_path for t in tasks} == {
        str(a): str(local),
        str(b): str(ambiguous),
    }
    t, unused = pair_media_files(
        [a, _file(tmp_path, "11_甲.srt"), _file(tmp_path, "11_乙.srt")]
    )
    assert not t[0].srt_path and len(unused) == 2


def test_same_drop_with_old_and_new_videos_and_an_explicit_replacement(tmp_path):
    videos, srts = _batch(tmp_path)
    tasks, _ = pair_media_files(videos[:2])
    old = _file(tmp_path / "old", "57.srt")
    tasks[0].srt_path = str(old)
    report = import_media(tasks, [srts[0].parent, *videos])
    assert tasks[0].srt_path == str(old)
    assert report.unmatched_srts == [srts[0]]
    report = import_media(tasks, [srts[0]])
    assert tasks[0].srt_path == str(srts[0]) and report.changed == {tasks[0].task_id}
    assert not import_media(tasks, [srts[0]]).changed


def test_conflicting_previous_session_needs_explicit_manual_confirmation(
    tmp_path, desktop, monkeypatch
):
    videos, srts = _batch(tmp_path)
    srts[1].write_text("1\n00:00:00,100 --> 00:00:00,999\n声音\n", encoding="utf8")
    task = EpisodeTask("t", "第57集", str(videos[0]), str(srts[1]))
    with pytest.raises(ValueError, match="集号"):
        check_episode_inputs(task, 3000)
    desktop.tasks = [task]
    desktop.current_task_id = "t"
    monkeypatch.setattr(
        QMessageBox, "question", lambda *args: QMessageBox.StandardButton.Yes
    )
    desktop._on_srt_bound("t", task.srt_path)
    loaded, _ = load_session(desktop.store.base_dir, "default")
    assert len(check_episode_inputs(loaded[0], 3000)) == 1
    loaded[0].srt_path = str(srts[2])
    with pytest.raises(ValueError, match="集号"):
        check_episode_inputs(loaded[0], 3000)


def test_preflight_tolerates_small_rounding_but_rejects_unusable_subtitles(tmp_path):
    srt = _file(tmp_path, "1.srt")
    task = EpisodeTask("1", "第1集", "1.mp4", str(srt))
    with pytest.raises(ValueError, match="没有可读取"):
        check_episode_inputs(task, 1000)
    srt.write_text("1\n00:00:00,100 --> 00:00:01,090\n你好\n", encoding="utf8")
    assert check_episode_inputs(task, 1000)[0].end_ms == 1090
    before = source_stamp(task)
    srt.write_text("1\n00:00:09,000 --> 00:00:10,090\n另一条\n", encoding="utf8")
    assert source_stamp(task) != before
    with pytest.raises(ValueError, match="粗剪版本"):
        check_episode_inputs(task, 1000)


def test_adjacent_dialogue_cannot_share_an_earlier_silence_or_change_order(tmp_path):
    raw = [
        SubtitleCue(1, 89400, 90066, "老师！"),
        SubtitleCue(2, 90066, 91400, "我们出发吗？"),
        SubtitleCue(3, 91400, 92033, "走。"),
    ]
    vad = [(85600, 89152), (89440, 91904), (92864, 95104)]
    windows = _group_cues_into_windows(raw, vad, {}, 0, 100000)
    assert all(
        a.window_end_ms <= b.window_start_ms for a, b in zip(windows, windows[1:])
    )
    assert all(
        w.window_start_ms <= w.cues[0].start_ms and w.window_end_ms >= w.cues[-1].end_ms
        for w in windows
    )
    # Previously cached estimates crossed even when their source indices did not.
    estimates = [
        SubtitleCue(1, 89592, 89972, "老师！"),
        SubtitleCue(2, 89296, 91363, "我们出发吗？"),
        SubtitleCue(3, 91401, 91816, "走。"),
    ]
    corrected = _apply_padding_and_merge(
        estimates, SubtitleTemplate.preset_portrait_9_16(), 100000
    )
    result = load_srt(save_srt(corrected, tmp_path / "check.srt"))
    assert verify_text_integrity(raw, result)[0]
    assert all(a.end_ms < b.start_ms for a, b in zip(result, result[1:]))
    assert not verify_text_integrity(raw, list(reversed(result)))[0]


def test_cancellation_only_touches_target_tasks_and_clears_stale_errors(tmp_path):
    tasks = [EpisodeTask(str(i), f"第{i}集", f"{i}.mp4") for i in range(5)]
    mark_failed(tasks[1], "old error")
    batch = BatchRun.start(tasks[1:4])
    assert not tasks[1].error_message
    assert batch.progress("1", 0.6, "检查") == 20
    assert batch.progress("1", 0.4, "对齐") == 20
    mark_failed(tasks[1], "本集错误")
    assert batch.progress("2", 0.5, "对齐") == 50
    summary = batch.finish(cancelled=True)
    assert "失败 1" in summary and "已取消 2" in summary
    save_session(tmp_path, "test", tasks, "2")
    restored, _ = load_session(tmp_path, "test")
    assert [t.status for t in restored] == [
        "pending",
        "error",
        "cancelled",
        "cancelled",
        "pending",
    ]


def test_failed_batch_nonmodal_pick_and_retry_only_errors(
    tmp_path, desktop, monkeypatch
):
    tasks, _ = pair_media_files(_batch(tmp_path)[0])
    desktop.tasks = tasks
    desktop.current_task_id = tasks[0].task_id
    desktop.import_panel.set_tasks(tasks, desktop.current_task_id)
    desktop._batch = BatchRun.start(tasks[:2])
    desktop._run_project_id = "default"
    desktop._set_batch_busy(True)
    assert (
        not desktop.combo_project.isEnabled()
        and not desktop.import_panel.btn_bind_srt.isEnabled()
    )
    monkeypatch.setattr(
        QMessageBox, "warning", lambda *a: pytest.fail("blocking modal")
    )
    desktop._on_task_failed(tasks[0].task_id, "第一个失败原因")
    desktop._on_task_failed(tasks[1].task_id, "第二个失败原因")
    desktop._on_all_finished(False)
    assert desktop.combo_project.isEnabled()
    assert "失败 2" in desktop.lbl_status.text()
    assert "第一个失败原因" in desktop.import_panel.table.item(0, 3).toolTip()
    desktop.import_panel.btn_next_failure.click()
    assert desktop.current_task_id == tasks[1].task_id
    assert "第二个失败原因" in desktop.import_panel.error_detail.text()
    requested = []
    monkeypatch.setattr(
        desktop, "_start_processing", lambda **kw: requested.append(kw["task_ids"])
    )
    desktop.import_panel.btn_retry_failed.click()
    assert requested == [{t.task_id for t in tasks[:2]}]
    assert "第二个失败原因" in (
        desktop.store.base_dir / "logs/processing.log"
    ).read_text("utf8")


def test_invalid_cached_wav_vad_or_level_metadata_is_not_a_hit(tmp_path):
    audio = tmp_path / "test.wav"
    sf.write(audio, np.zeros(48000, np.float32), 48000, subtype="PCM_24")
    assert valid_cached_wav(audio, 48000, 24, frames=48000)
    assert not valid_cached_wav(audio, 48000, 16, duration_ms=1000)
    audio.write_bytes(audio.read_bytes()[:4080])
    assert not valid_cached_wav(audio, 48000, 24, duration_ms=1000)
    audio.write_bytes(b"broken")
    assert not valid_cached_wav(audio, 48000, 24)
    meta = tmp_path / "test.json"
    for spans in [None, [[0, 2], [1, 100]], [[0, "bad"]], [[1, 2, 3]], [[-1, 2]]]:
        meta.write_text(json.dumps({"vad_spans": spans}))
        assert load_vad_cache(meta, 5000) is None
    meta.write_text(json.dumps({"report": {}}))
    assert load_leveling_meta_cache(meta) is None


def test_wrong_episode_script_needs_manual_consent_persisted_per_file(
    tmp_path, desktop, monkeypatch
):
    video = _file(tmp_path, "第57集.mp4")
    other = _file(tmp_path, "第58集.md")
    task = EpisodeTask("57", "第57集", str(video), script_path=str(other))
    with pytest.raises(ValueError, match="集号不一致"):
        check_episode_inputs(task, 20000)
    desktop.tasks = [task]
    desktop.current_task_id = task.task_id
    desktop.import_panel.set_tasks(desktop.tasks, task.task_id)
    monkeypatch.setattr(
        QMessageBox, "question", lambda *a: QMessageBox.StandardButton.Yes
    )
    desktop._on_script_bound(task.task_id, str(other))
    restored, _ = load_session(desktop.store.base_dir, "default")
    assert restored[0].confirmed_script_path == str(other)
    assert check_episode_inputs(restored[0], 20000) == []
    restored[0].script_path = str(_file(tmp_path, "第59集.md"))
    with pytest.raises(ValueError, match="集号不一致"):
        check_episode_inputs(restored[0], 20000)


def test_damaged_session_saved_as_backup_and_invalid_current_recovers(
    tmp_path, desktop
):
    root = desktop.store.base_dir
    folder = root / "sessions"
    folder.mkdir(exist_ok=True)
    path = folder / "default.json"
    path.write_bytes(b'{"version":1,"tasks":[')
    desktop._session_project = ""
    desktop._restore_queue()
    desktop._save_queue()
    (backup,) = folder.glob("default.unreadable-*.bak")
    assert backup.read_bytes() == b'{"version":1,"tasks":['
    assert load_session(root, "default") == ([], "")
    save_session(root, "default", [EpisodeTask("good", "第57集", "57.mp4")], "stale")
    assert load_session(root, "default")[1] == "good"


def test_real_worker_skips_invalid_first_srt_then_retries_only_failed_episode(
    tmp_path, desktop
):
    """Use actual Qt signals, FFmpeg, WAV, leveling, SRT export, and an offline alignment fallback."""
    from PySide6.QtCore import QEventLoop, QTimer
    from drama_studio.app import configure_runtime_environment

    configure_runtime_environment()
    fixture = Path(__file__).parent / "fixtures"
    win = desktop
    win.store.preferences.update(
        model_cache_dir=str(tmp_path / "models"),
        work_cache_dir=str(tmp_path / "cache"),
        xiaolu_sync_enabled=False,
    )
    win.edit_out_dir.setText(str(tmp_path / "export"))
    win.combo_aligner.setCurrentIndex(win.combo_aligner.findData("vad_fallback"))
    win.combo_device.setCurrentIndex(win.combo_device.findData("cpu"))
    video = str(fixture / "第01集_粗剪.mp4")
    srt = str(fixture / "第01集_粗剪.srt")
    bad = EpisodeTask("bad", "坏字幕", video, srt_path=str(tmp_path / "missing.srt"))
    good = EpisodeTask("good", "好字幕", video, srt_path=srt)
    win.tasks = [bad, good]
    win.current_task_id = "bad"
    win.import_panel.set_tasks(win.tasks, win.current_task_id)

    def finish_batch():
        loop = QEventLoop()
        timer = QTimer()
        timer.setSingleShot(True)
        timer.timeout.connect(loop.quit)
        timer.start(60000)
        win._proc_worker.finished.connect(loop.quit)
        loop.exec()
        timer.stop()
        QApplication.processEvents()
        assert win._proc_worker is None and win._batch is None

    win._start_processing(batch=True)
    finish_batch()
    assert bad.status == "error" and "missing.srt" in bad.error_message
    assert good.status == "done" and "wav" in win.results["good"].exported_files
    first_delivery = dict(win.results["good"].exported_files)
    bad.srt_path = srt
    win._retry_failed()
    assert set(win._batch.tasks) == {"bad"}
    finish_batch()
    assert good.status == bad.status == "done"
    assert (
        not bad.error_message and win.results["good"].exported_files == first_delivery
    )
    assert len(list((tmp_path / "export").rglob("*.srt"))) == 2
    log = (win.run_log.directory / "processing.log").read_text("utf8")
    assert "missing.srt" in log and "timings_ms=" in log


def test_relayout_keeps_manual_corrections_and_locked_cue_times():
    from drama_studio.align.engine import relayout_cues_with_template
    from drama_studio.models import CharTimestamp

    corrected = SubtitleCue(
        1,
        500,
        1200,
        "起雾",
        "齐物",
        char_timings=[CharTimestamp("起", 600, 800), CharTimestamp("雾", 800, 1100)],
    )
    locked = SubtitleCue(2, 2100, 2800, "留住", "留住！", locked=True)
    out, _, intact = relayout_cues_with_template(
        [corrected, locked],
        SubtitleTemplate.preset_portrait_9_16(),
        duration_ms=4000,
        vad_spans=[],
        audio_16k=np.zeros(64000, dtype=np.float32),
    )
    assert intact and out[0].effective_text == "齐物"
    assert corrected.raw_text == "起雾" and corrected.char_timings[0].char == "起"
    assert out[-1].locked and out[-1].effective_text == "留住！"
    assert (out[-1].start_ms, out[-1].end_ms) == (2100, 2800)


def test_background_queue_reviews_resume_only_with_matching_approval(
    tmp_path, desktop, monkeypatch
):
    from contextlib import closing
    from copy import deepcopy
    from drama_studio import pipeline
    from drama_studio.align.asr_engine import ASRRunResult
    from drama_studio.align.base import ASRSegment
    from drama_studio.bridge.job_review import load_review, prepare_review, save_review
    from drama_studio.bridge.jobs import JobQueue
    from drama_studio.gui.widgets.job_center import JobCenter
    from drama_studio.gui.widgets.job_review_dialog import JobReviewDialog
    from drama_studio.nlp.transcript_review import pending_checks

    root = desktop.store.base_dir
    project = desktop.store.get_active_project()
    project.resolve_project_id = "review-fixture-project"
    project.alignment_config.backend = "vad_fallback"
    project.alignment_config.device = "cpu"
    project.alignment_config.language = "zh"
    project.export_config.output_dir = str(tmp_path / "deliveries")
    desktop.store.preferences.update(
        model_cache_dir=str(tmp_path / "models"), work_cache_dir=str(tmp_path / "cache")
    )
    fixture = Path(__file__).parent / "fixtures"
    script = tmp_path / "第01集.md"
    script.write_text("都准备好了吗？\n好。\n你跟我去。\n那就出发吧！", encoding="utf8")
    desktop.tasks = [
        EpisodeTask("invalid", "无集号", str(tmp_path / "无集号.mov")),
        EpisodeTask(
            "ready", "第01集", str(fixture / "第01集_粗剪.mp4"), script_path=str(script)
        ),
    ]
    center = JobCenter(desktop)
    monkeypatch.setattr(pipeline, "select_asr_model_id", lambda *a: ("mock", []))
    monkeypatch.setattr(
        pipeline,
        "run_asr_transcription",
        lambda *a, **kw: ASRRunResult(
            [
                ASRSegment(500, 1800, "都准备好了吗"),
                ASRSegment(5800, 7150, "那就出发吧"),
            ],
            "zh",
            "mock",
        ),
    )
    with closing(JobQueue(center.root)) as queue:
        center._submit(queue)
        assert "1 集未入队" in center.label.text()
        (job,) = queue.history()
        ident = job["id"]
        response = queue.run(desktop.store, ident)
        assert response["state"] == "blocked" and response["phase"] == "等待文稿确认"
        assert response["result"]["qc"]["reason"] == "awaiting_confirmation"
        assert not list((tmp_path / "deliveries").rglob("*.srt"))
        with pytest.raises(ValueError, match="交付检查"):
            queue.return_outputs(ident, desktop.store)
        review_id = response["result"]["review_id"]
        center.refresh()
        center.list.setCurrentRow(0)
        assert center.review_button.isEnabled()
        dialog = JobReviewDialog(root, review_id, center)
        dialog.audio.setMuted(True)
        assert len(pending_checks(dialog.report)) == 2
        with pytest.raises(ValueError, match="仍有"):
            save_review(root, dialog.record, release=True)
        dialog.panel.confirm.click()
        assert not dialog.resume.isEnabled()
        dialog.reject()
        assert dialog.player.source().isEmpty()
        dialog.deleteLater()
        QApplication.processEvents()
        record = load_review(root, review_id)
        assert len(pending_checks(record["report"])) == 1 and not record["released"]
        # Simulate closing the window, retrying and reloading on another day.
        queue.control(ident, "retry")
        assert queue.run(desktop.store)["state"] == "blocked"
        dialog = JobReviewDialog(root, review_id, center)
        dialog.audio.setMuted(True)
        dialog.panel.confirm.click()
        assert dialog.resume.isEnabled()
        assert not load_review(root, review_id)["released"]
        dialog.resume.click()
        assert dialog.player.source().isEmpty()
        assert load_review(root, review_id)["released"]
        dialog.deleteLater()
        QApplication.processEvents()
        queue.control(ident, "retry")
        completed = queue.run(desktop.store)
        assert completed["state"] == "done" and completed["attempts"] == 3
        files = completed["result"]["files"]
        assert all(Path(p).exists() for p in files.values())
        assert "resolve-" in files["srt"]
        report = json.loads(Path(files["report"]).read_text("utf8"))[
            "script_match_report"
        ]
        assert report["review_count"] == 0 and not pending_checks(report)
        assert completed["result"].get("toolbox_return") is None
        # Reusing a different job binding must create a fresh pending review.
        from types import SimpleNamespace

        revised = deepcopy(record["report"])
        for item in revised["differences"]:
            item["confirmed"] = False
        copy = SimpleNamespace(
            processed_cues=load_srt(files["srt"]),
            script_match_report=revised,
            episode_label="fixture",
            extracted_wav_path=record["wav"],
        )
        new_review = prepare_review(root, "new-binding", copy)
        assert (
            new_review
            and new_review != review_id
            and pending_checks(copy.script_match_report)
        )
    center.close()
    center.deleteLater()
    QApplication.processEvents()


def test_stage_menu_respects_saved_text_and_discards_an_outdated_mix(
    tmp_path, desktop, monkeypatch
):
    from copy import deepcopy
    from drama_studio.app import configure_runtime_environment
    from drama_studio.models import AlignmentConfig, AudioLevelingConfig, ExportConfig
    from drama_studio.pipeline import process_single_episode
    from drama_studio.queue_session import load_edit_state

    configure_runtime_environment()
    fixture = Path(__file__).parent / "fixtures"
    win = desktop
    errors = []
    monkeypatch.setattr(
        QMessageBox, "warning", lambda *args: errors.append(str(args[-1]))
    )
    task = EpisodeTask(
        "mix",
        "第1集",
        str(fixture / "第01集_粗剪.mp4"),
        srt_path=str(fixture / "第01集_粗剪.srt"),
    )
    win.tasks = [task]
    win.current_task_id = task.task_id
    win.import_panel.set_tasks(win.tasks, task.task_id)
    result = process_single_episode(
        task,
        SubtitleTemplate.preset_portrait_9_16(),
        AudioLevelingConfig(),
        AlignmentConfig(backend="vad_fallback", device="cpu"),
        ExportConfig(output_dir=str(tmp_path / "out")),
        tmp_path / "models",
        tmp_path / "cache",
    )
    win._on_task_completed(task.task_id, result)
    original = Path(result.processed_wav_path)
    saved = original.read_bytes()
    edited = deepcopy(result.processed_cues)
    edited[0].display_text = "手动校正"
    edited[0].locked = True
    win._on_cues_edited("手动校正", result.processed_cues, edited)
    assert result.processed_cues[0].effective_text == "手动校正"

    win.act_relayout_only.trigger()
    assert not win._proc_worker and win._relayout_worker.wait(30000)
    QApplication.processEvents()
    assert win._relayout_source is None and not errors
    assert "重新断句" in win.lbl_status.text()
    timeline = deepcopy(result.processed_cues)
    assert timeline[0].effective_text == "手动校正"
    win.act_relevel_only.trigger()
    assert not win._proc_worker and win._relevel_worker.wait(30000)
    assert win._relevel_worker.staged_wav.is_file()
    QApplication.processEvents()
    assert not errors and not win._relevel_worker.staged_wav.exists()
    mix = Path(result.processed_wav_path)
    assert mix != original and original.read_bytes() == saved
    first_mix = mix.read_bytes()
    assert result.processed_cues == timeline and task.qc_status == "pending"
    assert (
        load_edit_state(win.store.base_dir, win._session_project, task).processed_cues
        == timeline
    )

    # Complete the render, then change the gain before the main thread
    # accepts its delivery. The previous file must stay byte-for-byte intact.
    cfg = win.audio_panel.current_config()
    cfg.output_gain_db -= 4
    win.audio_panel.set_config(cfg)
    win.act_relevel_only.trigger()
    assert win._relevel_worker.wait(30000)
    assert win._relevel_worker.staged_wav.read_bytes() != first_mix
    assert mix.read_bytes() == first_mix
    cfg.output_gain_db -= 1
    win.audio_panel.set_config(cfg)
    QApplication.processEvents()
    assert "保留原有混音" in win.lbl_status.text()
    assert mix.read_bytes() == first_mix and not win._relevel_worker.staged_wav.exists()
    assert result.processed_cues == timeline and not errors

    win.act_relevel_only.trigger()
    assert win._relevel_worker.wait(30000)
    win.current_task_id = "different-episode"
    QApplication.processEvents()
    assert not win._relevel_worker.staged_wav.exists()
    assert mix.read_bytes() == first_mix
    win.current_task_id = task.task_id
    win.act_relevel_only.trigger()
    assert win._relevel_worker.wait(30000)
    QApplication.processEvents()
    assert not errors and mix.read_bytes() != first_mix
    assert result.processed_cues == timeline


def test_script_batch_switch_uses_only_project_scripts_and_preserves_srt(
    desktop, tmp_path, monkeypatch
):
    win = desktop
    videos, srts = _batch(tmp_path)
    tasks, _ = pair_media_files([*videos, *srts])
    win.tasks, win.current_task_id = tasks, tasks[-1].task_id
    win.import_panel.set_tasks(tasks, win.current_task_id)
    folder = win.store.project_episodes_dir(win._session_project)
    for n in range(57, 61):
        (folder / f"第{n}集.md").write_text("文稿", encoding="utf8")
    _file(folder / "archive", "第61集.md")
    custom = _file(tmp_path / "manual", "57.txt")
    tasks[0].script_path = str(custom)
    notices = []
    monkeypatch.setattr(
        QMessageBox, "information", lambda *args: notices.append(args[-1])
    )
    win.act_batch_script.trigger()
    assert "第61集" in notices[0] and all(t.task_mode == "auto" for t in tasks)
    (folder / "第61集.md").write_text("补绑", encoding="utf8")
    monkeypatch.setattr(
        QMessageBox, "question", lambda *a: QMessageBox.StandardButton.No
    )
    win.act_batch_script.trigger()
    assert all(t.task_mode == "auto" for t in tasks) and not tasks[-1].script_path
    monkeypatch.setattr(
        QMessageBox, "question", lambda *a: QMessageBox.StandardButton.Yes
    )
    wording = win._engine_settings_dlg.combo_wording
    wording.setCurrentIndex(wording.findData("balanced"))
    win.act_batch_script.trigger()
    assert win.combo_run_scope.currentData() == "batch"
    assert (
        win.store.get_active_project().alignment_config.script_text_policy == "strict"
    )
    assert [Path(t.srt_path) for t in tasks] == srts
    assert [Path(t.script_path) for t in tasks] == [
        custom,
        *(folder / f"第{n}集.md" for n in range(58, 62)),
    ]
    restored, current = load_session(win.store.base_dir, win._session_project)
    assert current == tasks[-1].task_id and not win._proc_worker
    assert all(
        t.task_mode == "script_match" and t.status == "pending" for t in restored
    )
    assert win.import_panel.combo_task_mode.currentData() == "script_match"


def test_script_batch_does_not_infer_episode_from_synthetic_row_number(tmp_path):
    from drama_studio.media.pairing import plan_script_batch

    task = EpisodeTask("sample", "第01集", str(_file(tmp_path, "片头.mp4")))
    folder = tmp_path / "文稿"
    _file(folder, "第01集.md")
    assert plan_script_batch([task], folder) == ({}, ["第01集"])


def test_per_mode_edits_never_replace_each_other_or_changed_input(tmp_path):
    from drama_studio.app import configure_runtime_environment
    from drama_studio.media.ffmpeg_wrapper import probe_media
    from drama_studio.models import PipelineResult
    from drama_studio.pipeline import _build_empty_audio_report
    from drama_studio.queue_session import save_edit_state, load_edit_state

    configure_runtime_environment()
    fixture = Path(__file__).parent / "fixtures"
    script = tmp_path / "第01集.md"
    script.write_text("按文稿", encoding="utf8")
    task = EpisodeTask(
        "id",
        "第1集",
        str(fixture / "第01集_粗剪.mp4"),
        srt_path=str(fixture / "第01集_粗剪.srt"),
        script_path=str(script),
    )
    meta = probe_media(task.video_path)
    result = PipelineResult(
        "第1集",
        meta,
        [],
        [SubtitleCue(1, 100, 200, "精修过的字幕")],
        [],
        _build_empty_audio_report(48000, 1, meta.duration_ms),
        "",
        "",
    )
    save_edit_state(tmp_path, "p", task, result)
    task.task_mode = "script_match"
    result.task_mode_used = "script_match"
    result.processed_cues[0].raw_text = "按文稿"
    save_edit_state(tmp_path, "p", task, result)
    assert load_edit_state(tmp_path, "p", task).processed_cues[0].raw_text == "按文稿"
    task.task_mode = "auto"
    assert (
        load_edit_state(tmp_path, "p", task).processed_cues[0].raw_text
        == "精修过的字幕"
    )
    task.task_mode = "script_match"
    script.write_text("改稿后", encoding="utf8")
    assert load_edit_state(tmp_path, "p", task) is None


def test_engine_dialog_cancel_project_isolation_and_apply(desktop):
    from copy import deepcopy
    from PySide6.QtCore import QTimer
    from drama_studio.models import AlignmentConfig, ExportConfig

    win = desktop
    dlg = win._engine_settings_dlg
    project = win.store.get_active_project()
    initial = deepcopy((project.alignment_config, project.export_config))

    def adjust(save):
        dlg.combo_device.setCurrentIndex(dlg.combo_device.findData("cpu"))
        dlg.combo_bit_depth.setCurrentIndex(dlg.combo_bit_depth.findData(16))
        dlg.combo_wording.setCurrentIndex(dlg.combo_wording.findData("balanced"))
        dlg.terms.setText("齐物，字词")
        win._save_project_settings()
        (dlg.accept if save else dlg.reject)()

    QTimer.singleShot(0, lambda: adjust(False))
    win._open_engine_settings()
    assert (project.alignment_config, project.export_config) == initial
    assert dlg.combo_device.currentData() == initial[0].device
    assert dlg.combo_wording.currentData() == "strict"
    assert dlg.combo_bit_depth.currentData() == initial[1].wav_bit_depth
    QTimer.singleShot(0, lambda: adjust(True))
    win._open_engine_settings()
    assert (
        project.alignment_config.device == "cpu"
        and project.export_config.wav_bit_depth == 16
    )
    assert project.alignment_config.protected_terms == ["齐物", "字词"]
    assert project.alignment_config.script_text_policy == "balanced"
    saved = ConfigStore(win.store.base_dir).get_active_project()
    assert (
        saved.alignment_config == project.alignment_config
        and saved.export_config == project.export_config
    )
    other = AlignmentConfig.from_dict(
        dict(
            backend="obsolete",
            device="unknown",
            resource_mode="old",
            min_script_match_confidence=0.64,
        )
    )
    dlg.load_settings(other, ExportConfig.from_dict({"wav_bit_depth": 8}))
    assert (
        dlg.combo_device.currentData() == "auto"
        and dlg.combo_aligner.currentData() == "auto"
    )
    assert (
        dlg.combo_bit_depth.currentData() == 24
        and dlg.combo_profile.currentData() == "balanced"
    )
    assert (
        dlg.combo_match.currentData() == 0.64
        and dlg.combo_wording.currentData() == "strict"
    )
    assert (
        project.alignment_config.device == "cpu"
        and project.export_config.wav_bit_depth == 16
    )
