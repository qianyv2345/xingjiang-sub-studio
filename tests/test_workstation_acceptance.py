import json
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
import subprocess

import numpy as np
import pytest
from PySide6.QtCore import QEvent, QEventLoop, QTimer
from PySide6.QtMultimedia import QMediaPlayer
from PySide6.QtNetwork import QNetworkReply
from PySide6.QtWidgets import QApplication

from drama_studio.align.engine import run_quality_checks
from drama_studio.bridge.jobs import JobQueue, validate
from drama_studio.bridge.receipts import deliver_files
from drama_studio.config import ConfigStore
from drama_studio.gui.release_check import ReleaseChecker
from drama_studio.gui.widgets.edit_tools import VideoPreview
from drama_studio.gui.widgets.subtitle_editor import SubtitleEditorPanel
from drama_studio.media.ffmpeg_wrapper import find_ffmpeg_binaries, probe_media
from drama_studio.models import AnomalyType, EpisodeTask, SubtitleCue, SubtitleTemplate
from drama_studio.nlp.script_extractor import extract_script_episodes
from drama_studio.nlp.script_io import parse_dialogue_script
from drama_studio.qc import inspect_source_audio


def app():
    return QApplication.instance() or QApplication([])


def test_vfr_packet_intervals_and_rational_timebase(tmp_path):
    ff, _ = find_ffmpeg_binaries()
    for label, graph in (
        ("cfr", "null"),
        ("vfr", "select='not(mod(n,2))+not(mod(n,3))'"),
    ):
        file = tmp_path / (label + ".mkv")
        subprocess.run(
            [
                str(ff),
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "color=s=32x32:r=30000/1001:d=3",
                "-vf",
                graph,
                "-fps_mode",
                "vfr",
                "-c:v",
                "ffv1",
                str(file),
            ],
            check=True,
        )
        meta = probe_media(file)
        assert meta.video_time_base
        assert meta.frame_rate_mode == (
            "sample_uniform" if label == "cfr" else "variable_observed"
        )


def test_source_qc_uses_timestamps_and_separate_review_types():
    audio = np.zeros((48000, 2))
    audio[12000:12005, 1] = 1
    audio[36000, 0] = 0.9
    result = inspect_source_audio(
        audio, 48000, [(100, 600)], SimpleNamespace(duration_ms=1000, after_lufs=-39)
    )
    by_type = {a.anomaly_type: a for a in result}
    assert abs(by_type[AnomalyType.AUDIO_CLIPPING].start_ms - 250) <= 1
    assert abs(by_type[AnomalyType.AUDIO_TRANSIENT].start_ms - 750) <= 1
    assert AnomalyType.AUDIO_LOW in by_type
    items = run_quality_checks(
        [], SubtitleTemplate.preset_portrait_9_16(), [(25, 850)], np.zeros(16000), 1000
    )
    assert [
        (a.start_ms, a.end_ms)
        for a in items
        if a.anomaly_type == AnomalyType.UNCOVERED_SPEECH
    ] == [(25, 850)]


def test_multiepisode_text_and_unattributed_voice(tmp_path):
    p = tmp_path / "master.txt"
    p.write_text(
        "EP 1\nVO: It begins.\nEP 2\nV.O.: Wait here.\nADA: Back soon.\n",
        encoding="utf8",
    )
    assert [
        t.raw_line for t in parse_dialogue_script(p, episode=2, language="en").turns
    ] == ["Wait here.", "Back soon."]
    assert extract_script_episodes(
        p, language="en", excluded_voices={"offscreen"}
    ).episodes[2].lines == ["Back soon."]
    with pytest.raises(ValueError):
        parse_dialogue_script(p, episode=3, language="en")


def test_multi_master_and_ambiguous_episode_isolation(tmp_path):
    from drama_studio.gui.main_window import MainWindow
    from drama_studio.nlp.script_io import read_script_text

    a, b = tmp_path / "a.fountain", tmp_path / "b.fountain"
    a.write_text("EP 1\nADA: First.\nEP 3\nADA: Earlier.\n", encoding="utf8")
    b.write_text("EP 2\nADA: Second.\nEP 3\nADA: Later.\n", encoding="utf8")
    store = ConfigStore(tmp_path / "home")
    store.save_master_library(store.active_project_id, [a, b])
    b.unlink()  # the locally saved second source remains available
    tasks = [
        EpisodeTask(f"id{i}", f"第{i}集", str(tmp_path / f"第{i}集.mp4"))
        for i in range(1, 4)
    ]
    messages = []
    window = SimpleNamespace(
        store=store,
        tasks=tasks,
        _refresh_master_script_badge=lambda: None,
        _save_queue=lambda: None,
        anomaly_log_panel=SimpleNamespace(append_log=messages.append),
    )
    assert MainWindow._auto_extract_and_bind_master_script(window, tasks) == 2
    assert [read_script_text(task.script_path).strip() for task in tasks[:2]] == [
        "First.",
        "Second.",
    ]
    assert not tasks[2].script_path and any("多份剧本" in msg for msg in messages)


def test_confirmed_receipts_retry_and_project_scoping(tmp_path, monkeypatch):
    calls = []

    def receive(**kw):
        calls.append(kw)
        return len(calls) != 1, "模拟回执"

    monkeypatch.setattr("drama_studio.bridge.receipts.notify_xiaolu_outputs", receive)
    sources = []
    for folder in ("a", "b"):
        d = tmp_path / folder
        d.mkdir()
        file = d / "第1集.wav"
        file.write_bytes(b"same bytes at two locations")
        sources.append(file)
    receipts = tmp_path / "db"
    assert not deliver_files(receipts, "Demo", "project-id", sources)[0]
    assert deliver_files(receipts, "Demo", "project-id", sources)[0]
    assert deliver_files(receipts, "Demo", "project-id", sources)[0]
    assert len(calls) == 3 and all(c["project_id"] == "project-id" for c in calls)
    assert deliver_files(receipts, "Demo", "another-id", sources)[0] and len(calls) == 5
    sources[0].write_bytes(b"updated")
    assert deliver_files(receipts, "Demo", "project-id", sources)[0] and len(calls) == 6


def test_done_job_rechecks_digest_and_drop_frame_labels(tmp_path):
    from drama_studio.bridge.jobs import _sha

    p = tmp_path / "ep01.mov"
    p.write_bytes(b"video")
    body = dict(
        protocol=2,
        job_id="j1",
        project_id="p",
        project_name="Demo",
        timeline_id="e1",
        episode=1,
        video=str(p),
        output_dir=str(tmp_path / "out"),
        frame_rate="30000/1001",
        timeline_start="01:01:00;02",
    )
    validate(body)
    with pytest.raises(ValueError):
        validate({**body, "timeline_start": "01:01:00;00"})
    with closing(JobQueue(tmp_path / "jobs")) as q:
        q.submit(body)
        old = {
            "qc": {"status": "pass"},
            "files": {"wav": str(p)},
            "sha256": {"wav": _sha(p)},
        }
        with q.db:
            q.db.execute(
                "UPDATE jobs SET state='done',result=? WHERE id='j1'",
                (json.dumps(old),),
            )
        p.write_bytes(b"damaged")
        assert q.run(ConfigStore(tmp_path / "home"), "j1")["state"] == "blocked"


def test_update_timer_deduplicates_and_handles_failure(tmp_path):
    gui = app()
    store = ConfigStore(tmp_path / "home")
    checker = ReleaseChecker(store, "1.1")

    class Reply:
        def __init__(self, fail=False):
            self.fail = fail
            self.finished = SimpleNamespace(connect=lambda fn: None)

        def error(self):
            return (
                QNetworkReply.NetworkError.TimeoutError
                if self.fail
                else QNetworkReply.NetworkError.NoError
            )

        def errorString(self):
            return "test timeout"

        def readAll(self):
            return b'{"tag_name":"v2.0.0"}'

        def deleteLater(self):
            pass

    checker.network = SimpleNamespace(get=lambda req: Reply())
    noticed, status = [], []
    checker.available.connect(noticed.append)
    checker.message.connect(status.append)
    checker.start()
    assert checker.timer.isActive() and checker.timer.interval() == 6 * 60 * 60 * 1000
    checker._finished()
    checker.timer.timeout.emit()
    checker._finished()
    assert noticed == ["v2.0.0"]
    checker.network.get = lambda req: Reply(True)
    checker.check(manual=True)
    checker._finished()
    assert "timeout" in status[-1] and checker.reply is None
    checker.timer.stop()
    checker.deleteLater()
    gui.sendPostedEvents(checker, QEvent.Type.DeferredDelete)


def test_english_editor_preserves_words_and_video_decodes():
    gui = app()
    editor = SubtitleEditorPanel()
    tpl = SubtitleTemplate.preset_english_default()
    editor.set_data([SubtitleCue(1, 100, 2100, "Don't split O’Neill here.")], tpl)
    editor.table.selectRow(0)
    editor._split_selected()
    assert (
        len(editor._cues) == 2
        and " ".join(c.effective_text for c in editor._cues)
        == "Don't split O’Neill here."
    )
    clock = QMediaPlayer()
    preview = VideoPreview(clock, None)
    video = Path(__file__).parent / "fixtures" / "第01集_粗剪.mp4"
    loop = QEventLoop()
    seen = []

    def frame(arrived):
        if arrived.isValid():
            seen.append((arrived.width(), arrived.height()))
            loop.quit()

    preview.video.videoSink().videoFrameChanged.connect(frame)
    timer = QTimer()
    timer.setSingleShot(True)
    timer.timeout.connect(loop.quit)
    preview.own_audio.setVolume(0)
    try:
        for _ in range(2):
            seen.clear()
            preview.open_video(video)
            preview.toggle_play()
            timer.start(9000)
            if not seen:
                loop.exec()
            timer.stop()
            assert seen and all(w > 0 and h > 0 for w, h in seen)
            assert preview.close()
            assert preview.player.source().isEmpty()
    finally:
        timer.stop()
        preview.close()
        editor.close()
        preview.deleteLater()
        editor.deleteLater()
        gui.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def test_revision_note_requires_scene_confirmation_and_duplicate_review(tmp_path):
    p = tmp_path / "plan.txt"
    p.write_text(
        "第8集\n甲：甲。\n更改为9集\n场景8-3 现场 更改为9-1\n乙：乙。\n"
        "第9集更改为10集\n场景9-1 室内 更改为10-1\n丙：丙。\n第10集\n丁：丁。",
        encoding="utf8",
    )
    r = extract_script_episodes(p, language="zh")
    assert r.available_episodes == [8, 9, 10]
    assert r.episodes[9].lines == ["乙。"] and r.ambiguous_episodes == [10]
    with pytest.raises(ValueError):
        parse_dialogue_script(p, episode=10)


def test_cache_clean_preserves_unowned_files_and_active_job(tmp_path):
    from filelock import FileLock
    from drama_studio.cache import (
        clear_stage_cache,
        get_episode_cache_dir,
        prune_stage_cache,
    )

    folder = get_episode_cache_dir(tmp_path, "第01集.mp4", "abcdef123456abcd")
    artifact = folder / "asr_1234567890abcdef.json"
    artifact.write_bytes(b"z" * 1100000)
    unrelated = [tmp_path / "settings.txt", folder / "手工调整.srt"]
    for file in unrelated:
        file.write_bytes(b"keep")
    with FileLock(str(tmp_path / "processing.lock")):
        with pytest.raises(RuntimeError):
            clear_stage_cache(tmp_path)
    assert artifact.exists()
    prune_stage_cache(tmp_path, 1)
    assert not artifact.exists() and all(f.read_bytes() == b"keep" for f in unrelated)
    clear_stage_cache(tmp_path)
    assert all(f.is_file() for f in unrelated)


def test_manual_subtitle_result_restores_only_for_same_input(tmp_path):
    from drama_studio.pipeline import _build_empty_audio_report
    from drama_studio.models import CharTimestamp, PipelineResult
    from drama_studio.queue_session import save_edit_state, load_edit_state

    video = tmp_path / "ep01.mov"
    video.write_bytes(b"revision-one")
    task = EpisodeTask("local", "第1集", str(video))
    meta = probe_media(Path(__file__).parent / "fixtures" / "第01集_粗剪.mp4")
    meta.path = str(video)
    cue = SubtitleCue(
        1, 35, 1900, "手工复核", char_timings=[CharTimestamp("手", 40, 120)]
    )
    result = PipelineResult(
        "第1集",
        meta,
        [],
        [cue],
        [],
        _build_empty_audio_report(48000, 1, meta.duration_ms),
        "",
        "",
    )
    save_edit_state(tmp_path, "p", task, result)
    restored = load_edit_state(tmp_path, "p", task)
    assert (
        restored.processed_cues == [cue]
        and restored.media_info.orientation == meta.orientation
    )
    video.write_bytes(b"revision-two")
    assert load_edit_state(tmp_path, "p", task) is None


def test_adjacent_decodes_do_not_realign_late_sentence_in_earlier_audio():
    from drama_studio.align.engine import _group_cues_into_windows

    cues = [
        SubtitleCue(i + 1, start, end, text, src_win_start_ms=ws, src_win_end_ms=we)
        for i, (start, end, ws, we, text) in enumerate(
            [
                (500, 5800, 400, 6200, "First sentence."),
                (6000, 18500, 5900, 19000, "Another line."),
                (18900, 20000, 18700, 27000, "Short first phrase."),
                (20000, 26000, 18700, 27000, "Remaining later speech."),
            ]
        )
    ]
    windows = _group_cues_into_windows(cues, [], {}, 0, 29000)
    assert len(windows) > 1
    assert all(
        l.window_end_ms <= r.window_start_ms for l, r in zip(windows, windows[1:])
    )
    assert windows[-1].cues == cues[-2:]


def test_english_turn_hint_inside_word_and_accented_space():
    from drama_studio.nlp.segmenter import build_unit_tokens

    text = "We’re unfair to José Cruz."
    turns = [0] * 5 + [1] * 30
    tokens = build_unit_tokens(
        text,
        [],
        fallback_start_ms=0,
        fallback_end_ms=2000,
        language="en",
        char_turn_ids=turns,
    )
    assert [token.text for token in tokens] == ["We’re", "unfair", "to", "José", "Cruz"]


def test_user_approved_asr_terms_only_change_whole_english_words():
    from drama_studio.align.base import ASRSegment
    from drama_studio.nlp.asr_corrections import apply_corrections, read_corrections

    terms = read_corrections("爱达 → 艾达\nAda → Aida\nAda Lee → Ada Li")
    source = [ASRSegment(90, 1000, "Adaline met ADA LEE and Ada near 爱达。")]
    output, changes = apply_corrections(source, terms)
    assert output[0].text == "Adaline met Ada Li and Aida near 艾达。"
    assert source[0].text == changes[0][2] and output[0].start_ms == 90
    with pytest.raises(ValueError):
        read_corrections("Ada → Aida\nada → Ida")


def test_delivery_spacing_and_blocking_visible_in_editor(tmp_path):
    from drama_studio.models import ExportConfig
    from drama_studio.qc import verify_delivery, workbench_issues

    cue = SubtitleCue(1, 101, 900, "Hello")
    result = SimpleNamespace(
        media_info=SimpleNamespace(fps=25, duration_ms=1000),
        text_integrity_ok=True,
        sync_verified=True,
        processed_cues=[cue],
        anomalies=[],
    )
    config = ExportConfig(export_srt=True, export_wav=False, export_muxed_mp4=False)
    srt = tmp_path / "edit.srt"
    srt.write_text("1\n00:00:00,100 --> 00:00:00,900\nHello\n", encoding="utf8")
    result.delivery_qc = verify_delivery(result, {"srt": str(srt)}, config)
    assert result.delivery_qc["status"] == "pass"
    assert result.delivery_qc["issues"][0]["level"] == "auto_fix"
    assert workbench_issues(result)[0].start_ms == 100
    cue.start_ms = 200
    result.delivery_qc = verify_delivery(result, {"srt": str(srt)}, config)
    assert result.delivery_qc["status"] == "review"
    result.text_integrity_ok = False
    result.delivery_qc = verify_delivery(result, {"srt": str(srt)}, config)
    assert result.delivery_qc["status"] == "blocked"
    assert any(row.severity.value == "error" for row in workbench_issues(result))


def test_editor_can_repair_a_blocked_order_and_undo_it():
    from unittest.mock import MagicMock
    from PySide6.QtGui import QUndoStack
    from drama_studio.gui.main_window import MainWindow
    from drama_studio.models import AnomalyItem, AnomalySeverity

    gui = app()
    view = MagicMock()
    view.current_task_id = "ep"
    view.undo_stack = QUndoStack(gui)
    view.template_panel.current_template.return_value = (
        SubtitleTemplate.preset_landscape_16_9()
    )
    view._get_cached_16k.return_value = np.zeros(48000)
    view._preserve_pipeline_issues = MainWindow._preserve_pipeline_issues
    raw = [SubtitleCue(1, 100, 700, "先说。"), SubtitleCue(2, 900, 1500, "再说。")]
    bad = [SubtitleCue(1, 100, 700, "再说。"), SubtitleCue(2, 900, 1500, "先说。")]
    mismatch = AnomalyItem(
        AnomalyType.TEXT_MISMATCH, AnomalySeverity.ERROR, 0, 2000, None, "原文顺序有误"
    )
    result = SimpleNamespace(
        raw_cues=raw,
        processed_cues=bad,
        anomalies=[mismatch],
        vad_spans_ms=[],
        text_integrity_ok=False,
        extracted_wav_path="",
        audio_report=SimpleNamespace(duration_ms=2000),
        delivery_qc={"status": "blocked", "issues": []},
    )
    view.results = {"ep": result}
    MainWindow._on_cues_edited(view, "恢复原文语序", bad, raw)
    assert result.text_integrity_ok and mismatch not in result.anomalies
    assert result.delivery_qc["status"] == "pending"
    view.undo_stack.undo()
    assert not result.text_integrity_ok and mismatch in result.anomalies
    view.undo_stack.clear()
    view.undo_stack.deleteLater()
    gui.sendPostedEvents(view.undo_stack, QEvent.Type.DeferredDelete)
