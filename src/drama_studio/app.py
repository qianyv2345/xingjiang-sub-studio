"""Application entrypoint with Windows DPI scaling, bundled FFmpeg PATH injection, and theme support."""

from __future__ import annotations

import os
from pathlib import Path
import sys
import warnings

from PySide6.QtCore import Qt
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QApplication

from drama_studio import __brand_name__, __version__
from drama_studio.bridge.xiaolu_bridge import activate_running_studio
from drama_studio.config import ConfigStore, default_app_data_dir
from drama_studio.gui.main_window import MainWindow
from drama_studio.gui.theme import build_studio_qss, resolve_asset_path
from drama_studio.media.ffmpeg_wrapper import find_ffmpeg_binaries


def configure_runtime_environment() -> None:
    """Inject bundled FFmpeg into PATH, apply Windows Qwen safeguard, and prevent CPU thread starvation."""
    from drama_studio.align.runtime import ensure_qwen_windows_safe

    # Cap BLAS/OpenMP worker threads so heavy DSP/ML workers cannot starve the Windows Qt UI thread
    safe_threads = str(min(4, max(2, (os.cpu_count() or 4) // 2)))
    os.environ.setdefault("OMP_NUM_THREADS", safe_threads)
    os.environ.setdefault("MKL_NUM_THREADS", safe_threads)
    os.environ.setdefault("OPENBLAS_NUM_THREADS", safe_threads)

    ensure_qwen_windows_safe()
    warnings.filterwarnings("ignore", category=SyntaxWarning, module=r"jieba.*")
    warnings.filterwarnings("ignore", category=SyntaxWarning, module=r"pydub.*")

    try:
        ff_bin, _ = find_ffmpeg_binaries()
        ff_dir = str(ff_bin.parent)
        cur_path = os.environ.get("PATH", "")
        if ff_dir not in cur_path:
            os.environ["PATH"] = ff_dir + os.pathsep + cur_path
    except FileNotFoundError:
        pass


def _check_workbench(app: QApplication, win: MainWindow, clip: Path | None) -> None:
    """Exercise the actual frozen Qt widgets, codecs and bundled FFmpeg with no live project."""
    from PySide6.QtCore import QElapsedTimer, QEventLoop, QTimer

    from drama_studio.models import EpisodeTask, SubtitleCue

    win.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
    win.audio_panel.btn_mute.setChecked(True)
    win.resize(1280, 720)
    win.show()
    app.processEvents()
    assert win.welcome.isVisible() and not win.welcome.files.icon().isNull()
    if clip is None:
        return
    task = EpisodeTask("smoke", "第01集", str(clip.resolve(strict=True)))
    win.tasks = [task]
    win.import_panel.set_tasks(win.tasks, task.task_id)
    win._on_episode_selected(task.task_id)
    deadline = QElapsedTimer()
    deadline.start()
    while win.monitor.image.isNull() or task.video_path not in win.import_panel.thumbnails.images:
        if deadline.elapsed() >= 12_000:
            raise RuntimeError("视频预览或剧集缩略图超时")
        loop = QEventLoop()
        QTimer.singleShot(35, loop.quit)
        loop.exec()
    assert not win.import_panel.thumbnails.images[task.video_path].isNull()
    win.monitor.set_cues([SubtitleCue(1, 100, 500, "预览字幕")])
    win.monitor.seek(100)
    assert win.monitor.caption == "预览字幕"
    for key in ("template", "audio", "delivery", "review"):
        win.inspector.buttons[key].click()
        app.processEvents()
        assert win.inspector.pages[key].isVisible() and win.monitor.isVisible()
    win._on_remove_episode(task.task_id)
    assert win.welcome.isVisible() and win.monitor.player.source().isEmpty()


def main() -> int:
    configure_runtime_environment()

    if len(sys.argv) > 1 and sys.argv[1] == "--ai":
        from drama_studio.bridge.ai_client import main as ai_main
        return ai_main(sys.argv[2:])

    if len(sys.argv) > 1 and sys.argv[1] == "--jobs":
        from drama_studio.bridge.jobs import main as jobs_main
        return jobs_main(sys.argv[2:])

    smoke_test = "--smoke-test" in sys.argv
    smoke_e2e = "--smoke-e2e" in sys.argv
    if len(sys.argv) == 1 and activate_running_studio(default_app_data_dir()):
        return 0
    smoke_tmp_dir = None
    if smoke_test or smoke_e2e:
        import tempfile

        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        smoke_tmp_dir = tempfile.TemporaryDirectory(prefix="drama_smoke_")

    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )
    app = QApplication(sys.argv)
    app.setApplicationName("XingJiangSubStudio")
    app.setApplicationDisplayName(__brand_name__)
    app.setApplicationVersion(__version__)
    app.setStyle("Fusion")
    store = ConfigStore(base_dir=Path(smoke_tmp_dir.name)) if smoke_tmp_dir else ConfigStore()
    init_theme = store.preferences.get("theme_mode", "light")
    app.setProperty("theme_mode", init_theme)
    app.setStyleSheet(build_studio_qss(init_theme))

    for icon_name in ("app_icon.ico", "app_icon.png"):
        ic = resolve_asset_path(icon_name)
        if ic is not None and ic.is_file():
            app.setWindowIcon(QIcon(str(ic)))
            break

    win = MainWindow(store, enable_bridge=not (smoke_test or smoke_e2e))
    if not (smoke_test or smoke_e2e):
        from drama_studio.diagnostics import install_gui_exception_log
        install_gui_exception_log(win.run_log)
        app.setQuitOnLastWindowClosed(False)
        win.shutdownFinished.connect(app.quit, Qt.ConnectionType.QueuedConnection)
        win.enable_system_tray()
        win.release_checker.start()
    if smoke_test or smoke_e2e:
        clip = Path(sys.argv[sys.argv.index("--preview-file") + 1]) if "--preview-file" in sys.argv else None
        _check_workbench(app, win, clip)
        # Verify frozen binary dependencies (FFmpeg, ffprobe, Silero VAD, jieba, Qt widgets)
        ff, fp = find_ffmpeg_binaries()
        assert ff.is_file() and fp.is_file(), "FFmpeg/ffprobe missing in bundle"
        from pypdf import PdfReader
        from pypinyin import lazy_pinyin
        from PySide6.QtMultimediaWidgets import QVideoWidget
        assert PdfReader and QVideoWidget and lazy_pinyin("声幕") == ["sheng", "mu"]
        from drama_studio.audio.vad import get_vad_session
        get_vad_session()
        from drama_studio.nlp.segmenter import tokenize_with_pos
        toks = tokenize_with_pos("测试中文分词")
        assert len(toks) > 0
        from importlib import util as importlib_util
        if importlib_util.find_spec("librosa") is not None:
            import librosa
            assert hasattr(librosa, "resample")
        if importlib_util.find_spec("qwen_asr") is not None:
            from qwen_asr import Qwen3ASRModel, Qwen3ForcedAligner
            assert Qwen3ASRModel is not None and Qwen3ForcedAligner is not None
        from drama_studio.cache import stable_param_hash
        from drama_studio.nlp.script_matcher import match_asr_to_script
        assert callable(stable_param_hash) and callable(match_asr_to_script)
        panel = win.template_panel
        panel.btn_preset_169.click()
        assert panel.chars_spin.value() == 15 and panel.btn_1line.isChecked()
        panel.combo_tpl_lang.setCurrentIndex(panel.combo_tpl_lang.findData("en"))
        assert panel.btn_preset_169.isChecked() and panel.chars_spin.value() == 40 and panel.btn_1line.isChecked()
        panel.btn_preset_916.click()
        assert panel.chars_spin.value() == 28 and panel.btn_2line.isChecked()
        panel.chars_spin.setValue(29)
        panel.btn_save_tpl.click()
        assert len(store.templates) == 4
        assert ConfigStore(store.base_dir).builtin("en", "9:16").max_chars_per_line == 29
        panel.combo_tpl_lang.setCurrentIndex(panel.combo_tpl_lang.findData("zh"))
        win.template_panel.chars_slider.setValue(14)
        win.template_panel.btn_2line.click()
        assert win.template_panel.current_template().max_lines == 2

        if smoke_e2e:
            import tempfile
            from drama_studio.config import default_model_cache_dir
            from drama_studio.align.model_manager import is_model_cached
            from drama_studio.models import AlignmentConfig, AudioLevelingConfig, EpisodeTask, ExportConfig, SubtitleTemplate
            from drama_studio.pipeline import process_single_episode

            idx = sys.argv.index("--smoke-e2e")
            vid_p = sys.argv[idx + 1]
            srt_p = sys.argv[idx + 2]
            out_p = sys.argv[idx + 3]
            cdir = default_model_cache_dir()
            with tempfile.TemporaryDirectory() as td:
                for be in ("funasr", "qwen3"):
                    if (be == "funasr" and not is_model_cached("funasr_fa", cdir)) or (
                        be == "qwen3" and not is_model_cached("qwen3_aligner", cdir)
                    ):
                        continue
                    t = EpisodeTask(task_id=f"e2e_{be}", episode_label=f"第01集_{be}", video_path=vid_p, srt_path=srt_p)
                    res = process_single_episode(
                        t,
                        SubtitleTemplate.preset_portrait_9_16(),
                        AudioLevelingConfig.from_mode("standard"),
                        AlignmentConfig(backend=be),
                        ExportConfig(output_dir=out_p),
                        cdir,
                        Path(td) / be,
                    )
                    assert res.text_integrity_ok and len(res.processed_cues) >= 5
                    print("SMOKE_E2E_OK", be, res.aligner_used, len(res.processed_cues))

        print("SMOKE_TEST_OK", ff, fp)
        win.audio_panel.release_sources()
        win.close()
        del win
        app.processEvents()
        if smoke_tmp_dir is not None:
            smoke_tmp_dir.cleanup()
        return 0

    win.show()
    if "--handoff-file" in sys.argv:
        try:
            idx = sys.argv.index("--handoff-file")
            handoff_p = Path(sys.argv[idx + 1])
            import json
            from PySide6.QtCore import QTimer

            payload = json.loads(handoff_p.read_text(encoding="utf-8-sig"))
            if not isinstance(payload, dict):
                raise ValueError("交接内容不是有效的项目对象")
            QTimer.singleShot(250, lambda p=payload, window=win: window._on_xiaolu_handoff(p))
        except (IndexError, OSError, ValueError) as exc:
            message = f"无法接收工具箱任务，请检查交接文件。{exc}"
            win.run_log.record(message)
            win.anomaly_log_panel.append_log(message)
            win.lbl_status.setText(message)
    rc = app.exec()
    win.audio_panel.release_sources()
    del win
    app.processEvents()
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
