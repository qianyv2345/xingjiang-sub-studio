"""Regression tests for the four subtitle layouts and in-place preset saves."""
import json
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication, QInputDialog, QMessageBox

from drama_studio.config import ConfigStore
from drama_studio.gui.widgets.template_panel import TemplateSettingsPanel
from drama_studio.models import EpisodeTask, SubtitleTemplate
from drama_studio.pipeline import _select_template_for_language


def test_layout_switches_save_reset_and_copy(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    store = ConfigStore(tmp_path)
    panel = TemplateSettingsPanel(store)
    dialogs = []

    def prompt(*args, **kwargs):
        dialogs.append(args[1])
        return "自定横屏", True

    monkeypatch.setattr(QInputDialog, "getText", prompt)
    panel.btn_preset_169.click()
    assert panel.chars_spin.value() == 15 and panel.btn_1line.isChecked()
    panel.combo_tpl_lang.setCurrentIndex(panel.combo_tpl_lang.findData("en"))
    assert panel.btn_preset_169.isChecked() and panel.btn_1line.isChecked()
    assert panel.chars_spin.value() == 40 and "英文横屏" in panel.tpl_combo.currentText()
    panel.btn_preset_916.click()
    assert panel.chars_spin.value() == 28 and panel.btn_2line.isChecked()
    assert panel.current_template().width_mode == "strict"
    panel.tpl_combo.setCurrentIndex(panel.tpl_combo.findData("preset_en_default"))
    assert panel.btn_preset_169.isChecked() and panel.btn_1line.isChecked()
    panel.chars_spin.setValue(38)
    panel.btn_save_tpl.click()
    panel.btn_save_tpl.click()
    assert not dialogs and panel.tpl_combo.count() == 4
    assert panel.btn_save_tpl.text() == "已保存"
    panel.btn_preset_916.click()
    panel.btn_preset_169.click()
    assert panel.chars_spin.value() == 38
    assert ConfigStore(tmp_path).builtin("en", "16:9").max_chars_per_line == 38
    assert store.create_project("新项目").get_template_for_language("en").max_chars_per_line == 38
    panel.btn_reset_default.trigger()
    assert panel.chars_spin.value() == 40 and panel.current_template().language == "en"
    panel.btn_save_tpl.click()
    assert ConfigStore(tmp_path).builtin("en", "16:9").max_chars_per_line == 40
    panel.btn_save_as_tpl.trigger()
    assert len(dialogs) == 1 and panel.tpl_combo.count() == 5
    panel.chars_spin.setValue(37)
    panel.btn_save_tpl.click()
    assert len(dialogs) == 1 and ConfigStore(tmp_path).templates[-1].max_chars_per_line == 37
    panel.close()
    app.processEvents()


def test_builtin_save_failure_preserves_library(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    store = ConfigStore(tmp_path)
    panel = TemplateSettingsPanel(store)
    messages = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: messages.append(args[-1]))

    def fail():
        raise OSError("磁盘写入失败")

    monkeypatch.setattr(store, "save_templates", fail)
    panel.chars_spin.setValue(12)
    panel.btn_save_tpl.click()
    assert messages and panel.btn_save_tpl.text() == "保存"
    assert store.builtin("zh", "9:16").max_chars_per_line == 9
    panel.close()
    app.processEvents()


def test_legacy_defaults_project_edits_and_auto_language(tmp_path):
    store = ConfigStore(tmp_path)
    project = store.get_active_project()
    edited = SubtitleTemplate.preset_landscape_16_9()
    edited.max_chars_per_line = 17
    project.set_template_for_language("zh", edited)
    english = project.get_template_for_language("en")
    english.name = "英文标准字幕 (26字符 · 2行)"
    english.max_chars_per_line, english.max_lines = 26, 2
    store.projects_path.write_text(json.dumps({"projects": {"default": project.to_dict()}}), encoding="utf8")
    store = ConfigStore(tmp_path)
    project = store.get_active_project()
    assert project.active_template.max_chars_per_line == 17
    assert project.get_template_for_language("en").max_chars_per_line == 40
    portrait = store.builtin("en", "9:16")
    portrait.max_chars_per_line = 30
    store.add_or_update_template(portrait)
    presets = {**project.active_templates_by_lang, **{t.template_id: t for t in store.templates}}
    task = EpisodeTask("1", "第1集", "1.mp4")
    selected = _select_template_for_language(store.builtin("zh", "9:16"), "en", task, None, presets)
    assert selected.max_chars_per_line == 30 and selected.max_lines == 2
    assert selected.aspect_preset == "9:16"


def test_desktop_jobs_respect_unified_and_per_episode_layouts(tmp_path):
    from drama_studio.bridge.desktop_jobs import build_desktop_job
    from drama_studio.models import MediaInfo, Orientation

    store = ConfigStore(tmp_path)
    project = store.get_active_project()
    clip = tmp_path / "57.mp4"
    clip.write_bytes(b"video fixture")
    task = EpisodeTask("57", "第57集", str(clip))
    task.media_info = MediaInfo(
        str(clip), clip.name, "mp4", 1000, 854, 480, 24, "24/1", "16:9", Orientation.LANDSCAPE
    )
    portrait = store.builtin("en", "9:16")
    landscape = store.builtin("en", "16:9")
    landscape.max_chars_per_line = 39
    store.add_or_update_template(landscape)

    def queued():
        return build_desktop_job(task, project, portrait, store=store)["subtitle_template"]

    project.batch_use_unified_template = False
    assert queued() == landscape.to_dict()
    task.template_override = store.builtin("zh", "16:9")
    assert queued() == task.template_override.to_dict()
    project.batch_use_unified_template = True
    assert queued() == portrait.to_dict()


def test_saved_layout_survives_project_switch_and_relaunch(tmp_path):
    from drama_studio.gui.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    store = ConfigStore(tmp_path)
    win = MainWindow(store=store, enable_bridge=False)
    panel = win.template_panel
    panel.btn_preset_169.click()
    panel.combo_tpl_lang.setCurrentIndex(panel.combo_tpl_lang.findData("en"))
    panel.chars_spin.setValue(36)
    panel.btn_save_tpl.click()
    win._save_project_settings()
    store.create_project("横屏")
    win._load_active_project_to_ui()
    panel.btn_preset_169.click()
    panel.combo_tpl_lang.setCurrentIndex(panel.combo_tpl_lang.findData("en"))
    assert panel.chars_spin.value() == 36 and panel.btn_preset_169.isChecked()
    store.switch_project("default")
    win._load_active_project_to_ui()
    assert panel.chars_spin.value() == 36
    assert win.close()
    app.processEvents()
    persisted = ConfigStore(tmp_path)
    assert persisted.get_active_project().active_template == persisted.builtin("en", "16:9")
    assert len(persisted.templates) == 4
