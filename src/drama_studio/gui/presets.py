"""Import and export portable versioned workstation presets."""

import json
from pathlib import Path
from PySide6.QtWidgets import QFileDialog, QMessageBox

from drama_studio.models import AudioLevelingConfig, SubtitleTemplate
from drama_studio.storage import write_json


def transfer(parent, kind, preset, *, save):
    dialog = QFileDialog.getSaveFileName if save else QFileDialog.getOpenFileName
    name, _ = dialog(
        parent, "导出模板" if save else "导入模板", "", "星酱模板 (*.json)"
    )
    if not name:
        return None
    try:
        if save:
            data = preset.to_dict()
            if kind == "audio":
                data.update(manual_points=[], gain_ranges=[])
            write_json(Path(name), {"version": 1, "kind": kind, "template": data})
            return None
        obj = json.loads(Path(name).read_text(encoding="utf-8-sig"))
        if obj.get("kind") != kind or obj.get("version") != 1:
            raise ValueError("模板类型或版本不兼容")
        if kind == "audio":
            cfg = AudioLevelingConfig.from_dict(obj["template"])
            if not -36 <= cfg.target_lufs <= -5 or not -24 <= cfg.output_gain_db <= 12:
                raise ValueError("音频模板参数超出范围")
            cfg.manual_points, cfg.gain_ranges = (
                preset.manual_points,
                preset.gain_ranges,
            )
            return cfg
        template = SubtitleTemplate.from_dict(obj["template"])
        if (
            template.max_lines not in (1, 2)
            or not 1 <= template.max_chars_per_line <= 200
            or template.language not in {"en", "zh"}
        ):
            raise ValueError("字幕模板参数无效")
        return template.clone()
    except (OSError, ValueError, KeyError, TypeError) as exc:
        QMessageBox.warning(parent, "模板读写失败", str(exc))
        return None
