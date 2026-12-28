"""Project-specific inference and export settings with explicit Apply/Cancel semantics."""

from __future__ import annotations

from PySide6.QtCore import QSignalBlocker
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QGroupBox,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from drama_studio.gui.widgets.themed_controls import ThemedComboBox
from drama_studio.models import AlignmentConfig, ExportConfig


class EngineExportSettingsDialog(QDialog):
    """Secondary settings dialog hosting low-frequency AI backend, device, and export format controls."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("处理引擎与导出参数设置")
        self.setModal(True)
        self.resize(530, 470)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 14, 14, 14)
        lay.setSpacing(10)

        ai_box = QGroupBox("AI 强制对齐与硬件推理")
        ai_form = QFormLayout(ai_box)
        ai_form.setSpacing(8)
        self.combo_aligner = ThemedComboBox()
        self.combo_aligner.addItem(
            "自动优选 (中文可选 FunASR / 双语推荐 Qwen3)", "auto"
        )
        self.combo_aligner.addItem("Qwen3-ForcedAligner (中英通用精修)", "qwen3")
        self.combo_aligner.addItem("FunASR fa-zh (仅限中文快速模式)", "funasr")
        self.combo_aligner.addItem("仅 VAD 辅助 (无强制对齐模型时兜底)", "vad_fallback")
        self.combo_device = ThemedComboBox()
        self.combo_device.addItem("自动 (GPU 优先，显存不足自动降级)", "auto")
        self.combo_device.addItem("CUDA GPU 加速", "cuda")
        self.combo_device.addItem("CPU 安全模式", "cpu")
        self.combo_profile = ThemedComboBox()
        for text, key in (
            ("低资源 · 单窗口推理", "low"),
            ("均衡", "balanced"),
            ("高精度 · 优先本地大模型", "precision"),
        ):
            self.combo_profile.addItem(text, key)
        self.combo_match = ThemedComboBox()
        for text, value in (("宽松", 0.43), ("标准", 0.54), ("严格", 0.75)):
            self.combo_match.addItem(text, value)
        self.terms = QLineEdit()
        self.terms.setPlaceholderText("角色、地名、固定短语，用逗号分隔")
        ai_form.addRow("资源模式", self.combo_profile)
        ai_form.addRow("匹配门槛", self.combo_match)
        self.combo_wording = ThemedComboBox()
        self.combo_wording.addItem("严格按分集文稿出字（默认）", "strict")
        self.combo_wording.addItem("保留实录增删，校正同音与近音字", "balanced")
        self.combo_wording.setToolTip(
            "严格模式只用音频确定时间。缺少语音或顺序有变化时，先在文稿对照中确认。"
        )
        ai_form.addRow("文稿用字", self.combo_wording)
        ai_form.addRow("项目词库", self.terms)
        self.spellings = QPushButton("编辑无稿识别纠错词表…")
        ai_form.addRow("无稿纠错", self.spellings)
        ai_form.addRow("强制对齐引擎", self.combo_aligner)
        ai_form.addRow("推理计算设备", self.combo_device)
        lay.addWidget(ai_box)

        exp_box = QGroupBox("导出音频规格与防覆盖策略")
        exp_form = QFormLayout(exp_box)
        exp_form.setSpacing(8)
        self.combo_bit_depth = ThemedComboBox()
        self.combo_bit_depth.addItem("24-bit / 48 kHz PCM (广播与达芬奇推荐)", 24)
        self.combo_bit_depth.addItem("16-bit / 48 kHz PCM (兼容体积较小)", 16)
        self.chk_mux_mp4 = QCheckBox(
            "同步封装导出参考 MP4 视频（自动嵌入新字幕与新音轨）"
        )
        hint = QLabel("同名文件会自动添加 _v2、_v3 等后缀，保留原始粗剪和已有成品。")
        hint.setObjectName("MutedLabel")
        hint.setWordWrap(True)
        exp_form.addRow("WAV 音频位深", self.combo_bit_depth)
        exp_form.addRow("视频封装选项", self.chk_mux_mp4)
        exp_form.addRow("", hint)
        lay.addWidget(exp_box)

        btns = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        ok_btn = btns.button(QDialogButtonBox.StandardButton.Ok)
        if ok_btn is not None:
            ok_btn.setText("完成")
        btns.button(QDialogButtonBox.StandardButton.Cancel).setText("取消")
        btns.rejected.connect(self.reject)
        btns.accepted.connect(self.accept)
        lay.addWidget(btns)

    def load_settings(self, align: AlignmentConfig, export: ExportConfig) -> None:
        """Refresh every choice, including defaults when importing older project files."""
        threshold = align.min_script_match_confidence
        if self.combo_match.findData(threshold) < 0:
            self.combo_match.addItem(f"自定义 {threshold:g}", threshold)
        for combo, value, default in (
            (self.combo_profile, align.resource_mode, "balanced"),
            (self.combo_match, threshold, 0.54),
            (self.combo_wording, align.script_text_policy, "strict"),
            (self.combo_aligner, align.backend, "auto"),
            (self.combo_device, align.device, "auto"),
            (self.combo_bit_depth, export.wav_bit_depth, 24),
        ):
            index = combo.findData(value)
            with QSignalBlocker(combo):
                combo.setCurrentIndex(index if index >= 0 else combo.findData(default))
        with QSignalBlocker(self.chk_mux_mp4):
            self.chk_mux_mp4.setChecked(export.export_muxed_mp4)
        self.terms.setText("，".join(align.protected_terms))

    def apply_settings(self, align: AlignmentConfig, export: ExportConfig) -> None:
        align.backend = self.combo_aligner.currentData() or "auto"
        align.device = self.combo_device.currentData() or "auto"
        align.resource_mode = self.combo_profile.currentData() or "balanced"
        align.min_script_match_confidence = self.combo_match.currentData() or 0.54
        align.script_text_policy = self.combo_wording.currentData() or "strict"
        align.protected_terms = [
            term.strip()
            for term in self.terms.text().replace("，", ",").split(",")
            if term.strip()
        ]
        export.export_muxed_mp4 = self.chk_mux_mp4.isChecked()
        export.wav_bit_depth = self.combo_bit_depth.currentData() or 24

    def summary(self) -> str:
        engine = self.combo_aligner.currentText().split("(")[0].strip()
        device = self.combo_device.currentText().split("(")[0].strip()
        bits = self.combo_bit_depth.currentData() or 24
        mux = " · 合成MP4" if self.chk_mux_mp4.isChecked() else ""
        return f"{engine} · {device} · {bits}-bit / 48 kHz{mux}\n{self.combo_wording.currentText()}"
