"""Review a spoken comment in context before inserting any subtitle."""

from __future__ import annotations

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDoubleSpinBox,
    QHBoxLayout,
    QPlainTextEdit,
    QVBoxLayout,
)

from drama_studio.gui.widgets.studio_controls import button, label, rule
from drama_studio.nlp.extra_captions import caption_gap, plan_caption
from drama_studio.nlp.srt_io import format_srt_time


def _clock(ms: int) -> str:
    clock = format_srt_time(ms).replace(",", ".")
    return clock.removeprefix("00:")


class ExtraCaptionDialog(QDialog):
    previewRequested = Signal(int, int)

    def __init__(self, result, row, template, parent=None, *, draft=()):
        super().__init__(parent)
        self.setWindowTitle("补成字幕")
        self.resize(595, 535)
        self.episode, self.row, self.template = result, row, template
        self.gap = gap = caption_gap(result, row)
        self.captions = []
        self.addition = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(21, 18, 21, 17)
        layout.setSpacing(10)
        header = QHBoxLayout()
        header.addWidget(label(f"{result.episode_label}  ·  补成字幕", "SectionTitle"))
        header.addStretch()
        self.listen = button(
            "试听原声", "ear", "试听所选范围及前后各 0.75 秒", style="Slim"
        )
        self.listen.clicked.connect(self._listen)
        header.addWidget(self.listen)
        layout.addLayout(header)
        before = (
            result.processed_cues[gap.index - 1].effective_text if gap.index else "片头"
        )
        after = (
            result.processed_cues[gap.index].effective_text
            if gap.index < len(result.processed_cues)
            else "片尾"
        )
        context = label(f"{before}   →   补入位置   →   {after}", "SoftBanner")
        context.setTextFormat(Qt.TextFormat.PlainText)
        context.setWordWrap(True)
        layout.addWidget(context)
        times = QHBoxLayout()
        self.start, self.end = QDoubleSpinBox(), QDoubleSpinBox()
        for name, box, value in (
            ("开始", self.start, gap.start),
            ("结束", self.end, gap.end),
        ):
            times.addWidget(label(name))
            box.setAccessibleName(f"字幕{name}秒数")
            box.setDecimals(3)
            box.setRange(gap.lower / 1000, gap.upper / 1000)
            box.setSingleStep(0.05)
            box.setSuffix(" 秒")
            box.setValue(value / 1000)
            times.addWidget(box)
        times.addStretch()
        times.addWidget(
            label(f"可用 {_clock(gap.lower)} – {_clock(gap.upper)}", "TinyLabel")
        )
        layout.addLayout(times)
        self.wording = QPlainTextEdit()
        self.wording.setAccessibleName("要补入的台词")
        self.wording.setPlaceholderText("请按原声填写漏掉的台词")
        original = row.get("asr_text", "")
        if draft:
            corrected = "\n".join(r["text"] for r in draft)
            self.use_script = QCheckBox(f"按剧本校字 · {len(draft)} 条弹幕")
            self.use_script.setChecked(True)
            self.use_script.setToolTip(
                f"取消勾选可对比识别原文。编辑后先撤销修改才能切换。\n{original}"
            )
            self.use_script.toggled.connect(
                lambda checked: self.wording.setPlainText(
                    corrected if checked else original
                )
            )
            self.wording.textChanged.connect(
                lambda: self.use_script.setEnabled(
                    self.wording.toPlainText() in {corrected, original}
                )
            )
            self.wording.setPlainText(corrected)
            options = QHBoxLayout()
            options.addWidget(self.use_script)
            options.addStretch()
            hint = (
                "剧本另有笑声，请试听后决定是否补入。"
                if any(r["original"] != r["text"] for r in draft)
                else "可继续改字，换行指定断句。"
            )
            options.addWidget(label(hint, "MutedLabel"))
            layout.addLayout(options)
        else:
            layout.addWidget(label("核对弹幕配音或漏句，换行可指定断句位置。"))
            self.wording.setPlainText(original)
        self.wording.setMaximumHeight(126)
        layout.addWidget(self.wording, 1)
        self.summary = label("", "SectionTitle")
        layout.addWidget(self.summary)
        self.preview = QPlainTextEdit()
        self.preview.setAccessibleName("补字幕断句预览")
        self.preview.setReadOnly(True)
        layout.addWidget(self.preview, 2)
        layout.addWidget(rule())
        bar = QHBoxLayout()
        note = label("保留原对白和源文稿。确认后可撤销，需重新导出。", "TinyLabel")
        note.setWordWrap(True)
        bar.addWidget(note, 1)
        cancel = button("取消", style="Slim")
        cancel.clicked.connect(self.reject)
        bar.addWidget(cancel)
        self.apply = button(
            "加入字幕", "check", style="PrimaryButton", tone="white", size=15
        )
        self.apply.clicked.connect(self._accept_preview)
        bar.addWidget(self.apply)
        layout.addLayout(bar)
        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.setInterval(140)
        self.timer.timeout.connect(self._refresh)
        self.wording.textChanged.connect(self._queue)
        self.start.valueChanged.connect(self._queue)
        self.end.valueChanged.connect(self._queue)
        self._refresh()
        self.wording.setFocus()

    def _queue(self):
        self.apply.setEnabled(False)
        self.timer.start()

    def _bounds(self):
        return round(self.start.value() * 1000), round(self.end.value() * 1000)

    def _listen(self):
        start, end = self._bounds()
        if start < end:
            self.previewRequested.emit(
                max(0, start - 750), min(self.episode.media_info.duration_ms, end + 750)
            )

    def _refresh(self):
        self.timer.stop()
        self.addition = None
        self.captions = []
        start, end = self._bounds()
        try:
            self.captions, self.addition = plan_caption(
                self.episode,
                self.row,
                self.wording.toPlainText(),
                self.template,
                start,
                end,
            )
        except ValueError as exc:
            self.summary.setText("请先核对")
            self.preview.setPlainText(str(exc))
            self.apply.setEnabled(False)
            return
        quick = any(
            c.duration_ms < self.template.min_duration_ms for c in self.captions
        )
        estimated = any(ct.interpolated for c in self.captions for ct in c.char_timings)
        hint = (
            "  ·  含短句，请试听"
            if quick
            else ("  ·  含估算时间，请试听" if estimated else "")
        )
        if start > self.row["start_ms"] or end < self.row["end_ms"]:
            hint = "  ·  已避开相邻字幕，请核对文字范围"
        self.summary.setText(f"预览  ·  {len(self.captions)} 条{hint}")
        self.preview.setPlainText(
            "\n".join(
                f"{_clock(c.start_ms)}  –  {_clock(c.end_ms)}     {c.effective_text.replace(chr(10), ' / ')}"
                for c in self.captions
            )
        )
        self.apply.setEnabled(True)

    def _accept_preview(self):
        self._refresh()
        if self.addition:
            self.accept()
