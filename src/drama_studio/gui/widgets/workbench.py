"""Composition of the workbench. Pages never own the project or processing state."""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, QSignalBlocker, Qt, Signal
from PySide6.QtGui import QColor, QLinearGradient, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLineEdit,
    QScrollArea,
    QSizePolicy,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from drama_studio.gui.theme import THEME_ORDER, THEMES
from drama_studio.gui.widgets.studio_controls import button, label, palette, rule
from drama_studio.gui.widgets.themed_controls import ThemedComboBox


def column(widget: QWidget, *, margin: int = 0, spacing: int = 0) -> QVBoxLayout:
    layout = QVBoxLayout(widget)
    layout.setContentsMargins(margin, margin, margin, margin)
    layout.setSpacing(spacing)
    return layout


def scroll_page(page: QWidget) -> QScrollArea:
    area = QScrollArea()
    area.setFrameShape(QFrame.Shape.NoFrame)
    area.setWidgetResizable(True)
    area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    area.setWidget(page)
    page.show()
    return area


class Inspector(QFrame):
    """One page at a time, with a permanent tab strip and stable video geometry."""

    pageChanged = Signal(str)

    def __init__(self, review, template, audio, delivery):
        super().__init__()
        self.setObjectName("Inspector")
        self.setMinimumWidth(405)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Expanding)
        layout = column(self)
        row = QHBoxLayout()
        row.setContentsMargins(6, 0, 6, 0)
        row.setSpacing(0)
        self.stack = QStackedWidget()
        self.stack.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.buttons = {}
        self.pages = {}
        self.current = ""
        for key, text, glyph, page in (
            ("review", "校对", "cc", review),
            ("template", "排版", "text", template),
            ("audio", "音频", "mix", scroll_page(audio)),
            ("delivery", "导出", "export", scroll_page(delivery)),
        ):
            self.pages[key] = page
            tab = button(text, glyph, style="WorkspaceTab", size=17, tone="muted")
            tab.setCheckable(True)
            tab.setFixedHeight(45)
            tab.toggled.connect(lambda on, name=key: self._toggle(name, on))
            row.addWidget(tab, 1)
            self.buttons[key] = tab
            self.stack.addWidget(page)
        layout.addLayout(row)
        layout.addWidget(rule())
        layout.addWidget(self.stack, 1)
        self.select("review")

    def _toggle(self, key: str, on: bool) -> None:
        if on:
            self.select(key)
        elif self.current == key:
            self.select("review")

    def select(self, key: str) -> None:
        for name, item in self.buttons.items():
            with QSignalBlocker(item):
                item.setChecked(key == name)
        if key != self.current:
            self.current = key
            self.stack.setCurrentWidget(self.pages[key])
            self.pageChanged.emit(key)


class DeliveryPanel(QWidget):
    """Project settings, plus explicit shortcuts for the current episode."""

    def __init__(self):
        super().__init__()
        content = column(self, margin=16, spacing=11)
        content.addWidget(label("导出本集", "SectionTitle"))
        out = QHBoxLayout()
        self.scope = ThemedComboBox()
        self.scope.addItem("字幕 + 音频", "both")
        self.scope.addItem("仅字幕  SRT", "srt_only")
        self.scope.addItem("仅音频  WAV", "wav_only")
        self.scope.setAccessibleName("导出内容")
        self.export = button(
            "重新导出", "export", "按当前编辑结果重新导出本集", style="PrimaryButton", tone="white"
        )
        self.open = button("打开目录", "folder", "打开当前集所在的输出目录", style="Slim")
        out.addWidget(self.scope, 1)
        out.addWidget(self.open)
        out.addWidget(self.export)
        content.addLayout(out)
        self.summary = label("先完成处理，再导出当前集。", "SoftBanner")
        self.summary.setWordWrap(True)
        content.addWidget(self.summary)
        content.addWidget(label("项目输出位置", "SectionTitle"))
        dest = QHBoxLayout()
        self.folder = QLineEdit()
        self.folder.setPlaceholderText("原片所在目录下的「智能修正输出」")
        self.folder.setClearButtonEnabled(True)
        self.folder.setAccessibleName("输出目录")
        self.browse = button("选择", "folder", "选择项目输出目录", style="Slim")
        dest.addWidget(self.folder, 1)
        dest.addWidget(self.browse)
        content.addLayout(dest)
        self.details = label("")
        self.details.setWordWrap(True)
        content.addWidget(self.details)
        content.addWidget(rule())
        content.addWidget(label("识别与对齐", "SectionTitle"))
        recognition = QHBoxLayout()
        self.language = ThemedComboBox()
        for text, code in (("自动检测", "auto"), ("中文", "zh"), ("English", "en")):
            self.language.addItem(text, code)
        self.language.setAccessibleName("识别语言")
        self.model = ThemedComboBox()
        for text, code in (
            ("自动 (Qwen3-0.6B)", "auto"),
            ("Qwen3-ASR-0.6B", "qwen3_asr_0.6b"),
            ("Qwen3-ASR-1.7B", "qwen3_asr_1.7b"),
            ("FunASR (仅中文)", "funasr_asr"),
        ):
            self.model.addItem(text, code)
        self.model.setAccessibleName("识别模型")
        recognition.addWidget(self.language, 2)
        recognition.addWidget(self.model, 3)
        content.addLayout(recognition)
        options = QHBoxLayout()
        self.engine = button("引擎与导出设置", "sliders", style="Slim")
        self.models = button("模型与缓存", "box", style="Slim")
        options.addWidget(self.engine, 1)
        options.addWidget(self.models, 1)
        content.addLayout(options)
        content.addWidget(rule())
        appearance = QHBoxLayout()
        appearance.addWidget(label("界面主题", "SectionTitle"))
        appearance.addStretch()
        self.theme = ThemedComboBox()
        self.theme.setAccessibleName("界面主题")
        for mode in THEME_ORDER:
            self.theme.addItem(THEMES[mode].display_name, mode)
        appearance.addWidget(self.theme)
        content.addLayout(appearance)
        content.addStretch()


class ReelArt(QWidget):
    """Small vector illustration that follows the selected accent."""

    def __init__(self):
        super().__init__()
        self.setFixedSize(284, 161)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)

    def paintEvent(self, _event):
        pal = palette()
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(Qt.PenStyle.NoPen)
        p.translate(142, 80)
        p.rotate(-7)
        rec = QRectF(-103, -56, 182, 109)
        p.setBrush(QColor(pal.selection))
        p.drawRoundedRect(rec, 13, 13)
        p.rotate(7)
        grad = QLinearGradient(0, -57, 0, 43)
        grad.setColorAt(0, QColor("#323355"))
        grad.setColorAt(0.58, QColor("#9d8ab2"))
        grad.setColorAt(1, QColor("#ffc6a8"))
        p.setBrush(grad)
        frame = QPainterPath()
        frame.addRoundedRect(QRectF(-86, -55, 176, 105), 10, 10)
        p.fillPath(frame, grad)
        p.save()
        p.setClipPath(frame)
        p.setBrush(QColor("#ffdcbd"))
        p.drawEllipse(QPointF(32, 1), 17, 17)
        for shade, points in (
            ("#6a628a", [(-86, -16), (-47, 8), (-18, -5), (5, 12), (66, -9), (90, 12)]),
            ("#383954", [(-86, -1), (-47, 17), (-30, 12), (5, 22), (28, 15), (63, 2), (90, -17)]),
        ):
            ridge = QPainterPath()
            ridge.moveTo(-86, 52)
            for x, y in points:
                ridge.lineTo(x, y)
            ridge.lineTo(90, 52)
            ridge.closeSubpath()
            p.fillPath(ridge, QColor(shade))
        p.setBrush(QColor("#fef6f1"))
        for x, y, r in ((61, -31, 1.2), (-31, -24, 1.8), (16, -35, 1), (-56, -38, 1)):
            p.drawEllipse(QPointF(x, y), r, r)
        p.setPen(QPen(QColor("#fffffb"), 3, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        for start, end in ((-39, 9), (17, 41)):
            p.drawLine(start, 31, end, 31)
        p.restore()
        p.setBrush(QColor(pal.accent))
        p.drawRoundedRect(QRectF(3, 37, 113, 36), 8, 8)
        p.setPen(QPen(QColor("#ffffff"), 2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        for i, h in enumerate((2, 4, 3, 7, 10, 6, 2, 4, 7, 3, 4, 7, 11, 8, 4, 7, 3, 2, 5, 3, 2)):
            p.drawLine(19 + i * 4, 55 - h, 19 + i * 4, 55 + h)
        p.setPen(QPen(QColor(pal.accent), 3, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        for x, y, r in ((104, -46, 6), (117, -56, 2), (-112, 41, 3)):
            p.drawLine(x - r, y, x + r, y)
            p.drawLine(x, y - r, x, y + r)
        p.end()


class WelcomePanel(QFrame):
    def __init__(self):
        super().__init__()
        self.setObjectName("Workspace")
        layout = column(self, margin=20, spacing=12)
        center = Qt.AlignmentFlag.AlignHCenter
        layout.addStretch(4)
        layout.addWidget(ReelArt(), 0, center)
        heading = label("把粗剪视频拖到这里", "WelcomeTitle")
        layout.addWidget(heading, 0, center)
        layout.addWidget(label("可以同时放入分集文稿或剪映 SRT，星酱会按集号配对。"), 0, center)
        layout.addSpacing(9)
        actions = QHBoxLayout()
        actions.setSpacing(11)
        self.files = button("导入文件", "add", "选择视频、文稿或 SRT", style="PrimaryButton", tone="white")
        self.folder = button("导入文件夹", "folder", style="Outline")
        actions.addStretch()
        for b in (self.files, self.folder):
            b.setFixedSize(140, 39)
            actions.addWidget(b)
        actions.addStretch()
        layout.addLayout(actions)
        self.script = button("从全剧剧本拆分文稿", "file", style="Link", tone="accent")
        layout.addWidget(self.script, 0, center)
        layout.addStretch(5)
