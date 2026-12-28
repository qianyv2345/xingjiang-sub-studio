"""Studio-wide iconography and compact, keyboard-accessible controls."""

from __future__ import annotations

from functools import lru_cache

from PySide6.QtCore import QByteArray, QSize, Qt
from PySide6.QtGui import QIcon, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import (
    QAbstractButton,
    QApplication,
    QFrame,
    QLabel,
    QPushButton,
    QSizePolicy,
    QToolButton,
    QWidget,
)

from drama_studio.gui.theme import get_palette


# Local vector paths: toolbar icons never depend on a particular emoji or symbol font.
_PATHS = {
    "play": "M7 4.8 19 12 7 19.2Z",
    "pause": "M7 5H10V19H7ZM14 5H17V19H14Z",
    "stop": "M6 6H18V18H6Z",
    "prev": "M5 5V19M18 5 8 12 18 19Z",
    "next": "M19 5V19M6 5 16 12 6 19Z",
    "add": "M12 5V19M5 12H19",
    "remove": "M5 12H19",
    "more": "M4 12h.4m7.4 0h.4m7.4 0h.4",
    "check": "M4 12.5 9 17.5 20 6.5",
    "close": "M6 6 18 18 M18 6 6 18",
    "folder": "M3 7V5Q3 4 4 4H9L12 7H20Q21 7 21 9V18Q21 20 19 20H5Q3 20 3 18ZM3 10H21",
    "new": "M3 7V5Q3 4 4 4H9L12 7H20Q21 7 21 9V18Q21 20 19 20H5Q3 20 3 18ZM12 10V17M8.5 13.5H15.5",
    "queue": "M3 5Q3 3 5 3H19Q21 3 21 5V19Q21 21 19 21H5Q3 21 3 19ZM9 3V21M5.8 8H6M5.8 12H6",
    "link": "M9 8 12 5Q16 1 20 5Q23 8 19 12L16 15M8 9 5 12Q1 16 5 20Q8 23 12 19L15 16M8.5 15.5 15.5 8.5",
    "gear": "M10 3H14L14.7 5.4 16.6 6.5 19 6 21 9.5 19.3 11V13L21 14.5 19 18 16.6 17.5 14.7 18.6 14 21H10L9.3 18.6 7.4 17.5 5 18 3 14.5 4.7 13V11L3 9.5 5 6 7.4 6.5 9.3 5.4ZM15.2 12A3.2 3.2 0 1 1 8.8 12A3.2 3.2 0 1 1 15.2 12Z",
    "undo": "M9 5 3 11 9 17M4 11H14Q20 11 20 18",
    "redo": "M15 5 21 11 15 17M20 11H10Q4 11 4 18",
    "down": "M6 9 12 15 18 9",
    "open": "M9 4H5Q3 4 3 6V18Q3 20 5 20H17Q19 20 19 18V14M13 4H21V12M11 14 21 4",
    "cc": "M3 6Q3 4.5 5 4.5H19Q21 4.5 21 6V18Q21 19.5 19 19.5H5Q3 19.5 3 18ZM10 10Q6.6 8 6.6 12Q6.6 16 10 14M17 10Q13.6 8 13.6 12Q13.6 16 17 14",
    "file": "M6 3H14L19 8V20Q19 21 18 21H6Q5 21 5 20V4Q5 3 6 3ZM14 3V8H19M9 12H15M9 16H14",
    "film": "M3 5Q3 4 4 4H20Q21 4 21 5V19Q21 20 20 20H4Q3 20 3 19ZM7 4V20M17 4V20M3 9H7M17 9H21M3 15H7M17 15H21",
    "text": "M4 8V4H20V8M12 4V20M8 20H16",
    "mix": "M3 10V14M7.5 6V18M12 3V21M16.5 8V16M21 10V14",
    "export": "M12 15V3M7 8 12 3 17 8M4 14V19Q4 20 5 20H19Q20 20 20 19V14",
    "import": "M12 3V15M7 10 12 15 17 10M4 15V19Q4 20 5 20H19Q20 20 20 19V15",
    "list": "M9 6H21M9 12H21M9 18H21M3 6 4 7 6 4M3 12 4 13 6 10M3 18 4 19 6 16",
    "search": "M17 10.5A6.5 6.5 0 1 1 4 10.5A6.5 6.5 0 1 1 17 10.5ZM15 15 21 21",
    "filter": "M4 6H20M7 12H17M10 18H14",
    "delete": "M4 6H20M9 6V3H15V6M6 6 7 20H17L18 6M10 10V16M14 10V16",
    "split": "M4 5V19M20 5V19M12 3V21M9 9 6 12 9 15M15 9 18 12 15 15",
    "merge": "M12 4V20M2 12H9M6 9 9 12 6 15M22 12H15M18 9 15 12 18 15",
    "back": "M14 5 7 12 14 19",
    "forward": "M10 5 17 12 10 19",
    "fit": "M3 9V5H8M16 5H21V9M3 15V19H8M16 19H21V15M7 12H17",
    "expand": "M3 9V4H9M15 4H21V9M3 15V20H9M15 20H21V15",
    "sliders": "M4 7H8M12 7H20M4 17H13M17 17H20M12 7A2 2 0 1 1 8 7A2 2 0 1 1 12 7ZM17 17A2 2 0 1 1 13 17A2 2 0 1 1 17 17Z",
    "ear": "M4 16V11A8 8 0 0 1 20 11V16M4 12H7V19H5Q4 19 4 18ZM20 12H17V19H19Q20 19 20 18Z",
    "clock": "M21 12A9 9 0 1 1 3 12A9 9 0 1 1 21 12ZM12 7V12L15 14",
    "refresh": "M20 10A8 8 0 1 0 19 16M20 4V10H14",
    "edit": "M4 16 16 4Q17 3 18 4L20 6Q21 7 20 8L8 20 3 21ZM14 6 18 10",
    "mute": "M3 9H7L12 5V19L7 15H3ZM16 9 22 15M22 9 16 15",
    "sound": "M3 9H7L12 5V19L7 15H3ZM16 9Q19 12 16 15M18 5Q24 12 18 19",
    "help": "M21 12A9 9 0 1 1 3 12A9 9 0 1 1 21 12ZM9.5 9Q10 6 13 7Q16 8 14 11L12 13V14M12 17H12.1",
    "box": "M12 3 21 7.5V16.5L12 21 3 16.5V7.5ZM3 7.5 12 12 21 7.5M12 12V21M7.5 5.25 16.5 9.75",
    "visible": "M2 12Q12 -2 22 12Q12 26 2 12ZM15 12A3 3 0 1 1 9 12A3 3 0 1 1 15 12Z",
    "hidden": "M2 12Q5 8 8 7M11 5.5Q17 5 22 12Q20 15 17 17M13 18Q7 19 2 12M4 3 21 21",
}


def palette():
    app = QApplication.instance()
    return get_palette(app.property("theme_mode") if app else "light")


@lru_cache(maxsize=300)
def _glyph(name: str, color: str, size: int) -> QPixmap:
    fill = color if name in {"play", "pause", "stop", "prev", "next"} else "none"
    width = 3.4 if name == "more" else 1.75
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        f'<path d="{_PATHS[name]}" stroke="{color}" fill="{fill}" stroke-width="{width}" '
        'stroke-linejoin="round" stroke-linecap="round"/></svg>'
    )
    pixmap = QPixmap(size * 2, size * 2)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    QSvgRenderer(QByteArray(svg.encode("ascii"))).render(painter)
    painter.end()
    pixmap.setDevicePixelRatio(2.0)
    return pixmap


def icon(name: str, color: str = "", size: int = 17) -> QIcon:
    return QIcon(_glyph(name, color or palette().text, size))


def set_icon(button: QAbstractButton, name: str, *, size: int = 17, tone: str = "text"):
    button.setProperty("studioGlyph", name)
    button.setProperty("studioTone", tone)
    button.setIconSize(QSize(size, size))
    _paint_icon(button)


def _paint_icon(button: QAbstractButton):
    name = button.property("studioGlyph")
    if not name:
        return
    colors = palette()
    tone = button.property("studioTone")
    color = "#ffffff" if tone == "white" else getattr(colors, tone)
    size = button.iconSize().width()
    svg_icon = icon(name, color, size)
    svg_icon.addPixmap(
        _glyph(name, colors.accent if tone != "white" else color, size), QIcon.Mode.Normal, QIcon.State.On
    )
    button.setIcon(svg_icon)


def refresh_icons(root: QWidget):
    for button in root.findChildren(QAbstractButton):
        _paint_icon(button)


def button(
    text: str = "",
    glyph: str = "",
    tip: str = "",
    *,
    style: str = "Ghost",
    size: int = 17,
    tone: str = "text",
) -> QPushButton:
    b = QPushButton(text)
    b.setObjectName(style)
    b.setCursor(Qt.CursorShape.PointingHandCursor)
    b.setAccessibleName(text or tip)
    if tip:
        b.setToolTip(tip)
    if glyph:
        set_icon(b, glyph, size=size, tone=tone)
    if not text:
        b.setFixedSize(30, 30)
    return b


def menu_button(text: str, glyph: str, tip: str) -> QToolButton:
    b = QToolButton()
    b.setObjectName("Ghost")
    b.setText(text)
    b.setToolButtonStyle(
        Qt.ToolButtonStyle.ToolButtonTextBesideIcon if text else Qt.ToolButtonStyle.ToolButtonIconOnly
    )
    b.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
    b.setToolTip(tip)
    b.setAccessibleName(text or tip)
    b.setCursor(Qt.CursorShape.PointingHandCursor)
    if glyph:
        set_icon(b, glyph)
    if not text:
        b.setFixedSize(30, 30)
    return b


def label(text: str, name: str = "MutedLabel", *, flexible: bool = False) -> QLabel:
    item = QLabel(text)
    item.setObjectName(name)
    item.setTextFormat(Qt.TextFormat.PlainText)
    if flexible:
        item.setMinimumWidth(0)
        item.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
    return item


def rule(vertical: bool = False) -> QFrame:
    line = QFrame()
    line.setObjectName("Hairline")
    if vertical:
        line.setFixedSize(1, 22)
    else:
        line.setFixedHeight(1)
    return line


def set_role(widget: QWidget, name: str) -> None:
    if widget.objectName() == name:
        return
    widget.setObjectName(name)
    widget.style().unpolish(widget)
    widget.style().polish(widget)
    widget.update()
