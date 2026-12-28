"""Color tokens shared by the native studio panels and painted media controls."""


from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import sys


@dataclass(frozen=True)
class ThemePalette:
    """Semantic palette tokens driving QSS and custom QPainter widgets."""

    mode: str
    display_name: str
    is_dark: bool
    background: str
    surface: str
    surface_alt: str
    header_bg: str
    text: str
    muted: str
    line: str
    accent: str
    primary_start: str
    primary_end: str
    accent_hover: str
    accent_pressed: str
    accent_border: str
    selection: str
    selection_text: str
    track_bg: str
    ok_text: str
    ok_fg: str
    ok_start: str
    ok_end: str
    ok_hover: str
    ok_border: str
    warn_bg: str
    warn_text: str
    warn_border: str
    err_text: str
    danger_bg: str
    danger_border: str
    banner_bg: str
    banner_text: str
    banner_border: str
    badge_bg: str
    badge_text: str
    badge_border: str
    scroll_idle: str
    scroll_hover: str
    splitter: str
    splitter_hover: str
    glass_surface: str
    glass_surface_alt: str
    glass_track: str
    glass_border: str


THEMES: dict[str, ThemePalette] = {
    "light": ThemePalette(
        mode="light",
        display_name="纯净白 (浅色)",
        is_dark=False,
        background="#F1F3F7",
        surface="#FFFFFF",
        surface_alt="#F7F8FB",
        header_bg="#F6F7FA",
        text="#202739",
        muted="#657189",
        line="#E1E5EC",
        accent="#4558CD",
        primary_start="#4B5CDB",
        primary_end="#4B5CDB",
        accent_hover="#3E4EC3",
        accent_pressed="#333E9F",
        accent_border="#4B5CDB",
        selection="#EAEDFF",
        selection_text="#252A35",
        track_bg="#EFF1F6",
        ok_text="#11785B",
        ok_fg="#FFFFFF",
        ok_start="#158060",
        ok_end="#158060",
        ok_hover="#28698E",
        ok_border="#26688C",
        warn_bg="#FFF3DE",
        warn_text="#98520D",
        warn_border="#F7DEB6",
        err_text="#D73741",
        danger_bg="#FEF2F2",
        danger_border="#FECACA",
        banner_bg="#E5EBFF",
        banner_text="#252A35",
        banner_border="#C7D4FA",
        badge_bg="#ECEFFF",
        badge_text="#3F4FB8",
        badge_border="#D5DAF6",
        scroll_idle="rgba(119, 128, 145, 0.30)",
        scroll_hover="rgba(94, 118, 214, 0.65)",
        splitter="#E1E5EC",
        splitter_hover="rgba(94, 118, 214, 0.60)",
        glass_surface="#FFFFFF",
        glass_surface_alt="#F7F8FB",
        glass_track="#EFF1F6",
        glass_border="#E1E5EC",
    ),
    "dark": ThemePalette(
        mode="dark",
        display_name="曜石黑 (深色)",
        is_dark=True,
        background="#15171E",
        surface="#21242D",
        surface_alt="#292D38",
        header_bg="#1C1F27",
        text="#F0F2F8",
        muted="#A8B1C4",
        line="#383D49",
        accent="#A7AEFF",
        primary_start="#5661D9",
        primary_end="#5661D9",
        accent_hover="#5157BC",
        accent_pressed="#444BA6",
        accent_border="#646EE2",
        selection="#343B60",
        selection_text="#F0F2F8",
        track_bg="#181C24",
        ok_text="#60D7B8",
        ok_fg="#FFFFFF",
        ok_start="#2D84A8",
        ok_end="#216A89",
        ok_hover="#26779A",
        ok_border="#3A96BC",
        warn_bg="#453524",
        warn_text="#FFD48C",
        warn_border="#644C30",
        err_text="#F87171",
        danger_bg="rgba(239, 68, 68, 0.16)",
        danger_border="rgba(248, 113, 113, 0.38)",
        banner_bg="#292F3F",
        banner_text="#EEEEF3",
        banner_border="#48536F",
        badge_bg="#343957",
        badge_text="#BFC5FF",
        badge_border="#484E74",
        scroll_idle="rgba(163, 169, 182, 0.32)",
        scroll_hover="rgba(135, 157, 245, 0.65)",
        splitter="#383D49",
        splitter_hover="rgba(135, 157, 245, 0.65)",
        glass_surface="#21242D",
        glass_surface_alt="#292D38",
        glass_track="#181C24",
        glass_border="#383D49",
    ),
    "pink": ThemePalette(
        mode="pink",
        display_name="浅樱粉 (粉色)",
        is_dark=False,
        background="#F5F3F6",
        surface="#FFFFFF",
        surface_alt="#FAF8FA",
        header_bg="#FAF8FA",
        text="#292530",
        muted="#756B7B",
        line="#EAE4E9",
        accent="#BF3768",
        primary_start="#CB3369",
        primary_end="#CB3369",
        accent_hover="#B2285A",
        accent_pressed="#992049",
        accent_border="#CB3369",
        selection="#FDE9F0",
        selection_text="#352334",
        track_bg="#F3EFF2",
        ok_text="#137455",
        ok_fg="#FFFFFF",
        ok_start="#158060",
        ok_end="#158060",
        ok_hover="#0F714E",
        ok_border="#158060",
        warn_bg="#FFF3DD",
        warn_text="#975010",
        warn_border="#F1D7B5",
        err_text="#D73741",
        danger_bg="#FEF2F2",
        danger_border="#FECACA",
        banner_bg="#FFE6EE",
        banner_text="#3E222D",
        banner_border="#F4C2D2",
        badge_bg="#FCEAF2",
        badge_text="#AD2E5C",
        badge_border="#F5CFDD",
        scroll_idle="rgba(145, 101, 117, 0.28)",
        scroll_hover="rgba(252, 108, 133, 0.65)",
        splitter="#EAE4E9",
        splitter_hover="rgba(252, 108, 133, 0.60)",
        glass_surface="#FFFFFF",
        glass_surface_alt="#FAF8FA",
        glass_track="#F3EFF2",
        glass_border="#EAE4E9",
    ),
}

THEME_ORDER: tuple[str, ...] = ("light", "dark", "pink")


def normalize_theme_mode(mode: str | None) -> str:
    if mode in THEMES:
        return str(mode)
    return "light"


def get_palette(mode: str | None = "light") -> ThemePalette:
    return THEMES[normalize_theme_mode(mode)]


def resolve_asset_path(rel_path: str) -> Path | None:
    """Resolve a bundled asset path across PyInstaller _MEIPASS and source checkouts."""
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        cand = Path(getattr(sys, "_MEIPASS")) / "assets" / rel_path
        if cand.exists():
            return cand
    cand = Path(__file__).resolve().parents[3] / "assets" / rel_path
    return cand if cand.exists() else None


def _resolve_icons_dir() -> Path:
    resolved = resolve_asset_path("icons")
    if resolved is not None:
        return resolved
    return Path(__file__).resolve().parents[3] / "assets" / "icons"


def build_studio_qss(theme_mode: str = "light") -> str:
    """Render unified studio QSS stylesheet for 'light', 'dark', or 'pink'."""
    pal = get_palette(theme_mode)
    icons = _resolve_icons_dir()
    tokens = {
        **asdict(pal),
        "check_icon": (icons / "check.svg").as_posix(),
        "down_icon": (icons / "arrow_down.svg").as_posix(),
        "up_icon": (icons / "arrow_up.svg").as_posix(),
    }
    return STUDIO_QSS_TEMPLATE % tokens


STUDIO_QSS_TEMPLATE = """
QWidget {
    color: %(text)s;
    font-family: "Microsoft YaHei UI", "Microsoft YaHei", "Segoe UI", sans-serif;
    font-size: 13px;
    selection-background-color: %(selection)s;
    selection-color: %(selection_text)s;
}
QDialog, QMainWindow { background: %(background)s; }
QWidget#TransparentContainer, QFrame#GlassCard, QScrollArea, QScrollArea > QWidget > QWidget {
    background: transparent; border: 0;
}
QFrame#StudioHeader { background: %(surface)s; border-bottom: 1px solid %(line)s; }
QFrame#Workspace, QFrame#Inspector, QFrame#Panel, QFrame#Library {
    background: %(surface)s; border: none;
}
QFrame#Toolbar { background: %(surface)s; border-bottom: 1px solid %(line)s; }
QFrame#SampleStage { background: #191c26; border-radius: 8px; border: 1px solid %(line)s; }
QFrame#Timeline { background: %(surface)s; border-top: 1px solid %(line)s; }
QFrame#Hairline { background: %(line)s; border: none; }
QFrame#Card, QFrame#KpiCard { background: %(surface_alt)s; border: 1px solid %(line)s; border-radius: 9px; }
QLabel { background: transparent; }
QLabel#WelcomeTitle { font-size: 23px; font-weight: 700; }
QLabel#BrandTitle { font-size: 18px; font-weight: 700; letter-spacing: 0.6px; }
QLabel#PageTitle { font-size: 17px; font-weight: 700; }
QLabel#SectionTitle { font-size: 14px; font-weight: 650; }
QLabel#MutedLabel, QLabel#KpiTitle { font-size: 12px; color: %(muted)s; }
QLabel#TinyLabel { font-size: 11px; color: %(muted)s; }
QLabel#MonoTimeLabel { font-family: "Consolas", monospace; font-size: 13px; color: %(text)s; }
QLabel#KpiValue, QLabel#KpiAccent, QLabel#BigValueLabel { font-size: 19px; font-weight: 650; }
QLabel#KpiAccent, QLabel#BigValueLabel { color: %(accent)s; }
QLabel#MetricsLabel { color: %(accent)s; font-size: 12px; }
QLabel#PillBadge, QLabel#WarningChip, QLabel#AlertChip, QLabel#SuccessChip, QLabel#QuietChip {
    color: %(badge_text)s; background: %(badge_bg)s; font-weight: 550; padding: 3px 7px; border-radius: 5px; font-size: 12px;
}
QLabel#WarningChip { background: %(warn_bg)s; color: %(warn_text)s; }
QLabel#AlertChip { background: %(danger_bg)s; color: %(err_text)s; }
QLabel#SuccessChip { color: %(ok_text)s; background: rgba(28,171,130,0.11); }
QLabel#QuietChip { color: %(muted)s; background: %(track_bg)s; }
QLabel#PreviewCueList { color: %(muted)s; font-size: 12px; padding: 4px 0; }
QLabel#WarningBanner, QLabel#HardwareBanner, QLabel#SoftBanner {
    background: %(warn_bg)s; color: %(warn_text)s; border-radius: 7px; padding: 8px 10px; font-size: 12px;
}
QLabel#HardwareBanner { background: %(banner_bg)s; color: %(banner_text)s; }
QLabel#SoftBanner { background: %(surface_alt)s; color: %(muted)s; }
QPushButton, QToolButton {
    padding: 6px 11px; border-radius: 6px; font-weight: 500; background: %(surface)s;
    border: 1px solid %(line)s; color: %(text)s;
}
QPushButton:hover, QToolButton:hover { background: %(surface_alt)s; border-color: %(muted)s; }
QPushButton:pressed, QToolButton:pressed { background: %(track_bg)s; }
QPushButton#Ghost, QToolButton#Ghost, QPushButton#Link, QToolButton#Link {
    background: transparent; color: %(text)s; border: 1px solid transparent; padding: 5px 7px;
}
QPushButton#Ghost:hover, QToolButton#Ghost:hover { background: %(track_bg)s; }
QPushButton#Ghost:checked, QPushButton#Link, QToolButton#Link { color: %(accent)s; }
QPushButton#Ghost:checked:hover, QPushButton#Link:hover, QToolButton#Link:hover { background: %(selection)s; }
QPushButton#Slim { padding: 4px 8px; font-size: 12px; }
QPushButton#SoftAction, QPushButton#TogglePill:checked, QPushButton#SoftAction:hover {
    border: 1px solid transparent; color: %(badge_text)s; background: %(badge_bg)s; padding: 6px 10px; font-weight: 600;
}
QPushButton#SoftAction:hover { border-color: %(accent)s; }
QPushButton#PrimaryButton, QPushButton#TransportPlay, QPushButton#SuccessButton {
    color: white; font-weight: 600; padding: 7px 14px; background: %(primary_start)s; border: 1px solid %(accent_border)s; border-radius: 7px;
}
QPushButton#PrimaryButton:hover, QPushButton#TransportPlay:hover { color: white; background: %(accent_hover)s; }
QPushButton#PrimaryButton:pressed, QPushButton#TransportPlay:pressed { background: %(accent_pressed)s; }
QPushButton#TransportPlay { border-radius: 17px; padding: 0; }
QPushButton#SuccessButton { background: %(ok_start)s; border-color: %(ok_border)s; }
QPushButton#DangerButton { background: %(danger_bg)s; border-color: %(danger_border)s; color: %(err_text)s; }
QPushButton#DangerButton:hover { color: white; background: %(err_text)s; }
QPushButton:disabled, QToolButton:disabled, QPushButton#PrimaryButton:disabled,
QPushButton#TransportPlay:disabled, QPushButton#SuccessButton:disabled, QPushButton#SoftAction:disabled {
    background: %(track_bg)s; color: %(muted)s; border-color: transparent;
}
QPushButton#Ghost:disabled, QToolButton#Ghost:disabled, QPushButton#Link:disabled {
    background: transparent; color: %(muted)s; border-color: transparent;
}
QPushButton:focus, QToolButton:focus { border-color: %(accent)s; }
QToolButton::menu-indicator, QPushButton::menu-indicator { image: none; width: 0; }
QMenu { background: %(surface)s; color: %(text)s; border: 1px solid %(line)s; padding: 5px; }
QMenu::item { padding: 7px 22px 7px 12px; border-radius: 5px; }
QMenu::item:selected { color: %(accent)s; background: %(selection)s; }
QMenu::item:disabled { color: %(muted)s; }
QMenu::separator { background: %(line)s; height: 1px; margin: 5px; }
QGroupBox { border: 1px solid %(line)s; background: %(surface)s; border-radius: 8px;
    margin-top: 12px; padding: 14px 12px 9px; font-weight: 600; }
QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 5px; color: %(text)s; }
QFrame#SegmentTrack { background: %(track_bg)s; border: 0; border-radius: 7px; }
QPushButton[segment="true"] { background: transparent; border: 0; border-radius: 5px; padding: 4px 9px; color: %(muted)s; }
QPushButton[segment="true"]:checked { font-weight: 600; background: transparent; color: %(accent)s; }
QPushButton[segment="true"]:!checked:hover { background: %(surface_alt)s; color: %(text)s; }
QPushButton#FilterTab { padding: 5px 10px; border: 1px solid transparent; background: %(surface_alt)s; color: %(muted)s; font-size: 12px; }
QPushButton#FilterTab:checked { color: %(badge_text)s; border-color: %(line)s; background: %(selection)s; font-weight: 600; }
QPushButton#FilterTab:hover { color: %(accent)s; }
QLabel#ReviewContext { font-weight: 600; font-size: 14px; }
QPushButton#SourceChoice { text-align: left; min-height: 21px; padding: 7px 12px; color: %(text)s; background: %(surface)s; border-color: %(line)s; }
QPushButton#SourceChoice:hover { border-color: %(accent)s; }
QPushButton#SourceChoice:checked { background: %(selection)s; color: %(accent)s; border-color: %(accent_border)s; font-weight: 600; }
QPushButton#WorkspaceTab { color: %(muted)s; padding: 10px 5px; border: 0; border-radius: 0; border-bottom: 2px solid transparent; background: transparent; }
QPushButton#WorkspaceTab:hover { color: %(text)s; background: %(surface_alt)s; }
QPushButton#WorkspaceTab:checked { color: %(accent)s; border-bottom-color: %(accent)s; font-weight: 650; }
QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit {
    background: %(surface)s; border: 1px solid %(line)s; border-radius: 6px; padding: 3px 8px; min-height: 23px;
}
QSpinBox, QDoubleSpinBox { padding: 1px 23px 1px 7px; min-height: 24px; }
QComboBox { padding-right: 20px; }
QComboBox#ProjectSelector { font-size: 14px; font-weight: 600; background: transparent; border-color: transparent; }
QComboBox#ProjectSelector:hover { background: %(surface_alt)s; }
QComboBox#CompactSelect { background: %(surface_alt)s; font-size: 12px; padding-left: 6px; min-height: 21px; }
QLineEdit#Search { background: %(surface_alt)s; padding: 4px 7px; border: 1px solid transparent; }
QComboBox:hover, QSpinBox:hover, QDoubleSpinBox:hover, QLineEdit:hover { border-color: %(muted)s; }
QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus, QLineEdit:focus, QLineEdit#Search:focus { border-color: %(accent)s; }
QComboBox:disabled, QLineEdit:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled { color: %(muted)s; background: %(surface_alt)s; }
QComboBox::drop-down { width: 22px; border: none; }
QComboBox::down-arrow { image: url("%(down_icon)s"); width: 10px; height: 10px; }
QComboBox QAbstractItemView { background: %(surface)s; color: %(text)s; border: 1px solid %(line)s;
    padding: 4px; selection-background-color: %(selection)s; selection-color: %(accent)s; outline: none; }
QComboBox QAbstractItemView::item { min-height: 27px; padding: 4px 8px; border-radius: 4px; }
QComboBox QAbstractItemView::item:selected { color: %(accent)s; background: %(selection)s; }
QSpinBox::up-button, QDoubleSpinBox::up-button, QSpinBox::down-button, QDoubleSpinBox::down-button {
    width: 19px; border: none; background: transparent; }
QSpinBox::up-arrow, QDoubleSpinBox::up-arrow { image: url("%(up_icon)s"); height: 9px; width: 9px; }
QSpinBox::down-arrow, QDoubleSpinBox::down-arrow { image: url("%(down_icon)s"); height: 9px; width: 9px; }
QSpinBox::up-button:hover, QDoubleSpinBox::up-button:hover, QSpinBox::down-button:hover, QDoubleSpinBox::down-button:hover { background: %(selection)s; }
QCheckBox { spacing: 6px; }
QCheckBox::indicator { width: 15px; height: 15px; border-radius: 4px; border: 1px solid %(line)s; background: %(surface)s; }
QCheckBox::indicator:hover { border-color: %(accent)s; }
QCheckBox::indicator:checked { background: %(primary_start)s; border-color: %(accent_border)s; image: url("%(check_icon)s"); }
QSlider:horizontal { min-height: 16px; }
QSlider::groove:horizontal { background: %(track_bg)s; height: 4px; border-radius: 2px; }
QSlider::sub-page:horizontal { background: %(primary_start)s; border-radius: 2px; }
QSlider::handle:horizontal { background: %(surface)s; border: 2px solid %(accent)s; width: 10px; height: 10px; margin: -5px 0; border-radius: 7px; }
QTableWidget, QListWidget, QPlainTextEdit, QTextEdit {
    background: %(surface)s; alternate-background-color: %(surface_alt)s; color: %(text)s;
    outline: none; border: 1px solid %(line)s; border-radius: 6px; gridline-color: %(line)s;
}
QTableWidget#Sheet, QTableWidget#Episodes { border: 0; border-radius: 0; background: %(surface)s; }
QTableWidget::item { padding: 3px 6px; border: none; border-bottom: 1px solid %(line)s; }
QTableWidget::item:hover { background: %(surface_alt)s; }
QTableWidget::item:selected { color: %(selection_text)s; background: %(selection)s; }
QPlainTextEdit#ScriptPreview { font-size: 14px; padding: 9px 13px; }
QPlainTextEdit#IssueDetails { background: %(surface_alt)s; font-size: 12px; padding: 6px 9px; border: none; border-radius: 0; }
QListWidget#Jobs::item { padding: 10px 8px; border-bottom: 1px solid %(line)s; }
QListWidget#Jobs::item:selected { color: %(selection_text)s; background: %(selection)s; }
QPlainTextEdit#FailureDetail { background: %(danger_bg)s; color: %(err_text)s; border: none; padding: 8px; }
QPlainTextEdit#RunLog { background: %(surface_alt)s; font-family: "Consolas", "Microsoft YaHei UI"; font-size: 12px; padding: 7px; }
QPlainTextEdit#CaptionInput { font-size: 14px; color: %(text)s; padding: 2px; border: 1px solid %(accent)s; border-radius: 4px; }
QTableWidget#Sheet QLineEdit { padding: 0 4px; background: %(surface)s; border: 1px solid %(accent)s; }
QHeaderView::section { background: %(surface_alt)s; color: %(muted)s; padding: 6px; border: none; border-bottom: 1px solid %(line)s; font-weight: 500; font-size: 12px; }
QTabWidget::pane { border: none; background: %(surface)s; }
QTabBar::tab { padding: 8px 12px; border: none; border-bottom: 2px solid transparent; background: transparent; color: %(muted)s; }
QTabBar::tab:hover { color: %(text)s; }
QTabBar::tab:selected { color: %(accent)s; font-weight: 600; border-bottom-color: %(accent)s; }
QTabWidget#ReviewTabs QTabBar::tab { padding: 6px 10px; border-bottom: 0; border-radius: 5px; margin: 4px 2px; font-size: 12px; }
QTabWidget#ReviewTabs QTabBar::tab:selected { background: %(selection)s; color: %(badge_text)s; }
QStatusBar { background: %(surface_alt)s; border: none; border-top: 1px solid %(line)s; }
QStatusBar QLabel { font-size: 12px; color: %(muted)s; padding: 1px 5px; }
QStatusBar::item { border: none; }
QProgressBar { background: %(track_bg)s; border-radius: 5px; text-align: center; font-size: 11px; min-height: 12px; }
QProgressBar#Aggregate { min-height: 9px; max-height: 9px; }
QProgressBar::chunk { background: %(primary_start)s; border-radius: 4px; }
QScrollBar:vertical { background: transparent; width: 8px; margin: 0; }
QScrollBar::handle:vertical { background: %(scroll_idle)s; border-radius: 3px; min-height: 30px; }
QScrollBar::handle:vertical:hover, QScrollBar::handle:horizontal:hover { background: %(scroll_hover)s; }
QScrollBar:horizontal { background: transparent; height: 9px; margin: 0; }
QScrollBar::handle:horizontal { background: %(scroll_idle)s; border-radius: 4px; min-width: 32px; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical, QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {
    background: none; height: 0; }
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal, QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {
    background: none; width: 0; }
QSplitter::handle { background: %(line)s; }
QSplitter::handle:hover { background: %(accent)s; }
QToolTip { background: %(surface)s; color: %(text)s; border: 1px solid %(line)s; padding: 6px; }
"""

STUDIO_QSS = build_studio_qss("light")
