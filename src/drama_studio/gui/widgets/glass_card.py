"""Lightweight content sections and audio measurement tiles."""

from __future__ import annotations

from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QVBoxLayout, QWidget


class GlassCard(QFrame):
    """A section with an optional title, summary and actions."""

    def __init__(
        self,
        title: str = "",
        badge: str = "",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("GlassCard")
        self.root_layout = QVBoxLayout(self)
        self.root_layout.setContentsMargins(11, 8, 11, 9)
        self.root_layout.setSpacing(6)

        if title:
            hdr = QHBoxLayout()
            hdr.setContentsMargins(0, 0, 0, 2)
            lbl = QLabel(title)
            lbl.setObjectName("SectionTitle")
            hdr.addWidget(lbl)
            hdr.addStretch()
            if badge:
                b_lbl = QLabel(badge)
                b_lbl.setObjectName("PillBadge")
                hdr.addWidget(b_lbl)
                self.badge_label: QLabel | None = b_lbl
            else:
                self.badge_label = None
            self.root_layout.addLayout(hdr)
        else:
            self.badge_label = None

    def body(self) -> QVBoxLayout:
        return self.root_layout


class KpiCard(QFrame):
    """Loudness or dynamic range, with a short comparison."""

    def __init__(
        self,
        title: str,
        initial_val: str = "-",
        sub_text: str = "",
        accent: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("KpiCard")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 5, 10, 5)
        lay.setSpacing(1)

        self.title_lbl = QLabel(title)
        self.title_lbl.setObjectName("KpiTitle")
        self.val_lbl = QLabel(initial_val)
        self.val_lbl.setObjectName("KpiAccent" if accent else "KpiValue")
        self.sub_lbl = QLabel(sub_text)
        self.sub_lbl.setObjectName("MutedLabel")
        self.sub_lbl.setStyleSheet("font-size: 11px;")

        lay.addWidget(self.title_lbl)
        lay.addWidget(self.val_lbl)
        lay.addWidget(self.sub_lbl)

    def set_metric(self, value: str, sub: str = "") -> None:
        self.val_lbl.setText(value)
        self.sub_lbl.setText(sub)
