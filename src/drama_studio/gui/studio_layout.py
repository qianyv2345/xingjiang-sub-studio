"""Sizing preferences for the three independent panes of the desktop editor."""

from __future__ import annotations

from PySide6.QtCore import QObject, QTimer
from PySide6.QtWidgets import QSplitter

from drama_studio.config import ConfigStore


class StudioLayout(QObject):
    """Keep the queue and timeline in logical pixels and scale the picture proportionally."""

    KEY = "workspace_layout"

    def __init__(self, store: ConfigStore, main: QSplitter, editor: QSplitter, center: QSplitter):
        super().__init__(main)
        self.store = store
        self.main, self.editor, self.center = main, editor, center
        self._save = QTimer(self, singleShot=True, interval=350)
        self._save.timeout.connect(store.save_prefs)
        saved = store.preferences.get(self.KEY)
        self.sizes = dict(saved) if isinstance(saved, dict) else {}
        self._apply()
        main.splitterMoved.connect(lambda *_: self._remember("library", main.sizes()[0]))
        center.splitterMoved.connect(lambda *_: self._remember("timeline", center.sizes()[1]))
        editor.splitterMoved.connect(self._remember_editor)

    def _remember_editor(self, *_):
        picture, tools = self.editor.sizes()
        if picture and tools:
            self._remember("picture", round(picture / (picture + tools) * 1000))

    def _remember(self, key: str, value: int) -> None:
        if value > 0:
            self.sizes[key] = value
            self.store.preferences[self.KEY] = self.sizes
            self._save.start()

    def _size(self, key: str, low: int, high: int, default: int) -> int:
        value = self.sizes.get(key)
        return value if type(value) is int and low <= value <= high else default

    def _apply(self):
        library = self._size("library", 232, 406, 272)
        timeline = self._size("timeline", 162, 800, 209)
        picture = self._size("picture", 100, 900, 538)
        self.main.setSizes([library, 1280])
        self.center.setSizes([575, timeline])
        self.editor.setSizes([picture * 4, (1000 - picture) * 4])

    def reset(self):
        self._save.stop()
        self.sizes.clear()
        self.store.preferences.pop(self.KEY, None)
        self._apply()
        self.store.save_prefs()

    def flush(self):
        if self._save.isActive():
            self._save.stop()
            self.store.save_prefs()
