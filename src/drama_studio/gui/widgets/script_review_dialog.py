from pathlib import Path
import sqlite3

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSplitter,
    QVBoxLayout,
)

from drama_studio.nlp.review_store import save_decision


class ScriptReviewDialog(QDialog):
    def __init__(self, result, episode, directory: Path, excluded_voices, parent=None):
        super().__init__(parent)
        self.result, self.episode, self.directory = result, episode, directory
        self.excluded = excluded_voices
        self.setWindowTitle(f"原文对照 · 第{episode.episode}集")
        self.resize(900, 575)
        layout = QVBoxLayout(self)
        self.summary = QLabel()
        layout.addWidget(self.summary)
        filters = QHBoxLayout()
        self.status, self.scene, self.speaker = QComboBox(), QComboBox(), QComboBox()
        for label, key in (
            ("全部内容", ""),
            ("待检查", "review"),
            ("已提取", "dialogue"),
            ("非对白", "other"),
        ):
            self.status.addItem(label, key)
        for box, label, key in [
            (self.scene, "全部场景", "scene"),
            (self.speaker, "全部角色", "speaker"),
        ]:
            box.addItem(label, "")
            for value in dict.fromkeys(
                getattr(r, key) for r in episode.passages if getattr(r, key)
            ):
                box.addItem(value, value)
        for box in (self.status, self.scene, self.speaker):
            filters.addWidget(box)
            box.currentIndexChanged.connect(self.refresh)
        layout.addLayout(filters)
        split = QSplitter()
        self.rows = QListWidget()
        self.rows.currentItemChanged.connect(self.show_row)
        split.addWidget(self.rows)
        self.source = QPlainTextEdit()
        self.source.setReadOnly(True)
        split.addWidget(self.source)
        layout.addWidget(split)
        self.label = QLabel()
        self.edit = QPlainTextEdit()
        self.edit.setMaximumHeight(95)
        layout.addWidget(self.label)
        layout.addWidget(self.edit)
        bar = QHBoxLayout()
        for label, func in [
            ("保存为对白", lambda: self.decide("dialogue")),
            ("排除所选内容", lambda: self.decide("other")),
            ("关闭", self.accept),
        ]:
            button = QPushButton(label)
            button.clicked.connect(func)
            bar.addWidget(button)
        layout.addLayout(bar)
        self.refresh()

    def refresh(self):
        stats = self.episode.statistics()
        by_scene = self.episode.scene_statistics()
        scene = self.scene.currentData()
        detail = f" · 当前场景 {by_scene.get(scene, 0)} 条对白" if scene else f" · {len(by_scene)} 个含对白场景"
        self.summary.setText(f"对白 {stats['dialogue']} · 非对白 {stats['other']} · 待检查 {stats['review']}" + detail)
        self.rows.clear()
        self.source.clear()
        self.edit.clear()
        self.label.clear()
        for i, record in enumerate(self.episode.passages):
            if self.status.currentData() and record.status != self.status.currentData():
                continue
            if self.scene.currentData() and record.scene != self.scene.currentData():
                continue
            if (
                self.speaker.currentData()
                and record.speaker != self.speaker.currentData()
            ):
                continue
            tag = {"dialogue": "对白", "other": "非对白", "review": "待查"}[
                record.status
            ]
            item = QListWidgetItem(
                f"{record.start}  {tag}  {record.speaker}  {record.original[:48]}"
            )
            item.setData(Qt.ItemDataRole.UserRole, i)
            self.rows.addItem(item)
        if self.rows.count():
            self.rows.setCurrentRow(0)

    def show_row(self, item, _previous):
        if item is None:
            return
        r = self.episode.passages[item.data(Qt.ItemDataRole.UserRole)]
        context = self.result.source[max(0, r.start - 3) : r.end + 2]
        self.source.setPlainText(
            "\n".join(
                f"{'▶' if r.start <= line.number <= r.end else '  '} {line.number}   {line.text}"
                for line in context
            )
        )
        self.label.setText(
            f"{self.result.source[r.start - 1].location}   ·   {r.reason}   ·   输出语言 {self.result.output_language}"
        )
        self.edit.setPlainText(r.text or r.original)

    def decide(self, status):
        item = self.rows.currentItem()
        if item is None:
            return
        r = self.episode.passages[item.data(Qt.ItemDataRole.UserRole)]
        text = self.edit.toPlainText().strip()
        try:
            save_decision(
                self.directory,
                self.result.fingerprint,
                self.episode.episode,
                self.result.output_language,
                r,
                status,
                text,
            )
        except (OSError, ValueError, sqlite3.Error) as exc:
            QMessageBox.warning(self, "保存失败", str(exc))
            return
        r.status, r.text, r.reason, r.language = (
            status,
            text,
            "人工复核",
            self.result.output_language,
        )
        self.episode.select(self.result.output_language, self.excluded)
        self.refresh()
