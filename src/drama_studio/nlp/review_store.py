"""Per-project parser cache and source-bound editorial decisions, stored only locally."""

from contextlib import closing
from dataclasses import asdict
import json
from pathlib import Path
import sqlite3

from drama_studio.nlp.script_review import ExtractedEpisode, Passage

PARSER_VERSION = 6


class ReviewStore:
    def __init__(self, directory: Path):
        directory.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(
            directory / "script-review.sqlite3", timeout=10
        )
        self.connection.executescript("""
            CREATE TABLE IF NOT EXISTS parses (
                revision INTEGER, source TEXT, episode INTEGER, data TEXT,
                PRIMARY KEY(revision, source, episode));
            CREATE TABLE IF NOT EXISTS decisions (
                source TEXT, episode INTEGER, language TEXT, position TEXT, original TEXT, status TEXT, edited TEXT,
                PRIMARY KEY(source, episode, language, position));
        """)

    def episode(self, digest, number, parse):
        hit = self.connection.execute(
            "SELECT data FROM parses WHERE revision=? AND source=? AND episode=?",
            (PARSER_VERSION, digest, number),
        ).fetchone()
        if hit:
            data = json.loads(hit[0])
            return ExtractedEpisode(
                number,
                data["title"],
                warnings=data["warnings"],
                passages=[Passage(**row) for row in data["passages"]],
            )
        item = parse()
        data = json.dumps(asdict(item), ensure_ascii=False)
        with self.connection:
            self.connection.execute(
                "INSERT OR REPLACE INTO parses VALUES (?,?,?,?)",
                (PARSER_VERSION, digest, number, data),
            )
        return item

    def apply(self, digest, ep, language):
        changes = {
            key: (original, status, edited)
            for key, original, status, edited in self.connection.execute(
                "SELECT position,original,status,edited FROM decisions WHERE source=? AND episode=? AND language=?",
                (digest, ep.episode, language),
            )
        }
        for row in ep.passages:
            value = changes.get(row.key)
            if value and value[0] == row.original:
                row.status, row.text = value[1:]
                row.language = language
                row.reason = "人工复核"

    def close(self):
        self.connection.close()


def save_decision(directory, digest, episode, language, row, status, text):
    if status not in {"dialogue", "other"} or (
        status == "dialogue" and not text.strip()
    ):
        raise ValueError("请填写需要保留的对白。")
    with closing(ReviewStore(directory)) as store, store.connection:
        store.connection.execute(
            "INSERT OR REPLACE INTO decisions VALUES (?,?,?,?,?,?,?)",
            (digest, episode, language, row.key, row.original, status, text.strip()),
        )
