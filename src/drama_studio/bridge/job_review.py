"""Allow a queued job to resume only after its exact subtitle timeline was reviewed."""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re

from drama_studio.models import PipelineResult
from drama_studio.nlp.transcript_review import pending_checks
from drama_studio.storage import write_json


def _path(home: Path, review_id: str) -> Path:
    if not re.fullmatch("[0-9a-f]{64}", review_id):
        raise ValueError("文稿确认记录无效，请重试任务。")
    return home / "jobs" / "reviews" / (review_id + ".json")


def _key(binding: str, result: PipelineResult) -> str:
    rows = result.script_match_report["differences"]
    identity = [
        binding,
        [
            (cue.effective_text, cue.start_ms, cue.end_ms)
            for cue in result.processed_cues
        ],
        [{k: v for k, v in row.items() if k != "confirmed"} for row in rows],
    ]
    encoded = json.dumps(identity, sort_keys=True, ensure_ascii=False).encode("utf8")
    return hashlib.sha256(encoded).hexdigest()


def load_review(home: Path, review_id: str) -> dict:
    data = json.loads(_path(home, review_id).read_text(encoding="utf8"))
    if (
        not isinstance(data, dict)
        or data.get("review_id") != review_id
        or not isinstance(data.get("report"), dict)
        or not isinstance(data["report"].get("differences"), list)
    ):
        raise ValueError("请重试任务，重新生成文稿确认记录。")
    return data


def save_review(home: Path, review: dict, *, release: bool = False) -> None:
    waiting = pending_checks(review["report"])
    if release and waiting:
        raise ValueError("仍有文稿内容待试听确认。")
    review["report"]["review_count"] = len(waiting)
    review["released"] = release
    write_json(_path(home, review["review_id"]), review)


def prepare_review(home: Path, binding: str, result: PipelineResult) -> str:
    """Return an open review ID or an empty string when explicitly approved for requeue."""
    review_id = _key(binding, result)
    report = result.script_match_report
    try:
        prior = load_review(home, review_id)
    except (OSError, ValueError):
        prior = None
    if prior:
        before, now = prior["report"]["differences"], report["differences"]
        if len(before) == len(now) and all(
            isinstance(a, dict)
            and {k: v for k, v in a.items() if k != "confirmed"}
            == {k: v for k, v in b.items() if k != "confirmed"}
            for a, b in zip(before, now)
        ):
            for old, row in zip(before, now, strict=True):
                if row.get("needs_confirmation"):
                    row["confirmed"] = old.get("confirmed") is True
            report["review_count"] = len(pending_checks(report))
            if prior.get("released") is True and not pending_checks(report):
                return ""
    record = dict(
        review_id=review_id,
        report=deepcopy(report),
        wav=result.extracted_wav_path,
        episode=result.episode_label,
    )
    save_review(home, record)
    return review_id
