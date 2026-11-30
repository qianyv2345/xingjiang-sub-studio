"""Local delivery receipts for the existing toolbox media-pool endpoint."""

from collections import defaultdict
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3
import urllib.error
import urllib.request

from filelock import FileLock
from drama_studio.bridge.xiaolu_bridge import notify_xiaolu_outputs


def deliver_bound_subtitle(result):
    """Replay the exact delivery. The receiver owns the durable import receipt."""
    key = "srt"
    if key not in result["files"]:
        return {"ok": False, "message": "本任务未导出 SRT"}
    payload = {k: result[k] for k in ("job_id", "project_id", "timeline_id", "episode", "frame_rate",
                                       "timeline_start", "render_binding", "subtitle_time_base")}
    payload.update(protocol=2, path=result["files"][key], sha256=result["sha256"][key])
    target = f"http://127.0.0.1:{result.get('toolbox_port', 18799)}/api/subtitle-return"
    request = urllib.request.Request(target, json.dumps(payload, ensure_ascii=False).encode(),
                                     {"Content-Type": "application/json; charset=utf-8"})
    try:
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(request, timeout=45) as response:
            receipt = json.load(response)
        if (receipt.get("protocol") != 2 or receipt.get("job_id") != payload["job_id"]
                or receipt.get("sha256") != payload["sha256"] or receipt.get("ok") is not True
                or receipt.get("state") not in {"waiting_manual", "aligned_verified"}):
            raise ValueError("工具箱未确认本任务的字幕摘要与落位状态")
        return receipt
    except urllib.error.HTTPError as exc:
        try:
            message = json.load(exc).get("error")
        except (ValueError, OSError):
            message = None
        return {"ok": False, "message": message or str(exc)}
    except (ValueError, OSError) as exc:
        return {"ok": False, "message": f"等待工具箱确认，可重试回传：{exc}"}


def deliver_files(root: Path, project_name: str, project_id: str, files, *, port=None):
    if not project_id.strip():
        return False, "缺少达芬奇项目 ID，未自动回导；导出文件已保留"
    root.mkdir(parents=True, exist_ok=True)
    groups = defaultdict(list)
    for path in dict.fromkeys(Path(f).resolve() for f in files):
        if path.suffix.lower() in {".srt", ".wav", ".mp4"}:
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            # Include the path: two episodes can have byte-identical silence or text.
            groups[path.parent].append((str(path), digest))
    if not groups:
        return False, "没有可导入的媒体或字幕"
    sent = 0
    who = project_id
    with (
        FileLock(str(root / "return.lock"), timeout=10),
        closing(sqlite3.connect(root / "returned.sqlite3")) as db,
    ):
        db.execute(
            "CREATE TABLE IF NOT EXISTS receipts (project TEXT,path TEXT,digest TEXT,PRIMARY KEY(project,path,digest))"
        )
        for folder, items in groups.items():
            pending = [
                (path, digest)
                for path, digest in items
                if not db.execute(
                    "SELECT 1 FROM receipts WHERE project=? AND path=? AND digest=?",
                    (who, path, digest),
                ).fetchone()
            ]
            if not pending:
                continue
            ok, msg = notify_xiaolu_outputs(
                project_name=project_name,
                project_id=project_id,
                output_dir=str(folder),
                files=[p for p, _ in pending],
                port=port,
            )
            if not ok:
                return False, msg
            with db:
                db.executemany(
                    "INSERT OR IGNORE INTO receipts VALUES (?,?,?)",
                    [(who, p, d) for p, d in pending],
                )
            sent += len(pending)
    return True, f"工具箱已确认 {sent} 个新文件" if sent else "这些文件已有工具箱回执"
