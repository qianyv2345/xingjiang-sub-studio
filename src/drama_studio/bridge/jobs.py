"""Versioned local job queue. SQLite records intent; a complete result directory is the delivery boundary."""

from __future__ import annotations

import argparse
from contextlib import closing
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import sys
from tempfile import TemporaryDirectory
import time

from filelock import FileLock

from drama_studio.cache import compute_media_fingerprint
from drama_studio.config import ConfigStore
from drama_studio.media.pairing import extract_episode_number
from drama_studio.models import (
    AlignmentConfig,
    AudioLevelingConfig,
    EpisodeTask,
    ExportConfig,
    SubtitleTemplate,
)
from drama_studio.nlp.script_extractor import extract_script_episodes
from drama_studio.pipeline import process_single_episode
from drama_studio.storage import write_json

PROTOCOL = 2


def _sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _verify_published(data):
    files = data["files"]
    if not files or set(files) != set(data["sha256"]):
        raise ValueError("交付文件清单不完整")
    for key, name in files.items():
        if not Path(name).is_file() or _sha(name) != data["sha256"][key]:
            raise ValueError(f"交付文件缺失或摘要不匹配，请复核 {key}")


def _inputs(body):
    return {
        key: compute_media_fingerprint(body[key]) if key == "video" else _sha(body[key])
        for key in ("video", "script", "srt")
        if body.get(key)
    }


def validate(body):
    if body.get("protocol") != PROTOCOL:
        raise ValueError("需要 protocol=2")
    for field in (
        "job_id",
        "project_id",
        "project_name",
        "timeline_id",
        "video",
        "output_dir",
    ):
        if not isinstance(body.get(field), str) or not body[field].strip():
            raise ValueError("缺少任务字段 " + field)
    if type(body.get("return_to_toolbox", False)) is not bool:
        raise ValueError("return_to_toolbox 必须为布尔值")
    ident = body["job_id"]
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,80}", ident) or Path(ident).is_reserved():
        raise ValueError("job_id 仅支持安全的字母、数字、下划线或连字符。")
    ep = body.get("episode")
    if (
        type(ep) is not int
        or ep <= 0
        or body.get("language", "auto") not in {"zh", "en", "auto"}
    ):
        raise ValueError("集数或语言无效")
    if body.get("mode", "auto") not in {
        "auto",
        "srt_fix",
        "asr_generate",
        "script_match",
    }:
        raise ValueError("未知处理模式")
    for field in ("video", "script", "srt", "output_dir"):
        if not body.get(field):
            continue
        p = Path(body[field])
        if not p.is_absolute() or (field != "output_dir" and not p.is_file()):
            raise ValueError(f"请提供有效的本地绝对路径 {field}")
        if (
            field in {"video", "srt"}
            or field == "script"
            and p.suffix.lower() in {".md", ".txt"}
        ):
            number = extract_episode_number(p.stem)
            if number is not None and number != ep:
                raise ValueError(f"{field} 文件与任务集数不一致")
    if body.get("mode") in {"srt_fix", "script_match"}:
        key = "srt" if body["mode"] == "srt_fix" else "script"
        if not body.get(key):
            raise ValueError(f"当前模式需要 {key}")
    rate = Fraction(str(body.get("frame_rate", "25")))
    if not 1 <= rate <= 240:
        raise ValueError("时间线帧率无效")
    binding = body.get("render_binding")
    if binding is not None:
        if not isinstance(binding, dict) or not body.get("frame_rate") or not body.get("timeline_start"):
            raise ValueError("绑定粗剪需要明确的帧率和起始时间码")
        for field in ("render_job_id", "bin_id", "track_name", "picture_signature"):
            if not isinstance(binding.get(field), str) or not binding[field].strip():
                raise ValueError(f"缺少渲染绑定 {field}")
        for field in ("origin", "timeline_end", "render_start", "render_end", "track"):
            if type(binding.get(field)) is not int:
                raise ValueError(f"渲染绑定需要整数 {field}")
        if not (binding["origin"] <= binding["render_start"] < binding["render_end"] <= binding["timeline_end"]
                and binding["track"] >= 1 and body.get("resolve_project_id") == body["project_id"]):
            raise ValueError("渲染范围、目标轨道或项目身份无效")
        port = body.get("toolbox_port", 18799)
        if type(port) is not int or not 1 <= port <= 65535:
            raise ValueError("工具箱端口无效")
    tc = str(body.get("timeline_start", "00:00:00:00"))
    if not re.fullmatch(r"\d{2}:[0-5]\d:[0-5]\d[:;]\d{2,3}", tc) or int(
        re.split(r"[:;]", tc)[-1]
    ) >= round(rate):
        raise ValueError("时间线起始时间码无效")
    if ";" in tc and rate not in (Fraction(30000, 1001), Fraction(60000, 1001)):
        raise ValueError("丢帧时间码需要 30000/1001 或 60000/1001")
    if ";" in tc:
        _, minute, second, frame = map(int, re.split(r"[:;]", tc))
        if minute % 10 and second == 0 and frame < (2 if rate < 40 else 4):
            raise ValueError("时间码落在丢帧跳过的标签上")
    if not -100 <= int(body.get("priority", 0)) <= 100:
        raise ValueError("优先级范围为 -100 至 100")


class JobQueue:
    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.root / "jobs.sqlite3", timeout=15)
        self.db.row_factory = sqlite3.Row
        self.db.execute("""CREATE TABLE IF NOT EXISTS jobs (
            id TEXT PRIMARY KEY, body TEXT NOT NULL, inputs TEXT NOT NULL, state TEXT NOT NULL,
            priority INTEGER, progress REAL DEFAULT 0, phase TEXT DEFAULT '', error TEXT DEFAULT '',
            result TEXT DEFAULT '', attempts INTEGER DEFAULT 0, updated REAL)""")
        self.db.commit()

    def close(self):
        self.db.close()

    def submit(self, body):
        validate(body)
        ident = body["job_id"]
        encoded = json.dumps(body, ensure_ascii=False, sort_keys=True)
        inputs = json.dumps(_inputs(body), sort_keys=True)
        with self.db:
            self.db.execute(
                "INSERT OR IGNORE INTO jobs(id,body,inputs,state,priority,updated) VALUES (?,?,?,'queued',?,?)",
                (ident, encoded, inputs, int(body.get("priority", 0)), time.time()),
            )
            row = self.db.execute(
                "SELECT body,inputs FROM jobs WHERE id=?", (ident,)
            ).fetchone()
            if (row["body"], row["inputs"]) != (encoded, inputs):
                raise ValueError(
                    "任务 ID 已绑定其他参数或输入版本，请使用新的任务 ID。"
                )
        return self.status(ident)

    def status(self, ident):
        row = self.db.execute(
            "SELECT id,state,priority,progress,phase,error,result,attempts,updated FROM jobs WHERE id=?",
            (ident,),
        ).fetchone()
        if row is None:
            raise KeyError(ident)
        ret = dict(row)
        ret["protocol"] = PROTOCOL
        if ret["result"]:
            ret["result"] = json.loads(ret["result"])
        return ret

    def history(self, *, with_titles: bool = False):
        # Keep CLI history stable. The window needs the project and episode,
        # never the full job body, model parameters or absolute input paths.
        columns = "id,state,progress,phase,error,attempts,priority,updated"
        if with_titles:
            columns += (
                ",CASE WHEN json_valid(body) THEN json_extract(body, '$.project_name') END AS project_name"
                ",CASE WHEN json_valid(body) THEN json_extract(body, '$.episode') END AS episode"
            )
        return [
            dict(r)
            for r in self.db.execute(f"SELECT {columns} FROM jobs ORDER BY updated DESC")
        ]

    def control(self, ident, action, priority=None):
        states = {
            "pause": (("queued", "running"), "paused"),
            "cancel": (("queued", "running", "paused"), "cancelled"),
            "resume": (("paused",), "queued"),
            "retry": (("failed", "cancelled", "blocked"), "queued"),
        }
        with self.db:
            if action == "priority":
                if priority is None or not -100 <= priority <= 100:
                    raise ValueError("优先级范围为 -100 至 100")
                self.db.execute(
                    "UPDATE jobs SET priority=?,updated=? WHERE id=?",
                    (priority, time.time(), ident),
                )
            else:
                before, after = states[action]
                placeholders = ",".join("?" for _ in before)
                cursor = self.db.execute(
                    f"UPDATE jobs SET state=?,updated=?,error='' WHERE id=? AND state IN ({placeholders})",
                    (after, time.time(), ident, *before),
                )
                if not cursor.rowcount:
                    raise ValueError("当前任务状态不支持此操作")
        return self.status(ident)

    def return_outputs(self, ident, store):
        from drama_studio.bridge.receipts import deliver_files, deliver_bound_subtitle

        job = self.status(ident)
        if job["state"] != "done":
            raise ValueError("仅可回传已通过交付检查的任务。")
        data = job["result"]
        _verify_published(data)
        if data.get("render_binding"):
            receipt = deliver_bound_subtitle(data)
        else:
            ok, message = deliver_files(
                store.base_dir / "bridge", data["project_name"],
                data.get("resolve_project_id", ""), data["files"].values(),
            )
            receipt = {"ok": ok, "message": message}
        data["toolbox_return"] = receipt
        with self.db:
            self.db.execute(
                "UPDATE jobs SET result=?,updated=? WHERE id=? AND state='done'",
                (json.dumps(data, ensure_ascii=False), time.time(), ident),
            )
        return {"protocol": PROTOCOL, "job_id": ident, **receipt}

    def _auto_return(self, body, store):
        if (
            body.get("return_to_toolbox")
            and self.status(body["job_id"])["state"] == "done"
        ):
            self.return_outputs(body["job_id"], store)

    def run(self, store, ident=None):
        # A crashed worker drops the OS lock. There is no timer that can steal
        # ownership from a slow GPU job that is still alive.
        with FileLock(str(self.root / "worker.lock"), timeout=0):
            if ident is None:
                row = self.db.execute(
                    "SELECT id FROM jobs WHERE state IN ('queued','running','publishing') ORDER BY priority DESC,rowid LIMIT 1"
                ).fetchone()
                if not row:
                    return None
                ident = row["id"]
            row = self.db.execute("SELECT * FROM jobs WHERE id=?", (ident,)).fetchone()
            if not row:
                raise KeyError(ident)
            if row["state"] == "done":
                try:
                    _verify_published(json.loads(row["result"]))
                except (OSError, ValueError, KeyError) as exc:
                    with self.db:
                        self.db.execute(
                            "UPDATE jobs SET state='blocked',error=?,updated=? WHERE id=?",
                            (str(exc), time.time(), ident),
                        )
            if row["state"] not in {"queued", "running", "publishing"}:
                if row["state"] == "done":
                    self._auto_return(json.loads(row["body"]), store)
                return self.status(ident)
            body = json.loads(row["body"])
            try:
                with self.db:
                    claimed = self.db.execute(
                        "UPDATE jobs SET state='running',attempts=attempts+1,updated=? WHERE id=? AND state IN ('queued','running','publishing')",
                        (time.time(), ident),
                    )
                if not claimed.rowcount:
                    return self.status(ident)

                def progress(value, phase):
                    with self.db:
                        changed = self.db.execute(
                            "UPDATE jobs SET progress=?,phase=?,updated=? WHERE id=? AND state='running'",
                            (min(0.99, value), phase, time.time(), ident),
                        )
                    if not changed.rowcount:
                        raise InterruptedError("任务已被暂停或取消")

                if _inputs(body) != json.loads(row["inputs"]):
                    raise ValueError("输入文件自提交后已更改，请重新提交。")

                def publishing():
                    with self.db:
                        cursor = self.db.execute(
                            "UPDATE jobs SET state='publishing' WHERE id=? AND state='running'",
                            (ident,),
                        )
                    if not cursor.rowcount:
                        raise InterruptedError("任务已被暂停或取消")

                result = execute_job(body, store, progress, publishing)
                state = "blocked" if result["qc"]["status"] == "blocked" else "done"
                with self.db:
                    self.db.execute(
                        "UPDATE jobs SET state=?,result=?,progress=1,phase=?,error='',updated=? WHERE id=? AND state IN ('running','publishing')",
                        (
                            state,
                            json.dumps(result, ensure_ascii=False),
                            "等待文稿确认" if result.get("review_id") else state,
                            time.time(),
                            ident,
                        ),
                    )
                self._auto_return(body, store)
            except Exception as exc:
                with self.db:
                    self.db.execute(
                        "UPDATE jobs SET state='failed',error=?,updated=? WHERE id=? AND state IN ('running','publishing')",
                        (str(exc), time.time(), ident),
                    )
            return self.status(ident)


def execute_job(body, store, progress, publishing):
    from drama_studio.media.ffmpeg_wrapper import probe_media

    ident = body["job_id"]
    output = Path(body["output_dir"])
    final = output / ident
    output.mkdir(parents=True, exist_ok=True)
    binding = hashlib.sha256(
        json.dumps([body, _inputs(body)], sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()
    if final.exists():
        prior = json.loads((final / "result.json").read_text(encoding="utf8"))
        if prior["binding"] != binding or not all(
            _sha(final / Path(name).name) == prior["sha256"][k]
            for k, name in prior["files"].items()
        ):
            raise ValueError("现有结果与任务不一致，无法交付。")
        return prior
    started = time.perf_counter()
    with TemporaryDirectory(dir=output, prefix=".xingjiang-") as temp:
        work = Path(temp)
        deliver = work / "delivery"
        script = body.get("script", "")
        language = body.get("language", "auto")
        if script and Path(script).suffix.lower() in {
            ".docx",
            ".pdf",
            ".doc",
            ".fountain",
        }:
            extracted = extract_script_episodes(
                script, language=language, episodes=[body["episode"]]
            )
            if body["episode"] in extracted.ambiguous_episodes:
                raise ValueError(
                    "所选集数存在多个标题，请在原文对照中核对后提交单集文稿。"
                )
            item = extracted.episodes.get(body["episode"])
            if not item or not item.lines:
                raise ValueError("剧本缺少指定集数或所选语言可用对白")
            script = str(work / f"第{body['episode']}集.md")
            Path(script).write_text(item.markdown_text, encoding="utf8")
        info = probe_media(body["video"])
        if body.get("render_binding") and Fraction(info.fps_str) != Fraction(body["frame_rate"]):
            raise ValueError("粗剪文件的实际帧率与 Resolve 入队记录不一致")
        if body.get("render_binding"):
            binding_range = body["render_binding"]
            if (info.video_frame_count != binding_range["render_end"] - binding_range["render_start"]
                    or info.frame_rate_mode == "variable_observed"):
                raise ValueError("粗剪视频的实际帧数或帧间隔与入队范围不符")
        tpl = store.builtin("en" if language == "en" else "zh", "16:9" if info.width >= info.height else "9:16")
        tpl = SubtitleTemplate.from_dict(
            {**tpl.to_dict(), **body.get("subtitle_template", {})}
        )
        audio = AudioLevelingConfig.from_dict(body.get("audio_template", {}))
        align = AlignmentConfig.from_dict(
            {**body.get("alignment", {}), "language": language}
        )
        task = EpisodeTask(
            ident,
            f"第{body['episode']}集_{ident[:8]}" if body.get("render_binding") else f"第{body['episode']}集",
            body["video"],
            srt_path=body.get("srt", ""),
            script_path=script,
            task_mode=body.get("mode", "auto"),
            media_info=info,
            selected_audio_index=int(body.get("audio_track", 0)),
        )
        if not 0 <= task.selected_audio_index < len(info.audio_tracks):
            raise ValueError("任务指定的音轨不存在")
        export = ExportConfig.from_dict(
            {
                **body.get("export", {}),
                "resolve_frame_rate": body["frame_rate"] if body.get("render_binding") else "",
                "output_dir": str(deliver),
                "export_report_json": True,
            }
        )
        result = process_single_episode(
            task,
            tpl,
            audio,
            align,
            export,
            Path(store.preferences["model_cache_dir"]),
            Path(store.preferences["work_cache_dir"]),
            progress_cb=progress,
            templates_by_lang={t.template_id: t for t in store.templates if t.is_builtin},
        )
        review_id = ""
        if result.delivery_qc["status"] == "awaiting_confirmation":
            from drama_studio.bridge.job_review import prepare_review
            from drama_studio.exporters.exporter import export_episode_outputs

            review_id = prepare_review(store.base_dir, binding, result)
            if not review_id:
                progress(0.98, "文稿已逐句确认，正在导出")
                export_episode_outputs(result, export)
        progress(0.99, "复核交付文件")
        data = dict(
            protocol=PROTOCOL,
            job_id=ident,
            binding=binding,
            project_id=body["project_id"],
            project_name=body["project_name"],
            episode=body["episode"],
            resolve_project_id=body.get("resolve_project_id", ""),
            timeline_id=body["timeline_id"],
            frame_rate=body.get("frame_rate", info.fps_str),
            source_frame_rate=info.fps_str,
            timeline_start=body.get("timeline_start", "00:00:00:00"),
            subtitle_time_base="milliseconds_from_first_video_frame",
            elapsed_seconds=round(time.perf_counter() - started, 3),
            qc=result.delivery_qc,
            cache_hits=result.cache_hits,
            stage_timings_ms=result.stage_timings_ms,
            files={
                k: str(final / Path(p).name) for k, p in result.exported_files.items()
            },
            sha256={k: _sha(p) for k, p in result.exported_files.items()},
        )
        if body.get("render_binding"):
            data["render_binding"] = body["render_binding"]
            data["toolbox_port"] = body.get("toolbox_port", 18799)
        if result.delivery_qc["status"] in {"blocked", "awaiting_confirmation"}:
            # The headless protocol has no review dialog. Never publish or
            # automatically return an unconfirmed file as a successful job.
            if result.delivery_qc["status"] == "awaiting_confirmation":
                data["review_id"] = review_id
                data["qc"] = {**result.delivery_qc, "status": "blocked", "reason": "awaiting_confirmation",
                              "review_id": review_id, "action": "在星酱批量任务中心选择本集，点击「试听确认」后重新入队。"}
            # Leave the diagnostic report accessible; only a validated package is published.
            report = output / (ident + ".qc.json")
            write_json(report, data["qc"])
            data.update(files={"qc": str(report)}, sha256={"qc": _sha(report)})
            return data
        write_json(deliver / "result.json", data)
        publishing()
        deliver.rename(final)
        return data


def main(argv=None):
    parser = argparse.ArgumentParser(prog="xingjiang-jobs")
    parser.add_argument("--state-dir", type=Path)
    parser.add_argument(
        "--response",
        type=Path,
        help="write JSON response for GUI-subsystem executables",
    )
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("capabilities")
    sub.add_parser("submit").add_argument("request", type=Path)
    for command in (
        "status",
        "pause",
        "cancel",
        "resume",
        "retry",
        "priority",
        "return",
    ):
        sp = sub.add_parser(command)
        sp.add_argument("id")
        if command == "priority":
            sp.add_argument("value", type=int)
    sub.add_parser("run").add_argument("id", nargs="?")
    sub.add_parser("drain")
    sub.add_parser("history")
    args = parser.parse_args(argv)
    store = ConfigStore()
    code = 0
    try:
        with closing(JobQueue(args.state_dir or store.base_dir / "jobs")) as queue:
            if args.action == "capabilities":
                out = {"protocol": PROTOCOL, "bound_subtitle_return": 1}
            elif args.action == "submit":
                out = queue.submit(
                    json.loads(args.request.read_text(encoding="utf-8-sig"))
                )
            elif args.action == "status":
                out = queue.status(args.id)
            elif args.action == "run":
                out = queue.run(store, args.id)
            elif args.action == "drain":
                out = []
                while (item := queue.run(store)) is not None:
                    out.append(item)
                    if item["state"] in {"failed", "blocked"}:
                        code = 1
            elif args.action == "return":
                out = queue.return_outputs(args.id, store)
                code = 0 if out["ok"] else 1
            elif args.action == "history":
                out = queue.history()
            else:
                out = queue.control(args.id, args.action, getattr(args, "value", None))
            if isinstance(out, dict) and out.get("state") in {"failed", "blocked"}:
                code = 1
    except (OSError, ValueError, KeyError, sqlite3.Error, RuntimeError) as exc:
        out = {"protocol": PROTOCOL, "error": str(exc)}
        code = 1
    if args.response:
        write_json(args.response, out)
    if sys.stdout:
        print(json.dumps(out, ensure_ascii=False))
    return code


if __name__ == "__main__":
    from drama_studio.app import configure_runtime_environment

    configure_runtime_environment()
    raise SystemExit(main())
