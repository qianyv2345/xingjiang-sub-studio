"""Run the local frozen application against the repository clip and an isolated toolbox receiver."""

import argparse
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
import threading

from drama_studio.config import ConfigStore
from drama_studio.storage import write_json


def verify(exe, folder, models, device):
    folder.mkdir(parents=True, exist_ok=False)
    store = ConfigStore(folder / "home")
    store.preferences.update(
        model_cache_dir=str(models),
        work_cache_dir=str(folder / "cache"),
        xiaolu_sync_enabled=False,
        xiaolu_auto_export_push=False,
    )
    store.save_prefs()
    received = []

    class Receiver(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            if self.path != "/api/import-outputs":
                self.send_error(404)
                return
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            received.append(body)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"ok":true,"message":"local test receiver"}')

    server = ThreadingHTTPServer(("127.0.0.1", 0), Receiver)
    local = folder / "appdata"
    write_json(
        local / "XiaoluToolbox" / "xingjiang_bridge" / "context.json",
        {
            "resolveConnected": True,
            "projectId": "fixture-id",
            "projectName": "Local QA",
            "xiaoluPort": server.server_port,
        },
    )
    env = dict(
        os.environ,
        LOCALAPPDATA=str(local),
        DRAMA_STUDIO_HOME=str(store.base_dir),
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        QT_QPA_PLATFORM="offscreen",
        PYTHONUTF8="1",
    )

    def command(*args):
        completed = subprocess.run(
            [str(exe), *map(str, args)],
            env=env,
            timeout=900,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        return completed.returncode

    def job(tag, *args):
        response = folder / (tag + ".json")
        code = command(
            "--jobs", "--state-dir", folder / "state", "--response", response, *args
        )
        data = (
            json.loads(response.read_text(encoding="utf8")) if response.exists() else {}
        )
        if code != 0:
            raise RuntimeError(f"{tag} failed ({code}) {data.get('error', '')}")
        return data

    fixture = Path(__file__).resolve().parents[1] / "tests" / "fixtures"
    body = dict(
        protocol=2,
        job_id="fixture-1",
        project_id="fixture",
        resolve_project_id="fixture-id",
        project_name="Local QA",
        timeline_id="test-timeline",
        episode=1,
        frame_rate="30/1",
        timeline_start="01:00:00:00",
        video=str(fixture / "第01集_粗剪.mp4"),
        script=str(fixture / "ep01_txt.txt"),
        mode="script_match",
        language="zh",
        alignment={
            "backend": "funasr",
            "device": device,
            "asr_model": "qwen3_asr_0.6b",
            "resource_mode": "low",
        },
        output_dir=str(folder / "delivery"),
        export={"export_srt": True, "export_wav": True, "export_muxed_mp4": True},
        return_to_toolbox=True,
    )
    request = folder / "request.json"
    write_json(request, body)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        if command("--smoke-test", "--preview-file", body["video"]) != 0:
            raise RuntimeError("打包程序启动或视频预览测试失败")
        assert job("submitted", "submit", request)["state"] == "queued"
        result = job("processed", "run", body["job_id"])
        assert result["state"] == "done", result
        assert result["result"]["toolbox_return"]["ok"]
        assert job("submitted-again", "submit", request)["state"] == "done"
        assert job("return-again", "return", body["job_id"])["ok"]
        files = result["result"]["files"]
        assert all(Path(f).is_file() for f in files.values()) and set(files) == {
            "srt",
            "wav",
            "mp4",
            "report",
        }

        def digest(path):
            with Path(path).open("rb") as stream:
                return hashlib.file_digest(stream, "sha256").hexdigest()

        assert result["result"]["sha256"] == {
            key: digest(path) for key, path in files.items()
        }
        assert len(received) == 1 and received[0]["projectId"] == "fixture-id"
        assert set(received[0]["files"]) == {files[k] for k in ["srt", "wav", "mp4"]}
        report = json.loads(Path(files["report"]).read_text(encoding="utf8"))
        summary = {
            "exe": exe.name,
            "exe_sha256": digest(exe),
            "verified_hashes": len(files),
            "qc": result["result"]["qc"]["status"],
            "files": sorted(files),
            "start": result["result"]["timeline_start"],
            "sync_ms": report["sync_check"]["sync_diff_ms"],
            "aligner": report["alignment"]["aligner_used"],
            "receiver_calls": len(received),
            "seconds": result["result"]["elapsed_seconds"],
        }
        summary["asr"] = next(
            (
                v["asr_model_used"]
                for v in report.values()
                if isinstance(v, dict) and "asr_model_used" in v
            ),
            "",
        )
        assert (
            "qwen" in summary["asr"].lower() and "funasr" in summary["aligner"].lower()
        )
        if device in {"cpu", "cuda"}:
            assert (
                device in summary["asr"].lower()
                and device in summary["aligner"].lower()
            ), summary
        write_json(folder / "verification.json", summary)
        print(json.dumps(summary, ensure_ascii=False))
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("exe", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"], default="cpu")
    args = parser.parse_args()
    verify(
        args.exe.resolve(), args.out.resolve(), args.model_dir.resolve(), args.device
    )
