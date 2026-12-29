"""Lightweight, zero-dependency local JSON/HTTP handoff with 小鹿的妙妙工具箱.

Both applications remain 100% standalone when the peer is closed or absent.
Communication uses short-timeout localhost HTTP + passive JSON snapshot files.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
from http.client import HTTPConnection, HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import secrets
import threading
from typing import Any, Callable
import urllib.error
import urllib.request


_DOCX_EXCLUDE_KEYWORDS = ("接戏表", "分场", "人物小传", "人物表", "大纲", "预算", "通告", "道具")
_DOCX_PREFER_KEYWORDS = ("剧本", "正文", "全本")


def resolve_output_directory(base: Path, project_id: str) -> Path:
    project_id = project_id.strip()
    return base / ("resolve-" + hashlib.sha256(project_id.encode("utf-8")).hexdigest()) if project_id else base


@dataclass(slots=True)
class XiaoluContext:
    """Latest DaVinci Resolve context published by 小鹿的妙妙工具箱."""

    resolve_connected: bool
    project_id: str
    project_name: str
    project_dir: str
    rough_cut_dir: str
    output_dir: str
    template_dir: str
    xiaolu_port: int
    xiaolu_pid: int
    updated_utc: str = ""

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> XiaoluContext:
        return cls(
            resolve_connected=bool(data.get("resolveConnected", False)),
            project_id=str(data.get("projectId", "") or ""),
            project_name=str(data.get("projectName", "") or "").strip(),
            project_dir=str(data.get("projectDir", "") or ""),
            rough_cut_dir=str(data.get("roughCutDir", "") or ""),
            output_dir=str(data.get("outputDir", "") or ""),
            template_dir=str(data.get("templateDir", "") or ""),
            xiaolu_port=int(data.get("xiaoluPort", 18799) or 18799),
            xiaolu_pid=int(data.get("xiaoluPid", 0) or 0),
            updated_utc=str(data.get("updatedUtc", "") or ""),
        )


def xiaolu_context_file_path() -> Path:
    local_app = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local"))
    return local_app / "XiaoluToolbox" / "xingjiang_bridge" / "context.json"


def xingjiang_bridge_file_path() -> Path:
    local_app = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local"))
    return local_app / "XiaoluToolbox" / "xingjiang_bridge" / "xingjiang.json"


def activate_running_studio(profile_dir: Path) -> bool:
    """Reuse the existing loopback bridge when the same desktop profile is reopened."""
    try:
        info = json.loads(xingjiang_bridge_file_path().read_text(encoding="utf-8"))
        if not isinstance(info, dict) or info.get("activationProfile") != str(profile_dir.resolve()):
            return False
        port = info.get("port")
        if not isinstance(port, int) or not 0 < port < 65536:
            return False
        connection = HTTPConnection("127.0.0.1", port, timeout=0.75)
        try:
            connection.request("POST", "/api/activate")
            response = connection.getresponse()
            return response.status == 200 and json.loads(response.read(256)) == {"activated": True}
        finally:
            connection.close()
    except (OSError, ValueError, HTTPException):
        return False


def read_xiaolu_context(*, query_live_http: bool = False, timeout_sec: float = 0.35) -> XiaoluContext | None:
    """Read current Resolve context from 小鹿的妙妙工具箱 (non-blocking)."""
    ctx_path = xiaolu_context_file_path()
    file_ctx: XiaoluContext | None = None
    if ctx_path.is_file():
        try:
            raw = json.loads(ctx_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                file_ctx = XiaoluContext.from_dict(raw)
        except Exception:
            file_ctx = None

    if query_live_http:
        port = file_ctx.xiaolu_port if file_ctx else 18799
        try:
            req = urllib.request.Request(f"http://127.0.0.1:{port}/api/context", method="GET")
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
                if isinstance(raw, dict):
                    return XiaoluContext.from_dict(raw)
        except Exception:
            pass
    return file_ctx


def discover_project_workspace_and_script(
    project_name: str,
    *,
    projects_root: str | Path = r"D:\2233bf",
    hint_dir: str | Path = "",
) -> tuple[str, str]:
    """Find `<projects_root>/<project_name>` and its primary .docx script if present."""
    clean_name = project_name.strip()
    candidates: list[Path] = []
    if hint_dir:
        candidates.append(Path(hint_dir))
    if clean_name and projects_root:
        root = Path(projects_root)
        candidates.append(root / clean_name)
        # Also allow wrapped book-title folder like `《项目名》`
        candidates.append(root / f"《{clean_name}》")

    workspace: Path | None = None
    for cand in candidates:
        if cand.is_dir():
            workspace = cand
            break
    if workspace is None:
        return "", ""

    docx_files: list[Path] = []
    for search_dir in (workspace, workspace / "剧本", workspace / "文稿", workspace / "codex"):
        if not search_dir.is_dir():
            continue
        for item in sorted(search_dir.iterdir()):
            if not item.is_file() or item.suffix.lower() not in {".docx", ".pdf", ".doc", ".fountain"}:
                continue
            if item.name.startswith("~$"):
                continue
            if any(bad in item.stem for bad in _DOCX_EXCLUDE_KEYWORDS):
                continue
            docx_files.append(item)

    if not docx_files:
        return str(workspace), ""

    docx_files.sort(
        key=lambda p: (
            0 if p.parent == workspace else 1,
            -(1 if clean_name and clean_name.lower() in p.stem.lower() else 0),
            -sum(1 for k in _DOCX_PREFER_KEYWORDS if k in p.stem),
            p.stem,
        )
    )
    return str(workspace), str(docx_files[0])


def notify_xiaolu_outputs(
    *,
    project_name: str,
    project_id: str = "",
    output_dir: str,
    files: list[str],
    port: int | None = None,
    timeout_sec: float = 1.8,
) -> tuple[bool, str]:
    """Push exported .srt / .wav files to 小鹿的妙妙工具箱 for DaVinci Media Pool import."""
    if not project_id.strip():
        return False, "缺少达芬奇项目 ID，未自动回导；导出文件已保留"
    if not files:
        return False, "没有需要同步的输出文件"
    target_port = port
    if not target_port:
        ctx = read_xiaolu_context(query_live_http=False)
        target_port = ctx.xiaolu_port if ctx else 18799

    payload = json.dumps(
        {
            "protocol": 1,
            "projectName": project_name,
            "projectId": project_id,
            "outputDir": output_dir,
            "files": files,
        },
        ensure_ascii=False,
    ).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{target_port}/api/import-outputs",
        data=payload,
        headers={"Content-Type": "application/json; charset=utf-8"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            data = json.loads(raw) if raw else {}
            if isinstance(data, dict) and data.get("ok"):
                return True, str(data.get("message") or "已推送至小鹿并导入达芬奇媒体池")
            err = data.get("error") if isinstance(data, dict) else raw
            return False, str(err or "小鹿工具箱未接受同步请求")
    except urllib.error.HTTPError as exc:
        try:
            body = exc.read().decode("utf-8", errors="replace")
            data = json.loads(body)
            msg = data.get("error") or body
        except Exception:
            msg = str(exc)
        return False, f"达芬奇同步未执行：{msg}"
    except Exception:
        return False, "小鹿的妙妙工具箱未开启或联动端口未启用，文件已保存至输出目录"


class XingJiangBridgeServer:
    """Lightweight daemon localhost HTTP server so peer tools can send rough cuts safely."""

    def __init__(
        self,
        *,
        on_handoff: Callable[[dict[str, Any]], None],
        get_status: Callable[[], dict[str, Any]],
        bridge_file: Path | None = None,
        on_activate: Callable[[], None] | None = None,
        profile_dir: Path | None = None,
        control: Callable[[dict], dict] | None = None,
    ) -> None:
        self._on_handoff = on_handoff
        self._on_activate = on_activate
        self._profile_dir = profile_dir
        self._control = control
        self._access = ""
        self._control_file = profile_dir / "bridge" / "ai-control.json" if profile_dir else None
        self._get_status = get_status
        self._bridge_file = bridge_file or xingjiang_bridge_file_path()
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.port: int = 0

    def start(self) -> int:
        if self._server is not None:
            return self.port
        parent = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

            def _send_json(self, code: int, obj: dict[str, Any]) -> None:
                body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:  # noqa: N802
                if self.path.rstrip("/") == "/api/health":
                    status = parent._get_status()
                    status.setdefault("ok", True)
                    self._send_json(200, status)
                    return
                self._send_json(404, {"ok": False, "error": "not found"})

            def _handle_control(self):
                token = parent._access
                if not token or parent._control is None:
                    self._send_json(404, {"ok": False, "error": "disabled"})
                    return
                auth = self.headers.get("Authorization", "")
                if (self.headers.get("Origin") is not None or not auth.isascii()
                        or not secrets.compare_digest(auth, "Bearer " + token)):
                    self._send_json(403, {"ok": False, "error": "forbidden"})
                    return
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                    if (self.headers.get_content_type() != "application/json" or not 0 < length <= 262144
                            or self.headers.get("Transfer-Encoding")):
                        raise ValueError
                    self.connection.settimeout(8)
                    payload = json.loads(self.rfile.read(length).decode("utf-8"))
                    if not isinstance(payload, dict) or token != parent._access:
                        raise ValueError
                    result = parent._control(payload)
                except (ValueError, OSError, RecursionError):
                    self._send_json(400, {"ok": False, "error": "invalid_request"})
                    return
                self._send_json(200 if result.get("ok") else 409, result)

            def do_POST(self) -> None:  # noqa: N802
                if self.path == "/api/ai/v1":
                    self._handle_control()
                    return
                if self.path.rstrip("/") == "/api/activate" and parent._on_activate is not None:
                    parent._on_activate()
                    self._send_json(200, {"activated": True})
                    return
                if self.path.rstrip("/") != "/api/handoff":
                    self._send_json(404, {"ok": False, "error": "not found"})
                    return
                try:
                    length = int(self.headers.get("Content-Length", "0") or "0")
                    if length <= 0 or length > 8 * 1024 * 1024:
                        self._send_json(400, {"ok": False, "error": "invalid body length"})
                        return
                    raw = self.rfile.read(length)
                    payload = json.loads(raw.decode("utf-8"))
                    if not isinstance(payload, dict):
                        self._send_json(400, {"ok": False, "error": "json object expected"})
                        return
                    parent._on_handoff(payload)
                    self._send_json(200, {"ok": True, "message": "已交由星酱声幕接收处理"})
                except Exception as exc:
                    self._send_json(500, {"ok": False, "error": str(exc)})

        try:
            self._server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
            self._server.daemon_threads = True
            self.port = int(self._server.server_address[1])
            self._write_bridge_file()
            self._thread = threading.Thread(target=self._server.serve_forever, daemon=True, name="XingJiangBridge")
            self._thread.start()
        except Exception:
            self.port = 0
        return self.port

    def _write_bridge_file(self) -> None:
        self._bridge_file.parent.mkdir(parents=True, exist_ok=True)
        import sys

        info = {
            "protocol": 1,
            "pid": os.getpid(),
            "port": self.port,
            "executable": sys.executable,
            "frozen": bool(getattr(sys, "frozen", False)),
            "scriptArgs": [] if getattr(sys, "frozen", False) else ["-m", "drama_studio"],
            "updatedUtc": datetime.now(timezone.utc).isoformat(),
        }
        if self._on_activate is not None and self._profile_dir is not None:
            info["activationProfile"] = str(self._profile_dir.resolve())
        tmp = self._bridge_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self._bridge_file)

    def enable_control(self, enabled: bool) -> None:
        from drama_studio.storage import write_json
        path = self._control_file
        self._access = ""
        if not path or not self._control:
            return
        if enabled and self.port:
            token = secrets.token_urlsafe(32)
            write_json(path, {"protocol": 1, "port": self.port, "pid": os.getpid(), "token": token})
            self._access = token
        elif path.exists():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(data, dict) and data.get("port") == self.port and data.get("pid") == os.getpid():
                    path.unlink(missing_ok=True)
            except (ValueError, OSError):
                pass

    def stop(self) -> None:
        self.enable_control(False)
        srv = self._server
        self._server = None
        if srv is not None:
            try:
                srv.shutdown()
                srv.server_close()
            except Exception:
                pass
        try:
            if self._bridge_file.is_file():
                data = json.loads(self._bridge_file.read_text(encoding="utf-8"))
                if int(data.get("pid", 0) or 0) == os.getpid():
                    self._bridge_file.unlink(missing_ok=True)
        except Exception:
            pass
