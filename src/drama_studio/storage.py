"""Atomic persistence for project settings, stage metadata and text exports."""

import json
import os
import time
from pathlib import Path
from tempfile import NamedTemporaryFile


def atomic_replace_file(
    src: Path,
    dst: Path,
    *,
    retries: int = 10,
    initial_delay_sec: float = 0.04,
) -> None:
    """Atomically replace `dst` with `src`, retrying brief Windows file-handle teardown locks."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    last_exc: PermissionError | None = None
    for attempt in range(max(1, retries)):
        try:
            os.replace(src, dst)
            return
        except PermissionError as exc:
            last_exc = exc
            if attempt < retries - 1:
                time.sleep(initial_delay_sec * (attempt + 1))
    src.unlink(missing_ok=True)
    raise PermissionError(
        f"无法替换目标文件（可能正被音频播放器、剪辑软件或系统预览占用）：{dst} ({last_exc})"
    ) from last_exc


def atomic_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        prefix="." + path.name + ".", suffix=".tmp", dir=path.parent, delete=False
    ) as f:
        tmp = Path(f.name)
        try:
            f.write(data)
            f.flush()
        except BaseException:
            f.close()
            tmp.unlink(missing_ok=True)
            raise
    try:
        atomic_replace_file(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def write_json(path: Path, value) -> None:
    atomic_bytes(
        path,
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False).encode("utf8"),
    )
