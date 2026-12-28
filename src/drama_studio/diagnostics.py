"""Small rotating local diagnostics for desktop builds without a console."""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

from drama_studio import __version__


class RunLog:
    """Keep batch outcomes and tracebacks locally. Never let logging interrupt a job."""

    def __init__(self, base_dir: Path):
        self.directory = base_dir / "logs"
        self._logger = logging.Logger("drama_studio.run")
        self._logger.propagate = False

    def record(self, message: str) -> None:
        try:
            if not self._logger.handlers:
                self.directory.mkdir(parents=True, exist_ok=True)
                handler = RotatingFileHandler(
                    self.directory / "processing.log",
                    maxBytes=1_000_000,
                    backupCount=3,
                    encoding="utf-8",
                )
                handler.setFormatter(
                    logging.Formatter(f"%(asctime)s v{__version__} %(message)s")
                )
                self._logger.addHandler(handler)
            self._logger.info(message)
        except (OSError, ValueError):
            pass

    def close(self) -> None:
        for handler in self._logger.handlers[:]:
            handler.close()
            self._logger.removeHandler(handler)


def install_gui_exception_log(log: RunLog) -> None:
    """Record unhandled Qt callbacks even in a windowed build with no stderr."""
    import sys
    import traceback

    original = sys.excepthook

    def report(exc_type, value, tb):
        if issubclass(exc_type, Exception):
            log.record(
                "未处理的界面异常\n"
                + "".join(traceback.format_exception(exc_type, value, tb))
            )
        original(exc_type, value, tb)

    sys.excepthook = report
