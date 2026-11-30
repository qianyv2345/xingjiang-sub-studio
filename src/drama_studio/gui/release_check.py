"""Nonblocking stable release checks; only a repository API request leaves the workstation."""

import json
from packaging.version import InvalidVersion, Version

from PySide6.QtCore import QObject, QTimer, QUrl, Signal
from PySide6.QtNetwork import QNetworkAccessManager, QNetworkReply, QNetworkRequest

API = "https://api.github.com/repos/qianyv2345/xingjiang-sub-studio/releases/latest"
RELEASES = "https://github.com/qianyv2345/xingjiang-sub-studio/releases"


def newer_version(data, installed):
    if not isinstance(data, dict) or data.get("draft") or data.get("prerelease"):
        return ""
    tag = str(data.get("tag_name") or "")
    try:
        v = Version(tag.lstrip("vV"))
        return tag if not v.is_prerelease and v > Version(installed) else ""
    except InvalidVersion:
        return ""


class ReleaseChecker(QObject):
    message = Signal(str)
    available = Signal(str)

    def __init__(self, store, version, parent=None):
        super().__init__(parent)
        self.store, self.version = store, version
        self.network = QNetworkAccessManager(self)
        self.timer = QTimer(self)
        self.timer.setInterval(6 * 60 * 60 * 1000)
        self.timer.timeout.connect(self.check)
        self.reply = None
        self.manual = False

    def start(self):
        self.timer.start()
        self.check()

    def check(self, manual=False):
        self.manual |= bool(manual)
        if self.reply:
            return
        req = QNetworkRequest(QUrl(API))
        req.setRawHeader(b"Accept", b"application/vnd.github+json")
        req.setRawHeader(b"User-Agent", b"XingJiangSubStudio")
        req.setTransferTimeout(6000)
        self.reply = self.network.get(req)
        self.reply.finished.connect(self._finished)

    def _finished(self):
        reply, manual = self.reply, self.manual
        self.reply, self.manual = None, False
        try:
            if reply.error() != QNetworkReply.NetworkError.NoError:
                if manual:
                    self.message.emit("更新检查暂不可用 · " + reply.errorString())
                return
            data = json.loads(bytes(reply.readAll()))
            tag = newer_version(data, self.version)
            if tag and (
                manual or self.store.preferences.get("last_update_notice") != tag
            ):
                self.store.preferences["last_update_notice"] = tag
                self.store.save_prefs()
                self.available.emit(tag)
            elif manual:
                self.message.emit("当前已是最新稳定版本。")
        except (ValueError, OSError) as exc:
            if manual:
                self.message.emit(f"更新检查失败 · {exc}")
        finally:
            reply.deleteLater()
