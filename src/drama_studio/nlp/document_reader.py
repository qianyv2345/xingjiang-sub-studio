"""Local document decoding. A source line has a stable, one-based position in the reader output."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import codecs
import shutil
import subprocess
import xml.etree.ElementTree as ET
import zipfile


@dataclass(frozen=True, slots=True)
class SourceLine:
    number: int
    text: str
    location: str
    cell: tuple[int, int, int] | None = None
    page: int = 0


def read_docx_source(path: Path) -> list[SourceLine]:
    w = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    mc = "{http://schemas.openxmlformats.org/markup-compatibility/2006}"
    try:
        with zipfile.ZipFile(path) as archive:
            root = ET.fromstring(archive.read("word/document.xml"))
    except (KeyError, zipfile.BadZipFile, ET.ParseError) as exc:
        raise ValueError(f"无法读取 Word 正文，请检查 DOCX 文件：{path.name}") from exc
    body = root.find(w + "body")
    if body is None:
        raise ValueError("Word 文档中没有正文。")
    lines: list[SourceLine] = []
    paragraph = 0
    table = 0

    def children(node):
        for child in node:
            if child.tag == mc + "AlternateContent":
                branch = child.find(mc + "Choice")
                if branch is None:
                    branch = child.find(mc + "Fallback")
                if branch is not None:
                    yield from children(branch)
            elif child.tag not in {w + "del", w + "moveFrom", w + "pPr", w + "rPr"}:
                yield child

    def walk(node, cell=None):
        nonlocal paragraph, table
        if node.tag == w + "tbl":
            table += 1
            table_id = table
            for row, tr in enumerate(node.findall(w + "tr"), 1):
                for col, tc in enumerate(tr.findall(w + "tc"), 1):
                    walk(tc, (table_id, row, col))
            return
        if node.tag == w + "p":
            paragraph += 1
            loc = f"段落 {paragraph}" if cell is None else "表 %d 行 %d 列 %d" % cell
            parts: list[str] = []

            def flush():
                for line in "".join(parts).split("\n"):
                    lines.append(SourceLine(len(lines) + 1, line, loc, cell))
                parts.clear()

            def runs(parent):
                for child in children(parent):
                    if child.tag == w + "txbxContent":
                        if parts:
                            flush()
                        walk(child, cell)
                    elif child.tag == w + "t":
                        parts.append(child.text or "")
                    elif child.tag in {w + "br", w + "cr"}:
                        parts.append("\n")
                    elif child.tag == w + "tab":
                        parts.append("\t")
                    elif child.tag == w + "noBreakHyphen":
                        parts.append("\u2011")
                    else:
                        runs(child)

            before = len(lines)
            runs(node)
            if parts or len(lines) == before:
                flush()
            return
        for child in children(node):
            walk(child, cell)

    walk(body)
    return lines


def decode_script_bytes(data: bytes) -> str:
    if data.startswith((codecs.BOM_UTF32_LE, codecs.BOM_UTF32_BE)):
        return data.decode("utf-32")
    if data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return data.decode("utf-16")
    for enc in ("utf-8-sig", "gb18030"):
        try:
            text = data.decode(enc)
            if "\x00" not in text:
                return text
        except UnicodeDecodeError:
            continue
    raise ValueError("无法识别文本编码，请另存为 UTF-8 或带 BOM 的 UTF-16。")


def read_source(path: Path) -> tuple[list[SourceLine], list[str]]:
    ext = path.suffix.lower()
    if ext == ".docx":
        return read_docx_source(path), []
    if ext == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(path)
        if reader.is_encrypted and not reader.decrypt(""):
            raise ValueError("PDF 已加密，请选择可以读取的本地副本。")
        lines = []
        warnings = []
        for n, page in enumerate(reader.pages, 1):
            raw = page.extract_text() or ""
            if not raw.strip() or "\ufffd" in raw or raw.count("\x00") > 1:
                warnings.append(f"PDF 第 {n} 页缺少可用文字层，请在本地 OCR 后核对。")
            for i, s in enumerate(raw.splitlines(), 1):
                lines.append(
                    SourceLine(len(lines) + 1, s, f"第 {n} 页第 {i} 行", page=n)
                )
        if not any(line.text.strip() for line in lines):
            raise ValueError(
                f"PDF 共 {len(reader.pages)} 页，未读到文字层，请先进行本地 OCR。"
            )
        return lines, warnings
    if ext == ".doc":
        converter = shutil.which("antiword")
        if not converter:
            raise ValueError(
                "读取旧版 DOC 需要本地 antiword，或将剧本另存为 DOCX 后导入。"
            )
        result = subprocess.run(
            [converter, "-m", "UTF-8.txt", "-w", "0", str(path.resolve())],
            capture_output=True,
            timeout=90,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if result.returncode:
            raise ValueError("旧版 Word 正文读取失败，请另存为 DOCX。")
        raw = decode_script_bytes(result.stdout)
    elif ext in {".md", ".txt", ".fountain", ".markdown"}:
        raw = decode_script_bytes(path.read_bytes())
    else:
        raise ValueError(f"不支持的剧本格式 {ext}")
    return [
        SourceLine(i, s, f"第 {i} 行") for i, s in enumerate(raw.splitlines(), 1)
    ], []
