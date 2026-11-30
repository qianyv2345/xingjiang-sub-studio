"""Compatibility entry points for ordered Word paragraphs, table cells and text boxes."""
from pathlib import Path

from drama_studio.nlp.document_reader import read_docx_source


def read_docx_lines(path: str | Path) -> list[str]:
    return [line.text for line in read_docx_source(Path(path))]


def read_docx_text(path: str | Path) -> str:
    return "\n".join(read_docx_lines(path))
