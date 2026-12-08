"""Step 1 - Load: read PDF, DOCX, TXT and MD files into plain text pages."""

import io
import re
from dataclasses import dataclass
from pathlib import Path

from docx import Document as DocxDocument
from docx.table import Table
from pypdf import PdfReader

SUPPORTED_TYPES = ["pdf", "docx", "txt", "md"]


class DocumentError(Exception):
    """Raised when a file cannot be used. The message is safe to show to the user."""


@dataclass
class Page:
    source: str  # file name
    number: int | None  # page number (PDF only)
    text: str


def clean_text(text: str) -> str:
    """Undo PDF line wrapping and collapse repeated whitespace."""
    text = text.replace("\x00", "")
    text = re.sub(r"(?<=[a-z])-\s*\n\s*(?=[a-z])", "", text)  # "retrie-\nval" -> "retrieval"
    return re.sub(r"\s+", " ", text).strip()


def load_document(name: str, data: bytes) -> list[Page]:
    """Turn the bytes of one file into a list of pages that contain text."""
    extension = Path(name).suffix.lower().lstrip(".")
    if extension not in SUPPORTED_TYPES:
        raise DocumentError(f"{name}: .{extension} files are not supported.")

    try:
        if extension == "pdf":
            pages = _read_pdf(name, data)
        elif extension == "docx":
            pages = [Page(name, None, _read_docx(data))]
        else:
            pages = [Page(name, None, data.decode("utf-8-sig", errors="replace"))]
    except DocumentError:
        raise
    except Exception as error:  # parsers raise many different types for damaged files
        raise DocumentError(f"{name}: the file is damaged or could not be read.") from error

    pages = [Page(p.source, p.number, clean_text(p.text)) for p in pages]
    pages = [p for p in pages if p.text]
    if not pages:
        raise DocumentError(f"{name}: no text found. Scanned (image-only) files need OCR first.")
    return pages


def _read_pdf(name: str, data: bytes) -> list[Page]:
    reader = PdfReader(io.BytesIO(data))
    if reader.is_encrypted and not reader.decrypt(""):
        raise DocumentError(f"{name}: the PDF is password protected.")
    return [Page(name, i, page.extract_text() or "") for i, page in enumerate(reader.pages, start=1)]


def _read_docx(data: bytes) -> str:
    """Read paragraphs and tables in the order they appear in the document."""
    lines = []
    for block in DocxDocument(io.BytesIO(data)).iter_inner_content():
        if isinstance(block, Table):
            lines += [" | ".join(cell.text for cell in row.cells) + "." for row in block.rows]
        else:
            lines.append(block.text)
    return "\n".join(lines)
