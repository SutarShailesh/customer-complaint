"""
Document loaders: turn .txt, .pdf and .docx files into plain text.
"""
import re
from pathlib import Path
from typing import Callable

from docx import Document
from pypdf import PdfReader

from src.config import SUPPORTED_EXTENSIONS


class DocumentLoadError(Exception):
    """Raised when a document cannot be read or has no text."""


# ---------- one reader per file type ----------

def _read_txt(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        # latin-1 maps every byte to a character, so it can never fail
        return path.read_text(encoding="latin-1")


def _read_pdf(path: Path) -> str:
    reader = PdfReader(path)
    if reader.is_encrypted:
        raise DocumentLoadError(f"Encrypted PDF not supported: {path.name}")
    # extract_text() can return nothing (e.g. scanned pages), so fall back to ""
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n".join(pages)


def _read_docx(path: Path) -> str:
    doc = Document(str(path))
    lines = [p.text for p in doc.paragraphs]
    # Tables are NOT inside doc.paragraphs, so read them separately
    for table in doc.tables:
        for row in table.rows:
            lines.append(" | ".join(cell.text.strip() for cell in row.cells))
    return "\n".join(lines)


# Extension -> reader. A new format = one new function + one new entry.
_LOADERS: dict[str, Callable[[Path], str]] = {
    ".txt": _read_txt,
    ".pdf": _read_pdf,
    ".docx": _read_docx,
}


def load_document(path: str | Path) -> str:
    """Read a supported document and return its text. Raises DocumentLoadError."""
    path = Path(path)
    if not path.is_file():
        raise DocumentLoadError(f"File not found: {path}")

    reader = _LOADERS.get(path.suffix.lower())
    if reader is None:
        raise DocumentLoadError(f"Unsupported file type: {path.name}")

    try:
        text = reader(path)
    except DocumentLoadError:
        raise  # already our own error (e.g. encrypted PDF), don't wrap it twice
    except Exception as e:
        # turn any library error (pypdf, docx, OS) into our single error type
        raise DocumentLoadError(f"Could not read {path.name}: {e}") from e

    text = text.strip()
    if not text:
        raise DocumentLoadError(f"No text found in {path.name}")
    return text


def discover_documents(data_dir: str | Path) -> list[Path]:
    """Return supported files in data_dir (top level only), sorted by name."""
    folder = Path(data_dir)
    if not folder.is_dir():
        raise FileNotFoundError(f"Data folder not found: {folder}")
    return sorted(
        p for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )


# Matches headings like "Complaint 1" or "complaint #2" at the start of a line
_HEADING = re.compile(r"^\s*Complaint\s*#?\s*\d+", re.MULTILINE | re.IGNORECASE)


def split_complaint_records(text: str) -> list[str]:
    """Split text into one record per 'Complaint N' heading (only if 2 or more)."""
    starts = [m.start() for m in _HEADING.finditer(text)]
    if len(starts) < 2:
        return [text]
    starts.append(len(text))  # end marker for the last record
    return [text[starts[i]:starts[i + 1]].strip() for i in range(len(starts) - 1)]