import re
from pathlib import Path
from typing import Callable

from docx import Document
from pypdf import PdfReader

from src.config import SUPPORTED_EXTENSIONS


class DocumentLoadError(Exception):
    """Raised when a document cannot be read or has no text."""


def _read_txt(path: Path) -> str:
    # TODO: try utf-8; on UnicodeDecodeError return latin-1 text
    ...


def _read_pdf(path: Path) -> str:
    # TODO: reader = PdfReader(path)
    # TODO: if reader.is_encrypted -> raise DocumentLoadError
    # TODO: join (page.extract_text() or "") for every page with "\n"
    ...


def _read_docx(path: Path) -> str:
    # TODO: doc = Document(path); collect paragraph texts
    # TODO: for each table row: " | ".join(cell.text.strip() for cell in row.cells)
    # TODO: return all lines joined with "\n"
    ...


_LOADERS: dict[str, Callable[[Path], str]] = {
    # TODO: map ".txt", ".pdf", ".docx" to the 3 functions
}


def load_document(path: str | Path) -> str:
    # TODO 1: path = Path(path); if not path.is_file() -> DocumentLoadError
    # TODO 2: pick the reader by path.suffix.lower(); unknown -> DocumentLoadError
    # TODO 3: call the reader inside try/except:
    #         re-raise DocumentLoadError as it is,
    #         wrap any other Exception with "raise DocumentLoadError(...) from e"
    # TODO 4: text = text.strip(); if empty -> DocumentLoadError
    ...


def discover_documents(data_dir: str | Path) -> list[Path]:
    # TODO: if folder missing -> raise FileNotFoundError
    # TODO: return sorted files from iterdir() whose suffix.lower() is in SUPPORTED_EXTENSIONS
    ...


_HEADING = re.compile(r"^\s*Complaint\s*#?\s*\d+", re.MULTILINE | re.IGNORECASE)


def split_complaint_records(text: str) -> list[str]:
    # TODO: starts = [m.start() for m in _HEADING.finditer(text)]
    # TODO: if fewer than 2 -> return [text]
    # TODO: slice text between each start and the next one, strip each part
    ...