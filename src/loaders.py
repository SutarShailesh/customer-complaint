class DocumentLoadError(Exception): ...

def _read_txt(path: Path) -> str
def _read_pdf(path: Path) -> str
def _read_docx(path: Path) -> str
_LOADERS: dict[str, Callable[[Path], str]]

def load_document(path: str | Path) -> str
def discover_documents(data_dir: str | Path) -> list[Path]
def split_complaint_records(text: str) -> list[str]