"""
Shared pytest fixtures. LLM tests use the real model from .env (Ollama by default).
"""
import shutil
from pathlib import Path

import pytest

from scripts.make_sample_data import create_sample_data
from src.loaders import discover_documents
from src.pipeline import process_batch

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


@pytest.fixture(scope="session")
def sample_dir() -> Path:
    """The data/ folder with the 5 sample files (created if data/ is empty)."""
    if not any(DATA_DIR.glob("*")):
        create_sample_data(DATA_DIR)
    return DATA_DIR


@pytest.fixture(scope="session")
def llm_chains():
    """Real LLM chains from .env. Skips LLM tests if the model is not available."""
    try:
        from src.chains import build_chains
        from src.config import Settings
        from src.llm import ensure_llm_ready, get_llm
    except ImportError as e:
        pytest.skip(f"LLM dependencies unavailable: {e}")
    settings = Settings.from_env()
    try:
        ensure_llm_ready(settings)
    except (ConnectionError, ValueError) as e:
        pytest.skip(str(e))
    return build_chains(get_llm(settings), settings.max_retries)


@pytest.fixture(scope="session")
def batch_results(llm_chains, sample_dir, tmp_path_factory):
    """Run the real batch ONCE (5 samples + 1 broken file); LLM tests share it."""
    folder = tmp_path_factory.mktemp("batch_input")
    for path in discover_documents(sample_dir):
        shutil.copy(path, folder)
    (folder / "broken.pdf").write_bytes(b"this is not a real pdf")
    from src.config import Settings
    return process_batch(discover_documents(folder), llm_chains,
                         Settings.from_env().max_workers)
