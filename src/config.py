"""
App settings, read from environment variables (.env).
"""
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()  # copy .env values into os.environ (real env vars win)

SUPPORTED_EXTENSIONS = (".txt", ".pdf", ".docx")

# Default model per provider (change any of them with LLM_MODEL in .env)
DEFAULT_MODELS = {
    "ollama": "llama3.2",
    "openai": "gpt-4o-mini",
    "gemini": "gemini-3.5-flash-lite",
}


@dataclass(frozen=True)
class Settings:
    """All app settings in one read-only object."""

    provider: str = "ollama"
    model: str = DEFAULT_MODELS["ollama"]
    temperature: float = 0.0          # 0 = most predictable output, best for extraction
    data_dir: Path = Path("data")
    output_dir: Path = Path("output")
    max_workers: int = 4
    max_retries: int = 2
    log_level: str = "INFO"
    requests_per_minute: int = 0      # 0 = no rate limit
    ollama_base_url: str = "http://localhost:11434"

    @classmethod
    def from_env(cls) -> "Settings":
        """Build Settings from environment variables, with safe defaults."""
        provider = os.getenv("LLM_PROVIDER", "ollama").strip().lower()
        if provider not in DEFAULT_MODELS:
            raise ValueError(
                f"Unknown LLM_PROVIDER '{provider}'. Use one of: {', '.join(DEFAULT_MODELS)}")

        return cls(
            provider=provider,
            # an empty "LLM_MODEL=" also falls back to the default
            model=os.getenv("LLM_MODEL") or DEFAULT_MODELS[provider],
            temperature=float(os.getenv("LLM_TEMPERATURE", "0")),
            data_dir=Path(os.getenv("DATA_DIR", "data")),
            output_dir=Path(os.getenv("OUTPUT_DIR", "output")),
            max_workers=int(os.getenv("MAX_WORKERS", "4")),
            max_retries=int(os.getenv("MAX_RETRIES", "2")),
            log_level=os.getenv("LOG_LEVEL", "INFO").upper(),
            requests_per_minute=int(os.getenv("REQUESTS_PER_MINUTE", "0")),
            ollama_base_url=os.getenv("OLLAMA_BASE_URL") or "http://localhost:11434",
        )
