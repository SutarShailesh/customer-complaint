"""
LLM factory: returns a chat model for the configured provider.
"""
import os

from langchain_core.rate_limiters import InMemoryRateLimiter
from langchain_core.runnables import Runnable

from src.config import Settings


def _rate_limiter(settings: Settings) -> InMemoryRateLimiter | None:
    """One limiter shared by all threads. None = no limit."""
    if settings.requests_per_minute <= 0:
        return None
    return InMemoryRateLimiter(
        requests_per_second=settings.requests_per_minute / 60,
        check_every_n_seconds=0.1,  # how often a waiting thread checks again
        max_bucket_size=1,          # no bursts
    )


def _require_key(name: str) -> None:
    """Fail at startup (exit code 2), not on the first document."""
    if not os.getenv(name):
        raise ValueError(f"{name} is not set in .env")


def get_llm(settings: Settings) -> Runnable:
    limiter = _rate_limiter(settings)

    # Lazy imports: each package is needed only if that provider is used
    if settings.provider == "ollama":
        from langchain_ollama import ChatOllama
        return ChatOllama(model=settings.model, temperature=settings.temperature,
                          format="json", rate_limiter=limiter)

    if settings.provider == "openai":
        _require_key("OPENAI_API_KEY")
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model=settings.model, temperature=settings.temperature,
                          rate_limiter=limiter)

    if settings.provider == "gemini":
        _require_key("GOOGLE_API_KEY")
        from langchain_google_genai import ChatGoogleGenerativeAI
        # newer Gemini models no longer support temperature, so we don't pass it
        return ChatGoogleGenerativeAI(model=settings.model, rate_limiter=limiter)

    raise ValueError(f"Unknown provider: {settings.provider}")