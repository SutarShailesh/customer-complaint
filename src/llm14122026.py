"""
LLM factory: returns a chat model for the configured provider.
"""
from langchain_core.runnables import Runnable

from src.config import Settings


def get_llm(settings: Settings) -> Runnable:
    """Create the chat model chosen in settings."""
    if settings.provider == "ollama":
        # Lazy import: the package is only needed if this provider is used
        from langchain_ollama import ChatOllama

        return ChatOllama(
            model=settings.model,
            temperature=settings.temperature,
            format="json",  # force Ollama to reply with valid JSON
        )

    raise ValueError(f"Unknown provider: {settings.provider}")