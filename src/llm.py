"""Local free LLM integration through Ollama."""

from __future__ import annotations

from functools import lru_cache

from langchain_ollama import ChatOllama

from config.settings import settings


AVAILABLE_LOCAL_MODELS = {
    "llama3.2:3b": "Best balance: strong quality for a small local model, reasonable speed, about 3-4 GB RAM.",
    "phi3:mini": "Very efficient and fast, good reasoning for its size, about 2-3 GB RAM.",
    "gemma3:1b": "Very lightweight option when RAM is tight, lower answer quality.",
    "tinyllama": "Fastest low-RAM fallback, best for demos rather than quality-heavy Q&A.",
}


@lru_cache(maxsize=4)
def get_llm(
    model: str = settings.ollama_model,
    temperature: float = settings.default_temperature,
    max_tokens: int = settings.default_max_tokens,
    base_url: str = settings.ollama_base_url,
) -> ChatOllama:
    """Return a cached Ollama chat model."""

    return ChatOllama(model=model, base_url=base_url, temperature=temperature, num_predict=max_tokens)
