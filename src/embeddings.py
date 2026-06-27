"""Embedding model factory."""

from __future__ import annotations

from functools import lru_cache

from langchain_huggingface import HuggingFaceEmbeddings

from config.settings import settings


@lru_cache(maxsize=2)
def get_embedding_model(
    model_name: str = settings.embedding_model_name,
    device: str = settings.embedding_device,
) -> HuggingFaceEmbeddings:
    """Load and cache the sentence-transformer embedding model."""

    return HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": device},
        encode_kwargs={"normalize_embeddings": True, "batch_size": 32},
    )
