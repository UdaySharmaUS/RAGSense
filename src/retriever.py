"""Similarity retrieval helpers."""

from __future__ import annotations

from dataclasses import dataclass

from langchain_core.documents import Document

from src.vector_store import VectorStoreManager


@dataclass
class RetrievedChunk:
    """A retrieved chunk with a normalized confidence score."""

    document: Document
    raw_score: float
    confidence: float


class Retriever:
    """Retrieve relevant chunks from the local FAISS store."""

    def __init__(self, manager: VectorStoreManager | None = None) -> None:
        self.manager = manager or VectorStoreManager()

    def search(self, query: str, top_k: int) -> list[RetrievedChunk]:
        """Run semantic search and convert FAISS distances to simple confidence."""

        vectorstore = self.manager.load()
        if vectorstore is None:
            return []

        results = vectorstore.similarity_search_with_score(query, k=top_k)
        retrieved: list[RetrievedChunk] = []
        for document, score in results:
            numeric_score = float(score)
            confidence = max(0.0, min(1.0, 1.0 / (1.0 + numeric_score)))
            retrieved.append(RetrievedChunk(document=document, raw_score=numeric_score, confidence=confidence))
        return retrieved
