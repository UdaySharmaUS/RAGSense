"""End-to-end RAG orchestration."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from langchain_core.output_parsers import StrOutputParser

from src.chunker import chunk_documents
from src.llm import get_llm
from src.logger import setup_logger
from src.pdf_loader import load_pdfs
from src.prompts import RAG_PROMPT
from src.retriever import RetrievedChunk, Retriever
from src.vector_store import IndexResult, VectorStoreManager


logger = setup_logger(__name__)


@dataclass
class AnswerResult:
    """Final answer plus retrieval diagnostics for the UI."""

    answer: str
    sources: list[RetrievedChunk]
    confidence: float


class RAGPipeline:
    """Coordinate PDF ingestion, retrieval, prompting, and local generation."""

    def __init__(self, vector_manager: VectorStoreManager | None = None) -> None:
        self.vector_manager = vector_manager or VectorStoreManager()
        self.retriever = Retriever(self.vector_manager)

    def ingest_pdfs(self, pdf_paths: list[Path], file_hashes: dict[str, str], chunk_size: int, chunk_overlap: int) -> IndexResult:
        """Load, clean, chunk, embed, and persist PDFs incrementally."""

        documents = load_pdfs(pdf_paths, file_hashes)
        chunks = chunk_documents(documents, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        return self.vector_manager.add_documents(chunks, file_hashes=file_hashes)

    def answer_question(self, question: str, top_k: int, model: str, temperature: float, max_tokens: int) -> AnswerResult:
        """Retrieve context and generate an answer constrained to that context."""

        retrieved = self.retriever.search(question, top_k=top_k)
        if not retrieved:
            return AnswerResult(answer="I could not find that information in the uploaded documents.", sources=[], confidence=0.0)

        context = self._format_context(retrieved)
        llm = get_llm(model=model, temperature=temperature, max_tokens=max_tokens)
        chain = RAG_PROMPT | llm | StrOutputParser()

        try:
            answer = chain.invoke({"question": question, "context": context})
        except Exception as exc:
            logger.exception("LLM generation failed")
            raise RuntimeError("Could not reach the local Ollama model. Make sure Ollama is running and the selected model is installed.") from exc

        confidence = sum(item.confidence for item in retrieved) / len(retrieved)
        return AnswerResult(answer=answer.strip(), sources=retrieved, confidence=confidence)

    @staticmethod
    def _format_context(retrieved: list[RetrievedChunk]) -> str:
        """Create a source-aware context block for the LLM."""

        blocks: list[str] = []
        for index, item in enumerate(retrieved, start=1):
            metadata = item.document.metadata
            source = metadata.get("source", "Unknown source")
            page = metadata.get("page", "Unknown page")
            blocks.append(
                f"[Context {index}] Source: {source}, Page: {page}, "
                f"Similarity confidence: {item.confidence:.2f}\n"
                f"{item.document.page_content}"
            )
        return "\n\n".join(blocks)
