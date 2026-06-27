"""PDF loading and metadata extraction."""

from __future__ import annotations

from pathlib import Path

from langchain_core.documents import Document
from pypdf import PdfReader

from src.logger import setup_logger
from src.text_cleaner import clean_text


logger = setup_logger(__name__)


class PDFLoadError(RuntimeError):
    """Raised when a PDF cannot be read."""


def load_pdf(path: Path, file_hash: str | None = None) -> list[Document]:
    """Read a PDF and return one LangChain document per page."""

    try:
        reader = PdfReader(str(path))
    except Exception as exc:
        logger.exception("Failed to open PDF: %s", path)
        raise PDFLoadError(f"Could not read PDF '{path.name}'.") from exc

    documents: list[Document] = []
    total_pages = len(reader.pages)

    for index, page in enumerate(reader.pages, start=1):
        try:
            text = clean_text(page.extract_text() or "")
        except Exception as exc:
            logger.warning("Skipping unreadable page %s in %s: %s", index, path.name, exc)
            continue

        if not text:
            continue

        documents.append(
            Document(
                page_content=text,
                metadata={
                    "source": path.name,
                    "file_path": str(path),
                    "file_hash": file_hash,
                    "page": index,
                    "total_pages": total_pages,
                },
            )
        )

    if not documents:
        raise PDFLoadError(f"No extractable text was found in '{path.name}'.")

    logger.info("Loaded %s pages from %s", len(documents), path.name)
    return documents


def load_pdfs(paths: list[Path], file_hashes: dict[str, str]) -> list[Document]:
    """Load multiple PDFs and preserve filename/page metadata."""

    all_documents: list[Document] = []
    for path in paths:
        all_documents.extend(load_pdf(path, file_hash=file_hashes.get(path.name)))
    return all_documents
