"""FAISS vector database persistence and incremental indexing."""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

from config.settings import settings
from src.embeddings import get_embedding_model
from src.logger import setup_logger


logger = setup_logger(__name__)


@dataclass
class IndexResult:
    """Summary of an indexing operation."""

    added_chunks: int
    skipped_files: list[str]
    indexed_files: list[str]


class VectorStoreManager:
    """Manage local FAISS index lifecycle and metadata manifest."""

    def __init__(self, persist_dir: Path = settings.vectorstore_dir) -> None:
        self.persist_dir = persist_dir
        self.index_dir = persist_dir / "faiss_index"
        self.manifest_path = persist_dir / "manifest.json"
        self._embeddings = None

    @property
    def embeddings(self):
        """Load embeddings only when vector operations need them."""

        if self._embeddings is None:
            self._embeddings = get_embedding_model()
        return self._embeddings

    def exists(self) -> bool:
        """Return whether a persisted FAISS index exists."""

        return (self.index_dir / "index.faiss").exists()

    def load(self) -> FAISS | None:
        """Load the persisted vector database if present."""

        if not self.exists():
            return None
        return FAISS.load_local(str(self.index_dir), self.embeddings, allow_dangerous_deserialization=True)

    def save(self, vectorstore: FAISS) -> None:
        """Persist a FAISS vector database to disk."""

        self.index_dir.mkdir(parents=True, exist_ok=True)
        vectorstore.save_local(str(self.index_dir))

    def load_manifest(self) -> dict[str, dict[str, str]]:
        """Read the index manifest containing known file hashes."""

        if not self.manifest_path.exists():
            return {}
        return json.loads(self.manifest_path.read_text(encoding="utf-8"))

    def save_manifest(self, manifest: dict[str, dict[str, str]]) -> None:
        """Write the index manifest."""

        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")

    def add_documents(self, chunks: list[Document], file_hashes: dict[str, str]) -> IndexResult:
        """Add new chunks to FAISS while skipping PDFs already indexed by hash."""

        manifest = self.load_manifest()
        known_hashes = {entry["sha256"] for entry in manifest.values()}
        accepted_hashes: set[str] = set()
        accepted_file_names: set[str] = set()
        skipped_file_names: set[str] = set()

        for filename, digest in file_hashes.items():
            if digest in known_hashes or digest in accepted_hashes:
                skipped_file_names.add(filename)
            else:
                accepted_hashes.add(digest)
                accepted_file_names.add(filename)

        new_chunks = [
            chunk
            for chunk in chunks
            if chunk.metadata.get("source") in accepted_file_names
        ]
        skipped_files = sorted(skipped_file_names)

        if not new_chunks:
            return IndexResult(added_chunks=0, skipped_files=skipped_files, indexed_files=[])

        vectorstore = self.load()
        if vectorstore is None:
            vectorstore = FAISS.from_documents(new_chunks, self.embeddings)
        else:
            vectorstore.add_documents(new_chunks)

        self.save(vectorstore)
        indexed_files = sorted({chunk.metadata.get("source", "unknown") for chunk in new_chunks})
        for filename in indexed_files:
            if filename in file_hashes:
                manifest[filename] = {"sha256": file_hashes[filename]}
        self.save_manifest(manifest)
        logger.info("Indexed %s chunks from %s files", len(new_chunks), len(indexed_files))
        return IndexResult(added_chunks=len(new_chunks), skipped_files=skipped_files, indexed_files=indexed_files)

    def clear(self) -> None:
        """Delete the local FAISS index and manifest."""

        if self.persist_dir.exists():
            for child in self.persist_dir.iterdir():
                if child.name == ".gitkeep":
                    continue
                if child.is_dir():
                    shutil.rmtree(child)
                else:
                    child.unlink()
        logger.info("Cleared vectorstore at %s", self.persist_dir)
