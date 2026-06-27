"""Application settings loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


load_dotenv()
BASE_DIR = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class AppConfig:
    """Typed runtime configuration for the application."""

    app_name: str = os.getenv("APP_NAME", "RAGSense")
    app_env: str = os.getenv("APP_ENV", "development")
    log_level: str = os.getenv("LOG_LEVEL", "INFO")

    upload_dir: Path = BASE_DIR / os.getenv("UPLOAD_DIR", "data/uploads")
    vectorstore_dir: Path = BASE_DIR / os.getenv("VECTORSTORE_DIR", "data/vectorstore")
    max_upload_mb: int = int(os.getenv("MAX_UPLOAD_MB", "25"))

    embedding_model_name: str = os.getenv("EMBEDDING_MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2")
    embedding_device: str = os.getenv("EMBEDDING_DEVICE", "cpu")

    default_chunk_size: int = int(os.getenv("DEFAULT_CHUNK_SIZE", "900"))
    default_chunk_overlap: int = int(os.getenv("DEFAULT_CHUNK_OVERLAP", "150"))
    default_top_k: int = int(os.getenv("DEFAULT_TOP_K", "4"))

    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    ollama_model: str = os.getenv("OLLAMA_MODEL", "llama3.2:3b")
    default_temperature: float = float(os.getenv("DEFAULT_TEMPERATURE", "0.1"))
    default_max_tokens: int = int(os.getenv("DEFAULT_MAX_TOKENS", "512"))

    def ensure_directories(self) -> None:
        """Create required local storage directories if they do not exist."""

        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self.vectorstore_dir.mkdir(parents=True, exist_ok=True)


settings = AppConfig()
settings.ensure_directories()
