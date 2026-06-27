"""General utility functions for file handling, validation, and exports."""

from __future__ import annotations

import hashlib
import re
from datetime import datetime
from pathlib import Path
from typing import BinaryIO

from config.settings import settings


class ValidationError(ValueError):
    """Raised when user-provided input is invalid."""


def sanitize_filename(filename: str) -> str:
    """Convert an uploaded filename into a safe local filename."""

    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", filename.strip())
    return cleaned or f"upload_{datetime.utcnow().timestamp():.0f}.pdf"


def sanitize_question(question: str) -> str:
    """Trim control characters and excessive whitespace from user questions."""

    question = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", " ", question)
    return re.sub(r"\s+", " ", question).strip()


def file_sha256(file_obj: BinaryIO) -> str:
    """Compute SHA-256 for an uploaded file-like object without losing position."""

    current_position = file_obj.tell()
    file_obj.seek(0)
    digest = hashlib.sha256()
    for block in iter(lambda: file_obj.read(1024 * 1024), b""):
        digest.update(block)
    file_obj.seek(current_position)
    return digest.hexdigest()


def validate_pdf_upload(filename: str, size_bytes: int) -> None:
    """Validate upload type and file size."""

    if not filename.lower().endswith(".pdf"):
        raise ValidationError(f"{filename} is not a PDF file.")

    max_bytes = settings.max_upload_mb * 1024 * 1024
    if size_bytes > max_bytes:
        raise ValidationError(
            f"{filename} is too large. Maximum allowed size is {settings.max_upload_mb} MB."
        )


def save_uploaded_file(file_obj: BinaryIO, filename: str) -> Path:
    """Save an uploaded PDF to the configured uploads directory."""

    safe_name = sanitize_filename(filename)
    destination = settings.upload_dir / safe_name
    file_obj.seek(0)
    destination.write_bytes(file_obj.read())
    file_obj.seek(0)
    return destination


def format_chat_history(messages: list[dict[str, str]]) -> str:
    """Create a markdown transcript for downloading chat history."""

    lines = ["# RAGSense Chat History", ""]
    for message in messages:
        role = message.get("role", "message").title()
        content = message.get("content", "")
        lines.extend([f"## {role}", content, ""])
    return "\n".join(lines)


def utc_timestamp() -> str:
    """Return a compact UTC timestamp for filenames."""

    return datetime.utcnow().strftime("%Y%m%d_%H%M%S")
