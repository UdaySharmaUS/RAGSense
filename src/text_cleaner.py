"""Text normalization utilities for PDF extraction output."""

from __future__ import annotations

import re


def clean_text(text: str) -> str:
    """Normalize whitespace and common PDF artifacts without removing meaning."""

    if not text:
        return ""

    text = text.replace("\x00", " ")
    text = re.sub(r"(?<=\w)-\s*\n\s*(?=\w)", "", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r" *\n *", "\n", text)
    return text.strip()
