"""Prompt templates for reliable retrieval-augmented answering."""

from __future__ import annotations

from langchain_core.prompts import ChatPromptTemplate


RAG_SYSTEM_PROMPT = """You are RAGSense, a careful PDF question-answering assistant.

Use only the provided context from uploaded PDF documents.
If the context does not contain the answer, say: "I could not find that information in the uploaded documents."
Do not use outside knowledge.
Do not guess.
Cite source filenames and page numbers when available.
Keep the answer concise and helpful."""

RAG_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", RAG_SYSTEM_PROMPT),
        (
            "human",
            "Question:\n{question}\n\nRetrieved context:\n{context}\n\nAnswer:",
        ),
    ]
)
