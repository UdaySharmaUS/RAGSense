# File Guide

- app.py: Streamlit UI, upload flow, chat interface, configuration controls, source display, chat transcript download.
- config/settings.py: environment-driven settings and directory setup.
- src/pdf_loader.py: reads PDFs page by page and attaches document metadata.
- src/text_cleaner.py: removes common PDF extraction noise.
- src/chunker.py: performs recursive text splitting with configurable overlap.
- src/embeddings.py: caches the lightweight local embedding model.
- src/vector_store.py: persists FAISS indexes, tracks duplicate files, and supports incremental indexing.
- src/retriever.py: performs semantic search and exposes normalized confidence scores.
- src/llm.py: configures free local Ollama chat models and makes model swapping simple.
- src/prompts.py: contains the hallucination-resistant RAG prompt template.
- src/rag_pipeline.py: orchestrates ingestion, retrieval, prompting, and final answer generation.
- src/utils.py: validation, hashing, safe filenames, input cleanup, and transcript export.
