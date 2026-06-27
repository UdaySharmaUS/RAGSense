"""Streamlit entrypoint for RAGSense."""

from __future__ import annotations

import streamlit as st

from config.settings import settings
from src.llm import AVAILABLE_LOCAL_MODELS
from src.rag_pipeline import RAGPipeline
from src.utils import (
    ValidationError,
    file_sha256,
    format_chat_history,
    sanitize_question,
    save_uploaded_file,
    utc_timestamp,
    validate_pdf_upload,
)
from src.vector_store import VectorStoreManager


st.set_page_config(page_title="RAGSense", page_icon=":material/picture_as_pdf:", layout="wide", initial_sidebar_state="expanded")


@st.cache_resource(show_spinner=False)
def get_pipeline() -> RAGPipeline:
    """Cache the RAG pipeline and its heavy embedding model."""

    return RAGPipeline()


def initialize_session() -> None:
    """Initialize Streamlit session state keys."""

    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("last_sources", [])
    st.session_state.setdefault("indexed_files", [])


def render_sidebar(pipeline: RAGPipeline) -> dict[str, int | float | str]:
    """Render upload and configuration controls."""

    st.sidebar.title("RAGSense")
    st.sidebar.caption("Local PDF question answering with free models.")
    uploaded_files = st.sidebar.file_uploader("Upload PDF documents", type=["pdf"], accept_multiple_files=True)
    st.sidebar.divider()
    st.sidebar.subheader("Configuration")
    chunk_size = st.sidebar.slider("Chunk size", 300, 1800, settings.default_chunk_size, 50)
    chunk_overlap = st.sidebar.slider("Chunk overlap", 0, 400, settings.default_chunk_overlap, 25)
    top_k = st.sidebar.slider("Top-k retrieval", 1, 10, settings.default_top_k, 1)
    model_options = list(AVAILABLE_LOCAL_MODELS.keys())
    model_index = model_options.index(settings.ollama_model) if settings.ollama_model in model_options else 0
    model = st.sidebar.selectbox("Local LLM", options=model_options, index=model_index)
    st.sidebar.caption(AVAILABLE_LOCAL_MODELS[model])
    temperature = st.sidebar.slider("Temperature", 0.0, 1.0, settings.default_temperature, 0.05)
    max_tokens = st.sidebar.slider("Max tokens", 128, 2048, settings.default_max_tokens, 64)

    if uploaded_files and st.sidebar.button("Process documents", type="primary", use_container_width=True):
        process_uploads(pipeline, uploaded_files, chunk_size, chunk_overlap)

    col_a, col_b = st.sidebar.columns(2)
    if col_a.button("Reset chat", use_container_width=True):
        st.session_state.messages = []
        st.session_state.last_sources = []
        st.rerun()
    if col_b.button("Clear DB", use_container_width=True):
        VectorStoreManager().clear()
        st.session_state.indexed_files = []
        st.session_state.last_sources = []
        st.success("Vector database cleared.")
        st.rerun()

    transcript = format_chat_history(st.session_state.messages)
    st.sidebar.download_button("Download chat history", data=transcript, file_name=f"ragsense_chat_{utc_timestamp()}.md", mime="text/markdown", use_container_width=True)
    return {"top_k": top_k, "model": model, "temperature": temperature, "max_tokens": max_tokens}


def process_uploads(pipeline: RAGPipeline, uploaded_files: list, chunk_size: int, chunk_overlap: int) -> None:
    """Validate, save, and index uploaded PDFs."""

    progress = st.sidebar.progress(0, text="Preparing files...")
    saved_paths = []
    file_hashes: dict[str, str] = {}
    try:
        for index, uploaded_file in enumerate(uploaded_files, start=1):
            validate_pdf_upload(uploaded_file.name, uploaded_file.size)
            digest = file_sha256(uploaded_file)
            path = save_uploaded_file(uploaded_file, uploaded_file.name)
            saved_paths.append(path)
            file_hashes[path.name] = digest
            progress.progress(index / max(len(uploaded_files), 1) * 0.35, text=f"Saved {path.name}")
        progress.progress(0.45, text="Extracting and chunking text...")
        result = pipeline.ingest_pdfs(saved_paths, file_hashes=file_hashes, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        progress.progress(1.0, text="Index ready.")
        st.session_state.indexed_files = sorted(set(st.session_state.indexed_files + result.indexed_files))
        if result.added_chunks:
            st.sidebar.success(f"Indexed {result.added_chunks} chunks from {len(result.indexed_files)} file(s).")
        if result.skipped_files:
            st.sidebar.info(f"Skipped duplicate file(s): {', '.join(result.skipped_files)}")
    except ValidationError as exc:
        st.sidebar.error(str(exc))
    except Exception as exc:
        st.sidebar.error(str(exc))
    finally:
        progress.empty()


def render_main(config: dict[str, int | float | str], pipeline: RAGPipeline) -> None:
    """Render chat interface and retrieval diagnostics."""

    st.title("RAGSense")
    st.caption("Ask questions grounded only in your uploaded PDF documents.")
    if not VectorStoreManager().exists():
        st.info("Upload and process PDFs from the sidebar to start asking questions.")

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    question = st.chat_input("Ask a question about your PDFs")
    if question:
        cleaned_question = sanitize_question(question)
        if not cleaned_question:
            st.warning("Please enter a valid question.")
            return
        st.session_state.messages.append({"role": "user", "content": cleaned_question})
        with st.chat_message("user"):
            st.markdown(cleaned_question)
        with st.chat_message("assistant"):
            with st.spinner("Retrieving context and generating answer..."):
                try:
                    result = pipeline.answer_question(cleaned_question, top_k=int(config["top_k"]), model=str(config["model"]), temperature=float(config["temperature"]), max_tokens=int(config["max_tokens"]))
                    st.markdown(result.answer)
                    st.session_state.messages.append({"role": "assistant", "content": result.answer})
                    st.session_state.last_sources = result.sources
                    render_confidence(result.confidence)
                except Exception as exc:
                    st.error(str(exc))
    render_sources()


def render_confidence(confidence: float) -> None:
    """Display a simple confidence indicator based on retrieved similarity."""

    label = "Low"
    if confidence >= 0.72:
        label = "High"
    elif confidence >= 0.55:
        label = "Medium"
    st.progress(confidence, text=f"Retrieval confidence: {label} ({confidence:.2f})")


def render_sources() -> None:
    """Show source references and retrieved chunks."""

    sources = st.session_state.get("last_sources", [])
    if not sources:
        return
    st.divider()
    st.subheader("Sources Used")
    for index, item in enumerate(sources, start=1):
        metadata = item.document.metadata
        source = metadata.get("source", "Unknown source")
        page = metadata.get("page", "Unknown page")
        with st.expander(f"{index}. {source} - Page {page} - Confidence {item.confidence:.2f}", expanded=index == 1):
            st.caption(f"Raw FAISS score: {item.raw_score:.4f}")
            st.write(item.document.page_content)


def main() -> None:
    """Run the Streamlit app."""

    initialize_session()
    pipeline = get_pipeline()
    config = render_sidebar(pipeline)
    render_main(config, pipeline)


if __name__ == "__main__":
    main()
