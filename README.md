# RAGSense - Intelligent PDF Question Answering System

RAGSense is a production-style Retrieval-Augmented Generation (RAG) app for asking questions about uploaded PDF documents. It extracts PDF text, cleans and chunks it, embeds it with a lightweight local Hugging Face model, stores vectors in FAISS, retrieves relevant context, and asks a local Ollama model to answer only from that context.

## Why This Stack

- Embedding model: sentence-transformers/all-MiniLM-L6-v2 is the default because it is free, small, fast on CPU, widely used, and produces strong semantic search quality for its memory footprint.
- Vector database: FAISS is the default because it is local, fast, lightweight, persistent, and does not require a server.
- LLM: llama3.2:3b through Ollama is recommended as the best balance of answer quality, speed, and RAM usage. You can switch models by changing OLLAMA_MODEL in .env or using the sidebar selector.

## Features

- Upload one or multiple PDF files
- PDF text extraction with page metadata
- Text cleaning and recursive chunking
- Configurable chunk size and overlap
- Local sentence-transformer embeddings
- FAISS vector storage with persistence
- Duplicate PDF detection by SHA-256 hash
- Incremental indexing for new documents
- Semantic retrieval with top-k control
- Context-grounded local LLM answers
- Refusal response when context is missing
- Source filename, page number, similarity score, and confidence display
- Chat history, reset chat, clear database, and transcript download
- File type and file size validation
- Logging and exception handling

## Screenshots

Add screenshots here after running the app locally.

## Installation

~~~bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
~~~

Install Ollama from https://ollama.com and pull the recommended model:

~~~bash
ollama pull llama3.2:3b
~~~

Create a local environment file:

~~~bash
copy .env.example .env
~~~

## Running Locally

~~~bash
streamlit run app.py
~~~

Open the local Streamlit URL, upload PDFs from the sidebar, process them, and start asking questions.

## Folder Structure

~~~text
RAGSense/
|-- app.py
|-- requirements.txt
|-- README.md
|-- .env.example
|-- config/
|   `-- settings.py
|-- data/
|   |-- uploads/
|   `-- vectorstore/
|-- src/
|   |-- pdf_loader.py
|   |-- text_cleaner.py
|   |-- chunker.py
|   |-- embeddings.py
|   |-- vector_store.py
|   |-- retriever.py
|   |-- llm.py
|   |-- rag_pipeline.py
|   |-- prompts.py
|   |-- utils.py
|   `-- logger.py
|-- assets/
|-- tests/
`-- docs/
~~~

## Configuration

- EMBEDDING_MODEL_NAME: swap embedding models
- OLLAMA_MODEL: swap local LLMs with one configuration change
- DEFAULT_CHUNK_SIZE, DEFAULT_CHUNK_OVERLAP, DEFAULT_TOP_K: tune retrieval
- MAX_UPLOAD_MB: upload safety limit

## Docker Deployment

Run the app and Ollama together with Docker Compose:

~~~bash
docker compose up --build
docker exec -it ragsense-ollama ollama pull llama3.2:3b
~~~

Then open http://localhost:8501. See `docs/deployment.md` for details.

## Future Improvements

- OCR support for scanned PDFs
- Per-document delete from the vector index
- Hybrid BM25 plus vector retrieval
- Reranking for higher precision
- Optional Dockerfile for reproducible deployment
- Evaluation dataset and RAG quality metrics

## License

MIT License. Use freely for learning, interviews, and portfolio projects.
