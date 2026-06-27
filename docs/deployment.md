# Deployment Guide

## Best Option: Docker Compose

This project uses a local Ollama model, so Docker Compose is the cleanest deployment option. It runs two containers:

- ragsense-app: Streamlit, LangChain, FAISS, embeddings, and the app UI
- ragsense-ollama: local Ollama server and model storage

### Run with Docker

From the project root:

~~~powershell
docker compose up --build
~~~

In another terminal, pull the model into the Ollama container:

~~~powershell
docker exec -it ragsense-ollama ollama pull llama3.2:3b
~~~

Open:

~~~text
http://localhost:8501
~~~

After the first run, start it again with:

~~~powershell
docker compose up
~~~

Stop it with:

~~~powershell
docker compose down
~~~

To remove downloaded Ollama models and cached embeddings too:

~~~powershell
docker compose down -v
~~~

## Streamlit Community Cloud

Streamlit Community Cloud is excellent for normal Streamlit apps, but it is not the best fit for this exact local-LLM version because Ollama needs a running model server and model files. Community Cloud can install Python dependencies from requirements.txt, but this app's local generation layer expects Ollama at OLLAMA_BASE_URL.

Possible options:

1. Use Docker Compose locally or on a VPS. Recommended for this project.
2. Deploy Streamlit UI on Community Cloud and point OLLAMA_BASE_URL to a separate hosted Ollama server. This requires exposing and securing that server.
3. Replace Ollama with a cloud inference API. This is not the default because the project goal is free/local operation.
