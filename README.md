# SourceAsk

**SourceAsk** is a lightweight Retrieval-Augmented Generation (RAG) web app built with Streamlit. Upload multiple PDF or TXT documents, ask a question, and get an answer grounded strictly in your uploaded files—with source filenames displayed below the answer.

## Tech Stack

- **[Streamlit](https://streamlit.io/)** — Interactive web UI for uploading files, asking questions, and inspecting retrieved chunks.
- **[pypdf](https://pypdf.readthedocs.io/)** — Extracts plain text from uploaded `.pdf` files.
- **[sentence-transformers](https://www.sbert.net/)** (`all-MiniLM-L6-v2`) — Generates local dense vector embeddings for document chunks and user queries.
- **[faiss-cpu](https://github.com/facebookresearch/faiss)** — Indexes chunk embeddings locally for fast cosine-similarity retrieval.
- **[google-genai](https://github.com/googleapis/python-genai)** — Official Google Gen AI SDK used to generate grounded answers (with transient-error retries and automatic fallback).

## Setup

1. **Install dependencies** using `py`:
   ```powershell
   py -m pip install -r requirements.txt