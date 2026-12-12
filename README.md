# SourceAsk

**SourceAsk** is a lightweight Retrieval-Augmented Generation (RAG) web app built with Streamlit. Upload multiple PDF or TXT documents, ask a question, and get an answer grounded strictly in your uploaded files—with source filenames displayed below the answer.

## Tech Stack

- **[Streamlit](https://streamlit.io/)** — Interactive web UI for uploading files, asking questions, and inspecting retrieved chunks.
- **[pypdf](https://pypdf.readthedocs.io/)** — Extracts plain text from uploaded `.pdf` files.
- **[NVIDIA NIM](https://build.nvidia.com/)** (via the `openai` Python SDK) — Generates dense vector embeddings (`nvidia/nemotron-3.5-embed-1b`) and grounded chat completions (`nvidia/nemotron-3.5-bolt-e4b` by default, with configurable fallback).
- **[faiss-cpu](https://github.com/facebookresearch/faiss)** — Indexes chunk embeddings locally for fast cosine-similarity retrieval.

## Setup

1. **Install dependencies** using `py`:
   ```powershell
   py -m pip install -r requirements.txt
   ```

2. **Set your NVIDIA API key** (or enter it in the app sidebar):
   ```powershell
   $env:NVIDIA_API_KEY="nvapi-..."
   ```
   Optional environment variables:
   - `NVIDIA_CHAT_MODEL` (default: `nvidia/nemotron-3.5-bolt-e4b`)
   - `NVIDIA_CHAT_FALLBACK_MODEL` (default: `meta/llama-3.1-8b-instruct`)

3. **Run the app**:
   ```powershell
   py -m streamlit run app.py
   ```
