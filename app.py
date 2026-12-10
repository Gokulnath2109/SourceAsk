"""
Step 5: Source Attribution & Error Handling (SourceAsk)
A Streamlit document Q&A app that extracts text from uploaded PDF/TXT files,
splits it into overlapping chunks, embeds them with all-MiniLM-L6-v2,
retrieves the top 3 chunks via FAISS, generates a grounded answer via
Google Gen AI, and displays unique source filenames below valid answers.
"""

import os
import time
import faiss
import numpy as np
import streamlit as st
from google import genai
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer


@st.cache_resource
def load_embedding_model() -> SentenceTransformer:
    """Load and cache the SentenceTransformer model so it only loads once."""
    return SentenceTransformer("all-MiniLM-L6-v2")


NOT_FOUND_RESPONSE = "Not found in the uploaded documents."


def extract_text(uploaded_file) -> str:
    """Extract plain text from an uploaded PDF or TXT file."""
    filename = uploaded_file.name.lower()
    uploaded_file.seek(0)

    # Handle PDF files using pypdf
    if filename.endswith(".pdf"):
        reader = PdfReader(uploaded_file)
        if reader.is_encrypted:
            raise ValueError("PDF is encrypted and cannot be read")
        pages_text = []
        for page in reader.pages:
            # extract_text() can return None on blank or image-only pages
            pages_text.append(page.extract_text() or "")
        return "\n".join(pages_text)

    # Handle TXT files by decoding the raw bytes as UTF-8
    if filename.endswith(".txt"):
        return uploaded_file.getvalue().decode("utf-8", errors="replace")

    return ""


def chunk_text(
    text: str,
    source: str,
    chunk_size: int = 600,
    overlap: int = 100,
) -> list[dict]:
    """Split text into overlapping chunks, each tagged with its source filename."""
    if not text.strip():
        return []

    chunks = []
    # Advance by (chunk_size - overlap) so consecutive chunks share `overlap` characters
    step = chunk_size - overlap
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()

        if chunk:
            chunks.append({"text": chunk, "source": source})

        # Stop once we reach the end of the text to avoid redundant tail chunks
        if end >= len(text):
            break
        start += step

    return chunks


def build_faiss_index(chunks: list[dict], model: SentenceTransformer) -> faiss.IndexFlatIP:
    """Convert text chunks into embeddings and store them in a FAISS index."""
    texts = [chunk["text"] for chunk in chunks]

    # Generate vector embeddings as a float32 NumPy array (required by FAISS)
    embeddings = model.encode(texts, convert_to_numpy=True)
    embeddings = np.asarray(embeddings, dtype="float32")

    # Normalize vectors to unit length so inner product equals cosine similarity
    faiss.normalize_L2(embeddings)

    # Create a flat inner-product index matching the embedding dimension (384 for MiniLM)
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)
    return index


def search_chunks(
    query: str,
    chunks: list[dict],
    index: faiss.IndexFlatIP,
    model: SentenceTransformer,
    top_k: int = 3,
) -> list[dict]:
    """Embed the user's question and return the top_k most similar chunks."""
    query_embedding = model.encode([query], convert_to_numpy=True)
    query_embedding = np.asarray(query_embedding, dtype="float32")
    faiss.normalize_L2(query_embedding)

    # Ensure we don't ask FAISS for more results than we have chunks
    k = min(top_k, len(chunks))
    scores, indices = index.search(query_embedding, k)

    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx != -1:
            results.append(
                {
                    "text": chunks[idx]["text"],
                    "source": chunks[idx]["source"],
                    "score": float(score),
                }
            )
    return results


def build_grounded_prompt(question: str, chunks: list[dict]) -> str:
    """Build a strict prompt instructing the LLM to answer only from the retrieved chunks."""
    context_blocks = [
        f"[Excerpt {i} | Source: {chunk['source']}]\n{chunk['text']}"
        for i, chunk in enumerate(chunks, start=1)
    ]
    context = "\n\n".join(context_blocks)

    return (
        "You are a strict document Q&A assistant.\n"
        "Answer the user's question using ONLY the context excerpts provided below.\n"
        "Do NOT use outside knowledge or make assumptions.\n"
        "If the answer is not explicitly present in the context, reply exactly:\n"
        "Not found in the uploaded documents.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {question}\n"
        "Answer:"
    )


def _iter_exception_chain(exc: Exception):
    """Yield an exception and its chained causes/contexts without repeating."""
    current: Exception | None = exc
    seen = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        yield current
        current = current.__cause__ or current.__context__


def is_not_found_error(exc: Exception) -> bool:
    """Return True if the exception represents a 404 / NOT_FOUND model error."""
    for current in _iter_exception_chain(exc):
        if getattr(current, "code", None) == 404:
            return True
        exc_info = f"{type(current).__name__} {current}".upper()
        if "404" in exc_info or "NOT_FOUND" in exc_info:
            return True
    return False


def is_retryable_error(exc: Exception) -> bool:
    """Return True for transient 503, rate-limit, or network/disconnect errors."""
    retryable_codes = {429, 503}
    retryable_keywords = (
        "503",
        "UNAVAILABLE",
        "429",
        "RESOURCE_EXHAUSTED",
        "RATE LIMIT",
        "SERVER DISCONNECTED",
        "REMOTEDISCONNECTED",
        "CONNECTIONERROR",
        "CONNECTION RESET",
        "CONNECTION ABORTED",
        "BROKEN PIPE",
        "TIMED OUT",
        "TIMEOUT",
        "TRANSPORT",
        "NETWORK",
    )

    for current in _iter_exception_chain(exc):
        if isinstance(current, (ConnectionError, TimeoutError)):
            return True
        if getattr(current, "code", None) in retryable_codes:
            return True

        exc_info = f"{type(current).__name__} {current}".upper()
        if any(keyword in exc_info for keyword in retryable_keywords):
            return True

    return False


def generate_answer(question: str, chunks: list[dict], api_key: str) -> str:
    """Generate a grounded answer with transient-error retries and a fallback Gemini model."""
    prompt = build_grounded_prompt(question, chunks)
    client = genai.Client(api_key=api_key)

    primary_model = "gemini-3.8-flash"
    fallback_model = "gemini-3.5-flash-lite"
    retry_delays = (1, 2, 4)
    last_error = None

    # Initial attempt + up to 3 retries with 1s, 2s, 4s backoff on transient errors
    for attempt in range(len(retry_delays) + 1):
        try:
            response = client.models.generate_content(
                model=primary_model,
                contents=prompt,
            )
            return (response.text or "").strip()
        except Exception as exc:
            if is_not_found_error(exc):
                # Fail fast on 404 / NOT_FOUND and move straight to the fallback model
                last_error = exc
                break
            if not is_retryable_error(exc):
                raise
            last_error = exc
            if attempt < len(retry_delays):
                time.sleep(retry_delays[attempt])

    # Primary model was unavailable or not found; try the fallback model once
    try:
        response = client.models.generate_content(
            model=fallback_model,
            contents=prompt,
        )
        return (response.text or "").strip()
    except Exception as exc:
        raise exc from last_error


# --- Page Setup ---
st.set_page_config(page_title="SourceAsk", page_icon="📄")
st.title("SourceAsk")
st.caption("Ask questions and get answers grounded strictly in your uploaded documents.")

# --- Sidebar: API Key Configuration ---
with st.sidebar:
    st.header("API Settings")
    # Read GEMINI_API_KEY from environment, with an optional sidebar input fallback
    env_api_key = os.getenv("GEMINI_API_KEY", "")
    sidebar_api_key = st.text_input(
        "Gemini API Key",
        type="password",
        help="Optional if GEMINI_API_KEY is already set in your environment.",
    )
    api_key = (sidebar_api_key or env_api_key).strip()

# --- File Uploader ---
# accept_multiple_files=True allows the user to select more than one document at once
uploaded_files = st.file_uploader(
    "Upload PDF or TXT documents",
    type=["pdf", "txt"],
    accept_multiple_files=True,
)

# --- Text Extraction, Chunking & Indexing ---
if uploaded_files:
    st.subheader("Uploaded Documents")
    all_chunks = []

    for uploaded_file in uploaded_files:
        # Skip zero-byte files cleanly before attempting extraction
        if uploaded_file.size == 0:
            st.warning(f"**{uploaded_file.name}** — Skipped (empty / 0-byte file).")
            continue

        try:
            text = extract_text(uploaded_file)
        except Exception as exc:
            st.error(f"**{uploaded_file.name}** — Could not read file ({exc}). Skipped.")
            continue

        # Skip files that yielded no readable characters (e.g., scanned/blank PDFs or whitespace-only TXT)
        if not text.strip():
            st.warning(f"**{uploaded_file.name}** — Skipped (0 extractable characters).")
            continue

        file_chunks = chunk_text(text, source=uploaded_file.name)
        all_chunks.extend(file_chunks)

        # Show filename, extracted character count, and chunk count for this file
        st.write(
            f"**{uploaded_file.name}** — {len(text):,} characters ({len(file_chunks)} chunks)"
        )

    st.metric("Total Chunks", len(all_chunks))

    if all_chunks:
        # Load the embedding model and index all chunks in FAISS
        with st.spinner("Embedding chunks and building FAISS index..."):
            model = load_embedding_model()
            index = build_faiss_index(all_chunks, model)

        # --- Question Input, Retrieval & Answer Generation ---
        st.subheader("Ask a Question")
        question = st.text_input("Enter your question about the uploaded documents:")

        if question.strip():
            top_chunks = search_chunks(question, all_chunks, index, model, top_k=3)

            if not api_key:
                st.warning("Please set GEMINI_API_KEY in your environment or enter it in the sidebar.")
            else:
                with st.spinner("Generating grounded answer..."):
                    try:
                        answer = generate_answer(
                            question=question,
                            chunks=top_chunks,
                            api_key=api_key,
                        )
                        st.subheader("Answer")
                        st.write(answer)

                        # Display unique source filenames unless the answer was not found
                        if answer.strip().rstrip(".") != NOT_FOUND_RESPONSE.rstrip("."):
                            unique_sources = list(
                                dict.fromkeys(chunk["source"] for chunk in top_chunks)
                            )
                            if unique_sources:
                                source_badges = " ".join(f"`{src}`" for src in unique_sources)
                                st.markdown(f"**Sources:** {source_badges}")
                    except Exception as exc:
                        st.error(f"Failed to generate answer: {exc}")

            # Keep the top 3 matching chunks inside an expander below for inspection
            with st.expander("Top 3 Matching Chunks (Retrieval Inspection)", expanded=False):
                for rank, item in enumerate(top_chunks, start=1):
                    st.markdown(
                        f"**Match {rank} — Source:** `{item['source']}` (similarity: `{item['score']:.3f}`)"
                    )
                    st.text(item["text"])
                    if rank < len(top_chunks):
                        st.divider()
    else:
        st.warning("No readable text was found in the uploaded files.")
else:
    st.info("Upload one or more PDF or TXT files above to get started.")
