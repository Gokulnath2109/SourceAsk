"""
Step 3: Embeddings, FAISS Indexing & Semantic Search
A simple Streamlit app that extracts text from uploaded PDF/TXT files,
splits it into overlapping chunks, embeds them with all-MiniLM-L6-v2,
stores them in a FAISS index, and retrieves the top 3 chunks for a question.
"""

import faiss
import numpy as np
import streamlit as st
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer


@st.cache_resource
def load_embedding_model() -> SentenceTransformer:
    """Load and cache the SentenceTransformer model so it only loads once."""
    return SentenceTransformer("all-MiniLM-L6-v2")


def extract_text(uploaded_file) -> str:
    """Extract plain text from an uploaded PDF or TXT file."""
    filename = uploaded_file.name.lower()

    # Handle PDF files using pypdf
    if filename.endswith(".pdf"):
        reader = PdfReader(uploaded_file)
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


# --- Page Setup ---
st.set_page_config(page_title="Document Q&A - Step 3", page_icon="📄")
st.title("Document Q&A System")
st.caption("Step 3: Embed chunks with all-MiniLM-L6-v2, index in FAISS, and search.")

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
        text = extract_text(uploaded_file)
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

        # --- Question Input & Retrieval ---
        st.subheader("Ask a Question")
        question = st.text_input("Enter your question about the uploaded documents:")

        if question.strip():
            top_chunks = search_chunks(question, all_chunks, index, model, top_k=3)

            st.subheader("Top 3 Matching Chunks")
            for rank, item in enumerate(top_chunks, start=1):
                with st.expander(
                    f"Match {rank} — Source: {item['source']} (similarity: {item['score']:.3f})",
                    expanded=True,
                ):
                    st.text(item["text"])
    else:
        st.warning("No readable text was found in the uploaded files.")
else:
    st.info("Upload one or more PDF or TXT files above to get started.")
