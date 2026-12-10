# Document Q&A System — Build Plan

## Goal
A simple Streamlit web app where users upload multiple PDF/TXT documents, ask a question, and get an answer strictly from those documents with source filenames shown.

## Tech Stack
- Python + Streamlit (UI)
- pypdf (PDF text extraction)
- sentence-transformers (`all-MiniLM-L6-v2`) + faiss-cpu (local semantic retrieval)
- LLM API or Ollama (answer generation from retrieved chunks)

## Steps (Build Strictly One Step at a Time)
- Step 1: Streamlit app that accepts multiple PDF/TXT uploads, extracts text, and displays each filename and extracted character count.
- Step 2: Split extracted text into ~600-character overlapping chunks (100-char overlap) tagged with their source filename, and preview chunk count on screen.
- Step 3: Embed chunks with `all-MiniLM-L6-v2`, index in FAISS, and add a question input box that displays the top 3 matching chunks (without LLM answer yet).
- Step 4: Send the question + top 3 chunks to the LLM to generate a grounded answer (or "Not found in the uploaded documents").
- Step 5: Display source filenames below the answer, handle empty/corrupt files cleanly, and write a clear `README.md`.