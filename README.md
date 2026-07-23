# PDF RAG Assistant

A Streamlit chat app that lets you upload a PDF and ask questions about it,
built on top of the RAG pipeline from the original notebook (unstructured
partitioning → title-based chunking → AI-enhanced summaries for
tables/images → HuggingFace embeddings → Chroma vector store → retrieval →
LLM answer generation).

## 1. Setup

```bash
pip install -r requirements.txt
```

`unstructured[pdf]` with `hi_res` strategy also needs a couple of system
packages for OCR/table detection. On Debian/Ubuntu:

```bash
sudo apt-get install -y poppler-utils tesseract-ocr libgl1
```

## 2. Environment variables

Create a `.env` file next to `app.py`:

```
GROQ_API_KEY=your_groq_key
GEMINI_API_KEY=your_gemini_key
OPENROUTER_API_KEY=your_openrouter_key
```

- `GROQ_API_KEY` — used for the chunk-summarisation step (`qwen/qwen3.6-27b`).
- `OPENROUTER_API_KEY` — used for the final answer generation
  (`google/gemma-4-26b-a4b-it:free` via OpenRouter).
- `GEMINI_API_KEY` — kept for parity with the notebook (not currently called).

## 3. Run locally

```bash
streamlit run app.py
```

## 4. Using the app

1. Upload a PDF in the sidebar.
2. Click **Process document** and wait for indexing (partitioning, chunking,
   summarising, embedding) to finish.
3. Ask questions in the chat box at the bottom.
4. Answers are generated from the retrieved chunks (top-3 by cosine
   similarity), including any tables/images captured for that chunk.

Each session gets its own temporary Chroma DB directory, so multiple users
on a shared deployment won't interfere with each other's documents.

## 5. Deploying to Streamlit Community Cloud

1. Push `app.py`, `requirements.txt`, and a `packages.txt` (below) to a GitHub repo.
2. Add a `packages.txt` file so the cloud build installs the OS dependencies
   `unstructured[pdf]` needs:

   ```
   poppler-utils
   tesseract-ocr
   libgl1
   ```

3. In the Streamlit Cloud dashboard, add `GROQ_API_KEY`, `GEMINI_API_KEY`,
   and `OPENROUTER_API_KEY` under **Secrets**.
4. Deploy — Streamlit Cloud will install `requirements.txt` and
   `packages.txt` automatically.

## Notes

- The `hi_res` partitioning strategy and the embedding model
  (`BAAI/bge-base-en-v1.5`) are both reasonably heavy; first run will
  download model weights.
- On resource-constrained free tiers, large or scanned-heavy PDFs may be
  slow to process — consider switching `strategy="hi_res"` to `"fast"` in
  `load_document()` if needed.
