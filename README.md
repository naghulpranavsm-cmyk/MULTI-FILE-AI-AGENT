# Multi-File AI Agent

A locally runnable document intelligence platform built with Streamlit, LangChain, Gemini, ChromaDB, hybrid BM25 + semantic retrieval, and deterministic Pandas analysis.

## Features

- **Seven file formats**: PDF, DOCX, TXT, CSV, XLSX, PPTX, and Markdown with extension, size, and magic-byte validation, SHA-256 duplicate detection, and persistent manifest.
- **Hybrid RAG**: configurable chunking, `sentence-transformers/all-MiniLM-L6-v2` embeddings, ChromaDB persistence, BM25 + vector fusion via reciprocal rank fusion, optional cross-encoder reranking, and citation-grounded context.
- **Gemini tool-calling agent**: intent-aware planner, typed Pydantic tool schemas, multi-step tool execution, trace logging, and evidence-only answers.
- **Six registered tools**: `document_search`, `document_summarizer`, `document_comparison`, `information_extraction`, `spreadsheet_analyzer`, `report_generator`.
- **Safe spreadsheet analytics**: profiling, statistics, aggregation/grouping, row filtering, column comparison, trend detection, and Matplotlib charts; formulas are never evaluated.
- **Professional reports**: evidence-backed PDF and DOCX reports with executive summaries, findings, comparisons, tables, calculated-analysis labels, and source references.
- **Six-page Streamlit UI**: Ask Your Documents, Document Library, Document Intelligence, Spreadsheet Analysis, Report Center, and Settings & Diagnostics.

## Project layout

```text
app.py                 Streamlit entry point and navigation
config/settings.py     Environment-driven settings and directory setup
processors/            Format-specific extractors, validation, and manifest
rag/                   Chunking, embeddings, Chroma store, hybrid retrieval, RAG pipeline
agent/                 Gemini client, tool registry, planner, agent controller, tool wiring
tools/                 Search, summarization, comparison, extraction, analysis, charts, reports
ui/                    Cached services and the six Streamlit pages
utils/                 Text normalization, safe logging, input sanitization
tests/                 Pytest suite covering every phase and UI workflows
```

## Local setup

Requires Python 3.11–3.14 (tested on Python 3.14.6).

```powershell
cd C:\Users\LENOVO\multi_file_ai_agent
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Copy `.env.example` to `.env` and add your Gemini key:

```powershell
Copy-Item .env.example .env
```

Edit `.env`:

```dotenv
GEMINI_API_KEY=your_gemini_api_key
GEMINI_MODEL=gemini-2.5-flash
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
CHUNK_SIZE=1000
CHUNK_OVERLAP=150
TOP_K=8
SIMILARITY_THRESHOLD=0.25
MAX_FILE_SIZE_MB=25
```

`GEMINI_API_KEY` is optional for local testing. Without it the app runs in **Offline Mode**: uploads, extraction, indexing, hybrid retrieval, deterministic extraction/comparison, spreadsheet statistics, charts, and evidence-only reports still work; AI-synthesized answers and summaries require the key. You can also paste a session-only key in **Settings & Diagnostics**; it is never written to disk or logged.

Run the application:

```powershell
streamlit run app.py
```

Open http://localhost:8501.

## Tests

```powershell
python -m pytest
```

The suite runs fully offline with static/fake LLM doubles and isolated temporary Chroma/manifest directories. A single benign ChromaDB telemetry deprecation warning may appear on Python 3.14.

## Docker deployment

```powershell
docker build -t multi-file-ai-agent .
docker run --rm -p 8501:8501 `
  -e GEMINI_API_KEY="your_gemini_api_key" `
  -v "${PWD}\chroma_db:/app/chroma_db" `
  -v "${PWD}\data:/app/data" `
  -v "${PWD}\generated_reports:/app/generated_reports" `
  multi-file-ai-agent
```

- Data, manifest, ChromaDB index, and generated reports are persisted via the volume mounts above.
- On first start the container downloads `sentence-transformers/all-MiniLM-L6-v2` (~90 MB) into `/app/.cache/huggingface`; mount `-v "${PWD}\hf_cache:/app/.cache/huggingface"` to reuse it across rebuilds.
- For an air-gapped deployment, pre-populate that Hugging Face cache directory before building or set `EMBEDDING_MODEL` to a locally available model path.
- Never bake `GEMINI_API_KEY` into the image; pass it at runtime with `-e`, Docker secrets, or your orchestrator's secret store.
- Health check: `GET /_stcore/health` on port `8501`.

## Security and limitations

- Document text is treated as untrusted data; prompt-injection delimiters are applied, and outputs cite exact tool-produced source strings.
- No `eval`, `exec`, arbitrary code execution, or spreadsheet formula evaluation.
- Uploads are limited by extension, size, and binary signature; filenames are sanitized.
- Scanned PDFs without an embedded text layer cannot be OCR'd offline and produce a warning.
- Logs record filenames, counts, and error types only — never document contents or API keys.
