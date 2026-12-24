# DocChat Enterprise

Retrieval-Augmented Generation (RAG) workspace for grounded question answering over technical and business documents with verifiable page-level citations.

Live Demo: https://jwmcpzwdlkgdfx4miazcw2.streamlit.app/

## Problem Statement

Enterprise teams frequently need to extract accurate answers from dense PDF, Markdown, and plain-text documentation without manual scanning or unverified LLM hallucinations. DocChat Enterprise provides a deterministic, citation-backed retrieval and generation pipeline that restricts model responses to indexed document excerpts and surfaces exact source references alongside query latency and token telemetry.

## Architecture Overview

The application is structured into three modular stages:

1. **Ingestion and Chunking (`ingest.py`)**
   - Parses uploaded `.pdf` (via `pypdf`), `.txt`, and `.md` files.
   - Normalizes whitespace and splits text into overlapping character windows (default: 850 characters with 150-character overlap) while preserving `source` filename and `page` metadata.

2. **Vector Indexing and Retrieval (`retriever.py`)**
   - Generates dense vector embeddings using OpenAI embedding models (`text-embedding-3-small` or `text-embedding-3-large`) in batched API calls.
   - L2-normalizes embeddings and builds an in-memory `faiss-cpu` inner-product index for cosine similarity search.
   - Retrieves the top-K most relevant chunks per query along with similarity scores.

3. **Grounded Generation and Observability (`app.py`)**
   - Constructs a strict context-bounded prompt requiring inline bracketed citations (`[1]`, `[2]`) and explicit disclosure when context is insufficient.
   - Generates responses via OpenAI Chat Completions (`gpt-4o-mini` or `gpt-4o`) with configurable temperature.
   - Renders expandable source cards displaying the document name, page number, similarity score, exact retrieved excerpt, end-to-end query latency (ms), and token usage.

## Repository Structure

```text
.
├── .streamlit/
│   └── config.toml      # Light editorial theme and minimal client toolbar
├── app.py               # Streamlit UI, session state, grounded QA, and telemetry
├── ingest.py            # Document parsing and overlapping text chunker
├── retriever.py         # OpenAI embeddings and FAISS similarity search
├── requirements.txt     # Pinned runtime dependencies
└── README.md            # Project documentation
```

## Local Setup and Execution

### Prerequisites

- Python 3.10 or higher
- An OpenAI API key

### Installation

```bash
git clone https://github.com/Dipanshu-birla1/doc-chat-rag.git
cd doc-chat-rag
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Configuration

Provide your OpenAI API key using either an environment variable or `.env` file:

```bash
export OPENAI_API_KEY="sk-..."
```

Alternatively, you can enter the key directly in the application sidebar at runtime.

### Run the Application

```bash
streamlit run app.py
```

The application will be available at `http://localhost:8501`.
