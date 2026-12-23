# doc-chat-rag

Retrieval-Augmented Generation (RAG) document question-answering app built for Codomax Generative AI Internship Module 04 (RAG, Embeddings & Vector Databases: "Chat With Your Documents").

## Pipeline

`Document -> Chunking -> Embeddings -> FAISS -> Retrieval -> LLM -> Answer`

1. **Ingestion (`ingest.py`)**: Extracts text from uploaded PDF, TXT, and MD files and splits it into overlapping 850-character chunks (150-character overlap) with source filename and page metadata.
2. **Embeddings & Indexing (`retriever.py`)**: Generates embeddings with OpenAI `text-embedding-3-small`, applies L2 normalization, and stores vectors in an in-memory FAISS `IndexFlatIP` index for cosine similarity search.
3. **Generation (`app.py`)**: Retrieves the top-k matching chunks and prompts the selected OpenAI chat model (`gpt-4o-mini` or `gpt-4o`) with strict grounding and inline `[source, p.X]` citations.

## Setup

Clone the repository and open it in VS Code:

```bash
git clone https://github.com/Dipanshu-birla1/doc-chat-rag.git
cd doc-chat-rag
code .
```

Create a virtual environment and install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Configuration

Create a `.env` file in the project root with your OpenAI API key:

```env
OPENAI_API_KEY=your_openai_api_key_here
```

## Run

```bash
streamlit run app.py
```
