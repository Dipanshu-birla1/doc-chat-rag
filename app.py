import os
import time
from typing import Any, Dict, List, Optional

import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI, OpenAIError

from ingest import load_and_chunk_files
from retriever import VectorRetriever

load_dotenv()

st.set_page_config(
    page_title="DocChat Enterprise | Grounded Document QA",
    layout="wide",
    initial_sidebar_state="expanded",
)

ENTERPRISE_CSS = """
<style>
    html, body, [class*="css"] {
        font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, sans-serif;
        color: #0F172A;
    }

    .stApp {
        background-color: #FFFFFF;
        overflow-x: hidden;
    }

    .block-container {
        max-width: 1040px;
        padding-top: 2rem;
        padding-bottom: 3rem;
        margin: 0 auto;
    }

    section[data-testid="stSidebar"] {
        background-color: #F8FAFC;
        border-right: 1px solid #E2E8F0;
    }

    .enterprise-header {
        border-bottom: 1px solid #E2E8F0;
        padding-bottom: 1.25rem;
        margin-bottom: 1.5rem;
    }

    .enterprise-title {
        font-size: 1.625rem;
        font-weight: 600;
        letter-spacing: -0.02em;
        color: #0F172A;
        margin: 0 0 0.35rem 0;
    }

    .enterprise-subtitle {
        font-size: 0.9375rem;
        color: #475569;
        margin: 0;
        line-height: 1.5;
    }

    .metric-grid {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 0.75rem;
        margin-bottom: 1.5rem;
    }

    @media (max-width: 768px) {
        .metric-grid {
            grid-template-columns: repeat(2, minmax(0, 1fr));
        }
    }

    .metric-card {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 6px;
        padding: 0.875rem 1rem;
    }

    .metric-label {
        font-size: 0.75rem;
        font-weight: 500;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: #64748B;
        margin-bottom: 0.25rem;
    }

    .metric-value {
        font-size: 1.25rem;
        font-weight: 600;
        color: #0F172A;
        font-variant-numeric: tabular-nums;
    }

    .citation-card {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 6px;
        padding: 0.75rem 1rem;
        margin-bottom: 0.625rem;
    }

    .citation-meta {
        font-size: 0.8125rem;
        font-weight: 600;
        color: #0F172A;
        margin-bottom: 0.375rem;
    }

    .citation-excerpt {
        font-size: 0.84375rem;
        color: #334155;
        line-height: 1.55;
        white-space: pre-wrap;
        word-break: break-word;
    }

    .telemetry-bar {
        font-size: 0.75rem;
        color: #64748B;
        margin-top: 0.375rem;
        font-variant-numeric: tabular-nums;
    }

    div[data-testid="stExpander"] {
        border: 1px solid #E2E8F0;
        border-radius: 6px;
        background-color: #FFFFFF;
        box-shadow: none;
    }

    div.stButton > button {
        border-radius: 6px;
        border: 1px solid #E2E8F0;
        font-weight: 500;
        box-shadow: none;
    }

    div.stButton > button[kind="primary"] {
        background-color: #0F172A;
        color: #FFFFFF;
        border-color: #0F172A;
    }
</style>
"""

st.markdown(ENTERPRISE_CSS, unsafe_allow_html=True)


def resolve_api_key(user_input_key: str) -> str:
    if user_input_key and user_input_key.strip():
        return user_input_key.strip()
    try:
        secret_key = st.secrets.get("OPENAI_API_KEY", "")
        if secret_key:
            return str(secret_key).strip()
    except Exception:
        pass
    return os.getenv("OPENAI_API_KEY", "").strip()


def init_session_state() -> None:
    defaults: Dict[str, Any] = {
        "retriever": None,
        "indexed_files": [],
        "chunk_count": 0,
        "messages": [],
        "last_latency_ms": None,
        "last_tokens": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def build_grounded_prompt(query: str, chunks: List[Dict[str, Any]]) -> str:
    context_blocks = []
    for idx, chunk in enumerate(chunks, start=1):
        source = chunk.get("source", "unknown")
        page = chunk.get("page", "N/A")
        text = chunk.get("text", "").strip()
        context_blocks.append(f"[{idx}] Source: {source} (Page {page})\n{text}")
    context_str = "\n\n---\n\n".join(context_blocks)
    return (
        "Answer the user question using ONLY the provided document excerpts below. "
        "Cite supporting excerpts inline using bracketed numbers like [1] or [2]. "
        "If the provided excerpts do not contain sufficient information to answer, "
        "explicitly state what is missing without fabricating details.\n\n"
        f"Document Excerpts:\n{context_str}\n\n"
        f"Question: {query}"
    )


def render_citations(
    citations: List[Dict[str, Any]],
    telemetry: Optional[Dict[str, Any]] = None,
) -> None:
    if not citations and not telemetry:
        return
    label = f"Sources and Grounded Citations ({len(citations)})"
    with st.expander(label, expanded=False):
        for idx, item in enumerate(citations, start=1):
            source = item.get("source", "Unknown document")
            page = item.get("page", "N/A")
            score = item.get("score")
            score_str = f" | Similarity: {score:.3f}" if isinstance(score, (int, float)) else ""
            excerpt = item.get("text", "").strip()
            st.markdown(
                f"""
                <div class="citation-card">
                    <div class="citation-meta">[{idx}] {source} — Page {page}{score_str}</div>
                    <div class="citation-excerpt">{excerpt}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        if telemetry:
            parts = []
            if telemetry.get("latency_ms") is not None:
                parts.append(f"Latency: {telemetry['latency_ms']} ms")
            if telemetry.get("chunks_used") is not None:
                parts.append(f"Chunks retrieved: {telemetry['chunks_used']}")
            if telemetry.get("total_tokens") is not None:
                parts.append(f"Tokens: {telemetry['total_tokens']}")
            if parts:
                st.markdown(
                    f'<div class="telemetry-bar">{" | ".join(parts)}</div>',
                    unsafe_allow_html=True,
                )


init_session_state()

with st.sidebar:
    st.subheader("Configuration")
    api_key_input = st.text_input(
        "OpenAI API Key",
        type="password",
        placeholder="sk-...",
        help="Uses environment or Streamlit secrets if left blank.",
    )
    embedding_model = st.selectbox(
        "Embedding Model",
        options=["text-embedding-3-small", "text-embedding-3-large"],
        index=0,
    )
    chat_model = st.selectbox(
        "Generation Model",
        options=["gpt-4o-mini", "gpt-4o"],
        index=0,
    )
    top_k = st.slider("Top-K Retrieved Chunks", min_value=1, max_value=10, value=5)
    chunk_size = st.slider("Chunk Size (chars)", min_value=400, max_value=1500, value=850, step=50)
    chunk_overlap = st.slider("Chunk Overlap (chars)", min_value=50, max_value=300, value=150, step=25)
    temperature = st.slider("Temperature", min_value=0.0, max_value=0.7, value=0.1, step=0.05)

    st.divider()
    st.subheader("Document Ingestion")
    uploaded_files = st.file_uploader(
        "Upload PDF, TXT, or Markdown files",
        type=["pdf", "txt", "md"],
        accept_multiple_files=True,
    )

    col_build, col_clear = st.columns(2)
    with col_build:
        build_clicked = st.button("Build Index", type="primary", use_container_width=True)
    with col_clear:
        clear_clicked = st.button("Reset", use_container_width=True)

if clear_clicked:
    st.session_state.retriever = None
    st.session_state.indexed_files = []
    st.session_state.chunk_count = 0
    st.session_state.messages = []
    st.session_state.last_latency_ms = None
    st.session_state.last_tokens = None
    st.rerun()

api_key = resolve_api_key(api_key_input)

if build_clicked:
    if not api_key:
        st.error("An OpenAI API key is required to generate embeddings.")
    elif not uploaded_files:
        st.warning("Upload at least one PDF, TXT, or Markdown document before building the index.")
    else:
        with st.spinner("Chunking documents and building FAISS vector index..."):
            try:
                chunks = load_and_chunk_files(
                    uploaded_files,
                    chunk_size=chunk_size,
                    overlap=chunk_overlap,
                )
                if not chunks:
                    st.error("No extractable text was found in the uploaded files.")
                else:
                    client = OpenAI(api_key=api_key)
                    retriever = VectorRetriever(client=client, embedding_model=embedding_model)
                    retriever.build_index(chunks)
                    st.session_state.retriever = retriever
                    st.session_state.indexed_files = [f.name for f in uploaded_files]
                    st.session_state.chunk_count = len(chunks)
                    st.session_state.messages = []
                    st.success(
                        f"Indexed {len(uploaded_files)} document(s) into {len(chunks)} chunks."
                    )
            except OpenAIError as exc:
                st.error(f"OpenAI API error during indexing: {exc}")
            except Exception as exc:
                st.error(f"Failed to index documents: {exc}")

st.markdown(
    """
    <div class="enterprise-header">
        <div class="enterprise-title">Document Intelligence Workspace</div>
        <p class="enterprise-subtitle">
            Retrieval-augmented question answering with verifiable page-level citations and latency telemetry.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

latency_display = (
    f"{st.session_state.last_latency_ms} ms"
    if st.session_state.last_latency_ms is not None
    else "--"
)
tokens_display = (
    str(st.session_state.last_tokens)
    if st.session_state.last_tokens is not None
    else "--"
)

st.markdown(
    f"""
    <div class="metric-grid">
        <div class="metric-card">
            <div class="metric-label">Indexed Documents</div>
            <div class="metric-value">{len(st.session_state.indexed_files)}</div>
        </div>
        <div class="metric-card">
            <div class="metric-label">Vector Chunks</div>
            <div class="metric-value">{st.session_state.chunk_count}</div>
        </div>
        <div class="metric-card">
            <div class="metric-label">Last Query Latency</div>
            <div class="metric-value">{latency_display}</div>
        </div>
        <div class="metric-card">
            <div class="metric-label">Last Query Tokens</div>
            <div class="metric-value">{tokens_display}</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if st.session_state.indexed_files:
    st.caption("Active corpus: " + ", ".join(st.session_state.indexed_files))
else:
    st.info("Upload documents in the sidebar and click Build Index to begin.")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant":
            render_citations(
                message.get("citations", []),
                message.get("telemetry"),
            )

query = st.chat_input("Ask a question about your indexed documents...")

if query:
    if not api_key:
        st.error("Please provide an OpenAI API key in the sidebar or environment.")
    elif st.session_state.retriever is None:
        st.warning("Build the document index before submitting a query.")
    else:
        st.session_state.messages.append({"role": "user", "content": query})
        with st.chat_message("user"):
            st.markdown(query)

        with st.chat_message("assistant"):
            start_time = time.perf_counter()
            try:
                retrieved_chunks = st.session_state.retriever.retrieve(query, top_k=top_k)
                if not retrieved_chunks:
                    answer_text = "No relevant excerpts were retrieved from the indexed documents."
                    telemetry = {
                        "latency_ms": int((time.perf_counter() - start_time) * 1000),
                        "chunks_used": 0,
                        "total_tokens": None,
                    }
                    citations: List[Dict[str, Any]] = []
                else:
                    client = OpenAI(api_key=api_key)
                    prompt = build_grounded_prompt(query, retrieved_chunks)
                    completion = client.chat.completions.create(
                        model=chat_model,
                        temperature=temperature,
                        messages=[
                            {
                                "role": "system",
                                "content": (
                                    "You are a precise enterprise document analyst. "
                                    "Answer strictly based on the provided excerpts and cite sources inline."
                                ),
                            },
                            {"role": "user", "content": prompt},
                        ],
                    )
                    answer_text = completion.choices[0].message.content or ""
                    elapsed_ms = int((time.perf_counter() - start_time) * 1000)
                    total_tokens = (
                        completion.usage.total_tokens
                        if getattr(completion, "usage", None) is not None
                        else None
                    )
                    st.session_state.last_latency_ms = elapsed_ms
                    st.session_state.last_tokens = total_tokens
                    telemetry = {
                        "latency_ms": elapsed_ms,
                        "chunks_used": len(retrieved_chunks),
                        "total_tokens": total_tokens,
                    }
                    citations = retrieved_chunks

                st.markdown(answer_text)
                render_citations(citations, telemetry)
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": answer_text,
                        "citations": citations,
                        "telemetry": telemetry,
                    }
                )
            except OpenAIError as exc:
                st.error(f"OpenAI API error during generation: {exc}")
            except Exception as exc:
                st.error(f"Error processing query: {exc}")
