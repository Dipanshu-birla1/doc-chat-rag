import os
from typing import Dict, List

import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI, OpenAIError

from ingest import load_and_chunk_files
from retriever import VectorRetriever


load_dotenv()

st.set_page_config(
    page_title="Chat With Your Documents",
    layout="wide",
)

st.markdown(
    """
    <style>
    header[data-testid="stHeader"] {display: none;}
    div[data-testid="stToolbar"] {display: none;}
    footer {display: none;}
    .block-container {padding-top: 2rem; padding-bottom: 2rem;}
    </style>
    """,
    unsafe_allow_html=True,
)

SYSTEM_PROMPT = (
    "You are a precise document assistant. Answer the user's question using ONLY "
    "the provided document context. Cite every factual claim inline using the format "
    "[source, p.X] where source is the filename and X is the page number. "
    "If the answer cannot be found in the uploaded documents, state clearly that "
    "the provided documents do not contain enough information to answer."
)


def get_openai_client() -> OpenAI:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY is not set. Add it to your .env file.")
    return OpenAI(api_key=api_key)


def format_context(results: List[Dict]) -> str:
    blocks = []
    for item in results:
        header = f"[{item['source']}, p.{item['page']}]"
        blocks.append(f"{header}\n{item['text']}")
    return "\n\n---\n\n".join(blocks)


if "messages" not in st.session_state:
    st.session_state.messages = []

if "retriever" not in st.session_state:
    st.session_state.retriever = None

if "indexed_count" not in st.session_state:
    st.session_state.indexed_count = 0


with st.sidebar:
    st.header("Documents")
    uploaded_files = st.file_uploader(
        "Upload PDF, TXT, or MD files",
        type=["pdf", "txt", "md"],
        accept_multiple_files=True,
    )
    index_clicked = st.button("Index documents", use_container_width=True)

    st.divider()
    model_name = st.selectbox("Model", ["gpt-4o-mini", "gpt-4o"], index=0)
    top_k = st.slider("Top-K", min_value=2, max_value=6, value=4, step=1)
    clear_clicked = st.button("Clear", use_container_width=True)

    if clear_clicked:
        st.session_state.messages = []
        st.session_state.retriever = None
        st.session_state.indexed_count = 0
        st.rerun()

    if index_clicked:
        if not uploaded_files:
            st.warning("Upload at least one PDF, TXT, or MD file first.")
        else:
            try:
                client = get_openai_client()
                with st.spinner("Chunking and indexing documents..."):
                    chunks = load_and_chunk_files(uploaded_files)
                    if not chunks:
                        st.warning("No readable text found in the uploaded files.")
                    else:
                        retriever = VectorRetriever(client=client)
                        retriever.build_index(chunks)
                        st.session_state.retriever = retriever
                        st.session_state.indexed_count = len(chunks)
                        st.success(f"Indexed {len(chunks)} chunks.")
            except ValueError as err:
                st.error(str(err))
            except OpenAIError as err:
                st.error(f"OpenAI API error: {err}")
            except Exception as err:
                st.error(f"Failed to index documents: {err}")


st.title("Chat With Your Documents")

if st.session_state.indexed_count > 0:
    st.caption(f"Index ready: {st.session_state.indexed_count} chunks loaded.")
else:
    st.caption("Upload documents in the sidebar and click Index documents to begin.")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("sources"):
            with st.expander("Sources"):
                for src in msg["sources"]:
                    st.markdown(
                        f"**{src['source']} (p.{src['page']})** - score: `{src['score']:.4f}`"
                    )
                    st.write(src["text"])

prompt = st.chat_input("Ask a question about your documents...")
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        if st.session_state.retriever is None:
            reply = "Please upload and index at least one document before asking questions."
            st.info(reply)
            st.session_state.messages.append({"role": "assistant", "content": reply})
        else:
            try:
                client = get_openai_client()
                results = st.session_state.retriever.retrieve(prompt, top_k=top_k)
                context = format_context(results)

                completion = client.chat.completions.create(
                    model=model_name,
                    temperature=0.2,
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {
                            "role": "user",
                            "content": f"Context:\n{context}\n\nQuestion:\n{prompt}",
                        },
                    ],
                )
                reply = completion.choices[0].message.content or ""
                st.markdown(reply)

                if results:
                    with st.expander("Sources"):
                        for src in results:
                            st.markdown(
                                f"**{src['source']} (p.{src['page']})** - score: `{src['score']:.4f}`"
                            )
                            st.write(src["text"])

                st.session_state.messages.append(
                    {"role": "assistant", "content": reply, "sources": results}
                )
            except ValueError as err:
                st.error(str(err))
            except OpenAIError as err:
                st.error(f"OpenAI API error: {err}")
            except Exception as err:
                st.error(f"Unexpected error: {err}")
