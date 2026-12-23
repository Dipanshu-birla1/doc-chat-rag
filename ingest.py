from io import BytesIO
from typing import Any, Dict, List

from pypdf import PdfReader


def chunk_text(
    text: str,
    source: str,
    page: int,
    chunk_size: int = 850,
    overlap: int = 150,
) -> List[Dict[str, Any]]:
    text = " ".join(text.split())
    if not text:
        return []

    chunks: List[Dict[str, Any]] = []
    start = 0
    step = max(chunk_size - overlap, 1)

    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(
                {
                    "text": chunk,
                    "source": source,
                    "page": page,
                }
            )
        if end >= len(text):
            break
        start += step

    return chunks


def load_and_chunk_files(
    uploaded_files: List[Any],
    chunk_size: int = 850,
    overlap: int = 150,
) -> List[Dict[str, Any]]:
    all_chunks: List[Dict[str, Any]] = []

    for uploaded_file in uploaded_files:
        filename = uploaded_file.name
        lower_name = filename.lower()
        raw_bytes = uploaded_file.getvalue()

        if lower_name.endswith(".pdf"):
            reader = PdfReader(BytesIO(raw_bytes))
            for page_num, page in enumerate(reader.pages, start=1):
                page_text = page.extract_text() or ""
                all_chunks.extend(
                    chunk_text(
                        page_text,
                        source=filename,
                        page=page_num,
                        chunk_size=chunk_size,
                        overlap=overlap,
                    )
                )
        elif lower_name.endswith((".txt", ".md")):
            text = raw_bytes.decode("utf-8", errors="replace")
            all_chunks.extend(
                chunk_text(
                    text,
                    source=filename,
                    page=1,
                    chunk_size=chunk_size,
                    overlap=overlap,
                )
            )

    return all_chunks
