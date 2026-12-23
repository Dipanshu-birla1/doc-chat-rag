from typing import Any, Dict, List, Optional

import faiss
import numpy as np
from openai import OpenAI


EMBEDDING_MODEL = "text-embedding-3-small"


class VectorRetriever:
    def __init__(self, client: OpenAI, embedding_model: str = EMBEDDING_MODEL) -> None:
        self.client = client
        self.embedding_model = embedding_model
        self.index: Optional[faiss.IndexFlatIP] = None
        self.chunks: List[Dict[str, Any]] = []

    def _embed_texts(self, texts: List[str]) -> np.ndarray:
        response = self.client.embeddings.create(
            model=self.embedding_model,
            input=texts,
        )
        vectors = np.array([item.embedding for item in response.data], dtype="float32")
        faiss.normalize_L2(vectors)
        return vectors

    def build_index(self, chunks: List[Dict[str, Any]], batch_size: int = 100) -> None:
        if not chunks:
            self.index = None
            self.chunks = []
            return

        all_vectors: List[np.ndarray] = []
        for i in range(0, len(chunks), batch_size):
            batch_texts = [c["text"] for c in chunks[i : i + batch_size]]
            all_vectors.append(self._embed_texts(batch_texts))

        matrix = np.vstack(all_vectors)
        dim = matrix.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(matrix)
        self.chunks = chunks

    def retrieve(self, query: str, top_k: int = 4) -> List[Dict[str, Any]]:
        if self.index is None or not self.chunks:
            return []

        query_vector = self._embed_texts([query])
        k = min(top_k, len(self.chunks))
        scores, indices = self.index.search(query_vector, k)

        results: List[Dict[str, Any]] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            chunk = self.chunks[idx]
            results.append(
                {
                    "text": chunk["text"],
                    "source": chunk["source"],
                    "page": chunk["page"],
                    "score": float(score),
                }
            )
        return results
