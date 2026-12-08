"""Step 4 - Store and retrieve: keep vectors in FAISS and find the closest chunks."""

from dataclasses import dataclass

import faiss
import numpy as np

from .chunker import Chunk


@dataclass
class SearchResult:
    chunk: Chunk
    score: float  # cosine similarity: higher means closer in meaning


class VectorStore:
    def __init__(self, chunks: list[Chunk], vectors: np.ndarray):
        self.chunks = chunks
        self.index = faiss.IndexFlatIP(vectors.shape[1])  # exact inner-product search
        self.index.add(vectors)

    def search(self, query_vector: np.ndarray, top_k: int) -> list[SearchResult]:
        scores, ids = self.index.search(query_vector, min(top_k, len(self.chunks)))
        return [SearchResult(self.chunks[i], float(s)) for s, i in zip(scores[0], ids[0])]
