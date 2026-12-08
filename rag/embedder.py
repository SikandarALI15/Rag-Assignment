"""Step 3 - Embed: turn text into vectors with a small open-source model on the CPU."""

from collections.abc import Callable

import numpy as np
from fastembed import TextEmbedding

MODEL_NAME = "BAAI/bge-small-en-v1.5"  # 384 dimensions, about 70 MB, no API key needed


class Embedder:
    def __init__(self, model_name: str = MODEL_NAME):
        # The model is downloaded once. Set FASTEMBED_CACHE_PATH to choose the folder.
        self.model = TextEmbedding(model_name)

    def embed_texts(
        self, texts: list[str], on_progress: Callable[[float], None] | None = None
    ) -> np.ndarray:
        vectors = []
        for i, vector in enumerate(self.model.embed(texts, batch_size=32), start=1):
            vectors.append(vector)
            if on_progress:
                on_progress(i / len(texts))
        return _normalize(np.array(vectors))

    def embed_query(self, question: str) -> np.ndarray:
        return _normalize(np.array(list(self.model.query_embed(question))))


def _normalize(vectors: np.ndarray) -> np.ndarray:
    """Scale vectors to length 1, so that inner product equals cosine similarity."""
    return (vectors / np.linalg.norm(vectors, axis=1, keepdims=True)).astype("float32")
