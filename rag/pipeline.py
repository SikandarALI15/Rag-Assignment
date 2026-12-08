"""Connects the steps: load -> chunk -> embed -> store -> retrieve."""

from collections.abc import Callable

from .chunker import Chunk, chunk_pages
from .embedder import Embedder
from .loader import load_document
from .store import SearchResult, VectorStore


class RAGPipeline:
    def __init__(self, embedder: Embedder):
        self.embedder = embedder
        self.store: VectorStore | None = None

    @property
    def chunks(self) -> list[Chunk]:
        return self.store.chunks if self.store else []

    def index(
        self,
        files: list[tuple[str, bytes]],
        chunk_size: int = 400,
        overlap: int = 100,
        on_progress: Callable[[float], None] | None = None,
    ) -> None:
        """Build a new index from (file name, file bytes) pairs, replacing the old one."""
        pages = [page for name, data in files for page in load_document(name, data)]
        chunks = chunk_pages(pages, chunk_size, overlap)
        vectors = self.embedder.embed_texts([c.text for c in chunks], on_progress)
        self.store = VectorStore(chunks, vectors)

    def retrieve(self, question: str, top_k: int = 5, min_score: float = 0.0) -> list[SearchResult]:
        """Return the closest chunks, or nothing if even the best one is below `min_score`."""
        if not self.store:
            return []
        results = self.store.search(self.embedder.embed_query(question), top_k)
        return results if results and results[0].score >= min_score else []
