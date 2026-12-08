"""Step 2 - Chunk: split pages into small overlapping pieces on sentence boundaries."""

import re
from dataclasses import dataclass

from .loader import Page


@dataclass
class Chunk:
    source: str
    page: int | None
    text: str

    @property
    def label(self) -> str:
        return f"{self.source}, page {self.page}" if self.page else self.source


# A full stop after one of these does not end a sentence ("Rs. 500", "Dr. Khan").
ABBREVIATIONS = ["Rs", "Dr", "Mr", "Mrs", "Ms", "Prof", "No", "Fig", "vs", "e.g", "i.e"]
SENTENCE_END = re.compile(
    "".join(rf"(?<!\b{re.escape(a)}\.)" for a in ABBREVIATIONS) + r"(?<=[.!?۔؟])\s+"
)


def split_sentences(text: str) -> list[str]:
    """Split after . ! ? (and the Urdu full stop) when followed by a space."""
    return [s for s in SENTENCE_END.split(text) if s]


def _split_long(sentence: str, limit: int) -> list[str]:
    """Break a sentence that is longer than one chunk, between words where possible."""
    pieces = []
    while len(sentence) > limit:
        cut = sentence.rfind(" ", 1, limit + 1)
        cut = cut if cut > 0 else limit
        pieces.append(sentence[:cut].strip())
        sentence = sentence[cut:].strip()
    return pieces + [sentence] if sentence else pieces


def chunk_pages(pages: list[Page], chunk_size: int = 400, overlap: int = 100) -> list[Chunk]:
    """Pack sentences into chunks of at most `chunk_size` characters.

    The last sentences of a chunk (up to `overlap` characters) are repeated at the
    start of the next one, so an idea that crosses a boundary is not lost.
    Chunks never cross a page, which keeps the page number in citations exact.
    """
    if not 0 <= overlap < chunk_size:
        raise ValueError("overlap must be zero or more, and smaller than chunk_size")

    chunks = []
    for page in pages:
        sentences = [p for s in split_sentences(page.text) for p in _split_long(s, chunk_size)]
        current: list[str] = []
        for sentence in sentences:
            if current and len(" ".join([*current, sentence])) > chunk_size:
                chunks.append(Chunk(page.source, page.number, " ".join(current)))
                # Keep a tail that fits both the overlap and the next chunk.
                while current and (
                    len(" ".join(current)) > overlap
                    or len(" ".join([*current, sentence])) > chunk_size
                ):
                    current.pop(0)
            current.append(sentence)
        if current:
            chunks.append(Chunk(page.source, page.number, " ".join(current)))
    return chunks
