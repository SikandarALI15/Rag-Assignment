"""Fast tests that need no API key and no model download. Run with: python -m pytest"""

import io

import numpy as np
import pytest
from docx import Document
from pypdf import PdfWriter

from rag.chunker import Chunk, chunk_pages, split_sentences
from rag.generator import build_context, quote_passages
from rag.loader import DocumentError, Page, clean_text, load_document
from rag.pipeline import RAGPipeline
from rag.store import SearchResult

VOCABULARY = ["library", "books", "hostel", "rent", "bus"]


class FakeEmbedder:
    """Counts a few known words, so similarity is easy to predict."""

    def embed_texts(self, texts, on_progress=None):
        counts = np.array([[t.lower().count(w) for w in VOCABULARY] + [0.1] for t in texts], "float32")
        return counts / np.linalg.norm(counts, axis=1, keepdims=True)

    def embed_query(self, question):
        return self.embed_texts([question])


def make_docx() -> bytes:
    document = Document()
    document.add_paragraph("Before the table.")
    table = document.add_table(rows=1, cols=2)
    table.cell(0, 0).text, table.cell(0, 1).text = "Bus pass", "Rs. 22,000"
    document.add_paragraph("After the table.")
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def make_pdf(password: str | None = None) -> bytes:
    writer = PdfWriter()
    writer.add_blank_page(200, 200)
    if password:
        writer.encrypt(password, algorithm="RC4-128")
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


def test_clean_text_repairs_pdf_line_breaks():
    assert clean_text("infor-\nmation  retrieval\nworks") == "information retrieval works"


def test_docx_keeps_tables_in_order():
    text = load_document("a.docx", make_docx())[0].text
    assert text.index("Before") < text.index("Bus pass | Rs. 22,000") < text.index("After")


@pytest.mark.parametrize(
    ("name", "data", "message"),
    [
        ("a.exe", b"x", "not supported"),
        ("a.pdf", b"this is not a pdf", "damaged"),
        ("a.docx", b"this is not a docx", "damaged"),
        ("a.txt", b"  \n ", "no text found"),
        ("scan.pdf", make_pdf(), "no text found"),
        ("locked.pdf", make_pdf("secret"), "password protected"),
    ],
)
def test_bad_files_give_a_clear_message(name, data, message):
    with pytest.raises(DocumentError, match=message):
        load_document(name, data)


@pytest.mark.parametrize(("size", "overlap"), [(60, 0), (60, 30), (100, 99), (300, 150)])
def test_chunks_respect_size_and_lose_nothing(size, overlap):
    sentences = [f"Sentence number {i} has {'many ' * (i % 12)}words." for i in range(40)]
    chunks = chunk_pages([Page("a.txt", None, " ".join(sentences))], size, overlap)
    assert all(len(c.text) <= size for c in chunks)
    joined = " ".join(c.text for c in chunks)
    assert all(f"number {i} " in joined for i in range(40))


def test_overlap_repeats_the_last_sentence():
    chunks = chunk_pages([Page("a.txt", None, "One one one. Two two two. Three three.")], 26, 13)
    assert [c.text for c in chunks] == ["One one one. Two two two.", "Two two two. Three three."]


def test_abbreviations_do_not_end_a_sentence():
    text = "The fine is Rs. 20 per day. Ask Dr. Khan, e.g. by email. Is the answer no? No."
    assert split_sentences(text) == [
        "The fine is Rs. 20 per day.",
        "Ask Dr. Khan, e.g. by email.",
        "Is the answer no?",
        "No.",
    ]


def test_text_without_spaces_is_still_split():
    chunks = chunk_pages([Page("a.txt", None, "x" * 250)], 100, 20)
    assert "".join(c.text for c in chunks) == "x" * 250


def test_retrieve_finds_the_right_file_and_rejects_unrelated_questions():
    pipeline = RAGPipeline(FakeEmbedder())
    pipeline.index([("library.txt", b"The library lends books."), ("hostel.txt", b"The hostel rent is due.")])
    results = pipeline.retrieve("What is the hostel rent?", top_k=2, min_score=0.5)
    assert results[0].chunk.source == "hostel.txt"
    assert pipeline.retrieve("Is there a bus?", min_score=0.5) == []


def test_context_and_quotes_use_the_same_source_numbers():
    chunks = [Chunk("a.pdf", 3, "First fact."), Chunk("b.txt", None, "Second fact.")]
    results = [SearchResult(chunk, 0.9) for chunk in chunks]
    assert build_context(results) == "[1] (a.pdf, page 3)\nFirst fact.\n\n[2] (b.txt)\nSecond fact."
    assert quote_passages(results) == r"> First fact\. [1]" + "\n\n" + r"> Second fact\. [2]"


def test_failed_indexing_keeps_the_old_index():
    pipeline = RAGPipeline(FakeEmbedder())
    pipeline.index([("a.txt", b"The library lends books.")])
    with pytest.raises(DocumentError):
        pipeline.index([("b.pdf", b"broken")])
    assert pipeline.chunks[0].source == "a.txt"
