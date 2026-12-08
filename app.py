"""Streamlit web app for the RAG pipeline. Run with: streamlit run app.py"""

import os
from pathlib import Path

import streamlit as st

st.set_page_config(page_title="Chat with your documents", page_icon="📚")
st.title("Chat with your documents")

# These libraries can take several seconds to load the first time. Importing them here,
# after the title, means the visitor sees a message and not an empty page.
with st.spinner("Starting the app. The first time can take up to a minute..."):
    from rag.embedder import MODEL_NAME, Embedder
    from rag.generator import MODELS, NOT_FOUND, GroqGenerator, LLMError, plain, quote_passages
    from rag.loader import SUPPORTED_TYPES, DocumentError
    from rag.pipeline import RAGPipeline

SAMPLE_FILE = Path(__file__).parent / "sample_data" / "student_handbook.pdf"
SAMPLE_QUESTIONS = [
    "How many books can I borrow from the library?",
    "What happens if my attendance is too low?",
    "How do I get my hostel deposit back?",
]


@st.cache_resource(show_spinner="Loading the embedding model (first run only)...")
def load_embedder() -> Embedder:
    return Embedder()


def get_saved_key() -> str:
    """Read the Groq key from Streamlit secrets or from an environment variable."""
    try:
        key = st.secrets.get("GROQ_API_KEY", "")
    except FileNotFoundError:  # there is no secrets.toml
        key = ""
    return key or os.getenv("GROQ_API_KEY", "")


def build_index(files: list[tuple[str, bytes]], chunk_size: int, overlap: int) -> None:
    pipeline = RAGPipeline(load_embedder())
    bar = st.progress(0.0, "Reading and embedding the documents...")
    try:
        pipeline.index(files, chunk_size, overlap, on_progress=bar.progress)
    except DocumentError as error:
        st.error(str(error))
        return
    finally:
        bar.empty()
    st.session_state.pipeline = pipeline
    st.session_state.messages = []
    st.rerun()


def document_controls(chunk_size: int, overlap: int) -> None:
    """Draw the upload box and the two buttons that build an index."""
    uploads = st.file_uploader(
        "Upload PDF, DOCX, TXT or MD files", type=SUPPORTED_TYPES, accept_multiple_files=True, key="uploads"
    )
    left, right = st.columns(2)
    process = left.button("Process my files", type="primary", width="stretch", disabled=not uploads)
    sample = right.button("Use the sample document", width="stretch")
    if process:
        build_index([(f.name, f.getvalue()) for f in uploads], chunk_size, overlap)
    if sample:
        build_index([(SAMPLE_FILE.name, SAMPLE_FILE.read_bytes())], chunk_size, overlap)


def escape(text: str) -> str:
    """Stop Streamlit from showing text between two $ signs as a formula."""
    return text.replace("$", r"\$")


def show_message(message: dict) -> None:
    """Draw the notice and the sources that belong to an answer."""
    if message.get("notice"):
        st.info(message["notice"])
    if message.get("sources"):
        with st.expander(f"Sources ({len(message['sources'])})"):
            for number, result in enumerate(message["sources"], 1):
                st.markdown(f"**[{number}] {escape(plain(result.chunk.label))}** · similarity {result.score:.2f}")
                st.caption(escape(plain(result.chunk.text)))


def answer(question: str, history: list[dict], llm: GroqGenerator | None, top_k: int, min_score: float) -> dict:
    """Run retrieval and generation for one question and draw the answer as it arrives."""
    pipeline: RAGPipeline = st.session_state.pipeline
    notice = None if llm else (
        "These are the closest passages. For a written answer, add a free Groq API key in the sidebar "
        "(the arrows at the top left)."
    )
    query = question

    if llm:
        try:
            with st.spinner("Understanding the question..."):
                query = llm.rewrite_question(question, history)
        except LLMError as error:
            llm, notice = None, f"{error} These are the closest passages instead."

    with st.spinner("Searching the documents..."):
        results = pipeline.retrieve(query, top_k, min_score)

    box = st.empty()
    text = ""
    if not results:
        text, notice = NOT_FOUND, None
    elif llm:
        try:
            for part in llm.stream_answer(question, query, results):
                text += part
                box.markdown(escape(text))
        except LLMError as error:
            text, notice = "", f"{error} These are the closest passages instead."
    if not text:
        text = quote_passages(results)
    box.markdown(escape(text))

    message = {
        "role": "assistant",
        "content": text,
        "notice": notice,
        "sources": [] if NOT_FOUND in text else results,
    }
    show_message(message)
    return message


# ---------------------------------------------------------------- Sidebar
with st.sidebar:
    st.header("Language model")
    api_key = get_saved_key()
    if api_key:
        st.success("Groq API key is set.")
    else:
        api_key = st.text_input(
            "Groq API key",
            type="password",
            help="Free from console.groq.com/keys. Without it the app still finds the right passages.",
        ).strip()
    model = st.selectbox("Model", MODELS)

    st.header("Search settings")
    top_k = st.slider("Chunks to retrieve", 1, 10, 5)
    min_score = st.slider(
        "Minimum similarity",
        0.0,
        1.0,
        0.5,
        0.05,
        help="If the best chunk scores lower than this, the app says the answer was not found.",
    )
    chunk_size = st.slider("Chunk size (characters)", 300, 1500, 400, 100)
    overlap = st.slider("Chunk overlap (characters)", 0, 250, 100, 50)
    st.caption("Chunk size and overlap apply the next time you process files.")

# ---------------------------------------------------------------- Main page
pipeline: RAGPipeline | None = st.session_state.get("pipeline")
if not pipeline:
    st.write(
        "Ask questions about your own files. Answers come only from the documents you add, "
        "and each one shows the passages it used."
    )
    document_controls(chunk_size, overlap)
    st.caption("No file at hand? The sample document is a made-up student handbook.")
    st.stop()

chunks = pipeline.chunks
files = list(dict.fromkeys(c.source for c in chunks))
with st.expander(f"Documents: {escape(plain(', '.join(files)))} (chunks: {len(chunks)})"):
    document_controls(chunk_size, overlap)
    st.caption(f"Embedding model: {MODEL_NAME} · Vector store: FAISS (cosine similarity)")
    st.dataframe(
        [{"File": c.source, "Page": c.page, "Characters": len(c.text), "Text": c.text} for c in chunks],
        hide_index=True,
    )

messages: list[dict] = st.session_state.messages
for message in messages:
    with st.chat_message(message["role"]):
        st.markdown(escape(message["content"]))
        show_message(message)

question = st.chat_input("Ask a question about the documents")

if not messages and files == [SAMPLE_FILE.name]:
    suggestions = st.empty()
    with suggestions.container():
        st.write("Try one of these:")
        for sample in SAMPLE_QUESTIONS:
            if st.button(sample):
                question = sample
    if question:
        suggestions.empty()

if question:
    with st.chat_message("user"):
        st.markdown(escape(question))
    with st.chat_message("assistant"):
        llm = GroqGenerator(api_key, model) if api_key else None
        reply = answer(question, messages, llm, top_k, min_score)
    messages += [{"role": "user", "content": question}, reply]

if messages and st.button("Clear chat"):
    st.session_state.messages = []
    st.rerun()
