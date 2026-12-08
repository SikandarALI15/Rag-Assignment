# Chat with your documents: an end-to-end RAG pipeline

**Live app:** _add your Streamlit link here_

A web app that answers questions about files you upload (PDF, DOCX, TXT, MD). It uses
Retrieval-Augmented Generation (RAG): it first finds the passages that match the question,
then asks a language model to answer from those passages only. Every answer shows its sources.

## How it works

```mermaid
flowchart LR
    A[Files] --> B[Load text] --> C[Split into chunks] --> D[Embed chunks] --> E[(FAISS index)]
    Q[Question] --> R[Rewrite for search] --> F[Embed question] --> E
    E --> G[Closest chunks] --> H[LLM] --> I[Answer with sources]
```

| Step | File | What it does |
|---|---|---|
| 1. Load | `rag/loader.py` | Reads the text of each page and repairs PDF line breaks |
| 2. Chunk | `rag/chunker.py` | Packs whole sentences into chunks of up to 400 characters, with up to 100 characters of overlap |
| 3. Embed | `rag/embedder.py` | Turns each chunk into 384 numbers with `BAAI/bge-small-en-v1.5`, running on the CPU |
| 4. Store and retrieve | `rag/store.py` | Keeps the vectors in FAISS and finds the 5 closest chunks by cosine similarity |
| 5. Generate | `rag/generator.py` | Sends the chunks and the question to `openai/gpt-oss-120b` on Groq and streams the answer |
| 6. Evaluate | `evaluate.py` | Measures how often retrieval finds the correct page |

`rag/pipeline.py` connects steps 1 to 4, and `app.py` is the Streamlit interface.

### Why RAG?

A language model does not know what is in your private files, and it may invent an answer.
RAG gives it the relevant text at question time, so there is no training, new files work
at once, and the reader can check each answer against its source.

### How the app avoids made-up answers

- If the best chunk scores below the minimum similarity (0.50), the LLM is not asked to answer.
- The prompt tells the LLM to use only the passages, to cite them, and to say when the answer is missing.
- Without an API key, or when the free limit is used up, the app quotes the closest passages instead.

## Run it on your computer

Python 3.11 or newer is required.

```
pip install -r requirements.txt
streamlit run app.py
```

The first run downloads the embedding model (about 70 MB). For written answers, create a free
key at <https://console.groq.com/keys> and paste it in the sidebar, or copy
`.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and put the key there.

## Deploy it on Streamlit Community Cloud

1. Upload this folder to a GitHub repository. Do not upload `secrets.toml`.
2. Sign in at <https://share.streamlit.io> with GitHub and click **Create app**.
3. Choose the repository and set the main file to `app.py`.
4. Open **Advanced settings**, choose Python 3.12, and add this under **Secrets**:

   ```toml
   GROQ_API_KEY = "your-key-here"
   ```

5. Click **Deploy**. The address of the app is the live link.

## Retrieval results

`python evaluate.py` asks 24 questions about the sample handbook (8 pages) and checks whether
the correct page is found. Most questions use different words from the document.

| Chunk size | Overlap | Chunks | Correct page is first | Correct page in top 5 | MRR |
|---:|---:|---:|---:|---:|---:|
| 300 | 50 | 33 | 96% | 100% | 0.98 |
| **400** | **100** | **27** | **92%** | **100%** | **0.94** |
| 500 | 100 | 20 | 75% | 96% | 0.84 |
| 800 | 150 | 15 | 67% | 100% | 0.80 |
| 1200 | 200 | 8 | 75% | 100% | 0.86 |

Small chunks worked best, because a large chunk mixes several topics in one vector. The app uses
400 characters: almost as accurate as 300, with more context for the LLM in each chunk.

The minimum similarity also comes from this test. The best score was 0.57 to 0.81 for the 24
questions and 0.40 to 0.55 for 8 unrelated ones, so 0.50 removes most unrelated questions
without rejecting real ones.

These numbers come from one short document, and the same questions were used to choose the
settings, so expect lower scores on other files. They measure retrieval, not the LLM's wording.

## Tests

```
pip install pytest
python -m pytest
```

## Limitations

- Scanned PDFs have no text layer and need OCR first.
- The embedding model is for English documents. With an API key, questions in other languages
  are translated to English before the search.
- The index is kept in memory, so files must be added again after the page is reloaded.
- With an API key, the question and the retrieved passages are sent to Groq. Do not use
  confidential files.

The sample handbook in `sample_data/` describes a made-up institute and was written for this demo.
