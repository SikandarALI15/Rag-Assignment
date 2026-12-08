"""Step 6 - Evaluate: measure how well retrieval works on the sample handbook.

Run with: python evaluate.py
"""

import json
from pathlib import Path

from rag.embedder import Embedder
from rag.pipeline import RAGPipeline

DATA = Path(__file__).parent / "sample_data"
TOP_K = 5


def main() -> None:
    questions = json.loads((DATA / "eval_questions.json").read_text(encoding="utf-8"))
    handbook = DATA / "student_handbook.pdf"
    pipeline = RAGPipeline(Embedder())

    print("chunk size | overlap | chunks | hit@1 | hit@5 |  MRR")
    for chunk_size, overlap in [(300, 50), (400, 100), (500, 100), (800, 150), (1200, 200)]:
        pipeline.index([(handbook.name, handbook.read_bytes())], chunk_size, overlap)
        ranks = []  # position of the first chunk from the correct page, or None
        for item in questions["answerable"]:
            pages = [r.chunk.page for r in pipeline.retrieve(item["question"], TOP_K)]
            ranks.append(pages.index(item["page"]) + 1 if item["page"] in pages else None)
        total = len(ranks)
        hit1 = sum(r == 1 for r in ranks) / total
        hit5 = sum(r is not None for r in ranks) / total
        mrr = sum(1 / r for r in ranks if r) / total
        print(f"{chunk_size:10} | {overlap:7} | {len(pipeline.chunks):6} | {hit1:5.0%} | {hit5:5.0%} | {mrr:.2f}")

    print("\nBest similarity score per question (default settings)")
    pipeline.index([(handbook.name, handbook.read_bytes())])
    related = [pipeline.retrieve(q["question"], 1)[0].score for q in questions["answerable"]]
    unrelated = [pipeline.retrieve(q, 1)[0].score for q in questions["unrelated"]]
    print(f"answerable: {min(related):.2f} to {max(related):.2f}")
    print(f"unrelated:  {min(unrelated):.2f} to {max(unrelated):.2f}")


if __name__ == "__main__":
    main()
