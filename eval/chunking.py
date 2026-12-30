"""Does splitting by article beat the usual fixed-size windows?

The baseline is what most tutorials do: raw page text, cut every 200 words with 40 words overlap.
Both versions use the same models and the same search. A question counts as found when one of the
top 5 chunks contains the sentence that answers it (the "evidence" in questions.jsonl).

python -m eval.chunking        takes a few minutes, because it embeds the baseline first
"""

import faiss
import pymupdf

from scrutineer.chunk import Chunk
from scrutineer.config import SEASON, SECTIONS, pdf_path
from scrutineer.index import Index, embed_passages
from scrutineer.retrieve import Retriever

from .common import load_questions, percent, save

SIZE, OVERLAP = 200, 40


def fixed_size_chunks() -> list[Chunk]:
    chunks = []
    for section in SECTIONS:
        with pymupdf.open(pdf_path(section)) as doc:
            words = " ".join(page.get_text() for page in doc).split()
        for start in range(0, len(words), SIZE - OVERLAP):
            text = " ".join(words[start : start + SIZE])
            chunks.append(Chunk(len(chunks), "", "", section, SEASON, "", text, [[1, 0, 0]]))
    return chunks


def evidence_found(retriever: Retriever, mode: str, question: dict) -> bool:
    hits = retriever.search(question["question"], mode=mode, top_k=5)
    # Our chunks hold labelled tables, the baseline holds plain ones. Either quote counts.
    quotes = [question["evidence"], question.get("plain_evidence", question["evidence"])]
    texts = [" ".join(hit.chunk.text.split()) for hit in hits]
    return any(quote in text for quote in quotes for text in texts)


if __name__ == "__main__":
    ours = Retriever.load()
    chunks = fixed_size_chunks()
    vectors = embed_passages(ours.embedder, [c.text for c in chunks])
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    baseline = Retriever(Index(chunks, index), ours.embedder, ours.reranker)

    questions = [q for q in load_questions("test") if q["article"]]
    report = {"questions": len(questions), "fixed_chunks": len(chunks), "evidence_in_top_5": {}}
    print("| Chunking | dense only | hybrid + reranker |")
    print("|---|---|---|")
    for name, retriever in (("Fixed 200-word windows", baseline), ("One chunk per article", ours)):
        found = {
            mode: sum(evidence_found(retriever, mode, q) for q in questions)
            for mode in ("dense", "rerank")
        }
        report["evidence_in_top_5"][name] = found
        cells = " | ".join(percent(found[mode], len(questions)) for mode in ("dense", "rerank"))
        print(f"| {name} | {cells} |")
    save("chunking", report)
