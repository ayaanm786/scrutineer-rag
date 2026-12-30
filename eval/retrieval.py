"""How often does each search method find the right article?

python -m eval.retrieval               compare BM25, dense, hybrid and hybrid + reranker
python -m eval.retrieval --split dev   the same on the questions used for choosing settings
python -m eval.retrieval --scores      best reranker score per dev question, to choose MIN_SCORE
"""

import argparse
import time

from scrutineer.config import SEASON
from scrutineer.retrieve import MODES, Retriever

from .common import load_questions, save

DEPTH = 10


def rank_of_answer(hits, question: dict) -> int | None:
    """Position of the first chunk from the right article (and the right season)."""
    year = question.get("year", SEASON)
    for rank, hit in enumerate(hits, start=1):
        if hit.chunk.article == question["article"] and hit.chunk.year == year:
            return rank
    return None


def compare_modes(retriever: Retriever, split: str) -> None:
    questions = [q for q in load_questions(split) if q["article"]]
    print(f"{len(questions)} answerable questions, {split} split\n")
    print("| Method | Hit@1 | Hit@5 | MRR@10 | Median time |")
    print("|---|---|---|---|---|")
    report = {}
    for mode in MODES:
        ranks, times = [], []
        for question in questions:
            started = time.perf_counter()
            hits = retriever.search(question["question"], mode=mode, top_k=DEPTH)
            times.append((time.perf_counter() - started) * 1000)
            ranks.append(rank_of_answer(hits, question))
        n = len(ranks)
        row = {
            "hit@1": sum(r == 1 for r in ranks) / n,
            "hit@5": sum(r is not None and r <= 5 for r in ranks) / n,
            "mrr@10": sum(1 / r for r in ranks if r) / n,
            "median_ms": round(sorted(times)[n // 2]),
            "missed_in_top_5": [
                q["question"] for q, r in zip(questions, ranks, strict=True) if not r or r > 5
            ],
        }
        report[mode] = row
        print(
            f"| {mode} | {row['hit@1']:.0%} | {row['hit@5']:.0%} "
            f"| {row['mrr@10']:.2f} | {row['median_ms']} ms |"
        )
    save(f"retrieval_{split}", {"questions": len(questions), "modes": report})


def show_scores(retriever: Retriever) -> None:
    rows = []
    for question in load_questions("dev"):
        best = retriever.search(question["question"], top_k=1)[0]
        rows.append((best.score, bool(question["article"]), question["question"]))
    for score, answerable, text in sorted(rows):
        print(f"{score:8.3f}  {'answerable  ' if answerable else 'UNANSWERABLE'}  {text}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("dev", "test"), default="test")
    parser.add_argument("--scores", action="store_true")
    args = parser.parse_args()
    loaded = Retriever.load()
    loaded.search("warm up")  # the first call is slower and would distort the timings
    if args.scores:
        show_scores(loaded)
    else:
        compare_modes(loaded, args.split)
