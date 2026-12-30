"""Find the passages that answer a question.

1. BM25 finds exact words and article numbers.
2. Dense search finds the same meaning in different words.
3. Reciprocal rank fusion merges the two ranked lists.
4. A cross-encoder reads question and passage together and sorts the best candidates again.
   An article that the question names ("C2.3.1") always comes first.
"""

import re
from dataclasses import dataclass

import numpy as np

from .chunk import Chunk
from .config import SEASON, settings
from .index import Index, load_models, tokenize

# BGE models are trained with this instruction in front of the question (not the passages).
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
MODES = ("bm25", "dense", "hybrid", "rerank")
ARTICLE_NUMBER = re.compile(r"\b[A-F]\d+(?:\.\d+)+\b", re.IGNORECASE)

# Fans and the FIA use different words. The official ones are added to the question.
GLOSSARY = {
    r"mgu-?k": "ERS-K",
    r"red[- ]flag\w*": "race suspended",
    r"engine (?:manufacturer|maker|supplier)s?": "PU Manufacturer",
    r"budget cap": "Cost Cap",
    r"drs|active aero\w*": "Driver Adjustable Bodywork",
    r"battery": "Energy Store",
    r"halo": "Secondary Roll Structure",
    r"track limits": "leave the track",
    r"jump(?:ed|ing|s)? (?:the )?start": "False Start",
    r"tyre warmers?": "tyre blankets",
    r"races|race weekends?": "Competitions",
    r"sprint weekends?": "Alternative Format Competition",
}


@dataclass
class Hit:
    chunk: Chunk
    score: float  # score of the last stage that ran
    bm25_rank: int | None = None
    dense_rank: int | None = None
    fused_rank: int | None = None
    named: bool = False  # the question asks for this article by its number


def fuse(rankings: list[list[int]], k: int = 60) -> list[tuple[int, float]]:
    """Reciprocal rank fusion: each list gives an item 1 / (k + rank) points.

    It uses ranks only, so BM25 scores (0 to 40) and cosine scores (0 to 1) never need rescaling.
    """
    points: dict[int, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            points[item] = points.get(item, 0.0) + 1.0 / (k + rank)
    return sorted(points.items(), key=lambda pair: -pair[1])


def season_of(question: str) -> int:
    """The PDFs also hold rules approved for later seasons. Use them only when asked."""
    years = [int(year) for year in re.findall(r"\b20\d\d\b", question)]
    return max([SEASON, *years])


def add_official_terms(question: str) -> str:
    """ "What does the halo weigh?" -> "What does the halo weigh? (Secondary Roll Structure)" """
    terms = [
        official
        for everyday, official in GLOSSARY.items()
        if re.search(rf"\b(?:{everyday})\b", question, re.IGNORECASE)
        and official.lower() not in question.lower()
    ]
    return f"{question} ({', '.join(terms)})" if terms else question


class Retriever:
    def __init__(self, index: Index, embedder, reranker):
        self.index = index
        self.embedder = embedder
        self.reranker = reranker

    @classmethod
    def load(cls) -> "Retriever":
        return cls(Index.load(), *load_models(local_files_only=True))

    def in_force(self, season: int) -> np.ndarray:
        """Which chunks apply in a season. A newer version of a rule replaces the older one."""
        rules = [c.label.removesuffix(f" ({c.year})") for c in self.index.chunks]
        newest: dict[str, int] = {}
        for rule, chunk in zip(rules, self.index.chunks, strict=True):
            if chunk.year <= season:
                newest[rule] = max(chunk.year, newest.get(rule, 0))
        return np.array(
            [newest.get(rule) == c.year for rule, c in zip(rules, self.index.chunks, strict=True)]
        )

    def bm25(self, question: str, allowed: np.ndarray) -> list[int]:
        scores = np.where(allowed, self.index.bm25.get_scores(tokenize(question)), 0.0)
        best = np.argsort(-scores, kind="stable")[: settings.candidates]
        return [int(i) for i in best if scores[i] > 0]

    def dense(self, question: str, allowed: np.ndarray) -> list[int]:
        vector = self.embedder.encode([QUERY_PREFIX + question], normalize_embeddings=True)
        # Ask for enough extra results that filtering cannot leave us short
        wanted = min(settings.candidates + int((~allowed).sum()), len(allowed))
        _, ids = self.index.vectors.search(np.asarray(vector, dtype="float32"), wanted)
        return [int(i) for i in ids[0] if allowed[i]][: settings.candidates]

    def named(self, question: str, allowed: np.ndarray) -> list[int]:
        """The chunks of every article that the question names by its number."""
        numbers = {number.upper() for number in ARTICLE_NUMBER.findall(question)}
        return [c.id for c in self.index.chunks if c.article in numbers and allowed[c.id]]

    def search(self, question: str, mode: str = "rerank", top_k: int | None = None) -> list[Hit]:
        top_k = top_k or settings.top_k
        question = add_official_terms(question)
        allowed = self.in_force(season_of(question))

        bm25 = self.bm25(question, allowed) if mode != "dense" else []
        dense = self.dense(question, allowed) if mode != "bm25" else []
        bm25_rank = {item: rank for rank, item in enumerate(bm25, start=1)}
        dense_rank = {item: rank for rank, item in enumerate(dense, start=1)}

        fused = fuse([bm25, dense], settings.rrf_k)
        hits = [
            Hit(self.index.chunks[i], score, bm25_rank.get(i), dense_rank.get(i), rank)
            for rank, (i, score) in enumerate(fused, start=1)
        ]
        if mode == "rerank" and hits:
            named = self.named(question, allowed)
            known = {hit.chunk.id: hit for hit in hits}
            first = [known.get(i) or Hit(self.index.chunks[i], 0.0) for i in named]
            for hit in first:
                hit.named = True
            hits = first + [hit for hit in hits if not hit.named][: settings.rerank_pool]
            scores = self.reranker.predict([(question, h.chunk.rerank_text) for h in hits])
            for hit, score in zip(hits, scores, strict=True):
                hit.score = float(score)
            hits.sort(key=lambda h: (not h.named, -h.score))
        return hits[:top_k]
