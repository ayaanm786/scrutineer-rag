"""The whole pipeline: question -> passages -> refuse or answer -> check the answer."""

import time
from collections.abc import Callable, Iterator

from .check import check_answer
from .config import SECTIONS, settings
from .llm import stream_chat
from .retrieve import Hit, Retriever, add_official_terms

Chat = Callable[[list[dict]], Iterator[str]]  # messages in, pieces of the answer out
PAGE_HEIGHT = 842  # A4, in PDF points
REFUSAL = "I can't find that in the 2026 regulations."

SYSTEM_PROMPT = f"""You answer questions about the 2026 FIA Formula 1 regulations.
Use only the numbered passages you are given. Do not use anything you remember about Formula 1.

- The question may use everyday words where the rules use official ones. For example, a team is a
  "Competitor" and the Grand Prix is "the Race". Go by the meaning.
- Answer in one or two short sentences. Give the exact values, units and conditions in the rule.
- After every fact, cite the passage it comes from, like this: [2]
- Only if none of the passages helps to answer the question, reply with exactly this sentence and
  nothing else:
{REFUSAL}"""


def build_messages(question: str, hits: list[Hit]) -> list[dict]:
    passages = "\n\n".join(
        f"[{n}] {hit.chunk.header}\n{hit.chunk.text}" for n, hit in enumerate(hits, start=1)
    )
    asked = add_official_terms(question)
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Passages:\n\n{passages}\n\nQuestion: {asked}"},
    ]


def describe(hit: Hit, n: int) -> dict:
    """One source as the web page needs it."""
    chunk = hit.chunk
    return {
        "n": n,
        "chunk_id": chunk.id,
        "label": chunk.label,
        "header": chunk.header,
        "text": chunk.text,
        "section": chunk.section,
        "year": chunk.year,
        "pages": [
            {"page": int(page), "top": round(top / PAGE_HEIGHT, 3)} for page, top, _ in chunk.boxes
        ],
        "pdf_url": SECTIONS[chunk.section][1],
        "score": round(hit.score, 3),
        "bm25_rank": hit.bm25_rank,
        "dense_rank": hit.dense_rank,
        "fused_rank": hit.fused_rank,
    }


class Assistant:
    def __init__(self, retriever: Retriever, chat: Chat = stream_chat):
        self.retriever = retriever
        self.chat = chat

    def ask(self, question: str) -> Iterator[dict]:
        """Yield events: one "sources", then "token" events, then one "done"."""
        started = time.perf_counter()

        def elapsed() -> int:
            return round((time.perf_counter() - started) * 1000)

        found = self.retriever.search(question)
        # Weak passages only slow the language model down, so it does not get them
        relevant = [hit for hit in found if hit.named or hit.score >= settings.min_score]
        hits = relevant or found
        search_ms = elapsed()
        yield {
            "type": "sources",
            "sources": [describe(hit, n) for n, hit in enumerate(hits, start=1)],
            "search_ms": search_ms,
        }

        # Nothing relevant enough: refuse here, so the LLM gets no chance to make something up.
        if not relevant:
            yield {"type": "token", "text": REFUSAL}
            yield self._done(REFUSAL, question, hits, "search", None, elapsed())
            return

        answer, first_token_ms = "", None
        for piece in self.chat(build_messages(question, hits)):
            first_token_ms = first_token_ms or elapsed()
            answer += piece
            yield {"type": "token", "text": piece}
        refused_by = "model" if REFUSAL[:20] in answer.replace("’", "'") else None
        yield self._done(answer.strip(), question, hits, refused_by, first_token_ms, elapsed())

    @staticmethod
    def _done(answer, question, hits, refused_by, first_token_ms, total_ms) -> dict:
        passages = [f"{hit.chunk.header}\n{hit.chunk.text}" for hit in hits]
        return {
            "type": "done",
            "answer": answer,
            "refused_by": refused_by,  # "search", "model" or None
            "check": None if refused_by else check_answer(answer, question, passages),
            "first_token_ms": first_token_ms,
            "total_ms": total_ms,
        }
