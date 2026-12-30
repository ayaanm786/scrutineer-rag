"""The evaluation questions are only useful if their expected answers are really in the rules."""

import json
import re

import pytest

from eval.common import load_questions
from scrutineer.config import INDEX_DIR, SEASON

QUESTIONS = load_questions("dev") + load_questions("test")


def test_questions_are_unique():
    texts = [q["question"] for q in QUESTIONS]
    assert len(texts) == len(set(texts))


@pytest.mark.skipif(not (INDEX_DIR / "chunks.json").exists(), reason="needs the built index")
def test_every_evidence_quote_is_in_its_article():
    chunks = json.loads((INDEX_DIR / "chunks.json").read_text(encoding="utf-8"))
    for q in QUESTIONS:
        if not q["article"]:
            continue
        year = q.get("year", SEASON)
        texts = [c["text"] for c in chunks if c["article"] == q["article"] and c["year"] == year]
        assert any(q["evidence"] in text for text in texts), q["question"]
        assert re.compile(q["answer"])
