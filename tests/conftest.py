"""Small stand-ins for the models, so the tests need no downloads and run in seconds."""

import faiss
import numpy as np
import pytest

from scrutineer.chunk import Chunk
from scrutineer.index import Index, tokenize
from scrutineer.rag import Assistant
from scrutineer.retrieve import Retriever


class FakeEmbedder:
    """Texts that share words get similar vectors."""

    def encode(self, texts, **_):
        vectors = np.zeros((len(texts), 256), dtype="float32")
        for row, text in enumerate(texts):
            for token in tokenize(text):
                vectors[row, sum(token.encode()) % 256] += 1
        return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-6)


class FakeReranker:
    """Score = how many words of the question are in the passage."""

    def predict(self, pairs):
        return [len(set(tokenize(q)) & set(tokenize(p))) for q, p in pairs]


def make_chunk(id: int, article: str, text: str, year: int = 2026) -> Chunk:
    label = f"Article {article}" + (f" ({year})" if year > 2026 else "")
    header = f"Section B > {article}"
    return Chunk(id, article, label, article[0], year, header, text, [[1, 80, 120]])


@pytest.fixture
def retriever() -> Retriever:
    chunks = [
        make_chunk(0, "B1.6.3", "A speed limit of 80km/h will be imposed in the Pit Lane."),
        make_chunk(1, "B2.5.2", "The Race distance is 305km."),
        make_chunk(2, "B2.5.2", "The Race distance is 290km.", year=2027),
        make_chunk(3, "C5.1.2", "Engine cubic capacity must be 1600cc."),
        make_chunk(4, "C9.6.1", "The number of forward gear ratios must be 8."),
        make_chunk(5, "B2.5.2", "The Race distance is 280km.", year=2028),
    ]
    embedder = FakeEmbedder()
    vectors = embedder.encode([c.search_text for c in chunks])
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return Retriever(Index(chunks, index), embedder, FakeReranker())


@pytest.fixture
def make_assistant(retriever, monkeypatch):
    """Build an assistant whose language model always writes the given answer."""
    monkeypatch.setattr("scrutineer.config.settings.min_score", 1.0)

    def build(answer: str) -> Assistant:
        def chat(messages):
            assistant.prompts.append(messages)
            first, space, rest = answer.partition(" ")
            yield first
            yield space + rest

        assistant = Assistant(retriever, chat)
        assistant.prompts = []
        return assistant

    return build
