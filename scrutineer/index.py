"""Build the search index and load it again.

On disk: chunks.json (text and citations), vectors.faiss (embeddings), meta.json (what built it).
The keyword index is rebuilt in memory at start-up because that takes well under a second.
"""

import json
import re
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from .chunk import Chunk, make_chunks
from .config import INDEX_DIR, SECTIONS, pdf_path, settings
from .parse import Article, parse_pdf

# Article numbers stay whole ("c3.10.1"); "80km/h" becomes 80, km, h so "80 km/h" matches it.
TOKEN = re.compile(r"[a-f]\d+(?:\.\d+)+|\d+(?:\.\d+)?|[a-z]+")
STOPWORDS = set(
    "a an and any are as at be been but by can do does for from has have how i if in is it its "
    "many may much must no not of on or shall should such that the their there they this to "
    "under was were what when where which who will with would you".split()
)


def tokenize(text: str) -> list[str]:
    tokens = [t for t in TOKEN.findall(text.lower()) if t not in STOPWORDS]
    # "tyres" and "tyre" should match; longer endings are left to the dense search
    return [
        t[:-1] if len(t) > 3 and t.endswith("s") and not t.endswith("ss") else t for t in tokens
    ]


def _parse(section: str) -> list[Article]:
    return parse_pdf(str(pdf_path(section)), section)


def parse_all() -> list[Article]:
    """Parse the six PDFs in parallel, one process per document."""
    with ProcessPoolExecutor(max_workers=len(SECTIONS)) as pool:
        return [article for articles in pool.map(_parse, SECTIONS) for article in articles]


def load_models(local_files_only: bool = False) -> tuple:
    """Load the embedder and the reranker. The build downloads them; after that, no network."""
    from sentence_transformers import CrossEncoder, SentenceTransformer

    options = {"device": "cpu", "local_files_only": local_files_only}
    return (
        SentenceTransformer(settings.embed_model, **options),
        CrossEncoder(settings.rerank_model, max_length=512, **options),
    )


def embed_passages(model, texts: list[str]) -> np.ndarray:
    vectors = model.encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=True)
    return np.asarray(vectors, dtype="float32")


def build_index(folder: Path = INDEX_DIR) -> dict:
    started = time.time()
    embedder, _ = load_models()
    articles = parse_all()
    chunks = make_chunks(articles)
    vectors = embed_passages(embedder, [c.search_text for c in chunks])

    # Vectors have length 1, so inner product equals cosine similarity.
    # Flat means exact search: with a few thousand vectors it takes about a millisecond.
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)

    folder.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(folder / "vectors.faiss"))
    (folder / "chunks.json").write_text(
        json.dumps([c.to_dict() for c in chunks], ensure_ascii=False), encoding="utf-8"
    )
    meta = {
        "embed_model": settings.embed_model,
        "articles": len(articles),
        "chunks": len(chunks),
        "seconds": round(time.time() - started, 1),
    }
    (folder / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


class Index:
    """Everything the retriever needs, loaded in memory."""

    def __init__(self, chunks: list[Chunk], vectors: faiss.Index):
        self.chunks = chunks
        self.vectors = vectors
        self.bm25 = BM25Okapi([tokenize(c.search_text) for c in chunks])

    @classmethod
    def load(cls, folder: Path = INDEX_DIR) -> "Index":
        if not (folder / "meta.json").exists():
            raise FileNotFoundError("No index yet. Run: python -m scrutineer build")
        meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
        if meta["embed_model"] != settings.embed_model:
            raise RuntimeError("The index was built with another embedding model. Build it again.")
        rows = json.loads((folder / "chunks.json").read_text(encoding="utf-8"))
        return cls([Chunk(**row) for row in rows], faiss.read_index(str(folder / "vectors.faiss")))
