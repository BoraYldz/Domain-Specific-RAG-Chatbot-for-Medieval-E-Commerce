"""Shared retrieval core for The Vault of Essence.

Loads the FAISS index + metadata built by ingest.py and exposes three retrieval
modes behind one interface:

  - "dense"  : cosine similarity over all-MiniLM-L6-v2 embeddings (FAISS)
  - "bm25"   : lexical BM25 over the same item texts (rank_bm25)
  - "hybrid" : Reciprocal Rank Fusion (RRF) of the dense and bm25 rankings

Both app.py (top-k retrieval for the chatbot) and the evaluation harness
(full rankings for Top-K / MRR, plus ablations over the three modes) import
this module so retrieval logic lives in exactly one place.
"""

import os
import re
import pickle

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

# rank_bm25 is only needed for the bm25/hybrid modes. Import lazily-friendly so a
# missing dependency doesn't break a pure-dense caller.
try:
    from rank_bm25 import BM25Okapi
except ImportError:  # pragma: no cover
    BM25Okapi = None

MODES = ("dense", "bm25", "hybrid")

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str):
    """Lowercase word/number tokenizer used for BM25."""
    return _TOKEN_RE.findall(text.lower())


class Retriever:
    """Loads the index once and serves dense / bm25 / hybrid retrieval."""

    def __init__(self, faiss_dir: str = "faiss_db", model_name: str = "all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)
        self.index = faiss.read_index(os.path.join(faiss_dir, "index.faiss"))
        with open(os.path.join(faiss_dir, "metadata.pkl"), "rb") as f:
            data = pickle.load(f)
        self.texts = data["texts"]
        self.metadatas = data["metadatas"]
        self.n = len(self.texts)

        if BM25Okapi is None:
            self.bm25 = None
        else:
            self.bm25 = BM25Okapi([_tokenize(t) for t in self.texts])

    # --- per-mode rankings (full, best-first list of doc indices) ----------

    def _dense_ranking(self, query: str):
        emb = self.model.encode([query]).astype("float32")
        faiss.normalize_L2(emb)
        _, idx = self.index.search(emb, self.n)
        return list(idx[0])

    def _bm25_ranking(self, query: str):
        if self.bm25 is None:
            raise RuntimeError("rank_bm25 not installed; bm25/hybrid modes unavailable.")
        scores = self.bm25.get_scores(_tokenize(query))
        return list(np.argsort(scores)[::-1])

    def _hybrid_ranking(self, query: str, rrf_k: int = 60):
        """Reciprocal Rank Fusion of the dense and bm25 rankings.

        RRF score for a doc = sum over each list of 1 / (rrf_k + rank). It needs
        only the ranks, so dense cosine scores and BM25 scores never have to be
        normalized onto a common scale.
        """
        dense = self._dense_ranking(query)
        lexical = self._bm25_ranking(query)
        fused = {}
        for ranking in (dense, lexical):
            for rank, doc in enumerate(ranking):
                fused[doc] = fused.get(doc, 0.0) + 1.0 / (rrf_k + rank)
        return sorted(fused, key=fused.get, reverse=True)

    def rank(self, query: str, mode: str = "hybrid"):
        """Return the full ranking (best-first list of doc indices) for a mode."""
        if mode == "dense":
            return self._dense_ranking(query)
        if mode == "bm25":
            return self._bm25_ranking(query)
        if mode == "hybrid":
            return self._hybrid_ranking(query)
        raise ValueError(f"Unknown retrieval mode: {mode!r} (expected one of {MODES})")

    # --- public retrieval --------------------------------------------------

    def retrieve(self, query: str, k: int = 5, mode: str = "hybrid"):
        """Return the top-k items as dicts: {name, text, metadata}."""
        top = self.rank(query, mode)[:k]
        return [
            {
                "name": self.metadatas[i]["name"],
                "text": self.texts[i],
                "metadata": self.metadatas[i],
            }
            for i in top
        ]
