"""Shared helpers for the evaluation harness: loading queries and scoring."""

import os
import json

HERE = os.path.dirname(os.path.abspath(__file__))
QUERIES = os.path.join(HERE, "queries.jsonl")


def load_queries(path: str = QUERIES):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def gold_name_set(query: dict) -> set:
    """The set of acceptable gold item names for a query (may be empty)."""
    return set(query.get("gold", []))


def hit_at_k(retrieved_names, gold: set, k: int) -> bool:
    """True if any gold item appears in the top-k retrieved names."""
    return bool(gold) and any(n in gold for n in retrieved_names[:k])


def reciprocal_rank(retrieved_names, gold: set) -> float:
    """1 / rank of the first gold item (0 if none retrieved)."""
    for rank, name in enumerate(retrieved_names, start=1):
        if name in gold:
            return 1.0 / rank
    return 0.0
