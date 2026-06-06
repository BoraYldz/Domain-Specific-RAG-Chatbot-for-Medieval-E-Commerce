"""Retrieval evaluation: Top-K accuracy and MRR for dense / bm25 / hybrid.

This is the Dense-only vs Hybrid ablation, plus the proposal's retrieval
metrics (Top-5 accuracy target >= 80%). Off-topic queries (empty gold) are
excluded from the metrics since there is no correct item to retrieve.

Needs only the local FAISS index + embedding model — no API keys.

Run:  python eval/run_retrieval.py
Out:  eval/results_retrieval.json
"""

import os
import sys
import json
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rag_core import Retriever, MODES
from common import load_queries, gold_name_set, hit_at_k, reciprocal_rank, QUERIES

K_VALUES = (1, 3, 5)
HERE = os.path.dirname(os.path.abspath(__file__))


def evaluate(retriever, queries, mode):
    """Compute Top-K accuracy (per k) and MRR over queries that have gold."""
    scored = [q for q in queries if gold_name_set(q)]  # skip off-topic
    topk = {k: 0 for k in K_VALUES}
    rr_sum = 0.0
    per_query = []
    for q in scored:
        gold = gold_name_set(q)
        ranked = retriever.rank(q["query"], mode=mode)
        names = [retriever.metadatas[i]["name"] for i in ranked]
        rr = reciprocal_rank(names, gold)
        rr_sum += rr
        hits = {k: hit_at_k(names, gold, k) for k in K_VALUES}
        for k in K_VALUES:
            topk[k] += int(hits[k])
        per_query.append({
            "id": q["id"], "type": q["type"], "rr": round(rr, 4),
            **{f"hit@{k}": hits[k] for k in K_VALUES},
        })
    n = len(scored)
    return {
        "n": n,
        "top_k_accuracy": {str(k): round(topk[k] / n, 4) for k in K_VALUES},
        "mrr": round(rr_sum / n, 4),
        "per_query": per_query,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", default=QUERIES,
                    help="path to a queries.jsonl file (default: in-house set)")
    ap.add_argument("--out", default=None,
                    help="output json path (default: results_retrieval[_<stem>].json)")
    args = ap.parse_args()

    stem = os.path.splitext(os.path.basename(args.queries))[0]
    out = args.out or os.path.join(
        HERE, "results_retrieval.json" if stem == "queries"
        else f"results_retrieval_{stem}.json")

    queries = load_queries(args.queries)
    print(f"[{stem}] Loaded {len(queries)} queries "
          f"({sum(1 for q in queries if gold_name_set(q))} with gold).\n")

    retriever = Retriever()
    results = {mode: evaluate(retriever, queries, mode) for mode in MODES}

    # Summary table
    header = f"{'mode':8s} | {'MRR':>6s} | " + " | ".join(f'Top-{k}' for k in K_VALUES)
    print(header)
    print("-" * len(header))
    for mode in MODES:
        r = results[mode]
        acc = "  | ".join(f"{r['top_k_accuracy'][str(k)]*100:4.1f}%" for k in K_VALUES)
        print(f"{mode:8s} | {r['mrr']:.4f} | {acc}")

    # Per-type breakdown for the best mode (hybrid) — useful for error analysis
    print("\nHybrid Top-5 accuracy by query type:")
    from collections import defaultdict
    agg = defaultdict(lambda: [0, 0])
    for pq in results["hybrid"]["per_query"]:
        agg[pq["type"]][0] += int(pq["hit@5"])
        agg[pq["type"]][1] += 1
    for t, (hits, tot) in sorted(agg.items()):
        print(f"  {t:12s} {hits}/{tot}  ({hits/tot*100:.0f}%)")

    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved detailed results to {out}")


if __name__ == "__main__":
    main()
