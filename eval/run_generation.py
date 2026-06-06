"""Generation evaluation: hallucination rate, persona score, and ablations.

For every query we generate a reply under four conditions, then score each with
the Sonnet 4.6 judge:

  rag_persona    RAG + persona   -> the live system
  norag_persona  no-RAG + persona -> isolates RAG's effect on hallucination
  rag_noPersona  RAG + no persona -> isolates the persona's effect
  baseline       no-RAG + no persona -> zero-shot ungrounded (proposal baseline)

Ablations read off these:
  RAG vs no-RAG    : rag_persona   vs norag_persona   (hallucination)
  persona on/off   : rag_persona   vs rag_noPersona   (persona score)
  zero-shot baseline: baseline                         (hallucination >= 30% expected)

Requires GROQ_API_KEY (generation) and ANTHROPIC_API_KEY (judge) in .env.

Run:  python eval/run_generation.py                # all queries, all conditions
      python eval/run_generation.py --max-queries 5  # quick smoke test
Out:  eval/results_generation.json
"""

import os
import sys
import json
import time
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv
from openai import OpenAI

from rag_core import Retriever
from persona import build_system
from common import load_queries, QUERIES
import judge as judge_mod

load_dotenv()

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
TOP_K = 5

# OpenAI-compatible generator providers. The live app stays on Groq; the eval
# can point at any of these via --provider so we keep the same Llama-3.3-70B
# model even when one provider's free tier is exhausted.
PROVIDERS = {
    # The live system's model (Groq free tier 70B — daily-capped).
    "groq":      {"base_url": "https://api.groq.com/openai/v1",
                  "key_env": "GROQ_API_KEY", "model": "llama-3.3-70b-versatile"},
    # Cerebras free tier (this account exposes gpt-oss-120b / zai-glm-4.7, not 70B).
    "cerebras":  {"base_url": "https://api.cerebras.ai/v1",
                  "key_env": "CEREBRAS_API_KEY", "model": "gpt-oss-120b"},
    # Anthropic's OpenAI-compatible endpoint — generator fallback per proposal Risk 3.
    "anthropic": {"base_url": "https://api.anthropic.com/v1/",
                  "key_env": "ANTHROPIC_API_KEY", "model": "claude-haiku-4-5"},
    "sambanova": {"base_url": "https://api.sambanova.ai/v1",
                  "key_env": "SAMBANOVA_API_KEY", "model": "Meta-Llama-3.3-70B-Instruct"},
}

CONDITIONS = {
    "rag_persona":   {"rag": True,  "persona": True},
    "norag_persona": {"rag": False, "persona": True},
    "rag_noPersona": {"rag": True,  "persona": False},
    "baseline":      {"rag": False, "persona": False},
}

def make_client(provider: str):
    cfg = PROVIDERS[provider]
    key = os.getenv(cfg["key_env"])
    if not key:
        raise SystemExit(f"Missing {cfg['key_env']} in .env for provider '{provider}'.")
    return OpenAI(base_url=cfg["base_url"], api_key=key), cfg["model"]


def generate(client, model: str, system: str, query: str, retries: int = 5) -> str:
    """One OpenAI-compatible completion, with backoff on transient errors."""
    for attempt in range(retries):
        try:
            r = client.chat.completions.create(
                model=model,
                max_tokens=512,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": query},
                ],
            )
            return r.choices[0].message.content.strip()
        except Exception as e:  # rate limit / transient
            if attempt == retries - 1:
                raise
            wait = 2 ** attempt + 2
            print(f"    gen error ({type(e).__name__}); retry in {wait}s")
            time.sleep(wait)


def catalog_names():
    with open(os.path.join(ROOT, "inventory.json")) as f:
        return [it["name"] for it in json.load(f)]


def summarize(records):
    """Aggregate metrics per condition (tolerates partial / resumed runs)."""
    out = {}
    for cond in CONDITIONS:
        rs = [r for r in records if r["condition"] == cond]
        n = len(rs)
        if n == 0:
            out[cond] = {"n": 0, "hallucination_rate": None,
                         "persona_score_mean": None, "in_character_rate": None}
            continue
        out[cond] = {
            "n": n,
            "hallucination_rate": round(sum(r["hallucinated"] for r in rs) / n, 4),
            "persona_score_mean": round(sum(r["persona_score"] for r in rs) / n, 3),
            "in_character_rate": round(sum(r["in_character"] for r in rs) / n, 4),
        }
    return out


def load_done(jsonl_path):
    """Return (records, done_set) from a previous/partial run, for resume."""
    records = []
    if os.path.exists(jsonl_path):
        with open(jsonl_path) as f:
            for line in f:
                if line.strip():
                    records.append(json.loads(line))
    done = {(r["id"], r["condition"]) for r in records}
    return records, done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", default=QUERIES,
                    help="path to a queries.jsonl file (default: in-house set)")
    ap.add_argument("--out", default=None,
                    help="output json path (default: results_generation[_<stem>].json)")
    ap.add_argument("--provider", default=os.getenv("GEN_PROVIDER", "groq"),
                    choices=list(PROVIDERS), help="generator backend (default: groq)")
    ap.add_argument("--conditions", default=",".join(CONDITIONS),
                    help="comma-separated subset of conditions to run")
    ap.add_argument("--persona-hardened", action="store_true",
                    help="use the voice-enforced HARDENED persona variant")
    ap.add_argument("--light-judge", action="store_true",
                    help="cheaper judge: omit the 231-name block, shorter reasons")
    ap.add_argument("--max-queries", type=int, default=None,
                    help="limit number of queries (for a quick/cheap smoke test)")
    ap.add_argument("--sleep", type=float, default=1.5,
                    help="seconds between generator calls (throttle)")
    args = ap.parse_args()

    conditions = [c.strip() for c in args.conditions.split(",") if c.strip()]
    bad = [c for c in conditions if c not in CONDITIONS]
    if bad:
        raise SystemExit(f"Unknown conditions: {bad}. Choose from {list(CONDITIONS)}.")

    gen_client, gen_model = make_client(args.provider)
    print(f"Generator: {args.provider} / {gen_model}"
          f"{' (HARDENED persona)' if args.persona_hardened else ''}"
          f"{' [light judge]' if args.light_judge else ''}")

    stem = os.path.splitext(os.path.basename(args.queries))[0]
    out = args.out or os.path.join(
        HERE, "results_generation.json" if stem == "queries"
        else f"results_generation_{stem}.json")
    jsonl = os.path.splitext(out)[0] + ".jsonl"  # incremental, resumable cache

    queries = load_queries(args.queries)
    if args.max_queries:
        queries = queries[:args.max_queries]

    names = catalog_names()

    # Resume: load anything already judged so we never repeat work or lose it.
    records, done = load_done(jsonl)
    if records:
        print(f"Resuming: {len(records)} responses already cached in {jsonl}\n")

    pending = [(q, cond) for q in queries for cond in conditions
               if (q["id"], cond) not in done]
    if not pending:
        print("Nothing to do — all (query, condition) pairs already judged.")
    else:
        retriever = Retriever()
        total = len(queries) * len(conditions)
        # Cache retrieval per query so we don't re-embed for each condition.
        ctx_cache = {}
        stopped = False
        with open(jsonl, "a") as jf:
            for q, cond in pending:
                if q["id"] not in ctx_cache:
                    res = retriever.retrieve(q["query"], k=TOP_K, mode="hybrid")
                    # Judge verifies against the SAME context the model sees, so
                    # grounded details (descriptions, discounts) aren't mis-flagged.
                    ctx_cache[q["id"]] = "\n\n".join(r["text"] for r in res)
                context = ctx_cache[q["id"]]
                cfg = CONDITIONS[cond]
                system = build_system(cfg["persona"], context if cfg["rag"] else None,
                                      hardened=args.persona_hardened and cfg["persona"])
                try:
                    reply = generate(gen_client, gen_model, system, q["query"])
                except Exception as e:
                    print(f"\nStopped on {q['id']}/{cond}: {type(e).__name__}: {e}")
                    print("Progress is saved — re-run the same command to resume "
                          "(rate-limit reset, or switch --provider).")
                    stopped = True
                    break
                time.sleep(args.sleep)
                if args.light_judge:
                    verdict = judge_mod.judge(q["query"], reply, None, context,
                                              max_tokens=400)
                else:
                    verdict = judge_mod.judge(q["query"], reply, names, context)
                rec = {
                    "id": q["id"], "type": q["type"], "condition": cond,
                    "provider": args.provider, "model": gen_model,
                    "query": q["query"], "reply": reply,
                    "persona_score": verdict["persona_score"],
                    "in_character": verdict["in_character"],
                    "hallucinated": verdict["hallucinated"],
                    "judge_reason": verdict["reason"],
                }
                records.append(rec)
                jf.write(json.dumps(rec) + "\n")
                jf.flush()
                print(f"[{len(records)}/{total}] {q['id']} {cond:14s} "
                      f"persona={verdict['persona_score']} "
                      f"hallu={verdict['hallucinated']}")
        if stopped:
            print(f"\nPartial: {len(records)} responses saved to {jsonl}")

    summary = summarize(records)

    # --- report -----------------------------------------------------------
    def pct(v):
        return "  n/a " if v is None else f"{v*100:5.1f}%"

    def num(v):
        return " n/a " if v is None else f"{v:5.2f}"

    print("\n=== Per-condition summary ===")
    hdr = f"{'condition':14s} | {'n':>3s} | {'hallu%':>6s} | {'persona':>7s} | {'in-char%':>8s}"
    print(hdr); print("-" * len(hdr))
    for cond, s in summary.items():
        print(f"{cond:14s} | {s['n']:3d} | {pct(s['hallucination_rate'])} | "
              f"{num(s['persona_score_mean'])}   | {pct(s['in_character_rate'])}")

    print("\n=== Ablations ===")
    rp, nrp, rnp, bl = (summary["rag_persona"], summary["norag_persona"],
                        summary["rag_noPersona"], summary["baseline"])
    print(f"RAG vs no-RAG (hallucination): {pct(rp['hallucination_rate'])} "
          f"(RAG) vs {pct(nrp['hallucination_rate'])} (no-RAG)")
    print(f"Persona on/off (persona score): {num(rp['persona_score_mean'])} "
          f"(on) vs {num(rnp['persona_score_mean'])} (off)")
    print(f"Zero-shot baseline hallucination: {pct(bl['hallucination_rate'])}  "
          f"(proposal expects >= 30%)")

    with open(out, "w") as f:
        json.dump({"summary": summary, "records": records}, f, indent=2)
    print(f"\nSaved {len(records)} judged responses to {out}")


if __name__ == "__main__":
    main()
