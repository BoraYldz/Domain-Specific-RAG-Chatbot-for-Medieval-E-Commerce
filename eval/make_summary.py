"""Aggregate all eval results into copy-paste tables for the report.

Writes:
  - eval/results_summary.csv  (one row per metric block; import into Sheets/Excel)
  - eval/results_summary.md   (markdown tables ready to paste into the report)

Run:  python eval/make_summary.py
"""

import os
import csv
import json

HERE = os.path.dirname(os.path.abspath(__file__))
CONDS = ["rag_persona", "norag_persona", "rag_noPersona", "baseline"]


def load(name):
    p = os.path.join(HERE, name)
    return json.load(open(p)) if os.path.exists(p) else None


def pct(v):
    return "" if v is None else f"{v*100:.1f}%"


def num(v):
    return "" if v is None else f"{v:.2f}"


def main():
    rows = []  # (section, metric, in_house, external)

    # Retrieval
    r_in, r_ex = load("results_retrieval.json"), load("results_retrieval_external_queries.json")
    if r_in and r_ex:
        for m in ("dense", "bm25", "hybrid"):
            rows.append(("retrieval", f"{m} Top-5",
                         pct(r_in[m]["top_k_accuracy"]["5"]), pct(r_ex[m]["top_k_accuracy"]["5"])))
            rows.append(("retrieval", f"{m} MRR",
                         num(r_in[m]["mrr"]), num(r_ex[m]["mrr"])))

    # Generation (original persona)
    g_in, g_ex = load("results_generation.json"), load("results_generation_external_queries.json")
    if g_in and g_ex:
        for c in CONDS:
            si, se = g_in["summary"][c], g_ex["summary"][c]
            rows.append(("generation", f"{c} hallucination", pct(si["hallucination_rate"]), pct(se["hallucination_rate"])))
            rows.append(("generation", f"{c} persona", num(si["persona_score_mean"]), num(se["persona_score_mean"])))
            rows.append(("generation", f"{c} in-character", pct(si["in_character_rate"]), pct(se["in_character_rate"])))

    # Hardening
    h_in, h_ex = load("results_hardened.json"), load("results_hardened_external.json")
    if h_in and h_ex:
        for label, key, fmt in [("persona", "persona_score_mean", num),
                                ("in-character", "in_character_rate", pct),
                                ("hallucination", "hallucination_rate", pct)]:
            rows.append(("hardening", f"hardened rag_persona {label}",
                         fmt(h_in["summary"]["rag_persona"][key]),
                         fmt(h_ex["summary"]["rag_persona"][key])))

    # CSV
    csv_path = os.path.join(HERE, "results_summary.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["section", "metric", "in_house", "external"])
        w.writerows(rows)

    # Markdown
    md_path = os.path.join(HERE, "results_summary.md")
    with open(md_path, "w") as f:
        f.write("# Evaluation results summary\n\n")
        for section in ("retrieval", "generation", "hardening"):
            sec_rows = [r for r in rows if r[0] == section]
            if not sec_rows:
                continue
            f.write(f"## {section.capitalize()}\n\n")
            f.write("| Metric | In-house | External |\n|---|---|---|\n")
            for _, metric, a, b in sec_rows:
                f.write(f"| {metric} | {a} | {b} |\n")
            f.write("\n")

    print(f"Wrote {csv_path}")
    print(f"Wrote {md_path}")


if __name__ == "__main__":
    main()
