"""Generate report figures (PNG) from the saved eval results.

Reads the results_*.json files and writes charts to eval/figures/:
  - hallucination_by_condition.png  (RAG vs no-RAG vs baseline)
  - persona_by_condition.png        (persona on vs off)
  - retrieval_modes.png             (dense vs bm25 vs hybrid, in-house vs external)
  - persona_hardening.png           (original vs hardened persona + in-character)

Run:  python eval/make_figures.py
"""

import os
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figures")
os.makedirs(FIG, exist_ok=True)

COND_LABELS = {
    "rag_persona": "RAG+persona\n(system)",
    "norag_persona": "no-RAG\n+persona",
    "rag_noPersona": "RAG\n+no-persona",
    "baseline": "baseline\n(zero-shot)",
}
CONDS = list(COND_LABELS)


def load(name):
    p = os.path.join(HERE, name)
    return json.load(open(p)) if os.path.exists(p) else None


def _grouped_bar(ax, labels, series, title, ylabel, ylim=None, pct=False):
    """series: dict label->list aligned to labels."""
    import numpy as np
    x = np.arange(len(labels))
    w = 0.8 / max(1, len(series))
    for i, (name, vals) in enumerate(series.items()):
        bars = ax.bar(x + i * w, vals, w, label=name)
        for b, v in zip(bars, vals):
            if v is None:
                continue
            txt = f"{v*100:.0f}%" if pct else f"{v:.2f}"
            ax.text(b.get_x() + b.get_width() / 2, v, txt,
                    ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x + w * (len(series) - 1) / 2)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    if ylim:
        ax.set_ylim(*ylim)
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)


def fig_generation():
    g_in = load("results_generation.json")
    g_ex = load("results_generation_external_queries.json")
    if not (g_in and g_ex):
        print("skip generation figs (results missing)")
        return
    labels = [COND_LABELS[c] for c in CONDS]

    # Hallucination
    fig, ax = plt.subplots(figsize=(8, 4.5))
    _grouped_bar(ax, labels, {
        "in-house": [g_in["summary"][c]["hallucination_rate"] for c in CONDS],
        "external": [g_ex["summary"][c]["hallucination_rate"] for c in CONDS],
    }, "Hallucination rate by condition (lower is better)", "hallucination rate",
        ylim=(0, 1.0), pct=True)
    ax.axhline(0.05, color="green", ls="--", lw=1, label="target ≤5%")
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(f"{FIG}/hallucination_by_condition.png", dpi=150)
    plt.close(fig)

    # Persona
    fig, ax = plt.subplots(figsize=(8, 4.5))
    _grouped_bar(ax, labels, {
        "in-house": [g_in["summary"][c]["persona_score_mean"] for c in CONDS],
        "external": [g_ex["summary"][c]["persona_score_mean"] for c in CONDS],
    }, "Persona consistency by condition (higher is better)", "persona score (1–5)",
        ylim=(0, 5))
    ax.axhline(4.0, color="green", ls="--", lw=1, label="target ≥4.0")
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(f"{FIG}/persona_by_condition.png", dpi=150)
    plt.close(fig)
    print("wrote hallucination_by_condition.png, persona_by_condition.png")


def fig_retrieval():
    r_in = load("results_retrieval.json")
    r_ex = load("results_retrieval_external_queries.json")
    if not (r_in and r_ex):
        print("skip retrieval fig (results missing)")
        return
    modes = ["dense", "bm25", "hybrid"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    # Top-5
    _grouped_bar(axes[0], modes, {
        "in-house": [r_in[m]["top_k_accuracy"]["5"] for m in modes],
        "external": [r_ex[m]["top_k_accuracy"]["5"] for m in modes],
    }, "Top-5 retrieval accuracy", "Top-5 accuracy", ylim=(0, 1.05), pct=True)
    # MRR
    _grouped_bar(axes[1], modes, {
        "in-house": [r_in[m]["mrr"] for m in modes],
        "external": [r_ex[m]["mrr"] for m in modes],
    }, "Mean Reciprocal Rank (MRR)", "MRR", ylim=(0, 1.05))
    fig.suptitle("Retrieval: dense vs bm25 vs hybrid")
    fig.tight_layout(); fig.savefig(f"{FIG}/retrieval_modes.png", dpi=150)
    plt.close(fig)
    print("wrote retrieval_modes.png")


def fig_hardening():
    g_in = load("results_generation.json")
    g_ex = load("results_generation_external_queries.json")
    h_in = load("results_hardened.json")
    h_ex = load("results_hardened_external.json")
    if not all([g_in, g_ex, h_in, h_ex]):
        print("skip hardening fig (results missing)")
        return
    sets = ["in-house", "external"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    _grouped_bar(axes[0], sets, {
        "original": [g_in["summary"]["rag_persona"]["persona_score_mean"],
                     g_ex["summary"]["rag_persona"]["persona_score_mean"]],
        "hardened": [h_in["summary"]["rag_persona"]["persona_score_mean"],
                     h_ex["summary"]["rag_persona"]["persona_score_mean"]],
    }, "Persona score: original vs hardened", "persona score (1–5)", ylim=(0, 5))
    axes[0].axhline(4.0, color="green", ls="--", lw=1)
    _grouped_bar(axes[1], sets, {
        "original": [g_in["summary"]["rag_persona"]["in_character_rate"],
                     g_ex["summary"]["rag_persona"]["in_character_rate"]],
        "hardened": [h_in["summary"]["rag_persona"]["in_character_rate"],
                     h_ex["summary"]["rag_persona"]["in_character_rate"]],
    }, "In-character rate: original vs hardened", "in-character rate", ylim=(0, 1.05), pct=True)
    fig.suptitle("Persona-hardening ablation (rag_persona)")
    fig.tight_layout(); fig.savefig(f"{FIG}/persona_hardening.png", dpi=150)
    plt.close(fig)
    print("wrote persona_hardening.png")


if __name__ == "__main__":
    fig_retrieval()
    fig_generation()
    fig_hardening()
    print(f"Figures written to {FIG}/")
