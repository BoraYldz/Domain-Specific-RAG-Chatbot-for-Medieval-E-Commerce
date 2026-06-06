# RAG Project Status Guide — The Vault of Essence (CS455)

**Updated project status & remaining tasks.** Companion to the original
RAG_Project_Status_Guide; this reflects the current state after the evaluation
work is complete. Deadline: **June 7, 23:59** (report PDF + code zip; demo after).

Legend: ✅ DONE · 🟡 PARTIAL · ❌ MISSING

For full detail see **HANDOFF.md** (onboarding + report/demo guide) and
**EVALUATION.md** (all eval numbers and findings).

---

## 1. What works now

| Component | Status | Notes |
|---|---|---|
| MongoDB Atlas catalog | ✅ | Cloud-hosted, 231 items, 9 categories |
| Inventory dataset | 🟡 | 231 items (proposal targeted ~300+) — expand or justify in report |
| Item aliases / synonyms | ✅ | Every item has aliases folded into its embedded text |
| Embeddings + vector store | ✅ | all-MiniLM-L6-v2 → FAISS |
| Dense retrieval | ✅ | Cosine over MiniLM |
| **BM25 + hybrid retrieval** | ✅ | Added; hybrid = Reciprocal Rank Fusion of dense + BM25 |
| RAG query pipeline | ✅ | Embed → hybrid top-5 → persona prompt → LLM |
| LLM generation (demo) | ✅ | Groq Llama-3.3-70B |
| Persona system prompt | ✅ | Hardened variant adopted (stronger in-character voice) |
| Streamlit chat UI | ✅ | Working, with conversation memory |

## 2. Evaluation — built and run since last status

| Task | Status | Notes |
|---|---|---|
| Labeled in-house query set | ✅ | 81 queries, 6 types, validated against catalog |
| External-style query set | 🟡 | 22 intent-phrased/edge-case queries. **Authored by the team to stress-test retrieval — NOT collected from real outside users** (see §4) |
| Top-K accuracy & MRR | ✅ | Hybrid Top-5 = 100% in-house, 89.5% external |
| Hallucination rate | ✅ | 2.5% (RAG) vs 40.7% (baseline) in-house |
| Zero-shot baseline | ✅ | 40.7% / 77.3% hallucination (ungrounded) |
| LLM-as-judge (persona) | ✅ | Claude Sonnet 4.6; persona 4.03 / 4.32 after hardening |
| Ablation studies | ✅ | RAG vs no-RAG, dense vs hybrid, persona on/off |
| Error analysis | ✅ | Examples in EVALUATION.md §7 |
| Figures + summary tables | ✅ | eval/figures/, eval/results_summary.{md,csv} |

> **Evaluation generator caveat:** the generation eval ran on **Claude Haiku 4.5**
> (Groq free-tier daily token cap was exhausted; paid Groq tier unavailable). This
> is the proposal's Risk 3 fallback. The deployed demo uses Groq Llama-3.3-70B.
> State this in the report wherever persona/hallucination numbers appear.

## 3. What still needs building

| Task | Status | Notes |
|---|---|---|
| Final report (~8–10 pp PDF) | ❌ | Outline + all numbers/figures ready in HANDOFF.md §4 / EVALUATION.md |
| AI-usage disclosure (announcement §16) | ❌ | Draft paragraph in HANDOFF.md §4 — required |
| Real external queries | ❌ | Recommended: collect ~20 from classmates (template in eval/templates/). See §4 |
| Satisfaction ratings (1–5) | ❌ | From real testers; template ready. Instructor asked for this |
| Demo | ❌ | Held after June 7; script in HANDOFF.md §5 |
| Code zip + clean README | 🟡 | README done; produce zip via `git archive` at submission (HANDOFF.md §6) |
| Dataset 231 → 300+ | 🟡 | Expand (~40–50 more) or justify the smaller set in the report |

## 4. Addressing the instructor's three comments

| Comment | How we address it |
|---|---|
| Expand the dataset to a realistic scale | 231 items now (up from 60). Either add ~40–50 more, or justify the size in the report. |
| External queries should cover diverse edge cases | The 22-query external set covers intent/synonym, out-of-stock, haggle, off-topic, multi-item, not-stocked. **Honesty note:** these are team-authored to *simulate* external phrasing, not collected from real users. To fully satisfy the comment, collect ~20 real queries (1-hour task, template ready). |
| Add qualitative user-satisfaction analysis | Template ready (`eval/templates/satisfaction_ratings.csv`); still needs to be collected from real testers and reported. |

## 5. Results summary (vs proposal targets)

| Metric | Result (in-house / external) | Target | |
|---|---|---|---|
| Top-5 retrieval accuracy (hybrid) | 100% / 89.5% | ≥80% | ✅ |
| Hallucination (RAG) | 2.5% / 4.5% | ≤5% | ✅ |
| Hallucination (baseline) | 40.7% / 77.3% | ≥30% | ✅ |
| Persona consistency (hardened) | 4.03 / 4.32 | ≥4.0 | ✅ |

Key findings (for the discussion section): (1) RAG nearly eliminates hallucination;
(2) the persona prompt is what drives character (3.88 → 1.07 when removed);
(3) grounding trades a little theatricality for accuracy; (4) hybrid is *not*
universally better — dense wins on paraphrased external queries.

## 6. Suggested order of remaining work

1. **(Optional but recommended)** Collect ~20 real external queries + satisfaction
   ratings (templates in `eval/templates/`); re-run eval on them.
2. **Decide** the dataset size point (expand vs justify).
3. **Write the report** (HANDOFF.md §4 outline; numbers from EVALUATION.md; figures
   from eval/figures/). Include the AI-usage disclosure.
4. **Git admin:** merge the `efe/eval` branch to main.
5. **Package:** produce the code zip; verify it runs from scratch (HANDOFF.md §1).
6. **Demo prep** (HANDOFF.md §5 script).

## 7. How to run / where things are

- Setup + run: **README.md** and **HANDOFF.md §1**
- All evaluation detail and numbers: **EVALUATION.md**
- Report outline, demo script, deliverables checklist: **HANDOFF.md**
