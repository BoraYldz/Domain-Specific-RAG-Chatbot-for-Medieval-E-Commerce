# Data-collection templates (for the two open instructor requirements)

The instructor asked for (a) external queries from **real people outside the team**
and (b) **qualitative satisfaction ratings**. These templates make collecting both
fill-in-the-blank. Both keep the same schemas the harness already understands.

## 1. Real external queries → `external_queries_real.jsonl`

Ask ~20 classmates/friends (who do NOT know the catalog) to type questions they'd
ask a fantasy shopkeeper. For each, fill one JSON line:

- `query`   — exactly what they typed (keep typos / casual phrasing).
- `gold`    — list of the **correct item name(s)** from `inventory.json` that
  should answer it. Use the exact catalog names. Empty list `[]` if the shop does
  not stock it (off-topic / not-stocked) — those are excluded from retrieval
  metrics but still test refusal in the generation eval.
- `type`    — one of: `intent`, `direct`, `alias`, `multi_item`, `out_of_stock`,
  `haggle`, `off_topic`, `not_stocked`.
- `source`  — keep as `"external_real"` so it's distinguishable from the
  simulated set.

Then run the eval on this file:

```bash
python eval/run_retrieval.py  --queries eval/templates/external_queries_real.jsonl
python eval/run_generation.py --provider anthropic --sleep 0.5 \
    --queries eval/templates/external_queries_real.jsonl
```

(Tip: a quick way to validate your gold names exist — the make_* scripts already
do this check; or grep the name in `inventory.json` before committing a row.)

## 2. Satisfaction ratings → `satisfaction_ratings.csv`

Have each external tester chat with the live app and rate the responses 1–5
(1 = unhelpful/out of character, 5 = helpful and fully in character). One row per
rated exchange. Then report mean satisfaction alongside the LLM-judge persona score
in the report (this is the qualitative complement the instructor asked for).

Columns: `tester_id, query, response, satisfaction_1to5, in_character_1to5, notes`.
