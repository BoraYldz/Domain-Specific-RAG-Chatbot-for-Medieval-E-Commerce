# Evaluation results summary

## Retrieval

| Metric | In-house | External |
|---|---|---|
| dense Top-5 | 100.0% | 89.5% |
| dense MRR | 0.97 | 0.85 |
| bm25 Top-5 | 98.6% | 84.2% |
| bm25 MRR | 0.95 | 0.68 |
| hybrid Top-5 | 100.0% | 89.5% |
| hybrid MRR | 0.96 | 0.81 |

## Generation

| Metric | In-house | External |
|---|---|---|
| rag_persona hallucination | 2.5% | 4.5% |
| rag_persona persona | 3.88 | 3.77 |
| rag_persona in-character | 58.0% | 63.6% |
| norag_persona hallucination | 60.5% | 68.2% |
| norag_persona persona | 3.67 | 3.23 |
| norag_persona in-character | 91.4% | 63.6% |
| rag_noPersona hallucination | 0.0% | 4.5% |
| rag_noPersona persona | 1.07 | 1.00 |
| rag_noPersona in-character | 0.0% | 0.0% |
| baseline hallucination | 40.7% | 77.3% |
| baseline persona | 1.00 | 1.00 |
| baseline in-character | 0.0% | 0.0% |

## Hardening

| Metric | In-house | External |
|---|---|---|
| hardened rag_persona persona | 4.03 | 4.32 |
| hardened rag_persona in-character | 80.2% | 90.9% |
| hardened rag_persona hallucination | 1.2% | 4.5% |

