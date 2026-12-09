# Article 3 — results (every number maps to a committed file)

## M0 (2026-12-09)
| Quantity | Value | File |
|---|---|---|
| Own nDCG@100 vs WorkRB, max abs. difference (val P1/CTX/P2, test P1) | 0.0 | `out/m0/ndcg_agreement.csv` |
| CurriculumMatch (P1) test macro nDCG@100 (published 0.6292) | 0.6292 | `out/m0/ndcg_agreement.csv` |
| Validation macro nDCG@100: P1 / ConTeXT / P2 | 0.6416 / 0.6214 / 0.6499 | `out/m0/ndcg_agreement.csv` |
| Validation oracle ceiling, P2, K = 100 / 200 / 300 | 0.7976 / 0.8990 / 0.9291 | `out/m0/ceiling_val_macro.csv` |
| Validation recall of grade-4 items in P2 top-200 | 0.9515 | `out/m0/ceiling_val_macro.csv` |
| Raw-data check (all 9 splits: grades, ids, targets) | all True | `out/m0/raw_check.json` |

G0 (ceiling ≥ 0.80 at K ≤ 200): **passed** at K = 200 (P1 0.8936, P2 0.8990); not at K = 100.
Audit: `review/CODE_AUDIT_M0.md` (PASS WITH FINDINGS; responses in DECISIONS.md).

## M1 preflight (2026-12-09)

| Check | Finding | Evidence |
| --- | --- | --- |
| Registered subset | 60 validation IDs reproduced independently. P2 macro nDCG@100 is 0.639874862416. | `out/m1/subset_qids.json`, `review/CODE_AUDIT_M1.md` |
| Local scorer formats and candidate IDs | Five scorers completed the MPS smoke checks. Reversing the candidate batches preserved scores for BGE, Qwen, and both GLiDE models. | `out/m1/smoke/order_*.json`, `review/CODE_AUDIT_M1.md` |
| D2 question order | Reversal changed scores and ranks across all six task/format cases. Maximum absolute changes were 0.173452 for Q-gen, 0.645537 for Q-gate on its 0–3 scale, and 0.268172 for Q-score. A fresh same-order run reproduced all six cases exactly. | `out/m1/smoke/{order_d2,d2_repeat}.json`, `review/CODE_AUDIT_M1.md` |
| Drex Decisions probe | One request returned all four binary answers and the ordered-score answer. OpenRouter reported 317 input tokens and $0.00001268. | `out/m1/drex_probe.json`, `SPEND.md` |

The registered 60-query scorer screens, 14-hour throughput check, and G1 decision are pending. The smoke evidence
covers two validation queries and validates the runtime and score handling for their tested batches.
