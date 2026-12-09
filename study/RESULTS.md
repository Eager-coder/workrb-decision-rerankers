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
