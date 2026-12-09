# Article 3 — tasks (milestones and gates: WORKFLOW.md; dates: PLAN.md §8)

## M0 — setup and ceiling (validation only)
- [x] venv `.venv` (Python 3.12): workrb 0.6.0, torch (MPS), transformers, sentence-transformers; `requirements.lock`
- [x] load five graded tasks (val + test) via WorkRB; cache in `data/` (git-ignored)
- [x] pool scores P1, P2 for val and test (retrieval only; no test metric yet except the P1 baseline reproduction)
- [x] own nDCG@100 (exp gain) == WorkRB's on P1 validation; P1 test ≈ 0.6292
- [x] oracle ceiling per pool × K on validation → G0 passed (P2 K=200: 0.899; K=100: 0.798)
- [x] code audit A0

## M1 — scorers (validation subset)
- [x] read all five pinned local model cards and inference code
- [x] commit `src/questions.py` and the fixed 60-query subset
- [x] add scorer wrappers, isolated smoke outputs, and synchronized inference timing cache
- [x] one DX request for answer format and reported API cost
- [x] complete all five MPS smoke checks and the independent A1 preflight review
- [ ] run the registered 60-query screens and any required K=100 timing fallback
- [ ] independently recompute measured gains and throughput and assess G1

## M2 — validation grid and freeze
- [ ] grid (PLAN §5) → frozen configs + validation table committed → G2
- [ ] full code audit A2

## M3 — test
- [ ] one run per frozen config; H1–H4; CIs; provenance; MAP; top-10 composition; cost
- [ ] result audit A3; `RESULTS.md`

## M4 — paper
- [ ] `papers/article3/` (IEEEtran, build.sh); references via add_bibtex; CITATION_AUDIT.md
- [ ] referee review R1 → revise → R2

## M5 — final
- [ ] scoop re-check; final build; acknowledgement; REPRODUCE.md; numbers vs RESULTS.md
