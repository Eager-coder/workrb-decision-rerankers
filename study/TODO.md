# Article 3 — tasks (milestones and gates: WORKFLOW.md; dates: PLAN.md §8)

## M0 — setup and ceiling (validation only)
- [ ] venv `.venv` (Python 3.12): workrb 0.6.0, torch (MPS), transformers, sentence-transformers; `requirements.lock`
- [ ] load five graded tasks (val + test) via WorkRB; cache in `data/` (git-ignored)
- [ ] pool scores P1, P2 for val and test (retrieval only; no test metric yet except the P1 baseline reproduction)
- [ ] own nDCG@100 (exp gain) == WorkRB's on P1 validation; P1 test ≈ 0.6292
- [ ] oracle ceiling per pool × K ∈ {100, 200} on validation → G0
- [ ] code audit A0

## M1 — scorers (validation subset)
- [ ] read model code (GLiDE `glide/`, d1 remote code, Qwen3-Reranker template)
- [ ] `src/questions.py` (Q-gen, Q-gate, QR instruction) committed
- [ ] 60-query subset; throughput per scorer; one DX request (format, usage.cost) → G1
- [ ] audit A1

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
