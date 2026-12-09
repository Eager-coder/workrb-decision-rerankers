# Article 3 — tasks (see PLAN.md §8 for dates)

- [ ] venv `output/research/article3/.venv` (Python 3.12): workrb 0.6.0, torch (MPS), transformers ≥ 5.14, sentence-transformers
- [ ] read the model code of d1-2B and GLiDE (`glide/` package) before running it
- [ ] data: load the five graded tasks (val + test) through WorkRB; ESCO v1.1.0 descriptions for the 13,891 skills
- [ ] retriever: CurriculumMatch scores for val and test; check its val/test macro nDCG@100 (expected test ≈ 0.629)
- [ ] `src/questions.py`: Q-gen and Q-gate wording, committed before any validation run
- [ ] smoke test (PLAN §8): throughput of G04, D2, G2 on the M2; one DX request with `usage.cost`
- [ ] validation grid (PLAN §5) → freeze configurations → commit validation table + frozen configs
- [ ] test runs (once each) → H1–H3 → figures/tables
- [ ] re-check arXiv for decision models × skills before writing and before submission
- [ ] paper `papers/article3/main.tex` (IEEEtran, ≤ 6 pages), `build.sh`, `CITATION_AUDIT.md` (full-text checks)
- [ ] references via `add_bibtex` only; `check_bib` (≥ 10 refs, ≥ 30 % Scopus/WoS, ≤ 20 % self-citation)
