# Article 3 — decisions log

Every change to `PLAN.md` is recorded here with its date **before** the computation it affects.

## 2026-12-09 — setup
- Author chose the WorkRB topic (top pick of `output/research/topic_search_2026-12-09/RANKING.md`) after rejecting
  a Google-suggested NKZ↔ESCO crosswalk (no Russian in ESCO; NKZ already ISCO-08-based; single-rater gold).
- Placement: separate paper (Article 3) in `output/research/article3/` and `papers/article3/`; Article 2 untouched
  and still submittable. Author left the placement to Claude ("as article 3 or I don't know").
- Author's rules for this paper: solo; public or synthetic data and open tools only; no experts, surveys or
  organisational data; paid-call budget $5–10.
- Plan v1 written from the challenge paper's full text (arXiv 2611.03525, Sections 2–8, Tables 2, 4, 5), the model
  cards of GLiDE-0.4B/2B, d1-3B/d1-2B, Clef-flash and Drex v1.5, and OpenRouter's Decisions API docs.
  Facts behind design choices:
  - Gate 4 of the cascade asks about the gold-positive list → excluded from Q-gate (no system may see gold).
  - Test labels are public since 2026-11-10 → commit-trail discipline (PLAN §3) and provenance check (H3a).
  - Clef-flash (9B, Apache-2.0) is not in the grid: it duplicates DX's size class and needs a 4-bit MLX port to run on
    the M2; it can be added only by a dated entry here before the validation grid runs.
- No computation has been run for Article 3.

## 2026-12-09 — plan v2 (before any computation)
Author asked to stress-test the plan before starting. Changes from v1, with reasons (`ASSESSMENT.md`):
- **Baselines at matched size added** (bge-reranker-v2-m3 0.57B, Qwen3-Reranker-0.6B): decision models as rerankers
  are not new in general (arXiv 2610.34816), so the claim must be "judge-trained vs retrieval-trained at the same
  size" (new H4), not "decision models work".
- **Second candidate pool P2** = the winner's published 0.6·z(CurriculumMatch) + 0.4·z(ConTeXT) (fixed weights):
  the paper shows retrieval is the main lever (12 untrained dense retrievers reached 0.806; a 35B reranker on BM25
  only 0.289).
- **Size band** set to ≤ 2.5B at inference (all small scorers + pool), counted with the challenge's Table 5 rule.
- **Drex (9B)** moved to an optional size reference outside the small band.
- **H1 baseline** is the configuration's own pool ranked alone (not P1 by default).
- **Go gates G0–G2** added (oracle ceiling, 60-query subset, full validation), and the review workflow
  (`WORKFLOW.md`).
- No label-derived priors (the paper's +0.023 query-independent prior is excluded) to keep "training-free" strict.
- The human-graded validation manifest is not released (dataset files checked: corpus, queries, qrels only), so no
  human-agreement number is possible; stated as a limitation.

## 2026-12-09 — M0 definitions (written before any metric was computed)
- **z-score in P2:** per query, over all 13,891 skills (mean and population std of that query's row). The winner's
  README does not say over which set z is taken; this is the simplest choice and is not tuned.
- **Retriever runs:** WorkRB's own `CurriculumMatchModel` and `ConTeXTMatchModel` classes on CPU (WorkRB's default
  device off CUDA); all queries of a split scored in one call (scores are per-query independent; see `src/pools.py`).
- **Oracle ceiling:** pool top-K reordered by the true grade (ties keep pool order), ranks after K in pool order,
  nDCG@100 on validation. Also recall of grade ≥ 2 / ≥ 3 / = 4 items within the top-K, K ∈ {50,100,200,300,500}
  (descriptive; the K grid for reranking stays {100, 200}).
- **Test access in M0:** only CurriculumMatch (P1) on test, to reproduce the published baseline 0.6292. ConTeXT and P2
  test scores are computed and stored but not evaluated before the freeze.
- Validation macro = mean over the four tasks that have a validation split (TechWolf has none); test macro = five.
