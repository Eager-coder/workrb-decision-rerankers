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
