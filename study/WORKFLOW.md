# Article 3 — workflow, milestones and review gates

Same discipline as Article 2 (pre-registration, dated decisions, independent audits), with a review gate after every
milestone. A gate is passed only when its checklist is done and its report is committed. Reviews are written by
**fresh agents** that did not write the code or text they review, with no access to this conversation's reasoning,
only to the repository.

## Standing rules
1. Decide before computing: any choice not in `PLAN.md` goes to `DECISIONS.md` (dated) and is committed first.
2. Validation only until M2's freeze commit; then one test run per frozen configuration.
3. Every number in the paper comes from a committed file in `out/` produced by committed code; `RESULTS.md` maps each
   paper number to its file and line.
4. Paid calls only through OpenRouter, cached in `cache/`, logged in `SPEND.md`.
5. References only through `add_bibtex`; every cited sentence checked against the full text in `CITATION_AUDIT.md`.
6. Commit after each step (`git diff` reviewable, `git restore` undoable).

## Milestones

| M | Content | Gate / go rule | Review at the gate |
|---|---|---|---|
| M0 | venv + `requirements.lock`; load the five graded tasks; pools P1/P2 for val and test (scores only); own nDCG@100 implementation checked against WorkRB; **oracle ceiling on validation** | G0: ceiling ≥ 0.80 for some pool at K ≤ 200; own nDCG = WorkRB nDCG (1e-6); pool P1 on test ≈ 0.6292 (published baseline reproduced) | code audit A0 (data loading, metric, ceiling) |
| M1 | read model code; load G04, G2, D2, BR, QR on the M2; `src/questions.py` committed; 60-query validation subset (15 per task) | G1: some ≤ 2.5B scorer beats its pool by ≥ 0.03 on the subset; throughput rule (PLAN §8); one DX request checks format and cost | quick audit A1 (prompt formats, readouts, P(yes) extraction, batching order) |
| M2 | full validation grid (PLAN §5); freeze configurations; commit validation table + frozen configs | G2: some small configuration beats its pool by ≥ 0.03, else stop | **full code audit A2** (independent re-implementation of the scoring of 20 queries; fusion; tie-breaking; no test access in any code path) |
| M3 | one test run per frozen configuration; H1–H4; CIs; provenance; MAP; top-10 composition; cost table | — | **result audit A3**: recompute every headline number from raw score files with a separate script; check CI code; check `out/test_access.log`: no test-label read other than `P1-baseline-reproduction` before the freeze commit |
| M4 | paper draft (IEEEtran, ≤ 6 pages), figures from code; citation audit | page check `build.sh`; `check_bib` (≥ 10 refs, ≥ 30 % Scopus/WoS, ≤ 20 % self-citation) | **referee review R1** (strict, as a top-venue reviewer: novelty vs the closest works, claims vs evidence, statistics, threats); revisions; **referee review R2** on the revised draft |
| M5 | scoop re-check (arXiv/OpenAlex), final build, AI-use acknowledgement, reproducibility docs | all review findings closed or answered in `DECISIONS.md` | final consistency pass: every number in the PDF matches `RESULTS.md` |

## Review reports (committed)
- Code and result audits: `output/research/article3/review/CODE_AUDIT_M{0,1,2}.md`, `RESULT_AUDIT_M3.md`.
- Referee reviews: `papers/article3/review/REFEREE_REVIEW_R{1,2}.md`.
- Each finding gets a severity (critical / major / minor), a fix or a written reason not to fix, and the commit that
  closes it.

## Who does what
- Claude (main session): implementation, analysis, drafting.
- Fresh review agents: audits and referee reports (strongest model for A2, A3, R1, R2; a cheaper model for mechanical
  checks such as citation look-ups and number matching).
- The author: approves topic, framing, title and every claim of novelty; decides at each gate whether to continue.
