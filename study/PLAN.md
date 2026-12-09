# Article 3 — pre-registered plan (v1, 2026-12-09)

Working title: **Small, Untrained Decision Models as Rerankers for Graded ESCO Skill Extraction**
(alternative: "Closing the Efficiency Gap of the WorkRB Skill Extraction Challenge with Single-Pass Decision Models").

Status: written by Claude at the author's request ("go with the WorkRB topic and write the plan"). The topic was chosen
by the author on 2026-12-09 from `output/research/topic_search_2026-12-09/RANKING.md`. This plan is binding once
committed; every change goes to `DECISIONS.md` with a date **before** the computation it affects.

Venue: IEEE DG 2027 (deadline 17 Dec 2026, 4–6 pages incl. references), as a separate paper; Article 2 stays as is
and remains a valid submission. Budget for paid calls: **$10 hard cap, target ≤ $5** (logged in `SPEND.md`).

---

## 1. Problem and gap

ESCO skill extraction ranks the 13,891 ESCO v1.1.0 skills for a job-ad sentence. The WorkRB Skill Extraction
Challenge (RecSys-HR 2026) scored systems with graded relevance (0–4) and nDCG@100 on five test sets
(Veys, Gascó, Decorte, arXiv 2611.03525; text read in full, Sections 2–8 and Table 4–5):

- Winner 0.8458 macro nDCG@100 with 13.9B parameters in six backbones (~250–300 GPU-hours). Ten best: ≥ 0.811.
- Organiser baselines: CurriculumMatch 0.6292, ConTeXT-match 0.6075 (both 109.5M parameters).
- Every system the organisers could size uses ≥ 42×, typically hundreds of times, the baselines' parameters
  (smallest sized: 4.6B at 0.7821). Between 0.109B and 4.6B there is no documented system.
- The paper's conclusion states that nobody competed at the baselines' scale, so the challenge cannot say what a
  small system would reach, and that a skill recommender an organisation could run itself is "still ahead of us".
- One training-free entry (hosted Claude reranking a top-200) reached 0.8109, but its size is unknown (hosted model).

**Gap we address:** what a small, open, *untrained* reranker can reach. "System One" decision models (2026) answer a
typed question about a text with a probability in one forward pass, and open ones exist at 0.4B–9B. A
retrieve-then-decide pipeline needs no training, no generation and no hosted frontier model.

Fit with the dissertation: methods for semantic matching of texts (job ads; later course descriptions and student
work) to ESCO skills, the step every skill-based career-tracking function of a digital university depends on.

## 2. Research questions and hypotheses

- **RQ1 (efficiency).** How much of the gap between the 109.5M baseline and the challenge's best systems does a
  training-free decision-model reranker close, at which model size?
- **RQ2 (circularity).** Does the gain come from asking the label cascade's own questions, or does a generic
  relevance question give it too?
- **RQ3 (integrity).** Is the gain bought without access to the withheld annotation and without hurting the original
  human (binary) positives?

Hypotheses, evaluated once on the **test** split with the configurations frozen on validation (Section 5):

- **H1 (primary).** The frozen *small* configuration (decision model ≤ 3.2B parameters, retriever included) improves
  macro nDCG@100 over the CurriculumMatch retriever alone; supported if the paired 95% bootstrap CI of the
  difference has a lower bound **> +0.05**.
- **H2 (circularity).** Q-gen (generic question) reaches at least **80 %** of the gain of Q-gate (gate questions)
  over the retriever, with the same model and K. If Q-gen ≥ Q-gate, H2 holds trivially. Reported in any case.
- **H3a (no leakage).** On each of the four extraction tasks the provenance statistic of Section 7 of the challenge
  paper (probability that a public grade-4 item outranks a jury grade-4 item) lies in **[0.40, 0.70]**
  (the challenge's clean systems: medians 0.48–0.63; leaking systems: exactly 1.0).
- **H3b (no binary harm).** Macro MAP on the original public positives (four extraction tasks) is not lower than the
  retriever's by more than **0.02**.

Descriptive bands (not hypotheses): ≥ 0.75 "clearly beyond the baselines inside the empty size band";
≥ 0.7821 "level with the smallest sized system, at a fraction of its size"; ≥ 0.811 "top-10 level".
The minimum detectable paired difference on this benchmark is about ±0.015 (challenge paper, Limitations).

## 3. Data

- WorkRB 0.6.0 (`pip install workrb`, Apache-2.0) tasks: `HouseGradedSkillExtractRanking`,
  `TechGradedSkillExtractRanking`, `TechWolfGradedSkillExtractRanking`, `SkillSkapeGradedSkillExtractRanking`,
  `ESCOGradedSkillNormRanking`. Labels on Hugging Face (`TechWolf/Skill-extraction-*-graded`,
  `TechWolf/Skill-normalisation-ESCO-graded`), CC BY 4.0, released 2026-11-10, full query × corpus grid.
- Queries: validation 286 (House 61, Tech 75, SkillSkape 100, SkillNorm 50; TechWolf has none), test 1,873
  (261 / 338 / 324 / 500 / 450). Corpus: 13,891 ESCO v1.1.0 skills.
- Binary counterparts for H3b: the original WorkRB tasks with human positives (`TechSkillExtractRanking`, etc.).
- Skill text given to the decision model: preferred label + ESCO v1.1.0 description (the cascade judge also saw both).
- **Test labels are public.** Discipline: no test metric is computed before the frozen configuration and its
  validation results are committed (commit hash recorded in `DECISIONS.md`); the test script runs once per frozen
  configuration; any rerun is logged with its reason.

## 4. Systems

All systems share one retriever and differ only in the reranker. Nothing is trained or fine-tuned on any label.

- **Retriever R:** WorkRB's `CurriculumMatchModel` (`Aleksandruz/skillmatch-mpnet-curriculum-retriever`, 109.5M),
  the strongest organiser baseline; scores all 13,891 skills; top-K go to the reranker.
- **Rerankers (decision models, zero-shot):**
  | ID | Model | Params | Licence | Runs |
  |---|---|---|---|---|
  | G04 | `fastino/GLiDE-0.4B` | 0.40B | Fastino Community | local (M2) |
  | D2 | `LiquidAI/d1-2B` (fallback `d1-3B`) | ~2B (3.1B) | LFM Open 1.0 | local (M2) |
  | G2 | `fastino/GLiDE-2B` | 1.88B | Fastino Community | local (M2) |
  | DX | `nace-ai/drex-v1.5` | 9B | Nace Open RAIL-M | OpenRouter `api/alpha/decisions` ($0.04/M input) |
  The small configuration for H1 is the best of G04 / D2 / G2 on validation. DX is a mid-size reference arm, run only
  if the smoke test confirms billing and the budget rule in Section 8 holds.
- **Question formats** (wording fixed in `src/questions.py` before any validation run; written from the rubric in
  Section 2 of the challenge paper, **not** copied from the released cascade prompts):
  - **Q-gen:** one yes/no question: does the job-ad sentence require or clearly imply this skill?
    Score s = P(yes).
  - **Q-gate:** three yes/no questions mirroring gates 1–3 (same occupational domain; activity mentioned or directly
    implied; right granularity, neither umbrella nor sub-step). Score s = p1 + p1·p2 + p1·p2·p3 (expected tier
    0–3). Gate 4 is not used: it asks about the gold-positive list, which no system may see.
- **Final ranking:** rerank the top-K by s (ties broken by retriever score), then append ranks K+1… in retriever order.
  Optional fusion s' = s + λ·z(retriever score), λ chosen on validation.

## 5. Choices made on validation (and only there)

Grid, evaluated on the 286 validation queries (macro over the four tasks with a validation split):

| Factor | Values |
|---|---|
| Model | G04, D2, G2 (+ DX if run) |
| Question | Q-gen, Q-gate |
| K | 100, 200 |
| λ | 0, 0.1, 0.3, 1.0 |

Rules: (1) the **small configuration** = best validation macro nDCG@100 among G04/D2/G2; (2) for that model, both
Q-gen and Q-gate are frozen at their own best K, λ (needed for H2); (3) DX, if run, is frozen the same way;
(4) ties within 0.005 go to the smaller K, then the smaller model; (5) after freezing, the validation table and
the frozen configurations are committed before any test run.

**Go rule:** if no small configuration beats the retriever by ≥ 0.03 on validation, no test run is made and the
result is reported as negative (as in Article 2's verifier).

## 6. Measures and statistics

- Primary metric: nDCG@100 on graded labels via WorkRB's evaluator (exponential gain as in the challenge), per task
  and macro over the five tasks; compared with the published leaderboard numbers (Table 4 of the challenge paper).
- Paired 95% CIs: bootstrap over queries, stratified by task, 10,000 resamples, for every difference against R and
  between Q-gen and Q-gate. Leaderboard systems have no per-query results, so they are compared as point estimates.
- H3a provenance statistic per extraction task; H3b macro MAP on public binary positives.
- Grade composition of the top-10 per query (graded-0 items per query; winner 0.15, BM25 6.1 per the paper).
- Agreement with the cascade on validation pairs (QWK of the Q-gate expected tier vs the released grade, with grades
  3 and 4 merged), compared with the paper's human–cascade QWK 0.69: describes how judge-like the reranker is.
- Cost: parameters (retriever + reranker), wall-clock on the MacBook (Apple M2, 16 GB), API dollars.

## 7. Exploratory (marked † in the paper)

Per-task errors; ESCO generic-skill prior (the paper's fourth limitation) checked by how often generic skills
(e.g. "work in teams") sit in the top-10; a transfer check of the same pipeline on course learning outcomes
(UniSkill, Apache-2.0) only if time remains after the test run.

## 8. Feasibility, budget, timeline

- **Smoke test (day 1, before the grid):** each local model loads on the M2 (MPS, else CPU) and scores 20
  validation queries × K = 100; a model is dropped if its measured throughput would put the full test run
  (1,873 × 200 prompts for Q-gen, ×3 for Q-gate) above **14 hours**. DX: one request to confirm the response format
  and that `usage.cost` matches $0.04/M input.
- **Budget rule for DX:** estimated test cost ≤ $4 for the frozen configuration (else K = 100); validation ≤ $1.5.
  Total project ≤ $10, target ≤ $5. Local models cost $0.
- **Security:** d1 and GLiDE ship their own model code (`trust_remote_code` / repo package); read it before running.
- Timeline: 10 Dec smoke test + data; 11 Dec validation grid + freeze + commit; 12 Dec test runs; 13–15 Dec paper;
  16 Dec citation audit and build check; 17 Dec submit. Article 1 shares the deadline: if the freeze slips past
  12 Dec, the author decides whether to continue for DG 2027 or move to a later venue.

## 9. Threats to validity (to state in the paper)

- Labels are LLM-made (cascade generous at grades 1–3); a judge-like reranker may score well partly by thinking like
  the judge. H2 and the QWK analysis quantify this; the paper must say so.
- Test labels are public; integrity rests on the commit trail and H3a, not on a hidden leaderboard.
- Results are not on the official CodaBench leaderboard.
- One retriever: reranking cannot recover what top-K missed (the challenge's BM25 + 35B reranker reached only 0.289).
- Vendor claims about the decision models are unverified; we measure, we do not rely on them.
- Scoop risk: the field is three months old; re-check arXiv on 12 Dec and before submission.

## 10. Outputs

Code `output/research/article3/src/`, results `out/`, decisions `DECISIONS.md`, spend `SPEND.md`, paper
`papers/article3/main.tex` (IEEEtran, `build.sh` with page check), citation audit `papers/article3/CITATION_AUDIT.md`.
