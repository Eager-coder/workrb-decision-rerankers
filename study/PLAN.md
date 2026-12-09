# Article 3 — pre-registered plan (v2, 2026-12-09)

Working title: **Graded Skill Extraction at Baseline Scale: Small, Untrained Judges versus Rerankers**
(alternative: "What a Two-Billion-Parameter, Training-Free System Reaches on the WorkRB Skill Extraction Challenge").

Status: v2 replaces v1 before any computation (reasons in `DECISIONS.md`, 2026-12-09 "v2"); risk assessment in
`ASSESSMENT.md`; milestones and review gates in `WORKFLOW.md`. Binding once committed; every later change goes to
`DECISIONS.md` with a date **before** the computation it affects.

Venue: IEEE DG 2027 (deadline 17 Dec 2026, 4–6 pages incl. references), separate from Article 2, which stays a valid
submission. Paid calls: **$10 hard cap, target ≤ $5** (`SPEND.md`). Local runs on the author's MacBook (Apple M2, 16 GB).

---

## 1. Problem and gap

ESCO skill extraction ranks 13,891 ESCO v1.1.0 skills for a job-ad sentence. The WorkRB challenge (RecSys-HR 2026;
Veys, Gascó, Decorte, arXiv 2611.03525) scores rankings with graded labels (0–4) and nDCG@100 (exponential gain)
over five test sets. Facts from the paper (full text read) and the winner's repository:

- Winner 0.8458 with 13.9B parameters (six backbones, ~250–300 GPU-h); ten best ≥ 0.811; baselines
  CurriculumMatch 0.6292 and ConTeXT-match 0.6075 (109.5M each).
- Every sized system uses ≥ 4.6B parameters; the organisers: nobody competed at the baselines' scale, so the
  challenge cannot say what a small system reaches.
- Binary-trained cross-encoders lowered graded nDCG (−0.0758, and 0.649 → 0.611): binary targets flatten the
  1 < 2 < 3 < 4 ordering the metric pays for.
- Training-free entries exist but are not small: hosted Claude on a top-200 (0.8109); twelve public dense retrievers
  with equal weights (0.806, size not given). Stock retrieve-then-rerank without tuning: 0.669.
- The winner's candidate pool: top concepts by 0.6·z(CurriculumMatch) + 0.4·z(ConTeXT) (two 109.5M encoders).

**Gap:** the best a training-free system of ≤ 2.5B parameters reaches, and which kind of small scorer — a
retrieval-trained reranker or a judge-trained "System One" decision model — gets there. Decision models as
rerankers in general are not new (arXiv 2610.34816, binary RAG); graded skill relevance at this size is.

Fit with the dissertation: methods for semantic matching of texts to ESCO skills, the step that skill-based career
tracking in a digital university depends on.

## 2. Research questions and hypotheses

- **RQ1 (baseline scale).** What macro nDCG@100 does a training-free system of ≤ 2.5B parameters reach?
- **RQ2 (scorer type).** At matched size, does a judge-trained decision model order graded candidates better than a
  retrieval-trained stock reranker?
- **RQ3 (circularity and integrity).** Does the gain depend on asking the label cascade's own questions, and is it
  obtained without the withheld annotation and without losing the human positives?

Evaluated once on the **test** split with configurations frozen on validation (Section 5):

- **H1 (primary).** The frozen best small configuration (≤ 2.5B parameters at inference, counted as in the challenge
  paper) improves macro nDCG@100 over its own candidate pool ranked alone: paired 95% bootstrap CI lower bound
  **> +0.05**.
- **H2 (circularity).** Q-gen reaches ≥ **80 %** of Q-gate's gain over the pool (same model, K, λ). Reported in any case.
- **H3a (no leakage).** Provenance statistic of the challenge paper's Section 7 in **[0.40, 0.70]** on each of the four
  extraction tasks (clean submissions: medians 0.48–0.63; leaking: 1.0).
- **H3b (no binary harm).** Macro MAP on the original human positives (four extraction tasks) not lower than the
  pool's by more than **0.02**.
- **H4 (scorer type).** The frozen ≤ 0.6B decision-model configuration (GLiDE-0.4B) vs the better of the two
  ≤ 0.6B stock rerankers, each frozen on validation with the same pool and K grid: macro nDCG@100 difference,
  paired 95% CI. Direction expected: decision model ahead (graded judgement vs binary training). Supported if the
  CI excludes 0 in that direction; the opposite direction is reported as a refutation.

Descriptive bands: ≥ 0.75 clearly beyond the baselines; ≥ 0.7821 level with the smallest sized system (4.6B);
≥ 0.811 top-10 level. Paired minimum detectable effect ≈ ±0.015 (challenge paper).

## 3. Data

- WorkRB 0.6.0 (`pip install workrb`, Apache-2.0); graded tasks `HouseGradedSkillExtractRanking`,
  `TechGradedSkillExtractRanking`, `TechWolfGradedSkillExtractRanking`, `SkillSkapeGradedSkillExtractRanking`,
  `ESCOGradedSkillNormRanking`; HF `TechWolf/Skill-extraction-*-graded`, `TechWolf/Skill-normalisation-ESCO-graded`
  (CC BY 4.0, BEIR layout: corpus with preferred label + description, full query × corpus qrels).
- Queries: validation 286 (House 61, Tech 75, SkillSkape 100, SkillNorm 50), test 1,873 (261 / 338 / 324 / 500 / 450).
- Binary counterparts (H3b): WorkRB's original extraction tasks with human positives.
- Skill text for scorers: preferred label + description from the benchmark corpus.
- **Test labels are public:** no test metric before the frozen configurations and the validation table are committed
  (hash in `DECISIONS.md`); one test run per frozen configuration; any rerun logged with its reason.
- No label-derived parameters: nothing is trained, and no per-skill priors are estimated from labels (the paper's
  +0.023 prior exploit is not used). Validation labels are used only for the discrete choices in Section 5.

## 4. Systems

**Candidate pools** (retrieval only, 0.22B at most):
- P1: CurriculumMatch alone (`Aleksandruz/skillmatch-mpnet-curriculum-retriever`, 109.5M).
- P2: 0.6·z(CurriculumMatch) + 0.4·z(ConTeXT-match), weights as published by the winner (not re-fitted).

**Scorers** (zero-shot, no training):

| ID | Model | Type | Params | Licence | Where |
|---|---|---|---|---|---|
| G04 | `fastino/GLiDE-0.4B` | decision model (encoder) | 0.40B | Fastino Community | M2 |
| G2 | `fastino/GLiDE-2B` | decision model | 1.88B | Fastino Community | M2 |
| D2 | `LiquidAI/d1-2B` (fallback `d1-3B`) | decision model | ~2B (3.1B) | LFM Open 1.0 | M2 |
| BR | `BAAI/bge-reranker-v2-m3` | stock cross-encoder reranker | 0.57B | Apache-2.0 | M2 |
| QR | `Qwen/Qwen3-Reranker-0.6B` | stock LLM reranker (yes/no readout) | 0.6B | Apache-2.0 | M2 |
| DX | `nace-ai/drex-v1.5` | decision model, size reference | 9B | Nace Open RAIL-M | OpenRouter `api/alpha/decisions` |

DX is outside the small band; it is run only if the budget rule (Section 8) holds and is reported as a reference.

**Question formats** for decision models (wording fixed in `src/questions.py` and committed before any validation
run; written from the rubric in Section 2 of the challenge paper, not copied from the released cascade prompts):
- **Q-gen:** one yes/no question — does the job-ad sentence require or clearly imply this skill? s = P(yes).
- **Q-gate:** three yes/no questions mirroring gates 1–3 (same occupational domain; activity mentioned or directly
  implied; right granularity). s = p1 + p1·p2 + p1·p2·p3. Gate 4 (gold-positive list) is not used by any system.
Stock rerankers use their documented query/document format (QR: its yes/no instruction template with a fixed task
instruction written before any run).

**Final ranking:** rerank the pool's top-K by s' = s + λ·z(pool score) (ties by pool score); ranks K+1… keep pool order.

**Size accounting:** sum of distinct backbones loaded at inference (challenge paper, Table 5 rule).

## 5. Choices made on validation only

| Factor | Values |
|---|---|
| Pool | P1, P2 |
| Scorer | G04, G2, D2, BR, QR (+ DX) |
| Question (decision models) | Q-gen, Q-gate |
| K | 100, 200 |
| λ | 0, 0.1, 0.3, 1.0 |

Rules: (1) per scorer and question format, freeze the (pool, K, λ) with the best validation macro nDCG@100 over the
four tasks that have a validation split; (2) the H1 small configuration is the best frozen ≤ 2.5B one; (3) H2 uses
the H1 model with both formats; (4) H4 uses G04 vs the better of BR/QR; (5) ties within 0.005 → smaller K, then
smaller model, then P1; (6) the full validation table and frozen configurations are committed before any test run.
Validation is small (286 queries, ±0.015 detectable); the selection effect on test is reported (validation vs test).

**Go rules (from `WORKFLOW.md`):** G0 — oracle ceiling (pool top-K reordered by true grades, validation) ≥ 0.80 for
some pool at K ≤ 200, else stop. G1 — on a 60-query validation subset at least one ≤ 2.5B scorer beats its pool by
≥ 0.03, else stop. G2 — on full validation some small configuration beats its pool by ≥ 0.03, else no test run.

## 6. Measures and statistics

- nDCG@100 graded via WorkRB's evaluator, per task and macro over five tasks; recomputed independently from the qrels
  with our own implementation (must agree to 1e-6).
- Paired 95% CIs: bootstrap over queries, stratified by task, 10,000 resamples; leaderboard entries compared as
  point estimates (no per-query results published).
- H3a provenance statistic; H3b MAP on human positives; grade composition of the top-10 (graded-0 items per query;
  winner 0.15, BM25 6.1); QWK of Q-gate expected tier vs released grades on validation pairs (grades 3–4 merged),
  read against the paper's human–cascade 0.69.
- Cost: parameters, MacBook wall-clock per 1,000 queries, API dollars.

## 7. Exploratory (marked † in the paper)

Per-task and per-grade errors; generic-skill share of top-10; listwise vs pointwise is out of scope; UniSkill
course-outcome transfer and TalentCLEF 2026 Task B only if time remains.

## 8. Feasibility, budget, timeline

- Throughput rule (M1): a local scorer is dropped if the measured rate puts its full test run (1,873 queries × K,
  ×3 prompts for Q-gate) above **14 h**; then K = 100 is tried before dropping.
- DX budget: validation ≤ $1.5; frozen test ≤ $4, else K = 100; total ≤ $10, target ≤ $5.
- Security: read the model code of GLiDE (`glide/` package) and d1 (`trust_remote_code`) before running it.
- Dates: 10 Dec M0–M1; 11 Dec M2 (validation grid, freeze, code audit); 12 Dec M3 (test, result audit); 13–15 Dec
  M4 (paper, referee review, citation audit); 16 Dec M5 (final checks); 17 Dec submit. If the freeze slips past
  12 Dec, the author decides whether to continue for DG 2027 or move to a later venue.

## 9. Threats to validity (to state in the paper)

LLM-made labels (generous at grades 1–3) and LLM-distilled scorers (H2 and QWK quantify; shared by the leaderboard);
no released human-graded manifest; public test labels (commit trail, H3a); not on the official leaderboard; English
only, one benchmark; vendor models' training data unknown; validation too small to rank close configurations;
scoop risk (re-check 12 Dec and before submission).

## 10. Outputs

Code `src/`, results `out/`, `RESULTS.md`, `REPRODUCE.md`, `requirements.lock`; reviews `review/`; paper
`papers/article3/` (`main.tex`, `build.sh`, `refs.bib` via `add_bibtex`, `CITATION_AUDIT.md`, `review/`).
