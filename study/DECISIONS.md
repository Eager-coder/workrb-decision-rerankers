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

## 2026-12-09 — responses to code audit A0 (`review/CODE_AUDIT_M0.md`), before any reranking
Verdict PASS WITH FINDINGS; every M0 number independently reproduced (raw parquet, third nDCG implementation).
1. (major) Inputs pinned: `out/manifest.json` holds sha256 of all cached task/score files and the HF snapshot commits
   of the five datasets and two retrievers; `src/manifest.py check` verifies; later scripts call `verify()`.
2. (major) Test guard: `src/guard.py`. Labels are stripped unless `load(..., labels=True)`; test labels need either the
   purpose `P1-baseline-reproduction` or a committed `out/frozen/FROZEN.json`. Every test-label read is appended to
   `out/test_access.log` (committed). A3 checks that log against the freeze commit (WORKFLOW updated).
3. (minor) Ties, fixed now: final rankings are explicit permutations from a stable sort on
   (final score desc, pool score desc, ESCO index asc); WorkRB is fed n − rank so both evaluators see the same order.
   In s' = s + λ·z(pool), z is taken over the query's K candidates being reranked (mean, population std).
4. (minor) The auditor's raw-data check is committed as `src/check_raw.py` (output `out/m0/raw_check.json`).
5. (minor) Cached tasks now store raw query ids (`qids`, matched by text; all 9 splits verified). The 60-query subset,
   per-query outputs and the bootstrap are keyed by id.
6. (minor) SkillNorm queries are skill terms, not sentences: questions get two wordings fixed in `src/questions.py`
   before any validation run — one for job-ad text (four extraction tasks), one for a skill term (SkillNorm) —
   with the same meaning; stock rerankers get the matching instruction.
7. (minor, disclosure) The first data cache (21:34–21:37) included test labels and was written a minute before the
   "M0 definitions" commit (21:38); only label counts were printed, no metric. The TechWolf comment in `data.py` fixed.
8. (info → rule) G0 passes only at K = 200 (validation ceiling P2 0.899; at K = 100 0.798, below 0.80 even for a
   perfect scorer). K = 300 has ceiling 0.929. **Rule fixed now:** a scorer's K grid becomes {100, 200, 300} if its
   M1 throughput puts the full test run at K = 300 within the 14-h limit; otherwise {100, 200}. Same tie rule
   (smaller K wins within 0.005).

## 2026-12-10 — M1 questions, subset and readouts (before any scorer is run on any query)
- **Question wording** fixed in `src/questions.py` (committed with this entry): two wordings (job-ad text / skill term);
  skill shown as "label: description" from the benchmark corpus.
- **Third format Q-score added** (one `score` question with five ordered levels, s = expected level). Both GLiDE and
  d1 offer a native ordered-score question type; it is the most direct match to graded relevance and costs one pass
  like Q-gen. It joins the validation grid (PLAN §5) as a third question format; H2 stays Q-gen vs Q-gate; Q-score is
  reported for every decision model. It shares the circularity of Q-gate (it paraphrases the grade definitions).
- **Readouts:** Q-gen and Q-gate use P(yes) (`noul`); Q-score uses `expected_level` (GLiDE) or the probability-weighted
  level (d1); stock rerankers use P(relevant) (bge: sigmoid of the logit; Qwen3-Reranker: softmax over yes/no).
- **Subset for G1:** `src/subset.py`, 15 validation queries per task (60), seed 20261210, drawn by id without labels
  (`out/m1/subset_qids.json`). G1 is judged on the subset at K = 200 with λ = 0 and λ = 0.3 (pool P2), macro over the
  four tasks; the best ≤ 2.5B scorer × format must beat P2 alone by ≥ 0.03 in either λ.
- **Precision/device:** decision models and Qwen3-Reranker in bf16 on MPS, bge in fp32 on MPS; batch composition can
  move probabilities slightly (GLiDE card); all scores cached per (model, format, query id, skill index).

## M1 implementation checks before the registered screen
- The screen requires MPS. A query's cached timing measures its original, synchronized inference call. The
  cache fingerprints the ordered candidate batch, model revision, prompt and adapter source, and runtime.
  Partial runs have their own output paths. For G1, the gate verifies all 60 registered query IDs, positive
  per-query durations, and matching MPS timing metadata before recomputing metrics. It reports the registered
  K=200 quality threshold and the combined quality and throughput eligibility verdict. K=100 timing is
  measured separately for configurations that exceed the 14-hour projection at K=200.
- D2 requires torchvision and Pillow even with text-only inputs. Its pinned vendored LFM3 code fails to
  import with the optional Hub kernels package in the original environment. Run D2 in a separate environment
  built from the same lock with the optional `kernels` line omitted, and request `use_kernels=False`.
  D2 keeps its pinned checkpoint, native scorer, default question grouping, bf16, and MPS.
- The D2 smoke check uses 17 candidates to cross its native 16-question set boundary. It showed that changes
  to order and grouping can change both scores and ranks. A fresh repeat matched all scores in the same order.
  The registered screen keeps the existing P2 candidate order and D2's native grouping. Each timing and score
  cache applies to its exact ordered batch. See `review/CODE_AUDIT_M1.md` for the measured comparisons.

## 2026-12-10 — d1 question grouping (before the registered screen)
Codex's M1 smoke checks (`review/CODE_AUDIT_M1.md`) showed d1-2B scores depend on candidate order and on the
native grouping of questions (16 per set): reversal moved Q-gen scores by up to 0.17 and changed top ranks; a
same-order repeat reproduced every score exactly. Rule:
- **Primary (all d1 results, validation grid and test):** the model's default grouping, candidates in pool order
  (the order a user would pass them). Deterministic given order; this is how the vendor ships the model.
- **Sensitivity (exploratory †, validation subset only, after the registered screen):** the frozen d1 format with one
  question per set (`set_size=1`, each pair answered alone), reported as nDCG difference and rank changes. It does not
  enter any selection or gate.
- The paper reports the order/grouping dependence as a property of d1 (GLiDE and both stock rerankers were
  order-invariant in the same check).
- (2026-12-10, environment) `transformers` 5.27 depends on `kernels`, so omitting the line from the lock does not
  remove it; `.venv-d2` is built from the lock and then `pip uninstall kernels`. d1-2B then loads on MPS (≈50 s).

## 2026-12-10 — scoring hardware moves to one rented GPU (before any registered screen run)
Reason: measured Mac (M2, MPS) rates (bge 46, Qwen3-Reranker 8.6, GLiDE-0.4B ≈ 11.5 pairs/s on 4 queries) put the
registered grid and test runs at several days, beyond the deadline. The author's NVIDIA Brev credit (HackAlem AI
coupon, $50) pays for one rented GPU.
- **All registered scoring** (M1 60-query screen, M2 validation grid, M3 test) runs on **one Brev instance type
  (NVIDIA L40S, CUDA, bf16 as before)**, Linux, the same pinned model revisions, question wording and code; Python
  packages from `requirements.lock` with CUDA wheels of the same versions; d1 in its own env without `kernels`
  (`use_kernels=False`), as on the Mac. If the L40S type is unavailable, one other bf16 GPU type is used for all runs
  and named here before use.
- **Mac efficiency** (PLAN §6 "MacBook wall-clock") is reported from MPS timing runs (`--limit` runs on the same
  subset queries), not from the GPU; GPU throughput is reported separately.
- **Agreement check before the registered screen:** the Codex MPS smoke batches (`out/m1/smoke/order_*.json`) are
  re-scored on the GPU; max absolute score differences and rank agreement are reported. Not a gate; if a scorer's
  GPU and Mac rankings disagree grossly (Kendall τ < 0.8 on any smoke batch), work stops and the author decides.
- **Throughput rule** (14 h per configuration's full test run) is applied to the GPU rates.
- **Spend:** Brev usage is logged in `SPEND.md` (separate line, paid from the coupon, not the $10 API cap); the instance
  is stopped when idle; stop and ask the author if Brev spend would exceed $30.
- (2026-12-10, GPU environment) The Brev L40S has NVIDIA driver 565 (CUDA ≤ 12.7); PyTorch 2.15.0 is published only
  for CUDA 13.2, so the GPU uses **torch 2.14.1+cu126** (GLiDE's own requirements pin 2.14.0); every other package as
  in `requirements.lock`, Python 3.12. Code: device chosen as cuda > mps > cpu; registered screens refuse any device
  but cuda; Mac `--limit` timing runs and smoke files carry a device tag so they never overwrite each other.
  Agreement check: `src/gpu_agree.py`.
- (2026-12-10 ~01:00, before any GLiDE-2B screen) GPU–Mac agreement passed for all five scorers (min Kendall τ 0.980,
  `out/m1/gpu_agreement_*.json`). GLiDE-2B's linear-attention layers fall back to a slow reference path without
  `flash-linear-attention`, which the GLiDE card lists as "optional (recommended)" and pins at 0.5.2. **GLiDE-2B runs
  in its own env `.venv-g2` = GPU env + `flash-linear-attention==0.5.2`** (triton 3.8.0). The agreement check is
  re-run in that env (the no-fla result is kept as `gpu_agreement_g2_nofla.json`); the cache fingerprint now includes
  the fla version, and any partial no-fla GLiDE-2B cache is deleted before the screen. Other scorers are unaffected
  (no linear-attention layers).

## 2026-12-10 — M2 grid implementation rules (before any M2 run; run only if G1 passes)
- Script `src/m2_grid.py`, tested on synthetic scorers: an echo scorer reproduces the pools alone (P1 0.6416,
  P2 0.6499) and an oracle scorer reproduces the M0 ceilings (P2 K=200 0.8990, K=100 0.7976).
- **Scoring:** order-invariant scorers (bge, Qwen3-Reranker, both GLiDE; reversal-tested in M1) score, per validation
  query, one batch = union of P2 and P1 top-Kmax (P2 order, then P1-only items); every (pool, K ≤ Kmax) reads its
  scores from it. d1 (order/grouping-dependent) scores one batch per (pool, K) in that pool's own order — the same
  batches it would see at test time.
- **K grid:** {100, 200}; plus 300 for a scorer × format whose M1 GPU throughput projects its full test run at
  K = 300 within 14 h (A0 rule 8). A scorer × format projected over 14 h at K = 200 gets {100} only; over 14 h at
  K = 100 it is dropped (reported).
- **Formats entering M2:** all registered formats of all five scorers that pass the throughput rule, whether or not
  each one passed G1 individually (G1 is a single go/no-go for the study, PLAN §5).
- **Selection (frozen proposal):** per scorer × format, best validation macro (four tasks) over pool × K × λ; within
  0.005 of the best → smallest K, then P1, then highest macro, then smaller λ. H1 configuration = best frozen
  configuration overall; within 0.005 → smaller total parameters (parameter counts from the weight files:
  bge 0.568B, Qwen3-Reranker 0.596B, GLiDE-0.4B 0.395B, GLiDE-2B 1.882B, d1-2B 1.918B incl. 0.189B unused vision
  tower; pools P1 0.110B, P2 0.219B). H4 pair: GLiDE-0.4B frozen vs the better frozen of bge / Qwen3-Reranker.
- The freeze itself (`out/frozen/FROZEN.json`) is written only after the author approves the proposal.

## 2026-12-10 ~01:30 — responses to result audit A1 (`review/RESULT_AUDIT_M1.md`), before the M2 selection
Verdict PASS WITH FINDINGS; all 11 screens recomputed from raw GPU scores (max diff 3.3e-16); G1 robust
(bootstrap 95% CIs of the top gains exclude 0.08).
1. (major, ties) bf16 readouts tie often (Qwen3-Reranker 73 % of candidates, d1 Q-gen 67 %, GLiDE Q-gen 15–23 %).
   **Kept bf16** (vendor default, the deployed setting); ties fall to pool order by the registered rule (λ > 0 breaks
   them the same way). Reported: tie rate per scorer × format; exploratory † fp32-readout check on the 60-query
   subset for Qwen3-Reranker and d1 Q-gen after M3 (not used for any selection).
2. (major, λ scale) Scores live on [0,1] (gen, rerankers), [0,3] (gate), [0,4] (score), so one λ means different
   weights. **H2 and every format comparison are made at each format's own frozen (pool, K, λ)**, not at a shared λ.
   PLAN §2 H2 wording "(same model, K, λ)" is replaced by "same model, each format at its own frozen configuration".
3. (major, batch) bf16 scores move up to ~0.02 with batch composition. **The test run uses exactly the M2 batch
   procedure**: order-invariant scorers score the union of P2 and P1 top-300 per query (P2 order, then P1-only
   items), and the frozen (pool, K) reads its candidates from that batch; d1 scores the frozen (pool, K) batch in pool
   order (as in M2). Validation and test therefore see identical batch construction. Reported: M1-vs-M2 score
   agreement on the 60 subset queries.
4. (minor) Code identity per run is carried by the fingerprint (hashes of `scorers.py`, `questions.py`, manifest);
   from M2 on, run logs also record the uploaded code archive's git commit.
5. (minor) Disclosure: the M2 rules (03e1204f, 00:50) were committed after the bge and Qwen M1 screens were visible
   (00:47–00:48 UTC+5); they fix no choice that depends on those results. Correction: the fla entry above says
   "~01:00"; it was committed at 00:48 (142ede5a), before the GLiDE-2B screen (00:55).
6. (minor) Subset deltas are noisy (Qwen3-Reranker P(Δ ≥ 0.03) = 0.66); λ was the better of two. Selection and all
   claims rely on the full validation (M2) and test (M3), not on M1.

## 2026-12-10 ~03:15 — two identical L40S for the test run (author approved "Yes, set it up"; before any test run)
- Second instance `art3-l40s-b`: same Brev type `l40s-48gb.1x` (Crusoe, $1.74/h), same driver 565.57, same envs
  (`setup.sh` incl. `.venv-g2` with flash-linear-attention 0.5.2), same code archive (git HEAD) and pinned snapshots;
  `manifest check` passed. Device name is identical, so cache fingerprints are shared.
- **Agreement rule, fixed before it is measured** (`src/gpu_pair.py`): machine B re-scores, for every scorer × format,
  2 M1-screen batches per validation task that machine A scored (8 batches per configuration, A's cache copied
  over). B is used only if every batch has Kendall τ ≥ 0.99 and max |diff| ≤ 0.01 against A; otherwise all registered
  runs stay on machine A. Results in `out/m1/gpu_pair_<scorer>.json`.
- Use: the test run is split by scorer × format between A and B (each GPU runs one job at a time, so per-job
  throughput stays clean); which machine ran each job is recorded in its log. Throughput claims keep using the M1
  timings.

## 2026-12-10 ~04:30 — FREEZE (author approved: "Approve, full run"; before any test metric of M1–M3 configurations)
- Frozen settings = `out/m2/frozen_proposal.json` (registered rule; re-derived by A2), written with roles to
  `out/frozen/FROZEN.json`.
- Gap completions (A2 findings 1–2), as proposed in `review/FREEZE_PROPOSAL.md`: (a) ties within 0.005 not resolved
  by K / model / pool → higher validation macro: **H1 = GLiDE-2B score (P1, K 300, λ 0.1)**; (b) **H4 = GLiDE-0.4B gen
  vs Qwen3-Reranker-0.6B**, other GLiDE-0.4B formats reported only; (c) **H2 decided by the test point estimate**
  gain(gen)/gain(gate) ≥ 0.80 for GLiDE-2B, each at its own frozen configuration, 95% CI and gen/score ratio
  reported; (d) M3 logs record git HEAD, dirty flag and file hashes; macro uses nanmean with n.
- Scope: **all 11 configurations** on the full test set (1,873 queries), one run each, split over machines A and B
  as in FROZEN.json; B re-checked against A after restart before use. Batch procedure = M2 (A1 response 3).

## 2026-12-10 ~08:55 — M3 analysis definitions (before any test-label read for M3)
`src/m3_analysis.py`, dry-run on validation (`out/m3_dryrun_val/`): reproduces every M2 frozen macro and the A2
bootstrap CIs (H1 +0.116 [0.105, 0.127]; H2 0.869 [0.825, 0.915]; H4 +0.042 [0.034, 0.050]).
- All per-query measures use the FULL final ranking (top-K reranked, then the rest in pool order).
- **H3a** (challenge paper §7, read in full 2026-12-10): per query, P(rank of a random 4-human item < rank of a
  random 4-jury item), ties ½; 4-human = grade-4 items that are original human positives (WorkRB binary tasks,
  `src/human_pos.py`, matched by sentence text and skill label; all human positives are grade 4 on validation),
  4-jury = the other grade-4 items; queries with both sets non-empty. The paper does not state how queries are
  aggregated: **per-task mean** is the decision value, per-task median reported. Range [0.40, 0.70] on each of the
  four extraction tasks, for the H1 configuration; all systems reported.
- **H3b**: AP on the original human positives over the full ranking (MAP = mean over queries, macro over the four
  extraction tasks), H1 configuration vs its own pool (P1); decision on the point estimate (≥ −0.02), paired 95% CI
  reported; MAP@100 (zero-fill) reported too.
- Bootstrap: queries resampled within task, 10,000 draws, seed 20261210; macro = mean over tasks of nanmean.
- Also reported: top-10 graded-0 count and mean grade; per-configuration share of tied candidate scores.

## 2026-12-10 ~09:45 — responses to result audit A3 (`review/RESULT_AUDIT_M3.md`); no registered decision changes
Verdict PASS WITH FINDINGS; every test number recomputed from raw scores by independent code; no out-of-order
test-label read; provenance of all 11 score files consistent with the freeze.
1. (major, wording) H3b passes on the macro (+0.012 [−0.004, +0.028]) but SkillSkape loses human positives
   (AP −0.055 [−0.078, −0.032]); vs P2 macro MAP is −0.014. The paper reports the per-task MAP table and does not
   claim "without losing the human positives"; wording: "no loss on average; a loss on SkillSkape".
2. (major, wording) H1 test 0.747 [0.741, 0.753] is below the 0.75 band; leaderboard numbers are point estimates
   and are presented as context only (gap to the smallest sized system 0.7821: −0.035).
3. (minor) d2 gen/gate ratio is reported both at own pools (1.080) and with both gains over P2 (0.937 [0.905, 0.972]).
4. (minor) H4 compares frozen configurations (different pool/K/λ) and Qwen3-Reranker ties 73 % of candidates:
   no mechanism is claimed until the exploratory fp32-readout check is done.
5. (minor, disclosure) the test-access log began after the M0 baseline reproduction (only P1 read, as allowed).
6. (minor) H3a reported with n per task (Tech: 48 queries).

## 2026-12-10 ~10:00 — framing (author decision: "Both, efficiency first")
Headline = efficiency: a ≤ 2.1B training-free reranker on the CurriculumMatch pool reaches 0.747 test macro
nDCG@100 (+0.118 over the official baseline). Second finding = scorer type (H4): judge-trained decision models vs
same-size stock rerankers, with the mechanism left open until the fp32-readout check. Leaderboard as context only.
- (2026-12-10) Title kept by the author: "Two Billion Parameters, No Training: Decision Models as Rerankers for
  Graded Skill Extraction".

## 2026-12-10 11:58 (header first said ~12:10; corrected to the commit time) — exploratory † checks after referee round R1 (`papers/article3/review/R1.md`); before computing
R1 (major) found on validation that at λ = 0 GLiDE-0.4B gen and Qwen3-Reranker are level (P1/300 0.664 vs 0.661);
the H4 gap appears with fusion. Registered results stay as they are; these checks are exploratory and marked †.
1. **Stock-reranker readout †.** bge-reranker-v2-m3 and Qwen3-Reranker-0.6B re-scored in **fp32 weights with the raw
   logit** (no sigmoid) on the M2 validation union batches and the M3 test union batches (one L40S, ~25 GPU-min).
   Readouts compared: sigmoid (registered) vs raw logit; tie share reported. Selection of (pool, K, λ) for the logit
   readout on validation by the registered rule, then one test evaluation.
2. **Matched-setting table †** for all order-invariant scorers (bge, Qwen, GLiDE-0.4B ×3, GLiDE-2B ×3): every
   pool ∈ {P1, P2} × K ∈ {100, 200, 300} × λ ∈ {0, 0.1, 0.3, 1}, read from the existing union batches, on validation
   and test (test labels read with purpose `M3-exploratory-matched`, logged). d1 is excluded (order-dependent batches
   exist only for its frozen setting on test).

## 2026-12-10 13:01 (header first said ~13:10; corrected to the commit time) — exploratory † item 3, after seeing the validation logit grid; before computing it
Validation (item 2) showed the fp32 logit readouts of Qwen3-Reranker and bge peaking at λ = 1, the edge of the
registered grid (Qwen logit P2/300/λ1 = 0.719 vs registered sigmoid 0.684; GLiDE-0.4B gen 0.729). The registered
fusion adds λ·z(pool) to the raw score, so λ is not comparable across score scales (P 0–1, expected level 0–4, logits
about ±10). **Scale-free fusion †:** s' = z(s) + λ·z(pool), both z over the K candidates, λ ∈ {0, 0.1, 0.3, 1, 3},
for every order-invariant scorer and readout (GLiDE ×3 formats ×2 sizes, Qwen and bge sigmoid and fp32 logit), all
pools and K. Per scorer, (pool, K, λ) chosen on validation by the registered rule; test evaluated once for these
choices, with paired bootstrap of GLiDE-0.4B gen minus each stock readout (same rule as H4). The registered results
and H4 verdict stay as reported; these are labelled exploratory in the paper.

## 2026-12-10 ~14:50 — exploratory † item 4: a ~2B stock reranker (author's go 2026-12-10); before computing
Question (R1 finding 7, R2): does the 2B result need a decision model, or does any good ~2B reranker read correctly
reach it? Model: **Qwen/Qwen3-VL-Reranker-2B** (2.13B, Apache-2.0, revision 4bd860ac4f15ad1897a214615cccc700f8f71818),
same family as Qwen3-Reranker-0.6B; sentence-transformers CrossEncoder as on the model card, **raw logit readout**
(the card's default LogitScore head), instruction = `QR_INSTRUCTION` (as for Qwen3-Reranker-0.6B), skill text as for
all scorers. Precision: fp32 weights if the smoke test projects ≤ 3 GPU-hours for val + test; otherwise bf16 weights
(tie share reported). Batches: the same M2 validation and M3 test union batches (P1 ∪ P2 top-300). Analysis: as items
2–3 (`x_matched.py` raw and z, `x_select.py`): per-scorer (pool, K, λ) on validation by the freeze rule, one test read
(purpose `M3-exploratory-matched`), paired bootstrap of GLiDE-2B score / gen and GLiDE-0.4B gen minus this reranker.
Reading of outcomes, fixed now: GLiDE-2B ahead with 95% CI excluding 0 on test → "at matched size a decision model
used as released beats this stock reranker"; CI including 0 or reranker ahead → the paper's framing moves from
decision models to small rerankers (title is the author's decision). GPU: one L40S, stopped automatically by a local
watcher when scoring ends; expected spend ≈ $3 (total ≈ $30.5, above the $30 stop rule, authorised by the author).
- (2026-12-10 15:00, item 4 amendment before any test scoring; header first written as ~15:15, corrected to the commit time) Smoke test (8 validation queries): bf16 weights tie
  on 98% of candidates (logit output quantised; Kendall τ vs fp32 0.93–0.95), so fp32 is used, as the rule above
  already implies (projected ≈ 2.95 GPU-h at 69 pairs/s). Cost ≈ $5.5, GPU total ≈ $33 of the $50 credit — approved by
  the author after being told the new figure. Validation and test run in one job; the machine is stopped by a local
  watcher when the job ends.
- (2026-12-10 ~18:35, outcome, recorded after computing) Test, per-scorer settings selected on validation by the
  freeze rule (`out/x_matched/selected{,_z}.csv`, `selected{,_z}_diffs.csv`): Qwen3-VL-Reranker-2B logit 0.719 (raw) /
  0.718 (z). GLiDE-2B score minus it: +0.028 [0.024, 0.032] raw, +0.029 [0.026, 0.033] z; GLiDE-2B gen: +0.015
  [0.012, 0.019] / +0.017 [0.014, 0.021]; GLiDE-0.4B gen: +0.002 [−0.001, 0.006] / +0.002 [−0.002, 0.006]. By the
  reading fixed above: "at matched size a decision model used as released beats this stock reranker"; the title stays.
  Item 5: Qwen fp32 sigmoid 0.667 / 0.666 vs bf16 probabilities 0.667 / 0.666 — the gain is the readout, not precision.
  Test access: 10 log lines at 18:05–18:27 = 2 runs × 5 tasks.

## 2026-12-10 15:02 (header first written as ~15:40, corrected to the commit time) — exploratory † item 5 after referee round R2 (`papers/article3/review/R2.md`); before computing
R2 (findings 1–2): the Qwen † row changed weight precision (bf16→fp32) and readout (P→logit) at once; saturation, not
the bf16 tie share, is the evidence for the mechanism. Add the readout **"P, fp32" = sigmoid of the stored fp32
logits** for Qwen3-Reranker-0.6B and bge (no GPU), and the saturation share (P < 0.01 or > 0.99) for every
probability readout. Computed with item 4 in the same `x_matched.py` runs (raw and z) — no separate test read;
selection on validation by the freeze rule. R2 finding 3: the paper will say that full test grids were computed for
the † table and released, and that no reported row was selected on test; grid values that were not selected on
validation are never quoted.

## 2026-12-10 ~19:30 — reproduction check of the registered test analysis (before running)
Final check pass: `m3_analysis.py test` failed from a clean checkout because it read uncompressed test scores, which
are kept only gzipped (`out/m3/scores/*.json.gz`). Loader fixed to fall back to the `.json.gz` file; the gzipped
contents are checked against `out/m3/scores_sha256.txt`. The analysis is re-run unchanged as a reproduction (one more
guard line, purpose `M3-test-evaluation`); `out/m3/analysis.json` must come out identical. No new analysis.

## 2026-12-14 18:43 (header first written as 18:45, corrected to the commit time) — exploratory † item 6 after an external review relayed by the author; reporting, no new scoring
Question: does the cascade-derived `score` wording trade agreement with the original human positives for graded nDCG?
Disclosure: the point estimates were already visible in the registered analysis (`analysis.json` → `H3b.map_all`,
`H3a.all_systems_mean`, computed 2026-12-10 for every frozen configuration), and during the review on 2026-12-14 an
ad-hoc paired bootstrap from `out/m3/per_query_metrics.csv` (seed 0, 5,000 draws) gave GLiDE-2B gen − score MAP
+0.027 [0.015, 0.038] over the four extraction tasks and +0.045 [0.030, 0.060] on SkillSkape. So this is not a blind
analysis; it adds no new test read, no new scores and no selection (both are frozen configurations, P1/300, λ=0.1).
What is reported (paper Table V, †; first written as "Table IV", corrected 2026-12-14): provenance statistic and MAP per task for GLiDE-2B gen next to score and P1;
ΔMAP gen − score per task and over the four tasks, paired bootstrap as the registered analysis (queries resampled
within task, 10,000 draws, seed 20261210; macro CI as `boot_macro`). Generated by `src/tables.py`; the registered
score − P1 rows are produced by the unchanged code path and must come out identical.
Reading: a CI excluding 0 → "the generic question keeps more of the human positives' ranking than the cascade-derived
question, at a smaller graded gain"; stated as exploratory, not as a hypothesis test.

## 2026-12-14 — title (author decision, after external review)
"No Training" was broader than the paper's claim (models are pretrained; pool, K, λ and format were chosen on labelled
validation queries). Author chose: "Two Billion Parameters, No Fine-Tuning: Decision Models as Rerankers for Graded
Skill Extraction". Referee reports R1/R2 keep the old title as historical records.
