# Result audit A3 — milestone M3 (test run, H1–H4)

Independent auditor, 2026-12-10. I did not write the code or run the experiments. Inputs: commit `8fa1a4fe`
(`out/m3/*`, `out/test_access.log`, `out/frozen/FROZEN.json`), `data/test/*.json` (read directly as JSON; the freeze is
committed), `data/scores/{cm,ctx}/test/*.npy`, and WorkRB 0.6.0's binary extraction tasks (local HF cache, offline).
No project file was changed except this report. Scratch scripts are in
`/private/tmp/claude-501/s/507320956692/scratchpad/a3audit/`: `human.py`, `recompute.py`, `stats.py` and `extra.py`.
They import no project module (`rerank.py`, `metrics.py`, `m3_analysis.py`, `m3_test.py`, `data.py` and `guard.py`
were not used). They contain their own P2 fusion (population-SD z per query over all 13,891 skills), stable candidate
order (score desc, index asc), union and d2 batch construction, z(pool) over the K candidates, the tie rule (final
desc, pool desc, index asc) via Python's sort, the rest of the ranking in pool order, and a pure-Python nDCG@100 with
2^g−1 gain. They also contain their own AP, provenance statistic and stratified paired bootstrap (seed 777, 10,000 draws).

**Verdict: PASS WITH FINDINGS.**
- Every headline number reproduces:
  - 24,349 per-query rows: max |diff| 1.1e-15 for nDCG; AP, AP@100 and provenance are identical.
  - Macros agree to 3.3e-16.
  - Bootstrap CIs agree to ≤ 0.0006.
- All 1,873 × 11 candidate batches equal my own construction.
- Provenance is consistent with the freeze, and I found no out-of-order test-label read.
- I found no critical issue. Findings 1–2 concern how the results may be worded in the paper. None changes a
  registered decision.

## Findings

1. **Major (claim wording): H3b passes on the registered macro, but the H1 system loses human positives on SkillSkape.**
   - AP difference of g2_score vs its pool P1, per task:
     - House +0.053 [0.014, 0.090]
     - Tech +0.010 [−0.023, 0.043]
     - TechWolf +0.041 [0.007, 0.075]
     - SkillSkape **−0.055 [−0.078, −0.032]**, on 500 queries, the largest task.
   - The macro, +0.012 [−0.004, +0.028], passes the registered ≥ −0.02 point rule only because House offsets SkillSkape.
   - Against the stronger pool P2, macro MAP is −0.014 [−0.030, +0.001]. P2 is not the registered comparison.
   - H3a points the same way. Every reranker lowers the provenance statistic relative to its pool (g2_score vs P1:
     House 0.640 → 0.512, SkillSkape 0.602 → 0.451, TechWolf 0.673 → 0.593). Grade-4 items found only by the jury
     move ahead of grade-4 human positives.
   - So H3a "supported" means "no leakage signature (not 1.0)". It does not mean the human positives are preserved.
     SkillSkape's 0.451 is 0.05 above the lower bound.
   - Fix: report the H3b per-task table with CIs and the comparison with P2. Word RQ3 as "no leakage signature and no
     macro MAP loss beyond 0.02, with a significant loss on SkillSkape". Do not claim "without losing the human
     positives". Interpret provenance below 0.5 as the reranker sharing the LLM jury's preferences (circularity, PLAN §9).
2. **Major (claim wording): H1 does not reach the "≥ 0.75 clearly beyond the baselines" band.**
   - g2_score test macro is 0.7469, 95% CI [0.7412, 0.7526]. In the bootstrap, P(≥ 0.75) = 0.15.
   - Over the four tasks that have a validation split, its test macro is 0.7513.
   - The commit message ("all supported") is correct for H1–H4, but no descriptive band at or above 0.75 is reached on
     the registered five-task macro.
   - Leaderboard figures (0.7821 for the smallest sized system, 0.811 for the top ten, 0.8458 for the winner) are point
     estimates without per-query data. The gap to 0.7821 is −0.035.
   - Fix: state "0.747 (just below the 0.75 band), +0.118 over CurriculumMatch (0.6292)". Compare with the leaderboard
     only as point-estimate differences, without CIs or significance language.
3. **Minor: the d2 gen/gate ratio mixes pools.** `analysis.json` reports d2 ratio 1.080. This divides d2_gen's gain over
   P1 by d2_gate's gain over P2, because the frozen pools differ. With both gains measured over P2, the ratio is
   0.937 [0.905, 0.972]. Both values are at least 0.80, so the conclusion stands. Fix: report both values and name the
   pools. Use the same note for g2: gen/gate is 0.921 [0.901, 0.941] and gen/score is 0.891 [0.870, 0.913], all over P1.
4. **Minor: H4 compares frozen configurations, not scorer types alone.**
   - g04_gen runs at P1, K 300, λ 0.1. qr_rr runs at P2, K 200, λ 0.3. QR got K = 200 through the smaller-K tie rule.
   - Qwen3-Reranker's bf16 readout ties: 72.8% of candidates share a value, with a median of 134 distinct values among
     about 339 per query. For g04_gen the share is 21.6%. Ties fall back to pool order through z(pool) (λ > 0).
   - The difference, +0.054 [0.050, 0.057], is positive on every task (+0.034 to +0.071). It is robust to the GLiDE-0.4B
     format: score +0.053 and gate +0.048, both with CIs excluding 0.
   - Its cause (graded judgement vs binary training, vs readout granularity, vs K) is not isolated.
   - Fix: claim the registered comparison. Treat the mechanism as a hypothesis. Run the promised exploratory fp32
     readout check (A1 response 1) before writing any mechanism sentence. Do not run any new test configuration.
5. **Minor (disclosure): the test-access log starts after M0's first test reads.**
   - `guard.py` and the log arrived in `0386f4b5` (12-09 21:57). The M0 result commit `b3c6d48a` (21:45) already
     reported test P1 = 0.6292.
   - The ten logged `P1-baseline-reproduction` reads (21:55–21:56) are re-runs. The first M0 reads are unlogged.
   - `out/m0/ndcg_agreement.csv` at `b3c6d48a` holds only P1 test rows (no P2/CTX test). This matches the M0 rule and
     A0's account.
   - The guard is advisory. Label files sit on the GPUs (manifest-verified), and the absence of reads rests on code
     inspection: `m3_test.score` calls `load(...)` without `labels`, which strips `pos_idx`/`pos_rel`.
   - Fix: one sentence in the paper's integrity statement. No rerun needed.
6. **Minor: the H3a sample is small for Tech.** Only 48 Tech queries have both 4-human and 4-jury items. The other tasks
   have 93–188. Fix: report n per task next to the statistic (it is in `analysis.json`).
7. **Info: selection effect.**
   - Every test macro is below its validation macro, by −0.003 to −0.016 (H1: 0.7573 → 0.7469).
   - Gains over the configuration's own pool hold up: −0.006 to +0.009 (H1: +0.1157 → +0.1178), because the pools also
     drop (P1 0.6416 → 0.6292).
   - The fall therefore reflects test difficulty and composition, not optimistic selection.
   - The validation/test Spearman correlation over the 11 configurations is 0.95, and g2_score is best on both.
   - TechWolf (no validation split) behaves like the other tasks: H1 gain +0.124, against +0.091 to +0.155 elsewhere.
   - The H1 gain is positive on all five tasks, smallest on SkillNorm (+0.091). H1 vs g2_gate is +0.0037
     [0.0013, 0.0061]. That is below the ±0.015 MDE, so do not rank the score and gate formats as different in practice.

## Checks that passed

- **Hashes:** all 11 decompressed score files match `scores_sha256.txt`. `FROZEN.json` now and at `a60b3470` has
  sha256 `b7832f1f…908c`, equal to `frozen_sha256` in every score file.
- **Provenance:** every file has `git_head` 771480c8 (committed 04:07:15, after the freeze at 04:06:10), dirty = 0 and
  device cuda. All 19 `src_sha256` entries equal the blobs at 771480c8. Hosts split exactly as `FROZEN.json`:
  - `brev-21yg3oz8x` (machine A) ran g2_gate, d2_gate, d2_gen, g04_score and qr_rr.
  - `brev-m04rq1tp2` (machine B) ran the other six.
- **One run per configuration:** each configuration appears once in `m3_A.log`/`m3_B.log`. Both machines passed the
  pre-run recheck (all batches identical to A). The scores were committed once.
- **Batches:** order-invariant scorers have exactly one `union` key per query and d2 exactly one `<pool>-K300` key.
  Candidate lists are equal to mine for 1,873/1,873 queries in all 11 configurations. Pair counts are 635,347 (union)
  and 561,900 = 1,873 × 300 (d2). There are no NaN scores and no all-zero-grade queries (no NaN nDCG).
- **Tie shares** reproduce `analysis.json`: d2_gen 0.771, qr_rr 0.728, g2_gen 0.312, g04_gen 0.216, others ≤ 0.003.
- **CI code** (`m3_analysis.boot_macro`): queries are resampled within task, with the same indices for all systems
  (paired), macro = mean of per-task nanmeans, and percentile intervals. Ratio CIs use per-draw gain ratios; the
  denominators are far from 0. My independent bootstrap agrees to ≤ 0.0006.
- **Human positives:** I built them myself from the four WorkRB binary test tasks, matching on whitespace-normalised
  sentence text and skill label. The result equals `data/test/human_*.json` for every query:
  - house 261/261 (binary has 262 sentences);
  - tech 338/338;
  - techwolf 324/324 (binary 326);
  - skillskape 500/500 (binary 1,191).
  There are no duplicate graded texts and no empty positive sets. Positives number 528, 583, 582 and 1,265. **Every
  human positive has grade 4 in the test labels** (2,958 of 2,958).
- **Test-access timeline** (log times are local, UTC+5 like `git log`; GPU log times are UTC):
  - Before the freeze `a60b3470` (12-10 04:06:10) the log has only `P1-baseline-reproduction` entries (12-09
    21:55–21:56).
  - After it there are only `M3-test-evaluation` entries (12-10 09:07:10–09:08:36, HEAD bfcb64bf), after the
    analysis-definitions commit `de4edcc7` (08:56:11). This was one `m3_analysis` run: one load per task plus one
    `human_pos` per extraction task.
  - The GPU copies `test_access_{A,B}.log` contain only the ten packaged pre-freeze lines, so no read was logged on
    either GPU.
  - `git diff bfcb64bf 8fa1a4fe -- src/` is empty, so the analysis code was not changed after the test read.
  - Rule order: freeze 04:06 → test script 04:07 → runs 04:11–09:04 local → analysis definitions 08:56 → first label
    read 09:07. Machine A was still scoring qr_rr when the definitions were committed, but scores carry no labels.
- **Baseline:** pool P1 test macro is 0.629175, which rounds to the published CurriculumMatch 0.6292.

## Recomputed key numbers (test, 1,873 queries; nDCG@100 per task and macro)

| system | house | tech | techwolf | skillskape | skillnorm | macro |
|---|---|---|---|---|---|---|
| pool P1 | 0.5746 | 0.6022 | 0.6056 | 0.7014 | 0.6620 | 0.6292 |
| pool P2 | 0.5979 | 0.6213 | 0.6202 | 0.7026 | 0.6605 | 0.6405 |
| br_rr | 0.6033 | 0.6254 | 0.6257 | 0.7076 | 0.6822 | 0.6488 |
| qr_rr | 0.6214 | 0.6422 | 0.6484 | 0.7337 | 0.6912 | 0.6674 |
| d2_gate | 0.7090 | 0.7100 | 0.7029 | 0.7780 | 0.6990 | 0.7198 |
| d2_gen | 0.6970 | 0.6928 | 0.6975 | 0.7802 | 0.7066 | 0.7148 |
| d2_score | 0.6992 | 0.6888 | 0.6949 | 0.7773 | 0.6959 | 0.7112 |
| g04_gate | 0.6852 | 0.6877 | 0.6999 | 0.7798 | 0.7257 | 0.7157 |
| g04_gen | 0.6928 | 0.6946 | 0.7065 | 0.7860 | 0.7256 | 0.7211 |
| g04_score | 0.7050 | 0.6953 | 0.7068 | 0.7737 | 0.7224 | 0.7206 |
| g2_gate | 0.7259 | 0.7171 | 0.7223 | 0.7993 | 0.7515 | 0.7432 |
| g2_gen | 0.7126 | 0.7083 | 0.7117 | 0.7960 | 0.7422 | 0.7342 |
| **g2_score (H1)** | 0.7293 | 0.7234 | 0.7295 | 0.7996 | 0.7528 | **0.7469** |

My bootstrap (seed 777), with `analysis.json` in parentheses:

- **H1** gain of g2_score over P1: +0.1178 [0.1129, 0.1227] (+0.1178 [0.1129, 0.1226]). Lower bound > 0.05:
  **supported**. Over P2: +0.1065 [0.1018, 0.1110].
- **H2** g2 gen/gate: 0.921 [0.901, 0.941] (0.921 [0.901, 0.941]): **supported** (≥ 0.80). Gen/score: 0.891
  [0.870, 0.913]. d2 gen/gate: 1.080 with mixed pools, 0.937 [0.905, 0.972] with both over P2.
- **H4** g04_gen − qr_rr: +0.0538 [0.0502, 0.0572] (+0.0538 [0.0502, 0.0573]): **supported**.
- **H3a** g2_score per-task mean (median), n:

  | task | mean | median | n |
  |---|---|---|---|
  | House | 0.512 | 0.500 | 99 |
  | Tech | 0.620 | 0.583 | 48 |
  | TechWolf | 0.593 | 0.667 | 93 |
  | SkillSkape | 0.451 | 0.500 | 188 |

  All lie in [0.40, 0.70]: **supported**. The pools are P1 0.602–0.673 and P2 0.578–0.684.
- **H3b** macro MAP over the full ranking: g2_score 0.4767 vs P1 0.4645, difference +0.0122 [−0.0039, +0.0284]
  (+0.0122 [−0.0042, +0.0280]). This **passes** the point rule (≥ −0.02). MAP@100 zero-fill: +0.0126
  [−0.0035, +0.0289] (0.4762 vs 0.4636). Per-task results are in finding 1.
- **Ties:** reproduced (see Checks that passed). I did not recompute the top-10 grade composition (`zero10`, `grade10`).
