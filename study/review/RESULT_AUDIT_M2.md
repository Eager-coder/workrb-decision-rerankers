# Result audit A2-R — milestone M2 (validation grid, frozen proposal, test-run plan)

Independent auditor, 2026-12-10. I did not write the code or run the experiments. Inputs: `out/m2/*` at `b9347bb3`,
`data/val/*.json`, `data/scores/{cm,ctx}/val/*.npy`, the M1 raw cache (`<scratch>/a1/cache/m1/`), the `out/m1` timing files and machine A's
`test_access.log`. No project file was changed except this report. Scratch scripts are in
`/private/tmp/claude-501/s/507320956692/scratchpad/a2audit/`: `recompute.py`, `analyse.py`, `m1m2.py`, `stab.py`, `thru.py`
and `margin.py`. They do not import `rerank.py`, `metrics.py` or `m2_grid.py`. The only project import is `data.load`.
They contain their own P2 fusion (population-SD z), candidate order keyed on (−score, index), z(pool) over the K candidates,
the tie rule (final desc, pool desc, index asc) and a pure-Python nDCG@100 with 2^g−1 gain.

**Verdict: PASS WITH FINDINGS.** Every grid number reproduces, the frozen proposal follows from the registered rule, and I
found no test access. I found no critical issue. One major finding must be fixed before `FROZEN.json` is written: the
registered rules leave the H1 configuration and the H4 GLiDE-0.4B format undetermined.

## Findings

1. **Major: the H1 configuration and the H4 format are not determined by the registered rules.**
   - H1: g2/score (0.7573) and g2/gate (0.7544) lie within 0.005 of each other. Both use P1 at K = 300 with the same
     1.882B model, so the rule "within 0.005 → smaller total parameters" does not resolve the tie. In split-half
     selection, H1 lands on g2/score in 428 of 500 splits and on g2/gate in 72.
   - H4 names "the frozen GLiDE-0.4B configuration", but there are three frozen formats: gen 0.7248, score 0.7236 and
     gate 0.7204, all within 0.005. `frozen_proposal.json` designates neither H1 nor H4.
   - The outcome on validation does not depend on the choice: every g04 format beats QR with a CI lower bound of at least
     +0.029. The test outcome could depend on it.
   - Fix: before the freeze, add a dated entry in DECISIONS that fixes both. For example:
     - (a) H1 = highest validation macro among the tied configurations (g2/score);
     - (b) H4 = the g04 format with the highest validation macro (gen), or all three formats with a Holm correction.
   - Write the H1, H2 and H4 designations into `FROZEN.json`.
2. **Minor: H2's decision rule and coverage.**
   - H2 says "≥ 80%" but does not say whether the point estimate or a CI bound decides. On validation the g2
     gen/gate gain ratio is 0.869, 95% CI [0.824, 0.915], and the d2 ratio is 0.945 [0.846, 1.050].
   - If H1 is g2/score, its circularity is not covered by gen vs gate. Q-score also paraphrases the grade definitions
     (DECISIONS 2026-12-10).
   - Fix: state the H2 criterion (point estimate, with the CI reported). Also report the gen/score ratio as descriptive
     (0.847 on validation).
3. **Minor: code identity is not recorded for M2.** The A1 response 4 promised that "from M2 on, run logs also record the uploaded
   code archive's git commit". `run_m2_log.txt` (37 lines) and the score JSONs contain no commit, HEAD or dirty flag.
   That response was committed at 01:10:03 +05, after the M2 run had started at 20:03:27Z (01:03:27 +05), so M2 could
   not comply. The scores are still traceable through the cache fingerprints.
   Fix for M3: write `git rev-parse HEAD`, a dirty flag and the sha256 of `scorers.py` and `questions.py` into each test
   score JSON, and run from a clean archive of the freeze commit.
4. **Minor (disclosure): several M2 jobs started before the A1 responses were committed.** The A1 responses were
   committed at 20:10:03Z. Three M2 jobs had started before that: br (20:03:27Z), qr (20:06:38Z) and g04/gen (20:09:18Z).
   The A1 auditor had asked for the bf16 decision "before the M2 runs of QR, d1 and GLiDE". This is harmless: the
   decision kept bf16, and the union procedure was already in `m2_grid.py` at `03e1204f`. The responses were committed
   before the selection, which ran at 22:47:38Z, as they state. Fix: add a one-line disclosure in DECISIONS.
5. **Minor: the pool choice is fragile, but it costs little.**
   - In every case the plain argmax is P2 at K = 300. The "then P1" step picks P1 for 7 of 11 configurations, at
     0.0007–0.0042 below the argmax. Several of these picks sit only 0.0007 inside the 0.005 window (`margin.py`).
   - Across 500 half-splits, the same pool is re-selected in only 57–66% of splits for d2/gen, d2/score, g04/gen,
     g04/gate and g04/score.
   - Held-out regret against the best configuration in the other half is only 0.003–0.005.
   - Because P1 alone is the lower baseline (0.6416 vs 0.6499), choosing P1 also enlarges the reported "gain over own
     pool" by up to 0.008 relative to P2.
   - Fix: none needed. Report the gain both over its own pool and in absolute macro, and keep the comparison to P2 alone.
6. **Minor: K = 300 sits at the edge of the grid in 10 of 11 picks, and λ = 0.1 in 8 of 11.**
   - The best macro still rises from K = 200 to K = 300 (+0.006 to +0.011 for the decision models). The oracle ceiling
     at K = 300 is 0.929.
   - The rule's preference for the smallest K applies only to br (K = 100) and qr (K = 200). The registered K grid
     (A0 rule 8) is used correctly, and all configurations are far below the 14-h limit (finding 7).
   - λ is coarse between 0 and 0.3. λ = 0 is always worse, by 0.017–0.065.
   - Fix: do not extend K or λ now (that would be post-hoc). State in the paper that K is at the grid edge, so results
     are lower bounds for larger K, and that λ is coarse.
7. **Minor: rates from M1 underestimate GLiDE-2B.** On the M2 union batches GLiDE-2B ran faster than in M1: gen 212
   vs 113 pairs/s, gate 71.8 vs 59.6, score 133.7 vs 119.2. The other scorers agree within 5%. The projection below uses
   the slowest of three estimates per job (M1 rate, M2 rate, M2 wall time).
   Also, `m2_grid.select` uses `np.mean`, so a query whose grades are all 0 would make the macro NaN. There are none in
   validation (0 NaN); test was not checked, because that needs labels. Fix: use `nanmean` and report n in M3.
8. **Info: M1 and M2 scores agree on the 60 subset queries** (table below).
   - d2 is bit-identical: its P2-K200 batch is the M1 batch.
   - br differs by at most 1.5e-6.
   - GLiDE and QR move by up to 0.04–0.10 in raw score (Kendall τ ≥ 0.976 per query), because the union batch differs
     from the M1 batch.
   - Subset macro nDCG changes by at most 0.002 at λ = 0 and by at most 0.0003 at λ = 0.3.
   The test run must keep the union batch (DECISIONS A1 response 3). Its construction from test *score* files is
   label-free: union sizes 312–385, mean 339.2, versus 341.4 on validation.

## Checks that passed

- **sha256:** all 11 decompressed score files match `scores_sha256.txt`.
- **Grid:** all 266 rows (2 pools alone + 11 × 2 × 3 × 4) recomputed. The maximum |own − grid.csv| is 2.2e-16 on
  macro and 4.4e-16 on every task column. There are no NaN per-query values.
- **Batches:**
  - All 2,288 union lists equal my P2 top-300 followed by the P1-only top-300 items, in P1 order. Sizes are 316–387,
    and the total of 97,654 pairs matches the log.
  - All 5,148 d2 batches (3 formats × 286 queries × 2 pools × 3 K) equal the pool top-K in pool order.
- **Selection:** I re-derived all 11 frozen (pool, K, λ, val_macro) from my own grid with the registered rule. All
  match. Within 0.005 of the best, the rule takes the smallest K, then P1, then the highest macro, then the smaller λ.
  There are no exactly equal macros, so the λ tie-break never fires.
- **Rule ambiguities noted:**
  - The window is inclusive (≥ best − 0.005) and is evaluated once, before the lexicographic steps.
  - PLAN §5(5) reads "smaller K, then smaller model, then P1". DECISIONS replaces this with "then P1, then highest
    macro", which is consistent, because within a scorer × format only the pool size differs.
  - H1 and H4 remain undetermined (finding 1).
- **Integrity:**
  - The machine A log equals the committed `out/test_access.log`: 10 lines, all `P1-baseline-reproduction`, dated
    2026-12-09 at HEAD `b3c6d48a`.
  - `m2_grid.py` hard-codes `"val"` and does not import or call a test loader. `m0_eval`'s test read runs only under
    `main()`.
  - Timeline:
    - M2 rules `03e1204f` (19:50:08Z) and G1 `ad8f5393` (20:03:24Z) both precede the first M2 job (20:03:27Z).
    - The selection (22:47:38Z) precedes the results commit `b9347bb3` (22:50:12Z).
    - `out/frozen/` does not exist yet, so the guard still blocks test labels.
    - `m2_grid.py` and `rerank.py` are unchanged since `03e1204f`.

## Recomputed frozen table (validation, macro of 4 tasks; CIs: paired bootstrap within task, 10,000 draws)

| config | pool | K | λ | val macro | argmax (P2, K300) | gain vs own pool | 95% CI | per-task Δ House/Tech/SkSk/Norm | queries < pool |
|---|---|---|---|---|---|---|---|---|---|
| g2/score | P1 | 300 | 0.1 | 0.7573 | 0.7606 | +0.1157 | [+0.105, +0.127] | .152/.116/.107/.087 | 23/286 |
| g2/gate | P1 | 300 | 0.1 | 0.7544 | 0.7566 | +0.1128 | [+0.101, +0.124] | .139/.118/.107/.087 | 19 |
| g2/gen | P1 | 300 | 0.1 | 0.7396 | 0.7433 | +0.0980 | [+0.088, +0.108] | .129/.092/.094/.077 | 24 |
| d2/gate | P2 | 300 | 0.1 | 0.7353 | 0.7353 | +0.0854 | [+0.076, +0.095] | .117/.087/.079/.059 | 30 |
| g04/gen | P1 | 300 | 0.1 | 0.7248 | 0.7291 | +0.0832 | [+0.074, +0.092] | .122/.080/.073/.057 | 29 |
| g04/score | P2 | 300 | 0.1 | 0.7236 | 0.7236 | +0.0737 | [+0.063, +0.084] | .097/.065/.069/.063 | 46 |
| d2/gen | P1 | 300 | 0.1 | 0.7224 | 0.7266 | +0.0808 | [+0.072, +0.090] | .116/.083/.080/.044 | 26 |
| d2/score | P1 | 300 | 0.1 | 0.7206 | 0.7237† | +0.0789 | [+0.069, +0.089] | .121/.083/.082/.030 | 34 |
| g04/gate | P1 | 300 | 0.3 | 0.7204 | 0.7248† | +0.0788 | [+0.070, +0.088] | .115/.074/.071/.056 | 35 |
| qr/rr | P2 | 200 | 0.3 | 0.6827 | 0.6839† | +0.0328 | [+0.027, +0.039] | .034/.019/.041/.037 | 48 |
| br/rr | P2 | 100 | 0.3 | 0.6586 | 0.6632 | +0.0087 | [+0.005, +0.013] | .007/.003/.004/.021 | 74 |

Pools alone: P1 0.6416, P2 0.6499. † marks an argmax at λ = 0.3 rather than 0.1.

## Selection optimism (500 stratified half-splits; select on half A by the registered rule, evaluate on half B)

| config | full gain | optimism mean (A − B) | 90th pct | held-out gain | held-out regret | same config / same pool re-selected |
|---|---|---|---|---|---|---|
| g2/score | +0.1157 | +0.0018 | +0.022 | +0.1140 | 0.0041 | 0.76 / 0.86 |
| g2/gate | +0.1128 | +0.0004 | +0.020 | +0.1123 | 0.0025 | 0.96 / 0.97 |
| g2/gen | +0.0980 | +0.0015 | +0.022 | +0.0965 | 0.0034 | 0.78 / 0.78 |
| d2/gate | +0.0854 | +0.0028 | +0.026 | +0.0838 | 0.0029 | 0.64 / 0.81 |
| g04/gen | +0.0832 | +0.0017 | +0.022 | +0.0814 | 0.0035 | 0.66 / 0.66 |
| d2/score | +0.0789 | +0.0036 | +0.025 | +0.0744 | 0.0050 | 0.52 / 0.57 |
| qr/rr | +0.0328 | +0.0015 | +0.023 | +0.0317 | 0.0034 | 0.75 / 0.98 |
| br/rr | +0.0087 | +0.0012 | +0.024 | +0.0088 | 0.0049 | 0.43 / 0.98 |

Best of all configurations (H1-style) has an optimism of +0.0030. Selecting from about 24 configurations inflates
validation macro by only about 0.002–0.004 at half size, and less at full size. The 90th percentile of about 0.02 is
query noise, not selection. The H1 margin (lower bound +0.105 against the +0.05 threshold) is far larger.

## Key paired differences (frozen configurations, bootstrap 95% CI)

| contrast | Δ | 95% CI | P(Δ ≤ 0) |
|---|---|---|---|
| best GLiDE-2B (g2/score) − best d2 (d2/gate) | +0.0220 | [+0.014, +0.030] | 0.000 |
| g2/gate − d2/gate | +0.0190 | [+0.009, +0.029] | 0.000 |
| H4: g04/gen − qr/rr (better of BR/QR) | +0.0421 | [+0.034, +0.050] | 0.000 |
| H4: g04/score − qr/rr ; g04/gate − qr/rr | +0.0409 ; +0.0377 | [+0.031, +0.051] ; [+0.029, +0.046] | 0.000 |
| H2: g2 gate − g2 gen | +0.0148 | [+0.009, +0.021] | 0.000 |
| H2: d2 gate − d2 gen | +0.0130 | [+0.006, +0.021] | 0.000 |
| g2 score − g2 gate (H1 tie) | +0.0029 | [−0.003, +0.009] | 0.160 |

## M1 (P2-K200 batch) vs M2 batch on the 60 subset queries (12,000 pairs per configuration)

| config | max abs Δs | mean abs Δs | exact | min τ | subset nDCG λ0 M1 → M2 | λ0.3 M1 → M2 |
|---|---|---|---|---|---|---|
| d2 gen/gate/score | 0 | 0 | 100% | 1.000 | identical | identical |
| br/rr | 1.5e-6 | 6e-9 | 63% | 1.000 | 0.6324 → 0.6324 | 0.6484 → 0.6484 |
| g04 gen/gate/score | 0.021/0.039/0.061 | 0.002–0.007 | 4–10% | 0.976 | Δ −0.0012 to +0.0002 | Δ −0.0003 to 0 |
| g2 gen/gate/score | 0.023/0.038/0.101 | 0.001–0.005 | 5–24% | 0.981 | Δ −0.0007 to +0.0005 | Δ +0.0002 to +0.0003 |
| qr/rr | 0.078 | 0.0015 | 52% | 0.976 | 0.6603 → 0.6583 | 0.6721 → 0.6721 |

## Test-run projection (1,873 queries; M2 batch procedure)

Pairs per job:
- Order-invariant scorers: the union over the test pools, 635,347 pairs (counted from test pool *score* files; no
  labels read).
- d2: the frozen (pool, K = 300) batch only, 561,900 pairs.

Hours are the slowest of three estimates: M1 rate, M2 rate and M2 wall time including load.

| job | br/rr | qr/rr | g04/gen | g04/score | g04/gate | d2/gen | d2/score | d2/gate | g2/gen | g2/score | g2/gate | total |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| GPU h | 0.35 | 0.29 | 0.35 | 0.51 | 0.99 | 0.41 | 0.89 | 1.44 | 1.56 | 1.48 | 2.96 | **11.2** |

The M2-wall-only total is 9.8 h. Every job is far under the 14-h rule.

**Two-GPU split (exhaustive search over the 2^11 assignments, makespan 5.62 h):**
- **A**: g2/gate, d2/gate, d2/gen, g04/score, qr/rr, 5.61 h
- **B**: g2/score, g2/gen, g04/gate, d2/score, g04/gen, br/rr, 5.62 h

Machine A holds one GLiDE-2B job and two d1 jobs; machine B holds two GLiDE-2B jobs and one d1 job. Each GPU runs one
job at a time. Using the M2 wall times alone, this split gives 5.1 h (A) and 4.8 h (B) (Brev ≈ $1.74/h per GPU, ≈ $20 in
total).
