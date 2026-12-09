# Result audit A1-R — milestone M1 (registered 60-query screen, G1, throughput)

Independent auditor, 2026-12-10. I did not write the code or run the experiments. Inputs: `out/m1/*` at `ad8f5393`,
the raw per-query GPU cache copied to `<scratch>/a1/cache/m1/` (660 registered files plus 11 others, see 7), the GPU
machine's `test_access.log`, `data/val/*.json` and `data/scores/{cm,ctx}/val/*.npy`. No project file was changed.
Scratch scripts: `/private/tmp/claude-501/s/507320956692/scratchpad/a1audit/{recompute.py,boot.py}`. They do not
import `src/`. They contain their own P2 fusion, z-score (fsum, population SD), candidate sort keyed on
(-score, index), fusion, tie rule and pure-Python nDCG@100 (2^g-1 gain).

**Verdict: PASS WITH FINDINGS.** Every M1 number reproduces from the raw scores to within 3.3e-16. Every
cached candidate list equals my own P2 top-200 in order (660 of 660). G1 holds: the best configurations clear it
with a large margin (g2/score bootstrap CI [+0.085, +0.117]). No test-label access was found. I found no critical
issue. Three major findings concern how M2 and M3 results should be read (score quantisation, scale-dependent λ,
batch composition). Each needs a dated decision before the M2 selection.

## Findings

1. **Major: bf16 readouts quantise P(yes), so the tie rule decides many ranks.** Evidence: exact equal scores within
   a query's 200 candidates.

   | Configuration | Candidates in tie groups |
   |---|---:|
   | qr/rr | 8,744 / 12,000 (73%) |
   | d2/gen | 7,997 (67%) |
   | g2/gen | 2,747 (23%) |
   | g04/gen | 1,744 (15%) |
   | d2/gate | 14 |
   | d2/score | 4 |
   | br (fp32), g04/g2 gate and score | 0 |

   Among each query's 20 highest scores there are on average 3.6 duplicates for QR, 4.3 for d2/gen, 1.1 for g2/gen
   and 0.2 for g04/gen. Tie groups reach 11–14 items, and d2/gen has only 26 distinct values above 0.9 across all 60
   queries. At λ = 0 these ranks fall back to pool order. The effect is not symmetric: Q-gate (a sum of three
   probabilities) and Q-score (an expected level) are much finer-grained than Q-gen and QR. That biases H2 (Q-gen vs
   Q-gate) and the QR side of H4. It is not a code bug: the bf16 precision and the tie rule are both registered.
   Fix: before the M2 runs of QR, d1 and GLiDE (only BR has started), log a dated decision. Either (a) keep bf16 and
   report tie rates plus an exploratory † fp32-readout sensitivity on the 60-query subset, or (b) upcast the final
   readout (head logits) to fp32 for all bf16 scorers before scoring M2.

2. **Major (H2 design): λ multiplies scores on different scales.** s' = s + λ·z(pool), where z has unit SD but s
   lies in [0,1] (gen, rr), [0,3] (gate) or [0,4] (score). Measured ranges: gen max 0.9957, gate 2.9379, score
   3.8662. The same λ therefore gives Q-gate and Q-score roughly 3–4 times less relative pool weight than Q-gen.
   PLAN H2 compares formats "(same model, K, λ)", so the 80% ratio is confounded by scale. The λ = 0.3 gains are
   telling: g04/gen +0.056 vs g04/gate +0.071, but at λ = 0 they are +0.014 vs +0.020.
   Fix: in DECISIONS, before the M2 select, define H2 at each format's own frozen (pool, K, λ). Alternatively, divide
   s by its maximum level (label-free, and rank-neutral at λ = 0).

3. **Major (unregistered M3 detail): batch composition differs between validation and test.** `m2_grid.py` scores
   order-invariant scorers on one union batch per query: P2 ∪ P1 top-Kmax. In the started BR run this is K = 300,
   340–350 candidates (verified exactly on 4 queries). M1, and presumably M3, score the K-sized pool list instead.
   "Order-invariant" was tested only by reversing the same set. bf16 scores move with batch composition: A1 measured
   singleton deltas up to 0.022 (GLiDE) and 0.024 (QR). For fp32 BR, the union vs M1 difference is 4e-8 to 1e-7 on
   the two overlapping queries. Fix: register before M3 that test batches use the same union construction (label-free).
   After M2, compare M2-union and M1 K=200 scores on the 60 subset queries (max |Δ|, Kendall τ, nDCG Δ).

4. **Minor: the executed code version is not recorded.** `scorers.py` changed in `142ede5a` (00:48:20 +05). The BR
   and QR screens had already run (00:47:12–00:48:08) and d2 had started at 00:48:08, so their fingerprints come
   from the earlier file. The change only adds the fla version to the fingerprint, and `questions.py`, `rerank.py`,
   `metrics.py` and the manifest have not changed since `f8365606` or earlier, so the scores are unaffected.
   However, the timing JSONs cannot show which commit ran, and re-running `m1_screen.py` at HEAD would miss the cache.
   Fix: write `git rev-parse HEAD`, a dirty flag and per-file sha256 into every M2/M3 timing and score JSON. Sync
   the GPU from a commit, not from the working tree.

5. **Minor: rule timing and a log-text inaccuracy.** The M2 rules (`03e1204f`, 00:50:08 +05) were committed after
   the BR and QR screen results had printed (00:47:42, 00:48:08 +05). The rule "formats enter M2 whether or not they
   passed G1" admits BR, which failed G1. This is harmless because H4 needs BR anyway, but it should be disclosed.
   The fla entry in DECISIONS says "~01:00", but it was committed at 00:48:20. It still precedes the fla G2 screen
   (19:55:00Z = 00:55 +05), so the ordering is fine. Fix: correct the time in the entry and add a one-line disclosure.

6. **Minor: subset deltas are fragile, and λ was picked post hoc.** With 15 queries per task, QR's pass (+0.0323
   at λ = 0.3) has bootstrap P(Δ ≥ 0.03) = 0.66, and the λ = 0 CIs of g04/gate and qr/rr include 0. Taking the
   maximum over λ inside each bootstrap draw (selection-aware) barely moves the top configurations. G1 as a
   study-level go rule is robust. Fix: describe per-configuration G1 passes as screening only; never cite subset
   numbers as evidence in the paper.

7. **Minor: extra cache directory.** `br/rr/d5aabe9e…` (11 House queries, 01:03:34 +05) is the start of the M2 grid
   (K = 300 union). It began 10 s after the G1 commit (01:03:24), which complies with "M2 only if G1 passes".
   M2 caches are written under `cache/m1/`. Fix: use `cache/m2/` or document it.

8. **Info: the z(pool) term in s' is taken over the K candidates** (as in DECISIONS, A0 response 3). Its effective
   weight therefore depends on K. The joint (K, λ) selection absorbs this, but the paper should state it.

## Checks that passed (evidence)

- **Recompute (task 1).** 60 queries × 11 configurations × {pool, λ0, λ0.3}: max |own − screen CSV| = 3.3e-16, and
  inference_s matches exactly. Max |own macro − gate.json| = 2.2e-16. The pool macro of 0.639875 equals A1's
  independent value. The cache candidates equal my P2 top-200 in order for 660/660 files, with exactly one file per
  registered query ID per configuration, each under the fingerprint named in its timing JSON.
- **Gate and throughput (task 2).** pairs/s = 12000 / Σ inference_s and hours = 1873·K/rate/3600 reproduce to a
  relative difference of 0. The G1 verdict and the passing list (10 of 11; BR fails) follow from the numbers. All
  configurations project at most 2.62 h at K = 300 (g2/gate), far under 14 h, so the K grid {100, 200, 300} is
  correct for all. The Q-gate rate already includes its 3 questions per pair, so no extra ×3 factor applies.
- **Q-gate and ranges (task 3).** s = p1 + p1·p2 + p1·p2·p3 matches the gate parts exactly (max |Δ| = 0) for g04,
  g2 and d2, with all parts in [0,1]. Observed ranges: gen [0.0003, 0.9957], gate [0.0011, 2.9379],
  score [0.0142, 3.8662], rr [0.0000, 0.9996]. All are within bounds.
- **Integrity (task 4).** The GPU `test_access.log` equals the committed log: 10 lines, all `P1-baseline-reproduction`,
  dated 2026-12-09 at HEAD `b3c6d48a`. No M1/M2 code path calls `load("test", …, labels=True)`. Scorers receive
  only the query text and the ESCO label and description. Validation grades enter only through nDCG, after scoring.
  Timeline (+05), each step before the run it governs:
  - questions, subset and readouts at `f8365606` (12-09 21:59)
  - d1 grouping at `89354e0c` (23:45)
  - GPU move at `3ba9918e` (00:14)
  - CUDA code at `cb7df984` (00:39)
  - runs from 00:46:14 (19:46:14Z)
  - fla `142ede5a` (00:48) < G2 fla screen (00:55)
  - M2 rules (00:50) < M2 run (01:03:34)

  GLiDE-2B fla vs no-fla fingerprints differ by construction: the digest includes `flash-linear-attention`
  (None vs 0.5.2). The no-fla G2 screen was stopped (19:54:16Z) before writing any cache, and each G2 format has
  exactly one cache fingerprint (a17a…, d0f1…, 8959…). I could not recompute the digests themselves, because the GPU
  platform and version strings are not available offline. The no-fla G2 agreement (τ 0.989) and the fla agreement
  (τ 0.992) are both kept.
- **GLiDE truncation.** Each question is its own sequence (left-padded micro-batches, token budget 16,384), so there
  is no context overflow with 200 × 3 questions. Only padding varies with the batch.

## Recomputed screen (60 queries, P2, K = 200; macro over 4 tasks)

| config | pool | λ0 | λ0.3 | Δλ0 | Δλ0.3 | pairs/s | test h K=300 | G1 |
|---|---|---|---|---|---|---|---|---|
| g2/score | 0.6399 | 0.7337 | 0.7399 | +0.0938 | +0.1000 | 119.2 | 1.31 | pass |
| g2/gate | 0.6399 | 0.7216 | 0.7397 | +0.0817 | +0.0998 | 59.6 | 2.62 | pass |
| d2/gate | 0.6399 | 0.6975 | 0.7263 | +0.0576 | +0.0864 | 108.5 | 1.44 | pass |
| d2/score | 0.6399 | 0.6805 | 0.7128 | +0.0406 | +0.0729 | 177.4 | 0.88 | pass |
| g04/gate | 0.6399 | 0.6595 | 0.7104 | +0.0196 | +0.0706 | 191.9 | 0.81 | pass |
| g04/score | 0.6399 | 0.6571 | 0.7074 | +0.0172 | +0.0676 | 377.2 | 0.41 | pass |
| g2/gen | 0.6399 | 0.6877 | 0.7064 | +0.0478 | +0.0665 | 113.4 | 1.38 | pass |
| g04/gen | 0.6399 | 0.6538 | 0.6956 | +0.0140 | +0.0558 | 557.5 | 0.28 | pass |
| d2/gen | 0.6399 | 0.6731 | 0.6936 | +0.0332 | +0.0538 | 377.4 | 0.41 | pass |
| qr/rr | 0.6399 | 0.6603 | 0.6721 | +0.0204 | +0.0323 | 636.0 | 0.25 | pass |
| br/rr | 0.6399 | 0.6324 | 0.6484 | −0.0075 | +0.0085 | 560.0 | 0.28 | fail |

Per-task Δ at λ 0.3 (House/Tech/SkillSkape/SkillNorm):

| config | House | Tech | SkillSkape | SkillNorm |
|---|---|---|---|---|
| g2/score | +.093 | +.134 | +.120 | +.054 |
| g2/gate | +.080 | +.135 | +.117 | +.067 |
| qr/rr | +.018 | +.006 | +.076 | +.029 |
| br/rr | +.005 | +.001 | +.016 | +.011 |

SkillNorm gains the least for every scorer. Queries worse than the pool at λ 0.3, out of 60: 2 (g2/score, g2/gate,
d2/gate), 6 (g04/gate), 10 (qr), 12 (br).

## Paired bootstrap of the macro Δ (queries resampled within task, 10,000 draws, seed 20261210)

| config | better λ | Δ | 95% CI | P(Δ ≥ 0.03) | CI of max over λ per draw |
|---|---|---|---|---|---|
| g2/score | 0.3 | +0.1000 | [+0.0849, +0.1165] | 1.00 | [+0.0851, +0.1205] |
| g2/gate | 0.3 | +0.0998 | [+0.0835, +0.1179] | 1.00 | [+0.0835, +0.1180] |
| d2/gate | 0.3 | +0.0864 | [+0.0712, +0.1031] | 1.00 | [+0.0712, +0.1031] |
| qr/rr | 0.3 | +0.0323 | [+0.0227, +0.0429] | 0.66 | [+0.0227, +0.0474] |
| br/rr | 0.3 | +0.0085 | [+0.0029, +0.0155] | 0.00 | [+0.0029, +0.0181] |

At λ 0 the CIs are: g2/score [+0.069, +0.119], g04/gate [−0.006, +0.046], qr [−0.006, +0.047], br [−0.033, +0.018].
Exploratory paired contrasts at λ 0.3: g04/gate − qr = +0.038 [+0.024, +0.053] (H4 direction); g2/score − g2/gate =
+0.000 [−0.009, +0.009]. These CIs cover only query sampling within the subset. The choice of λ between two values
is post hoc and adds mild optimism (the max-over-λ column), negligible for the top configurations.
