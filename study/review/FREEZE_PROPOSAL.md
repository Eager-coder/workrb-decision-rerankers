# Freeze proposal (M2 → M3), 2026-12-10 04:10 — needs the author's approval

Nothing below is frozen yet. On approval: the choices go to `DECISIONS.md`, `out/frozen/FROZEN.json` is written from
`out/m2/frozen_proposal.json` plus the choices, committed (hash recorded), and only then is the test run started.

## 1. Frozen settings per scorer × format (registered rule, re-derived independently in RESULT_AUDIT_M2)

| scorer × format | pool | K | λ | val macro | gain over own pool [95% CI] |
|---|---|---|---|---|---|
| GLiDE-2B score | P1 | 300 | 0.1 | 0.757 | +0.116 [0.105, 0.127] |
| GLiDE-2B gate | P1 | 300 | 0.1 | 0.754 | +0.113 |
| GLiDE-2B gen | P1 | 300 | 0.1 | 0.740 | +0.098 |
| d1-2B gate | P2 | 300 | 0.1 | 0.735 | +0.085 [0.076, 0.095] |
| GLiDE-0.4B gen | P1 | 300 | 0.1 | 0.725 | +0.083 |
| GLiDE-0.4B score | P2 | 300 | 0.1 | 0.724 | +0.074 |
| d1-2B gen | P1 | 300 | 0.1 | 0.722 | +0.081 |
| d1-2B score | P1 | 300 | 0.1 | 0.721 | +0.079 |
| GLiDE-0.4B gate | P1 | 300 | 0.3 | 0.720 | +0.079 |
| Qwen3-Reranker-0.6B | P2 | 200 | 0.3 | 0.683 | +0.033 [0.027, 0.039] |
| bge-reranker-v2-m3 | P2 | 100 | 0.3 | 0.659 | +0.009 [0.005, 0.013] |

Pools alone: P1 0.642, P2 0.650. Selection optimism (split-half): +0.000 to +0.004 per row.

## 2. Gaps in the rules the audit found (A2 finding 1–2) — proposed completions

| # | Gap | Proposal |
|---|---|---|
| a | H1: GLiDE-2B score (0.7573) and gate (0.7544) tie within 0.005, same model/pool/K; tie rules cannot separate | **Higher validation macro wins → H1 = GLiDE-2B score** |
| b | H4: three GLiDE-0.4B formats within 0.005; H4 does not say which counts | **Higher validation macro wins → GLiDE-0.4B gen** vs Qwen3-Reranker (the better stock reranker); the other two formats reported, not tested |
| c | H2 decision: point estimate or CI? H1 format (score) is not in H2 | **H2 decided by the test point estimate** (gen gain / gate gain ≥ 0.80, GLiDE-2B, each at own frozen config), 95% CI reported; gen/score ratio reported too. Validation: 0.869 [0.824, 0.915] |
| d | M3 provenance (A2 finding 3) | test logs record git HEAD, dirty flag, file hashes; macro uses `nanmean` with n reported |

## 3. Test-run scope and cost

Projected GPU hours on the test set (slowest of three estimates; M2 wall time alone gives 9.8 h):

| Option | Jobs | GPU-h | Cost | Wall time on 2 GPUs |
|---|---|---|---|---|
| **Full (recommended)** | all 11 | ~10–11 | ~$17–20 | ~5.6 h |
| Reduced | H1–H4 only: GLiDE-2B ×3, d1 gen+gate, GLiDE-0.4B gen, Qwen | ~8.5 | ~$15 | ~4.5 h |

Reduced saves only ~$4 because the expensive jobs (GLiDE-2B) are needed either way.
Spend so far: machine A 3.6 h ≈ $6.3, machine B ≈ $0.6. Full option total ≈ $25–27, under the $30 stop rule.

Job split (minimum makespan, A2): **A** = g2/gate, d2/gate, d2/gen, g04/score, qr/rr (5.6 h);
**B** = g2/score, g2/gen, g04/gate, d2/score, g04/gen, br/rr (5.6 h). Before the run, machine B re-checks one batch
per scorer against machine A after the restart.

## 4. Disclosures for the paper / DECISIONS
- K = 300 is the grid top and is chosen in 10 of 11 rows (+0.006 to +0.011 over K = 200): results are lower bounds
  for larger K; the grid is not extended.
- "Prefer P1" picks the lower-baseline pool in 7 of 11 rows; pool choice is unstable across half-splits but costs
  ≤ 0.005. Gains are reported over both pools.
- The A1 responses were committed after the first three M2 jobs started (changed nothing they ran).
- The M2 auditor counted test union-batch sizes from the test **retriever score** files (no labels read; guard log
  unchanged: 10 × `P1-baseline-reproduction`).

## Approval needed
1. Gap completions a–d as proposed (or changes).
2. Scope: full or reduced.
3. Go-ahead to write `FROZEN.json` and start the test run on both machines.
