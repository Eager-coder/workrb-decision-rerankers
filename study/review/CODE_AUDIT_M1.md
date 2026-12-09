# Code audit A1 — milestone M1 (prompt formats, readouts, probabilities, and batching)

Independent reviewer, 2026-12-09. Reviewed the specification committed at `f8365606`, implementation and smoke evidence through `4fb04119`, and remediation at `a61b87a3`. Scope follows `WORKFLOW.md:22`, `PLAN.md:97–105,125–127,145–150`, and `DECISIONS.md:73–98`. All independent checks used CPU or synthetic data. The review accessed validation data and made no model-inference runs, paid API calls, or test-label reads.

**Verdict — code review passed with one minor finding requiring inspection of measured smoke evidence. M1 remains pending.** The timing and combined gate findings are closed at `a61b87a3`. The reviewed commit contains the original four small smoke artifacts. The expanded MPS smoke results, D2 runtime evidence, and complete registered screens were pending at review.

## Findings and closure

1. **Major — the gate accepted unverified timing artifacts. Closed at `a61b87a3`.** At `4fb04119`, `src/m1_gate.py:16–41` read the CSV without its timing JSON and checked only the total duration. A synthetic CSV without the sidecar and with one −100 s row followed by 59 two-second rows was accepted as eligible through K=300. At `a61b87a3`, `src/m1_gate.py:18–46` requires paired files, validates scorer, format, device, K, row and pair counts, fingerprint syntax, CSV SHA-256, each duration, and agreement with the recorded total. The screen emits the paired hash and metadata at `src/m1_screen.py:111–133`. Independently confirmed rejection of a missing CSV or JSON, malformed JSON, wrong device/fingerprint/count/hash, negative/zero/NaN row duration, and a mismatched timing sum.
2. **Minor — quality alone could be read as clearance to advance. Closed at `a61b87a3`.** At `4fb04119`, `src/m1_gate.py:57–74` could report `g1_quality: pass` after measured throughput eliminated the only scorer that met the gain threshold. At `a61b87a3`, `src/m1_gate.py:64–97` reports `g1_and_throughput` and identifies eligible passing configurations. With one quality winner, a synthetic recheck stayed pending while K=100 timing was missing, failed when measured K=100 exceeded 14 h, and passed with timely K=100 or K=200 evidence.
3. **Minor — original smoke evidence covered only three candidates, and order deltas require review. Boundary coverage fixed at `a61b87a3`. Measured verification pending.** At `4fb04119`, `src/m1_screen.py:59–78` used three candidates, below the stock rerankers’ 32-pair batch size and D2’s 16-question packing size. At `a61b87a3`, `src/m1_screen.py:65–82` uses 33 candidates, reverses all 33, and scores positions 0, 16, and 32 individually. A CPU stub confirmed the workload for the stock reranker and all D2 formats. A deliberately position-dependent stub also completed successfully with a reversal delta greater than 0.9. The smoke command checks IDs and ranges and records score differences. A1 must inspect the saved reverse scores and rank differences before signing off on that evidence.

## Independent checks

### Prompt formats and readouts

- `src/questions.py:11–88` supplies extraction and SkillNorm task wordings, attaches each ESCO label and description, implements the three registered Q-gate questions, and orders Q-score from unrelated through explicit. The prompts contain no gold-positive list. The wording, question types, and readouts were committed in `f8365606`, before the scorer evidence.
- `src/scorers.py:73–133` looks up GLiDE and D2 answers by candidate and gate ID. The pinned GLiDE implementation returns probability of the true option under `noul` and exposes its ordinal expectation. Pinned D2 `api.py:123–140,210–213` returns the first Yes/No probability and indexed ordinal probabilities. D2 `runner.py:204–239` reconstructs output in question order across packed batches. Synthetic, deliberately reverse-keyed answers passed for both task wordings, all three formats, and both adapters. The fusion check independently exercised top-K candidate selection, the three ordering keys, and the pool-ordered tail.
- `src/scorers.py:139–154` sends query and candidate text as pairs to both stock rerankers. BR uses 512-token truncation and sigmoid normalization as described by the vendor. QR’s pinned template inserts the task-specific instruction, query, and document. Its pinned `LogitScore` configuration selects Yes and No, and the Sentence Transformers module subtracts the No logit from the Yes logit. Applying sigmoid yields the two-token softmax probability of Yes. Sentence Transformers restores input order after length sorting in `cross_encoder/model.py:689–718`. [Pinned BGE model card](https://huggingface.co/BAAI/bge-reranker-v2-m3/blob/953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e/README.md) · [Pinned Qwen model card](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B/blob/e61197ed45024b0ed8a2d74b80b4d909f1255473/README.md)

### Cache behavior

A synthetic `score_query` check at `a61b87a3` preserved the original duration on an exact retry, made a fresh call for reversed candidate order, and rejected a tampered zero-duration cache entry. The fingerprint changed when K, the run type, or the MPS fallback setting changed. Evidence is in `src/scorers.py:169–190,205–230`.

### Registered subset, original smoke evidence, and Drex probe

The fixed seed 20261210 reproduced every registered query ID from sorted validation IDs. The twelve validation query and retriever input hashes matched the manifest. An independent P2 implementation standardized the two retriever rows over the full catalog, fused them with weights 0.6 and 0.4, and computed exponential-gain nDCG@100. Each selected query had positive ideal DCG.

| Scope | Independently computed P2 nDCG@100 |
| --- | ---: |
| House | 0.672065610477 |
| Tech | 0.586506640046 |
| SkillSkape | 0.650380771835 |
| SkillNorm | 0.650546427306 |
| Four-task macro | 0.639874862416 |

The independent rankings gave the same candidate triplets for the two registered smoke query IDs. Across all 16 committed G04, G2, BR, and QR smoke checks, score ranges and gate composition agreed, reversed scores were bit-identical, and singleton scores preserved the same triplet order. Maximum absolute singleton differences were 0.02186036 for G04, 0.00639484 for G2, 1.19209e−7 for BR, and 0.01558948 for QR. These four artifacts use three candidates per query. The Drex artifact contains the registered four binary questions and one ordered question. The keyed answers and probability ranges matched, the level legend matched the request, and the artifact and spend ledger agreed on 317 input tokens and `$0.00001268` for one call.

## Outstanding evidence

- Inspect the measured forward, reverse, and singleton results of the expanded 33-candidate smoke run, including D2, before closing finding 3. The pinned D2 readout and adapter wiring were verified statically and synthetically. The separate environment, native checkpoint runtime, and MPS score behavior remain unverified here.
- Recompute full-screen gains and throughput from all available registered K=200 artifacts and any required measured K=100 fallback. Check the combined gate against measured outcomes. This review establishes the independent P2 baseline but makes no empirical G1 or throughput determination.
- Full-grid independent scoring and freeze verification belong to A2. Test evaluation belongs to A3.

Scratch checks exited 0. Local logs are `/private/tmp/article3-a1-independent.88pyeA` (subset, baseline, Drex), `/private/tmp/article3-a1-smoke.zIQ1y8` (original smoke), `/private/tmp/article3-a1-adapters.UDZbvR` (adapter and fusion), `/private/tmp/article3-a1-gate.SGog5j` (original gate findings), `/private/tmp/article3-a1-remediation-gate.P3fbIZ` (remediated gate), `/private/tmp/article3-a1-remediation-smoke.DhgHde` (expanded workload and inversion probe), and `/private/tmp/article3-a1-cache.y4feuQ` (cache behavior).

## Addendum — 2026-12-09, expanded stock-reranker smoke

Verified the BGE and Qwen MPS artifacts committed at `695c6c46`. All six validation input hashes matched the manifest. Independently rebuilding P2 reproduced the 33 candidate IDs and their order for each House and SkillNorm query. The singleton probes match candidate positions 0, 16, and 32. All four reversed batches preserved every score exactly and produced zero rank inversions.

| Model | House max absolute singleton delta | SkillNorm max absolute singleton delta |
| --- | ---: | ---: |
| BGE | 2.33e−10 | 1.19e−7 |
| Qwen | 0.0007444 | 0.0238564 |

Replacing the three batched scores with their measured singleton scores preserved the full 33-item order in each comparison. The stock-reranker portion of finding 3 is verified. Expanded GLiDE and D2 evidence and the full screens remain pending. CPU-only check exited 0. Log `/private/tmp/article3-a1-stock33.2lJVBc`.

## Addendum — 2026-12-09, expanded GLiDE-0.4B smoke

The staged MPS artifact `order_g04.json` matched all 33 independently reconstructed P2 candidate IDs for both tasks in each of the three formats. All 66 saved Q-gate scores matched their three probability components. Reversing each of the six batches preserved every candidate score exactly and yielded zero rank inversions at both λ values. The maximum absolute singleton differences for Q-gen, Q-gate, and Q-score were 0.004708, 0.020097, and 0.015015, respectively. Replacing the three sampled batched scores with singleton scores preserved every rank at λ = 0. At λ = 0.3 it caused one adjacent swap per Q-score query (House candidate 11782 moved from 4 to 3, SkillNorm candidate 943 moved from 33 to 32). This measures sensitivity to batch composition. Expanded G2 and D2 runs and complete screens remain pending. CPU check exited 0. Log `/private/tmp/article3-a1-g0433.WnXzqA`.

## Addendum — 2026-12-09, expanded GLiDE-2B smoke

The staged MPS artifact `order_g2.json` matched the independently rebuilt P2 top 33 for both tasks in all three formats. All 66 saved Q-gate scores matched their probability components. Every reversed score was identical to its forward value, with zero rank inversions at either λ. Maximum absolute singleton differences were 0.006993, 0.003577, and 0.014150 for Q-gen, Q-gate, and Q-score. Substituting singleton scores produced two adjacent swaps across the twelve task, format, and λ comparisons, both on House. Q-gen at λ = 0 moved candidate 1660 from 21 to 22. Q-score at λ = 0.3 moved candidate 143 from 10 to 11. The relative order of the three singleton probes held in every comparison. Expanded D2 and the complete screens remain pending. CPU check exited 0. Log `/private/tmp/article3-a1-g233.n467gd`.

## Addendum — 2026-12-09, D2 boundary smoke and preflight verdict

The staged D2 MPS artifact `order_d2.json` matched the independently rebuilt P2 top 17 in all six comparisons. The six validation input hashes, all requested score ranges, the three singleton IDs at P2 positions 0, 8, and 16, and all 34 saved gate compositions checked out. Matching reversal scores by candidate ID gave a much smaller mean absolute error than matching by input position in every case (14–33% of the positional error).

D2 showed material order sensitivity. Reversal caused 5–26 pairwise rank inversions out of 136 possible per ranking, with up to six ranks of movement. It changed the top-ranked candidate in House Q-gen at λ = 0 and House Q-gate at λ = 0.3. Maximum absolute reversal differences were 0.173452 in Q-gen, 0.645537 in Q-gate, and 0.268172 in Q-score. Singleton replacement caused up to eight inversions. At λ = 0.3, SkillNorm candidate 7339 fell from 4 to 12 in Q-gate and from 8 to 16 in Q-score. For Q-gen, the last forward candidate was alone in the second native set and exactly matched its singleton score on both tasks. Its score moved when reversal placed it in the larger set. These observations show sensitivity to candidate order and native grouping under the smoke workload.

**A1 preflight complete with the D2 sensitivity recorded.** Finding 3's measured inspection is complete. D2 results apply to the committed P2 candidate order and native question grouping for each K. The smoke does not establish that scores or ranks transfer across grouping or candidate orders. Full registered validation screening, measured K=100 fallbacks where required, and the combined G1 verdict remain open. CPU verification exited 0. Logs `/private/tmp/article3-a1-d217.HkkDpS` and `/private/tmp/article3-a1-d2-alignment.USoqYt`.

The independent comparison of `d2_repeat.json` with `order_d2.json` matched all six task, format, and query keys, each ordered sequence of 17 candidate IDs, and all 102 scores bit for bit at the same candidate order (CPU log `/private/tmp/article3-a1-d2-repeat.dF84X1`, exit 0).
