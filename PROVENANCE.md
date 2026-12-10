# Provenance

This repository was extracted on 2026-12-10 from the author's private dissertation repository with
`git filter-repo --path output/research/article3/ --path papers/article3/` (renamed to `study/` and `paper/`).
Every commit that touched these folders is kept with its original author date, committer date and message; files
outside them were removed, which changed all commit hashes. Commits after the extraction are made here directly.

Hashes quoted in `study/DECISIONS.md`, `study/out/test_access.log`, `study/out/m3/code_version.json` and the score
files refer to the original repository. The table maps them to this one.

What the history shows and does not show: git dates are written by the author's machine, so they are evidence of
order, not proof, and the original repository was not pushed to a server during the work, so no third-party
timestamp exists for it; this repository's first push is the earliest one. Independent checks that do not depend on dates: every test score file
records the SHA-256 of `FROZEN.json` and of each source file used, and the audits in `study/review/` recomputed
the results from the raw scores.

| Original | Here | Date (UTC+5) | Message |
|---|---|---|---|
| `e88e5401` | `b343bc67` | 2026-12-09 21:10 | Article 3: pre-registered plan v1 (decision-model rerankers on WorkRB graded skill extraction) |
| `18a5272d` | `4b81add0` | 2026-12-09 21:15 | Article 3: risk assessment, plan v2 (matched-size rerankers, winner's pool, go gates), workflow with review gates |
| `2614cbba` | `8cb1c873` | 2026-12-09 21:38 | Article 3 M0: data loader, retriever scoring, own nDCG, M0 definitions (before computing) |
| `b3c6d48a` | `5b90aa54` | 2026-12-09 21:45 | Article 3 M0 results: own nDCG == WorkRB (max diff 0), CurriculumMatch test 0.6292 reproduced, validation ceiling (G0 passed at K=200) |
| `0386f4b5` | `dbb42f04` | 2026-12-09 21:57 | Article 3 M0: code audit A0 and fixes (input manifest, test-label guard + access log, query ids, raw-data check, tie and K=300 rules) |
| `2b8131d6` | `224a5b40` | 2026-12-09 21:57 | Article 3: commit the test-label access log (exception to *.log ignore) |
| `f8365606` | `9d9719aa` | 2026-12-09 21:59 | Article 3 M1: question wording, Q-score format, G1 subset and readouts fixed before any scorer run |
| `a2b41b58` | `6fed57b4` | 2026-12-09 22:47 | Article 3 M1: isolate validation screening and record Drex probe |
| `4fb04119` | `df282a9c` | 2026-12-09 22:49 | Article 3 M1: record scorer smoke runs and pin d1 imports |
| `a61b87a3` | `97ef28d2` | 2026-12-09 22:55 | Article 3 M1: enforce gate evidence and cover real batch boundaries |
| `41e9fa59` | `f6392242` | 2026-12-09 23:00 | Article 3 M1: record independent A1 review and open evidence |
| `695c6c46` | `4db57012` | 2026-12-09 23:08 | Article 3 M1: record expanded stock-reranker smoke checks |
| `7c461e3e` | `e0129348` | 2026-12-09 23:13 | Article 3 M1: verify expanded BGE, Qwen, and GLiDE smoke evidence |
| `c7c9668c` | `56b91a95` | 2026-12-09 23:29 | Article 3 M1: complete GPU preflight and independent batch-order audit |
| `672749fb` | `9c486ad7` | 2026-12-09 23:29 | Article 3 M1: format the smoke replay command |
| `89354e0c` | `fe6b9d5a` | 2026-12-09 23:45 | Article 3: d1 grouping rule fixed before the registered screen |
| `e0c30211` | `323cfcbd` | 2026-12-09 23:47 | Article 3: d1 environment note (kernels removed after install) |
| `3ba9918e` | `428b66f1` | 2026-12-10 00:14 | Article 3: registered scoring moves to one Brev L40S (decided before any registered run) |
| `cb7df984` | `41d0bceb` | 2026-12-10 00:39 | Article 3: CUDA support for registered screens, GPU-Mac agreement check, GPU torch version logged |
| `13780857` | `c635167a` | 2026-12-10 00:46 | Article 3: log Brev L40S rental in SPEND |
| `142ede5a` | `7534ab50` | 2026-12-10 00:48 | Article 3: GLiDE-2B with flash-linear-attention (vendor-recommended), fla in cache fingerprint |
| `03e1204f` | `8c7b398e` | 2026-12-10 00:50 | Article 3: M2 grid script (tested on echo/oracle scorers) and M2 rules, before any M2 run |
| `ad8f5393` | `e777e512` | 2026-12-10 01:03 | Article 3 M1 results (L40S): GPU-Mac agreement (min tau 0.980), registered 60-query screens, G1 passed (10 of 11 configurations >= +0.03); Mac smoke timings for bge/Qwen |
| `193213b0` | `65be3fa4` | 2026-12-10 01:10 | Article 3: result audit A1 (PASS WITH FINDINGS) and responses (ties kept bf16 + report, H2 at own frozen configs, test uses M2 batch procedure) |
| `8f8a149b` | `17412aca` | 2026-12-10 01:28 | Article 3: GPU progress watcher (plain ssh loop, no model calls) |
| `d67454e5` | `fa86bb32` | 2026-12-10 03:02 | Article 3: second identical L40S, agreement rule fixed before measuring (gpu_pair.py) |
| `f66bdfff` | `61d36cd1` | 2026-12-10 03:04 | Article 3: gpu_pair skips macOS metadata files (no comparison had run) |
| `3ad451ec` | `c4690ff8` | 2026-12-10 03:08 | Article 3: second L40S passes agreement (88/88 batches bit-identical to machine A) |
| `10ccbf92` | `a3a5a976` | 2026-12-10 03:09 | Article 3: log second L40S (stopped while idle) |
| `b9347bb3` | `59c86fc4` | 2026-12-10 03:50 | Article 3 M2 (L40S A): full validation grid, 11 scorer x format, pools P1/P2, K 100/200/300, 4 lambdas; frozen proposal by the registered rule (not yet approved) |
| `9c5b0949` | `4686f65a` | 2026-12-10 04:03 | Article 3: result audit A2 (PASS WITH FINDINGS), freeze proposal for author approval, machine A stopped |
| `a60b3470` | `5ced084c` | 2026-12-10 04:06 | Article 3: FREEZE — frozen configurations and hypothesis roles (author approved, full test run) |
| `771480c8` | `11895990` | 2026-12-10 04:07 | Article 3: M3 test script (M2 batch procedure, provenance; reproduces frozen validation macros exactly on 4 configs) |
| `2fb33d6a` | `e824a2aa` | 2026-12-10 04:13 | Article 3: progress watcher shows both GPUs |
| `de4edcc7` | `2fb823b1` | 2026-12-10 08:56 | Article 3: M3 analysis script and definitions (H3a provenance per challenge paper §7, H3b MAP), validated on validation before any M3 test read |
| `bfcb64bf` | `9558053a` | 2026-12-10 08:56 | Article 3: correct time of the M3 analysis-definitions entry (08:55) |
| `8fa1a4fe` | `faeae904` | 2026-12-10 09:09 | Article 3 M3: test scores (11 frozen configs, 1,873 queries, two identical L40S), registered test analysis: H1, H2, H3a, H3b, H4 all supported; P1 pool reproduces the published baseline 0.6292 |
| `734a01d8` | `c88162d2` | 2026-12-10 09:15 | Article 3: result audit A3 (PASS WITH FINDINGS) and wording responses |
| `4edc5290` | `bf8540a0` | 2026-12-10 11:41 | Article 3: framing decision (efficiency first, scorer type second) |
| `b8cc7785` | `b59b22f9` | 2026-12-10 11:49 | Article 3 paper draft v1 (4 pages): efficiency-first framing, test table and size figure generated from results, 16 references via add_bibtex, citation audit |
| `08a1d1ed` | `4fa22ebb` | 2026-12-10 11:52 | Article 3: title approved by the author |
| `87ab1cda` | `942e5f8c` | 2026-12-10 11:58 | Article 3: exploratory checks after R1 (stock-reranker fp32 logit readout, matched-setting table), logged before computing |
| `85d85bdf` | `cb531ade` | 2026-12-10 12:20 | Article 3: revision after referee R1 (cost table, question table, H3 per-task table, wording/circularity framing, 2 new refs); matched-setting table pending |

Commits added after the release commit (cherry-picked from a re-extraction with identical hashes up to `cb531ade`):

| Original | Here | Date (UTC+5) | Message |
|---|---|---|---|
| `ee4753fc` | `4fb033f9` | 2026-12-10 13:01 | Article 3: exploratory † scale-free fusion check, logged after seeing the validation logit grid and before computing it |
| `6319d726` | `b6b7f4b2` | 2026-12-10 14:17 | Article 3 †: fp32 logit readout of stock rerankers and matched/scale-free fusion (val selection, one test read): GLiDE-0.4B gen vs Qwen3-Reranker shrinks from +0.054 to +0.017 [0.013, 0.020]; GPU spend ~$27.5 |
| `8bdbf499` | `a8978081` | 2026-12-10 14:26 | Article 3 paper: efficiency is the only headline; H4 reported as registered plus the † readout/fusion correction (Table IV, figure points); limitation on the missing 2B stock reranker |
| `55f74c55` | `a8c7d7b6` | 2026-12-10 14:26 | Article 3: Mac (MPS) 4-query timing for GLiDE-0.4B gate (2.8 pairs/s), quoted in the paper's cost paragraph |
| `9bc7022b` | `f0269eca` | 2026-12-10 14:27 | Article 3: correct two DECISIONS header times to their commit times (11:58, 13:01); order unchanged |
| `b60274bf` | `870b2c3d` | 2026-12-10 14:53 | Article 3: exploratory † item 4 (Qwen3-VL-Reranker-2B, logit readout) logged before computing, with outcome reading fixed |
| `23175aa5` | `559cd9ba` | 2026-12-10 15:00 | Article 3: item 4 amendment (fp32 required: bf16 ties 98%), author-approved cost; x_logit supports Qwen3-VL-Reranker-2B |
| `69c15609` | `d66a8b09` | 2026-12-10 15:02 | Article 3: referee R2 report; exploratory † item 5 (fp32 sigmoid readout, saturation share) logged before computing |
| `aad776ab` | `5bba28a6` | 2026-12-10 15:03 | Article 3 paper: R2 text fixes (provenance wording, fusion share, compute direction, Mac rates, 0.5B share); table generator ready for items 4-5 |
| `249469bf` | `56ada688` | 2026-12-10 18:21 | Article 3: SPEND — restart 3 (2B reranker), actual Brev spend from balance, both instances deleted |
| `64865237` | `1469ea9b` | 2026-12-10 18:22 | Article 3: SPEND — storage rate unknown, difference not itemised |
| `81240ac8` | `d2ec52b2` | 2026-12-10 18:38 | Article 3: † item 4 outcome — GLiDE-2B beats Qwen3-VL-Reranker-2B at matched size (+0.028 [0.024, 0.032]); paper updated |
| `a138ff21` | `22364727` | 2026-12-10 18:39 | Article 3: correct two DECISIONS header times to their commit times (item 4 amendment 15:00, item 5 15:02); order unchanged — both precede the qv validation analysis (~15:36) and test reads (18:05) |
| `c6c983a7` | `835b692a` | 2026-12-10 18:57 | Article 3: m3_analysis reads the committed gzipped test scores (clean-checkout fix); reproduction check logged before running |
| `9410965d` | `3e447a24` | 2026-12-10 19:08 | Article 3 final pass: z-fusion matched comparison first, projected vs measured cost, registered-evaluation wording, repo link, AI-use acknowledgment, balanced columns; tables from full-precision analysis (4 cells fixed); d1 CI rounded outward; two related decision-model reranking papers (Ebrahimi 2026, Lyu & Xia 2026) with audit rows |
