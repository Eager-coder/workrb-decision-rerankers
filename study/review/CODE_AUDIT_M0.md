# Code audit A0 — milestone M0 (data loading, metric, pools, ceiling)

Auditor: independent agent (did not write the code), 2026-12-09. Scope: `src/data.py`, `src/pools.py`,
`src/metrics.py`, `src/m0_eval.py`, `out/m0/*.csv` at commit `b3c6d48a`. No project file was modified; scratch
scripts are in `/private/tmp/claude-501/s/507320956692/scratchpad/a0/` (`raw_check.py`, `ceiling_check.py`,
`align_check.py`).

**Verdict: PASS WITH FINDINGS** — every M0 number was reproduced independently (data from the raw parquet, a third
nDCG@100, P2 fusion, ceiling, recall). No critical finding. Two major findings are about keeping *later* results
trustworthy (pinning and hashing the cached artefacts; a test-access guard) and should be closed before M1/M2.

## Findings

1. **Major — the cached artefacts all later work reuses are neither pinned nor hashed.**
   Evidence: `data/` is git-ignored; `requirements.lock` pins packages but not the HF revisions. WorkRB loads
   the latest datasets and models (no `revision=`). Snapshots in use: datasets House `8456f402…`, Tech `8ed07425…`,
   TechWolf `5e663216…`, SkillSkape `4fe3328c…`, SkillNorm `703d897f…`; models CurriculumMatch `5d338e72…`,
   ConTeXT `039a6344…`. Re-encoding queries on CPU gives rows that differ from the stored `.npy` by up to 4.5e-7
   (batch composition), so a regenerated pool is not bit-identical, and near-ties could flip (see 3).
   Fix: commit `out/m0/MANIFEST.tsv` with the sha256 of every `data/**/*.json` and `data/scores/**/*.npy`, plus the
   dataset and model commit hashes above. Have `scores()` and `load()` check the hash. Never regenerate the scores
   after M0; if regeneration is unavoidable, log it in `DECISIONS.md` and re-run M0.

2. **Major — no code-level guard on test access, and the WORKFLOW A3 check cannot work as written.**
   Evidence: `pools.pool(name, "test", task)` and `load("test", t)` work for any pool. Test labels
   (`data/test/*.json`) and the CTX/P2 test scores are already on disk. Separately, WORKFLOW M3 says to check "test
   files were first read after the freeze commit (git log)", but git cannot show reads of git-ignored files.
   In M0 the committed code and outputs are clean (finding 4 below).
   Fix: add a `require_frozen()` check in `data.load`/`pools.scores` for `split=="test"`. It should allow only
   P1 (already used) until a `FROZEN` file with the freeze commit hash exists, and append each test access
   (time, caller, config) to a committed `out/test_access.log`. Amend WORKFLOW A3 to check that log and the hashes
   from finding 1.

3. **Minor — tie-breaking differs between the two evaluators.** Own code uses a stable argsort (ties go to the lower
   target index). WorkRB uses `np.argsort(-pred)` (default quicksort, so tie order is implementation-defined).
   Evidence: on P1, 1 of 2,159 query rows has a tie within ranks 1–101 (TechWolf test row 25, ranks 60/61,
   grades 1 vs 0, items 9057/13663). Both evaluators happened to agree (diff 0.0). On P2 (float64 fusion) I found
   no tie. Later scorers will tie much more often: P(yes) read in bf16/fp16 saturates, and s′ = s + λ·z with λ = 0
   gives ties. PLAN's "ties by pool score" is then ignored if WorkRB gets raw s′.
   Fix: build the final ranking as an explicit permutation (key: s′ desc, pool score desc, index asc; ranks >K
   in pool order). Pass both evaluators the strictly decreasing scores `n − rank`. Assert there are no ties in
   the evaluated top 100. Also record in DECISIONS, before M2, over which set z(pool score) in s′ is taken (top-K
   or all 13,891). It is not defined yet.

4. **Minor — the "own == WorkRB" check verifies the metric, not the loader.** Both use the same `pos_idx`/`pos_rel`
   lists from WorkRB's loader. This audit's raw-parquet check (below) closes the gap for M0.
   Fix: commit a small `src/check_data.py` that repeats the raw check, so A2/A3 can re-run it.

5. **Minor — validation query order in the cache is alphabetical, and no query ids are stored.** WorkRB's
   `groupby("sentence")` sorts by text. Validation order differs from the HF order for all 4 tasks. Test order
   happens to match. Nothing in M0 depends on position, but per-query outputs, the 60-query M1 subset, the
   stratified bootstrap and H3a provenance will.
   Fix: store the `_id` of each query in the cache (a text→id map has no collisions; checked). Key every per-query
   file by id. Seed and record the 60-query subset in DECISIONS before M1.

6. **Minor — query input type.** `pools.py` passes `SKILL_SENTENCE` for every task. WorkRB uses `SKILL_NAME` for
   SkillNorm. CM/CTX ignore the argument: SkillNorm rows reproduce to 4.5e-7, so M0 is unaffected. However,
   SkillNorm queries are short skill terms (e.g. "build lifting machinery"), not job-ad sentences. They are ¼ of
   the validation macro and 450/1,873 test queries. The planned Q-gen/Q-gate wording ("job-ad sentence") does not
   fit them.
   Fix: take the query type from the task object. Settle the SkillNorm wording in `src/questions.py` and log it in
   DECISIONS before the M1 subset run.

7. **Minor — order of events and a wrong comment.** The `data/*.json` caches (with test labels) were written
   21:34–21:37, before the "before computing" commit at 21:38:09. Only label counts were printed, so no metric was
   computed. The score files (21:40–21:44) and outputs (21:45) come after it. Git timestamps are self-asserted.
   Separately, the `data.py` comment "WorkRB still declares one [TechWolf validation split]" is wrong: WorkRB
   declares TEST only (`skill_extraction.py:536`).
   Fix: correct the comment. No other action is needed beyond findings 1–2.

8. **Info — G0 passes only at K = 200.** Validation macro ceiling: P1 0.7937 / 0.8936 and P2 0.7976 / 0.8990 at
   K = 100 / 200. At K = 100 even a perfect scorer stays below 0.80. This is not a bug, but say it when
   interpreting K.

## What was checked and the evidence

**1. Data loading (raw parquet, no WorkRB loader; all 9 task×split pairs, not just two).** I read
`queries/*.parquet`, `corpus/corpus.parquet` and `qrels/*.parquet` with pandas and compared them with the cached JSON:
- Corpus: 13,891 rows, the same `_id` order and titles in all 5 datasets. There are 0 duplicate titles, with or
  without `strip()`. Cached `targets` equal the stripped corpus titles in corpus order, so WorkRB's target dedup is
  a no-op.
- Queries: 0 duplicate ids, 0 duplicate texts (with or without `strip()`). Counts: val 61/75/100/50; test
  261/338/324/500/450. Every query has exactly 13,891 qrels (full grid). There are 0 duplicate (query, corpus)
  pairs, 0 queries without qrels, and 0 qrels for unknown queries. WorkRB's query merge is therefore a no-op, and
  scoring is identical to per-query-id (official) scoring.
- Grades: the dense raw matrix, permuted to the cache order via text, equals the cached matrix exactly for all 9
  pairs. Every query has at least one grade > 0, so "skip queries without positives" never fires in either
  implementation (WorkRB skips on `idcg == 0`, own code returns NaN plus `nanmean`, which is equivalent).
- Query order: it differs from HF for all validation tasks (alphabetical) and matches HF for all test tasks.

**2. Third nDCG@100 (pure Python, from raw qrels, per raw query-id; score row taken via text → cached row).**
| split/task | audit | out/m0 own | WorkRB |
|---|---|---|---|
| val house / tech / skillskape / skillnorm | 0.589129 / 0.634358 / 0.700146 / 0.642850 | same | same |
| test house / tech / techwolf / skillskape / skillnorm | 0.574611 / 0.602206 / 0.605605 / 0.701446 / 0.662006 | same | same |
The maximum difference is < 1e-15. Test macro P1 = 0.629175, which matches the published 0.6292.
Validation P1 macro = 0.6416, P2 = 0.6499.

**3. Pools and ceiling.** `m0_eval.z` is a per-row mean with population std (`ddof=0`) over all 13,891 skills, in
float64, which matches the DECISIONS M0 entry. P2 = 0.6·z(cm) + 0.4·z(ctx). The ceiling logic sorts the pool's
top-K by grade descending (stable), keeps positions after K in pool order, and truncates at 100. Since the gain
2^g − 1 increases with grade and the discount decreases with rank, this is the maximum DCG@100 over all
permutations of the top-K with the rest fixed (rearrangement inequality). It is therefore a true upper bound for
the PLAN §4 final ranking. Edge cases: K < 100 correctly keeps pool ranks K+1..100, and K ≥ 100 truncates correctly.
I found no off-by-one. I re-implemented the fusion, the oracle and recall from raw grades (pure-Python sort keyed
(−score, index)) for all 4 validation tasks × P1/P2 × K ∈ {100, 200}. The maximum ceiling difference vs
`ceiling_val.csv` is 2.2e-16 and the recall_ge3 difference is 0. Example, Tech P2 K = 200: ceiling 0.892315,
recall_ge3 0.932824.

**4. Pre-registration.** Test-split code paths: `m0_eval.main` step (2) evaluates only `pool("P1","test",…)`, and
the ceiling and recall use `SPLIT_TASKS["val"]` only. `ndcg_agreement.csv` has test rows for P1 only. `git log -p
DECISIONS.md` shows the "M0 definitions" entry added in `2614cbba` (21:38:09) together with all four source files.
The outputs (`out/m0/*.csv`) first appear in `b3c6d48a` (21:45:38). `git diff 2614cbba b3c6d48a -- src` is empty,
so the outputs come from the committed code. Re-running `m0_eval.main()` with `OUT` redirected to scratch gives
byte-identical CSVs (deterministic).

**5. Other.** Row/query alignment: re-encoding queries 0, n/2 and n−1 of val house/tech/skillskape/skillnorm and
test techwolf/skillnorm with CurriculumMatch on CPU gives a max |Δ| of 2.98e-7 to 4.47e-7 against the stored row.
Against the neighbouring row it is 0.59–0.92, and the top-100 agree 100%. The scores are float32 cosines
(ties: see finding 3). The device is CPU: WorkRB moves the model to CPU when there is no CUDA, as stated in
DECISIONS. ConTeXT zero-padding across a whole split adds only −inf-masked, zero-similarity tokens, so scoring all
tasks in one call is equivalent up to float noise.

Commands (from `output/research/article3`):
```
.venv/bin/python -I <scratch>/raw_check.py       # raw parquet vs cache + third nDCG (48 s)
.venv/bin/python -I <scratch>/ceiling_check.py   # P2 fusion, ceiling, recall_ge3 (12 s)
HF_HUB_OFFLINE=1 .venv/bin/python -I <scratch>/align_check.py   # row alignment, tie inspection
PYTHONPATH=src .venv/bin/python -c "import pathlib,m0_eval; m0_eval.OUT=pathlib.Path('<scratch>/m0_rerun'); m0_eval.main()"
cmp out/m0/<f>.csv <scratch>/m0_rerun/<f>.csv    # identical x3
git log -p -- DECISIONS.md; git show --stat 2614cbba b3c6d48a; git diff 2614cbba b3c6d48a -- src
```
