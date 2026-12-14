# Decision models as rerankers for graded ESCO skill extraction (WorkRB)

Code, pre-registration, decision log, raw scores, audits and paper source for
"Two Billion Parameters, No Fine-Tuning: Decision Models as Rerankers for Graded Skill Extraction"
(S. Turan, A. Akanova, Astana IT University; submitted to IEEE DG 2027).

Released decision models (GLiDE-0.4B, GLiDE-2B, Liquid AI d1-2B) and stock rerankers (Qwen3-Reranker-0.6B,
bge-reranker-v2-m3) rerank the CurriculumMatch baseline's candidates on the five graded tasks of the WorkRB 2026
skill-extraction challenge, with no task-specific training. Test macro nDCG@100: baseline 0.629, GLiDE-2B 0.747.

Exploratory analyses added after the freeze (marked † in the paper; each logged in `study/DECISIONS.md` before
computing) re-read the stock rerankers as fp32 logits and add a matched-size stock reranker, Qwen3-VL-Reranker-2B
(test 0.719; GLiDE-2B leads it by +0.028 [0.024, 0.032]).

Revision of 2026-12-14 (after an external review): WorkRB's labelling described as in the challenge report, cost
claims limited to measured throughput, title changed from "No Training" to "No Fine-Tuning", and one more exploratory
† analysis (`study/DECISIONS.md`, item 6): with the generic question GLiDE-2B ranks the original human positives
better (MAP +0.027 [0.016, 0.038] over the five-level question) at 0.013 lower graded nDCG. No new scores were computed.

## Layout

| Path | What |
|---|---|
| `study/PLAN.md` | pre-registered plan, hypotheses and go rules (committed before any run) |
| `study/DECISIONS.md` | every change, dated and committed before computing |
| `study/out/frozen/FROZEN.json` | frozen configurations (commit "FREEZE", before the test run) |
| `study/out/test_access.log` | every read of test labels (time, git HEAD, purpose, script) |
| `study/out/m1`, `m2`, `m3` | screens, validation grid, raw test scores (`scores/*.json.gz`) and analysis |
| `study/out/x_logit`, `x_matched` | † logit-readout scores of the stock rerankers, per-scorer validation selection and full test grids |
| `study/review/` | independent result audits A1–A3 and the freeze proposal |
| `study/src/` | all code (`data.py` → `pools.py` → `m1_screen.py` → `m2_grid.py` → `m3_test.py` → `m3_analysis.py`) |
| `study/SPEND.md` | paid API calls and GPU rental |
| `paper/` | LaTeX source, generated tables and figure, citation audit, referee reports |
| `PROVENANCE.md` | how this repository was extracted, and the map from original to current commit hashes |

## Reproduce

Environment: `study/requirements.lock` (Python 3.12). Model weights are pinned by Hugging Face revision in
`study/src/scorers.py`; the WorkRB data are not redistributed here.

```sh
cd study
python src/data.py            # WorkRB 0.6.0 graded tasks -> data/<split>/<task>.json
python src/pools.py           # baseline retriever scores (CurriculumMatch, ConTeXT-match)
python src/m3_analysis.py test   # recompute every test number from the released raw scores (CPU)
python src/m3_test.py score <config>   # re-score one frozen configuration (GPU, NVIDIA L40S used)
PYTHONPATH=src python src/x_matched.py test raw   # † grids (also: val, z); then: python src/x_select.py raw
```

Test labels of the benchmark are public. The order plan → freeze → test run can be checked in the commit history
and in `study/out/test_access.log`; see `PROVENANCE.md` for what that history can and cannot show.

## Licence

Code and text: MIT (see `LICENSE`). Models and data keep their own licences.
