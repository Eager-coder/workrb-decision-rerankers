# Article 3 — decision-model rerankers for graded ESCO skill extraction

- Plan (binding): `PLAN.md`. Changes: `DECISIONS.md`. Tasks: `TODO.md`. Paid calls: `SPEND.md`.
- Origin: `output/research/topic_search_2026-12-09/RANKING.md` (topic 1).
- Key source: Veys, Gascó, Decorte, "Grading the Unannotated" (arXiv 2611.03525) — WorkRB challenge, graded labels.
- Paper (to be created): `papers/article3/`.

## M1 validation screen

Use the validation JSON files under `data/val/` and the corresponding CurriculumMatch and ConTeXT score arrays under
`data/scores/{cm,ctx}/val/`. The screen checks these inputs against the manifest. The five pinned model snapshots
must already be in the Hugging Face cache. Run one model process at a time on MPS.

```sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
for scorer in br qr g04 g2; do
  .venv/bin/python src/m1_screen.py "$scorer" all
done
.venv-d2/bin/python src/m1_screen.py d2 all
.venv/bin/python src/m1_gate.py
```

Build the separate d1 environment from `requirements.lock` with the optional `kernels` line omitted, as recorded in
`DECISIONS.md`. Use `all --check-order` for batch-order checks or add `--limit 1` for one registered query per task.
Both write outside the registered K=200 result paths. If a configuration projects above 14 hours at K=200,
repeat that scorer and format with `--k 100` before applying the drop rule.

The command \`.venv-d2/bin/python src/m1_repeat_d2.py\` replays the recorded d1 smoke batches in their original order.
