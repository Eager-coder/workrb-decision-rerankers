"""Score every (query, ESCO skill) pair with the two WorkRB baseline retrievers (CPU, as WorkRB runs them).

Writes data/scores/<model>/<split>/<task>.npy (float32, n_queries x 13,891, target order of the cached task).
All tasks of a split are scored in one call: both models score each query independently of the others
(cosine similarity; ConTeXT pads token embeddings with zeros and masks them), so this equals per-task calls.
Run: python src/pools.py [cm|ctx ...] [--split val|test]
"""
import argparse
import pathlib
import time

import numpy as np
import torch
from workrb.models.bi_encoder import ConTeXTMatchModel
from workrb.models.curriculum_encoder import CurriculumMatchModel
from workrb.types import ModelInputType

from data import DATA, SPLIT_TASKS, load

MODELS = {"cm": CurriculumMatchModel, "ctx": ConTeXTMatchModel}
SCORES = DATA / "scores"


def score_path(model: str, split: str, task: str) -> pathlib.Path:
    return SCORES / model / split / f"{task}.npy"


def scores(model: str, split: str, task: str) -> np.ndarray:
    return np.load(score_path(model, split, task))


def run(model_key: str, split: str):
    tasks = SPLIT_TASKS[split]
    recs = [load(split, t) for t in tasks]
    targets = recs[0]["targets"]
    assert all(r["targets"] == targets for r in recs), "target spaces differ between tasks"
    queries = [q for r in recs for q in r["queries"]]
    model = MODELS[model_key]()
    t0 = time.time()
    m = model.compute_rankings(queries=queries, targets=targets,
                               query_input_type=ModelInputType.SKILL_SENTENCE,
                               target_input_type=ModelInputType.SKILL_NAME)
    m = m.cpu().float().numpy() if isinstance(m, torch.Tensor) else np.asarray(m, dtype=np.float32)
    print(f"{model_key} {split}: {len(queries)} queries in {time.time() - t0:.0f}s")
    off = 0
    for t, r in zip(tasks, recs):
        n = len(r["queries"])
        p = score_path(model_key, split, t)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.save(p, m[off:off + n].astype(np.float32))
        off += n
    assert off == m.shape[0]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="*", default=["cm", "ctx"])
    ap.add_argument("--split", nargs="*", default=["val", "test"])
    a = ap.parse_args()
    torch.set_num_threads(8)
    for mk in a.models:
        for sp in a.split:
            run(mk, sp)
