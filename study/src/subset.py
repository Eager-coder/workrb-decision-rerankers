"""The M1 screening subset: 15 validation queries per task (60), drawn by query id with a fixed seed, no labels used.
Writes out/m1/subset_qids.json."""
import json

import numpy as np

from data import ROOT, SPLIT_TASKS, load

SEED = 20261210
N_PER_TASK = 15

if __name__ == "__main__":
    rng = np.random.default_rng(SEED)
    out = {}
    for t in SPLIT_TASKS["val"]:
        qids = sorted(load("val", t)["qids"])
        out[t] = sorted(rng.choice(qids, N_PER_TASK, replace=False).tolist())
    p = ROOT / "out" / "m1" / "subset_qids.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1))
    print({t: len(v) for t, v in out.items()})
