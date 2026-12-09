"""Second-GPU agreement check (DECISIONS 2026-12-10 "two identical L40S"): re-score, on this machine, batches that
machine A scored in the registered M1 screen (A's cache copied to REF), and compare.
Pass rule per scorer x format: every batch Kendall tau >= 0.99 and max |diff| <= 0.01.
Run: python src/gpu_pair.py <scorer> <ref_cache_root>   (ref root contains <scorer>/<fmt>/<fp>/<task>/<batch>.json)"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import kendalltau

from data import ROOT, load
from scorers import DEVICE, load_scorer, write_atomic

OUT = ROOT / "out" / "m1"
PER_TASK = 2


def main(key, ref):
    assert DEVICE == "cuda"
    scorer = load_scorer(key)
    rows = []
    for fmt_dir in sorted(d for d in (Path(ref) / key).iterdir() if not d.name.startswith(".")):
        fmt = fmt_dir.name
        fp = json.loads((OUT / f"timing_{key}_{fmt}.json").read_text())["fingerprint"]
        for task_dir in sorted(d for d in (fmt_dir / fp).iterdir() if not d.name.startswith(".")):
            task = task_dir.name
            rec = load("val", task)
            queries = dict(zip(rec["qids"], rec["queries"]))
            for f in sorted(x for x in task_dir.glob("*.json") if not x.name.startswith("."))[:PER_TASK]:
                a = json.loads(f.read_text())
                s, _ = scorer.score(fmt, task, queries[a["qid"]], a["candidates"])
                b = np.array([s[j] for j in a["candidates"]])
                m = np.array(a["scores"])
                tau = float(kendalltau(m, b).statistic) if np.ptp(m) > 0 else 1.0
                d = float(np.abs(m - b).max())
                rows.append({"format": fmt, "task": task, "qid": a["qid"], "n": len(m), "max_abs_diff": d,
                             "identical": bool(np.array_equal(m, b)), "kendall_tau": tau})
                print(key, fmt, task, f"tau={tau:.4f} maxdiff={d:.2e} identical={rows[-1]['identical']}", flush=True)
    ok = all(r["kendall_tau"] >= 0.99 and r["max_abs_diff"] <= 0.01 for r in rows)
    res = {"scorer": key, "device": DEVICE, "checks": rows, "min_tau": min(r["kendall_tau"] for r in rows),
           "max_abs_diff": max(r["max_abs_diff"] for r in rows),
           "all_identical": all(r["identical"] for r in rows), "pass": ok}
    write_atomic(OUT / f"gpu_pair_{key}.json", json.dumps(res, indent=2) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k != "checks"}), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
