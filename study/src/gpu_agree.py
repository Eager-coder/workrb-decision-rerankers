"""GPU vs Mac agreement check (DECISIONS 2026-12-10): re-score the forward batches of the MPS smoke files on this
device and compare. Writes out/m1/gpu_agreement_<scorer>.json. Stop rule: Kendall tau < 0.8 on any batch.
Run: python src/gpu_agree.py <scorer>"""
import json
import sys

import numpy as np
from scipy.stats import kendalltau

from data import ROOT, load
from scorers import DEVICE, load_scorer, write_atomic

OUT = ROOT / "out" / "m1"


def main(key):
    mac = json.loads((OUT / "smoke" / f"order_{key}.json").read_text())
    assert mac["device"] == "mps"
    scorer = load_scorer(key)
    queries = {}
    rows = []
    for c in mac["checks"]:
        if c["task"] not in queries:
            rec = load("val", c["task"])
            queries[c["task"]] = dict(zip(rec["qids"], rec["queries"]))
        q = queries[c["task"]][c["qid"]]
        fmt = c["format"]
        s, _ = scorer.score(fmt, c["task"], q, c["candidates"])
        gpu = np.array([s[j] for j in c["candidates"]])
        m = np.array(c["batch"])
        tau = float(kendalltau(m, gpu).statistic)
        rows.append({"format": fmt, "task": c["task"], "qid": c["qid"], "n": len(m), "max_abs_diff": float(np.abs(m - gpu).max()),
                     "mean_abs_diff": float(np.abs(m - gpu).mean()), "kendall_tau": tau,
                     "same_top1": int(np.argmax(m) == np.argmax(gpu)), "gpu_scores": gpu.tolist()})
        print(key, fmt, c["task"], f"tau={tau:.3f} maxdiff={rows[-1]['max_abs_diff']:.4f}", flush=True)
    res = {"scorer": key, "device": DEVICE, "checks": rows, "min_tau": min(r["kendall_tau"] for r in rows),
           "stop_rule_triggered": min(r["kendall_tau"] for r in rows) < 0.8}
    write_atomic(OUT / f"gpu_agreement_{key}.json", json.dumps(res, indent=2) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k != "checks"}))


if __name__ == "__main__":
    main(sys.argv[1])
