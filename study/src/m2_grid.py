"""M2: full validation grid (PLAN §5; DECISIONS 2026-12-10 "M2 grid") and the freeze proposal.

score  <scorer> <fmt> --kmax K : GPU inference for all 286 validation queries.
         Order-invariant scorers (br, qr, g04, g2; reversal-tested in M1) score one batch per query: the union of the
         P2 and P1 top-Kmax lists (P2 order, then P1-only items in P1 order); every (pool, K <= Kmax) is read from it.
         d1 (order- and grouping-dependent) scores one batch per (pool, K) in that pool's own order.
         Writes out/m2/scores/<scorer>_<fmt>.json (per query: candidate ids and scores per batch) + timing.
select : CPU. nDCG@100 for every scorer x format x pool x K x lambda on validation; per scorer x format the frozen
         (pool, K, lambda) by the registered rule; writes out/m2/grid.csv, out/m2/frozen_proposal.json.
No test file is read by this script.
"""
import argparse
import json
import math
import time

import numpy as np
import pandas as pd

from data import ROOT, SPLIT_TASKS, load
from metrics import grade_matrix, ndcg_from_ranking
from rerank import candidates, pool_scores, rerank_row

OUT = ROOT / "out" / "m2"
POOLS = ("P1", "P2")
LAMS = (0.0, 0.1, 0.3, 1.0)
ORDER_DEPENDENT = {"d2"}
TIE = 0.005


def score(key, fmt, kmax, ks):
    from scorers import DEVICE, REGISTERED_DEVICE, fingerprint, load_scorer, score_query, write_atomic
    from manifest import verify
    assert DEVICE == REGISTERED_DEVICE, "registered scoring runs on cuda only"
    verify("data/val/")
    verify("data/scores/")
    scorer = load_scorer(key)
    out = {"scorer": key, "format": fmt, "kmax": kmax, "ks": ks, "device": DEVICE, "queries": {}}
    total_s, total_pairs = 0.0, 0
    for task in SPLIT_TASKS["val"]:
        rec = load("val", task)
        P = {p: pool_scores(p, "val", task) for p in POOLS}
        for i, qid in enumerate(rec["qids"]):
            batches = {}
            if key in ORDER_DEPENDENT:
                for p in POOLS:
                    for k in ks:
                        batches[f"{p}-K{k}"] = candidates(P[p][i], k).tolist()
            else:
                a = candidates(P["P2"][i], kmax).tolist()
                b = [c for c in candidates(P["P1"][i], kmax).tolist() if c not in set(a)]
                batches["union"] = a + b
            entry = {}
            for name, cand in batches.items():
                fp = fingerprint(key, fmt, f"m2-{name}", kmax)
                record, hit = score_query(scorer, key, fmt, fp, task, qid, rec["queries"][i], cand)
                entry[name] = {"cand": record["candidates"], "s": record["scores"], "sec": record["inference_s"]}
                total_s += record["inference_s"]
                total_pairs += len(cand)
            out["queries"][f"{task}|{qid}"] = entry
            print(f"{key}/{fmt} {task} {i + 1}/{len(rec['qids'])}", flush=True)
    out["inference_s"] = total_s
    out["pairs"] = total_pairs
    out["pairs_per_s"] = total_pairs / total_s
    write_atomic(OUT / "scores" / f"{key}_{fmt}.json", json.dumps(out) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "queries"}), flush=True)


def scores_for(entry, pool, k, pool_row, order_dependent):
    """Candidate ids (pool top-K, pool order) and their scores."""
    cand = candidates(pool_row, k)
    if order_dependent:
        b = entry[f"{pool}-K{k}"]
        assert b["cand"] == cand.tolist()
        return cand, np.array(b["s"])
    m = dict(zip(entry["union"]["cand"], entry["union"]["s"]))
    return cand, np.array([m[int(c)] for c in cand])


def select():
    rows = []
    data = {}
    for task in SPLIT_TASKS["val"]:
        rec = load("val", task, labels=True)
        data[task] = (rec, grade_matrix(rec), {p: pool_scores(p, "val", task) for p in POOLS})
    # pools alone
    for p in POOLS:
        per = []
        for task, (rec, g, P) in data.items():
            v = ndcg_from_ranking(candidates_matrix(P[p], 100), g)
            per.append(float(np.mean(v)))
        rows.append(dict(scorer="pool", format="-", pool=p, K=0, lam=float("nan"), macro=float(np.mean(per)),
                         **{f"ndcg_{t}": x for t, x in zip(data, per)}))
    for f in sorted((OUT / "scores").glob("*.json")):
        res = json.loads(f.read_text())
        key, fmt = res["scorer"], res["format"]
        od = key in ORDER_DEPENDENT
        for p in POOLS:
            for k in res["ks"]:
                for lam in LAMS:
                    per = []
                    for task, (rec, g, P) in data.items():
                        vals = []
                        for i, qid in enumerate(rec["qids"]):
                            cand, s = scores_for(res["queries"][f"{task}|{qid}"], p, k, P[p][i], od)
                            top = rerank_row(P[p][i], cand, s, lam)[None, :]
                            vals.append(float(ndcg_from_ranking(top, g[i:i + 1])[0]))
                        per.append(float(np.mean(vals)))
                    rows.append(dict(scorer=key, format=fmt, pool=p, K=k, lam=lam, macro=float(np.mean(per)),
                                     **{f"ndcg_{t}": x for t, x in zip(data, per)}))
    grid = pd.DataFrame(rows)
    grid.to_csv(OUT / "grid.csv", index=False)
    frozen = {}
    for (key, fmt), d in grid[grid.scorer != "pool"].groupby(["scorer", "format"]):
        best = d.macro.max()
        tied = d[d.macro >= best - TIE]
        tied = tied[tied.K == tied.K.min()]
        if (tied.pool == "P1").any():
            tied = tied[tied.pool == "P1"]
        pick = tied.sort_values(["macro", "lam"], ascending=[False, True]).iloc[0]
        base = grid[(grid.scorer == "pool") & (grid.pool == pick.pool)].macro.iloc[0]
        frozen[f"{key}_{fmt}"] = dict(scorer=key, format=fmt, pool=pick.pool, K=int(pick.K), lam=float(pick.lam),
                                      val_macro=float(pick.macro), val_best=float(best),
                                      val_pool_alone=float(base), val_gain=float(pick.macro - base))
    (OUT / "frozen_proposal.json").write_text(json.dumps(frozen, indent=1) + "\n")
    print(pd.DataFrame(frozen.values()).to_string(index=False))


def candidates_matrix(P, k):
    return np.argsort(-P, axis=1, kind="stable")[:, :k]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("score", "select"))
    ap.add_argument("scorer", nargs="?")
    ap.add_argument("fmt", nargs="?")
    ap.add_argument("--kmax", type=int, default=200, choices=(100, 200, 300))
    a = ap.parse_args()
    if a.cmd == "score":
        ks = [k for k in (100, 200, 300) if k <= a.kmax]
        score(a.scorer, a.fmt, a.kmax, ks)
    else:
        select()
