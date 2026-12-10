"""Exploratory †: per scorer, choose (pool, K, lam) on validation by the registered rule (within 0.005 of the best:
smallest K, then P1, then highest macro, then smaller lam) and report validation and test macros, plus paired
bootstrap differences on test (queries within task, 10,000 draws, seed 20261210). Usage: x_select.py raw|z"""
import sys
import numpy as np
import pandas as pd
from data import ROOT

D = ROOT / "out" / "x_matched"


def choose(v):
    out = {}
    for s, d in v.groupby("sys"):
        c = d[d.macro >= d.macro.max() - 0.005].assign(p2=lambda x: (x.pool != "P1").astype(int))
        c = c.sort_values(["K", "p2", "macro", "lam"], ascending=[True, True, False, True])
        out[s] = tuple(c.iloc[0][["pool", "K", "lam"]])
    return out


def main(mode):
    tag = "" if mode == "raw" else "_z"
    v, t = pd.read_csv(D / f"val{tag}_grid.csv"), pd.read_csv(D / f"test{tag}_grid.csv")
    pq = pd.read_csv(D / f"test{tag}_per_query.csv.gz")
    ch = choose(v)
    rows = []
    for s, (p, K, l) in ch.items():
        m = lambda g: g[(g.sys == s) & (g.pool == p) & (g.K == K) & (g.lam == l)].iloc[0]
        rows.append({"sys": s, "pool": p, "K": K, "lam": l, "val": m(v).macro, "test": m(t).macro,
                     "tie": m(t).tie_share})
    res = pd.DataFrame(rows).sort_values("test", ascending=False)
    print(res.round(4).to_string(index=False))
    # per-query ndcg of each system at its chosen setting
    sel = pd.concat([pq[(pq.sys == s) & (pq.pool == p) & (pq.K == K) & (pq.lam == l)] for s, (p, K, l) in ch.items()])
    w = {task: g.pivot(index="qid", columns="sys", values="ndcg") for task, g in sel.groupby("task")}
    rng = np.random.default_rng(20261210)
    idx = {task: rng.integers(0, len(x), size=(10_000, len(x))) for task, x in w.items()}
    pairs = [(a, b) for a in ("g04_gen", "g2_score", "g2_gen") for b in sorted(ch) if b.startswith(("qr", "br", "qv"))]
    out = []
    for a, b in pairs:
        pt, acc = 0.0, np.zeros(10_000)
        for task, x in w.items():
            d = (x[a] - x[b]).to_numpy()
            pt += d.mean()
            acc += d[idx[task]].mean(axis=1)
        n = len(w)
        out.append({"a": a, "b": b, "diff": pt / n, "lo": np.percentile(acc / n, 2.5), "hi": np.percentile(acc / n, 97.5)})
    od = pd.DataFrame(out)
    print(od.round(4).to_string(index=False))
    res.to_csv(D / f"selected{tag}.csv", index=False)
    od.to_csv(D / f"selected{tag}_diffs.csv", index=False)


if __name__ == "__main__":
    main(sys.argv[1])
