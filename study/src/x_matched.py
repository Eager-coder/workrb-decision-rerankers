"""Exploratory † (DECISIONS 2026-12-10 ~12:10, item 2): matched-setting table for order-invariant scorers.

python src/x_matched.py val|test [raw|z]
  raw: registered fusion s + lam*z(pool) (item 2); z: scale-free s' = z(s) + lam*z(pool), lam up to 3 (item 3).

Every scorer (registered readouts from the union batches; plus fp32 raw-logit readouts of bge/Qwen from out/x_logit
when present) is evaluated at every pool {P1,P2} x K {100,200,300} x lambda {0,0.1,0.3,1}: macro nDCG@100 and the
tie share. Paired bootstrap (queries within task, 10,000 draws, seed 20261210) for GLiDE-0.4B gen minus each stock
reranker readout at every matched setting. Test labels read with purpose 'M3-exploratory-matched' (logged).
Writes out/x_matched/<split>_{grid.csv,diffs.csv}.
"""
import gzip
import json
import sys
from itertools import product

import numpy as np
import pandas as pd

from data import ROOT, SPLIT_TASKS, load
from metrics import grade_matrix, ndcg_from_ranking
from rerank import candidates, pool_scores, rerank_row

PURPOSE = "M3-exploratory-matched"
SYS = ["g04_gen", "g04_gate", "g04_score", "g2_gen", "g2_gate", "g2_score", "qr_rr", "br_rr"]
POOLS, KS = ("P1", "P2"), (100, 200, 300)
LAMS = {"raw": (0.0, 0.1, 0.3, 1.0), "z": (0.0, 0.1, 0.3, 1.0, 3.0)}
B, SEED = 10_000, 20261210
OUT = ROOT / "out" / "x_matched"


def score_maps(split):
    maps = {}
    for s in SYS:
        p = ROOT / "out" / ("m2" if split == "val" else "m3") / "scores" / f"{s}.json.gz"
        q = json.load(gzip.open(p))["queries"]
        maps[s] = {k: dict(zip(e["union"]["cand"], e["union"]["s"])) for k, e in q.items()}
    for key in ("qr", "br", "qv"):  # qv: item 4; *_sig32 = sigmoid of the fp32 logits (item 5)
        p = ROOT / "out" / "x_logit" / f"{key}_{split}.json"
        if p.exists():
            q = json.loads(p.read_text())["queries"]
            maps[f"{key}_logit32"] = {k: dict(zip(e["cand"], e["logit"])) for k, e in q.items()}
            if key in ("qr", "br"):
                maps[f"{key}_sig32"] = {k: dict(zip(e["cand"], (1 / (1 + np.exp(-np.asarray(e["logit"])))).tolist()))
                                        for k, e in q.items()}
    return maps


def zs(x):
    sd = x.std()
    return (x - x.mean()) / sd if sd > 0 else np.zeros_like(x)


def per_query(split, mode):
    maps = score_maps(split)
    rows = []
    for task in SPLIT_TASKS[split]:
        rec = load(split, task, labels=True, purpose=PURPOSE) if split == "test" else load(split, task, labels=True)
        g = grade_matrix(rec)
        P = {p: pool_scores(p, split, task) for p in POOLS}
        for i, qid in enumerate(rec["qids"]):
            qk = f"{task}|{qid}"
            for pool, K in product(POOLS, KS):
                prow = P[pool][i]
                cand = candidates(prow, K)
                for name, m in maps.items():
                    s = np.array([m[qk][int(c)] for c in cand], dtype=np.float64)
                    _, cnt = np.unique(s, return_counts=True)
                    tie = float(cnt[cnt > 1].sum() / len(s))
                    sf = zs(s) if mode == "z" else s
                    for lam in LAMS[mode]:
                        order = rerank_row(prow, cand, sf, lam, n=g.shape[1])[:100]
                        nd = float(ndcg_from_ranking(order[None, :], g[i][None, :])[0])
                        rows.append((task, qid, name, pool, K, lam, nd, tie))
    return pd.DataFrame(rows, columns=["task", "qid", "sys", "pool", "K", "lam", "ndcg", "tie"])


def main(split, mode="raw"):
    df = per_query(split, mode)
    tag = split if mode == "raw" else f"{split}_z"
    OUT.mkdir(parents=True, exist_ok=True)
    tasks = SPLIT_TASKS[split]
    grid = (df.groupby(["sys", "pool", "K", "lam", "task"])[["ndcg", "tie"]].mean().groupby(["sys", "pool", "K", "lam"])
            .mean().reset_index().rename(columns={"ndcg": "macro", "tie": "tie_share"}))
    grid.to_csv(OUT / f"{tag}_grid.csv", index=False)
    df.to_csv(OUT / f"{tag}_per_query.csv.gz", index=False)
    rng = np.random.default_rng(SEED)
    n_q = {t: df[df.task == t].qid.nunique() for t in tasks}
    idx = {t: rng.integers(0, n_q[t], size=(B, n_q[t])) for t in tasks}
    diffs = []
    stock = [s for s in df.sys.unique() if s.startswith(("qr", "br"))]
    for pool, K, lam in product(POOLS, KS, LAMS[mode]):
        d = df[(df.pool == pool) & (df.K == K) & (df.lam == lam)]
        for st in stock:
            acc, pt = np.zeros(B), 0.0
            for t in tasks:
                w = d[d.task == t].pivot(index="qid", columns="sys", values="ndcg")
                x = (w["g04_gen"] - w[st]).to_numpy()
                pt += x.mean()
                acc += x[idx[t]].mean(axis=1)
            acc /= len(tasks)
            diffs.append({"pool": pool, "K": K, "lam": lam, "vs": st, "diff": pt / len(tasks),
                          "lo": float(np.percentile(acc, 2.5)), "hi": float(np.percentile(acc, 97.5))})
    pd.DataFrame(diffs).to_csv(OUT / f"{tag}_diffs.csv", index=False)
    print(grid[(grid.K == 300)].pivot_table(index="sys", columns=["pool", "lam"], values="macro").round(4).to_string())
    print(pd.DataFrame(diffs)[lambda x: x.K == 300].round(4).to_string())


if __name__ == "__main__":
    main(*sys.argv[1:3])
