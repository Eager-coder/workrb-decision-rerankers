"""M0: (1) own nDCG@100 vs WorkRB's on validation; (2) published-baseline reproduction (CurriculumMatch on test,
the only test metric allowed before the freeze); (3) oracle ceiling and recall of the candidate pools (validation).

Pools: P1 = CurriculumMatch; P2 = 0.6*z(CurriculumMatch) + 0.4*z(ConTeXT), z = per-query z-score over all
13,891 skills (DECISIONS.md 2026-12-09, M0). Writes out/m0/*.csv and prints a summary.
"""
import pathlib

import numpy as np
import pandas as pd
from workrb.metrics.ranking import calculate_ranking_metrics

from data import ROOT, SPLIT_TASKS, load
from metrics import grade_matrix, ndcg, ndcg_from_ranking, rank
from pools import scores

OUT = ROOT / "out" / "m0"
KS = [50, 100, 200, 300, 500]


def z(m: np.ndarray) -> np.ndarray:
    m = m.astype(np.float64)
    return (m - m.mean(1, keepdims=True)) / m.std(1, keepdims=True)


def pool(name: str, split: str, task: str) -> np.ndarray:
    if name == "P1":
        return scores("cm", split, task).astype(np.float64)
    if name == "P2":
        return 0.6 * z(scores("cm", split, task)) + 0.4 * z(scores("ctx", split, task))
    if name == "CTX":
        return scores("ctx", split, task).astype(np.float64)
    raise KeyError(name)


def workrb_ndcg(s: np.ndarray, rec: dict) -> float:
    return calculate_ranking_metrics(s, rec["pos_idx"], metrics=["ndcg@100"],
                                     pos_label_relevance=rec["pos_rel"])["ndcg@100"]


def oracle_top(s: np.ndarray, g: np.ndarray, K: int) -> np.ndarray:
    """Pool top-K reordered by true grade (ties: pool order); positions after K keep pool order."""
    top = rank(s, max(K, 100))
    head = top[:, :K]
    gh = np.take_along_axis(g, head, axis=1)
    order = np.argsort(-gh, axis=1, kind="stable")
    head = np.take_along_axis(head, order, axis=1)
    return np.concatenate([head, top[:, K:]], axis=1)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    # (1) agreement with WorkRB + validation pool scores
    for t in SPLIT_TASKS["val"]:
        rec = load("val", t, labels=True)
        g = grade_matrix(rec)
        for p in ["P1", "CTX", "P2"]:
            s = pool(p, "val", t)
            own = float(np.nanmean(ndcg(s, g)))
            ref = workrb_ndcg(s, rec)
            rows.append(dict(split="val", task=t, pool=p, own=own, workrb=ref, diff=own - ref))
    # (2) published baseline: CurriculumMatch on test
    for t in SPLIT_TASKS["test"]:
        rec = load("test", t, labels=True, purpose="P1-baseline-reproduction")
        g = grade_matrix(rec)
        s = pool("P1", "test", t)
        own = float(np.nanmean(ndcg(s, g)))
        rows.append(dict(split="test", task=t, pool="P1", own=own, workrb=workrb_ndcg(s, rec),
                         diff=own - workrb_ndcg(s, rec)))
    agree = pd.DataFrame(rows)
    agree.to_csv(OUT / "ndcg_agreement.csv", index=False)
    print(agree.to_string(index=False, float_format=lambda x: f"{x:.6f}"))
    print("max |own - workrb| =", agree["diff"].abs().max())
    for (sp, p), d in agree.groupby(["split", "pool"]):
        print(f"macro {sp} {p}: own {d.own.mean():.4f}  workrb {d.workrb.mean():.4f}")

    # (3) ceiling and recall on validation
    rows = []
    for t in SPLIT_TASKS["val"]:
        g = grade_matrix(load("val", t, labels=True))
        for p in ["P1", "P2"]:
            s = pool(p, "val", t)
            top = rank(s, max(KS))
            for K in KS:
                ceil = float(np.nanmean(ndcg_from_ranking(oracle_top(s, g, K), g)))
                gk = np.take_along_axis(g, top[:, :K], axis=1)
                rec = {}
                for c in (2, 3, 4):
                    tot = (g >= c).sum(1)
                    hit = (gk >= c).sum(1)
                    ok = tot > 0
                    rec[f"recall_ge{c}"] = float(np.mean(hit[ok] / tot[ok]))
                rows.append(dict(task=t, pool=p, K=K, ceiling=ceil, **rec))
    cdf = pd.DataFrame(rows)
    cdf.to_csv(OUT / "ceiling_val.csv", index=False)
    mac = cdf.groupby(["pool", "K"]).mean(numeric_only=True).reset_index()
    mac.to_csv(OUT / "ceiling_val_macro.csv", index=False)
    print(mac.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
