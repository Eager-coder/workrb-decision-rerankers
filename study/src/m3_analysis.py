"""M3 analysis (PLAN §2, §6; FROZEN.json roles; DECISIONS 2026-12-10 "M3 analysis definitions").

python src/m3_analysis.py val   — dry run on validation (M2 scores), for testing the code; no test file is read.
python src/m3_analysis.py test  — the registered test analysis (test labels via the guard; needs committed freeze).

Per query and system (pools P1, P2 and the 11 frozen configurations), from the FULL final ranking
(top-K reranked, then the rest of the pool order):
  ndcg      nDCG@100 (gain 2^g-1)
  zero10    graded-0 items in the top 10;  grade10 mean grade of the top 10
  ap, ap100 average precision on the original human positives (extraction tasks): full ranking, and truncated at
            100 with the number of positives as denominator (zero-fill)
  prov      provenance statistic (challenge paper §7): P(rank of a random 4-human item < rank of a random 4-jury
            item), 4-human = grade-4 items that are human positives, 4-jury = other grade-4 items; queries with
            both sets non-empty
Paired stratified bootstrap (queries resampled within task, 10,000 draws, seed 20261210); macro = mean over tasks
of per-task nanmean.
"""
import gzip
import json
import sys

import numpy as np
import pandas as pd

from data import ROOT, SPLIT_TASKS, load
from human_pos import human_positives
from metrics import grade_matrix, ndcg_from_ranking
from rerank import candidates, pool_scores, rerank_row

FZ = json.loads((ROOT / "out" / "frozen" / "FROZEN.json").read_text())
CFGS = list(FZ["configs"])
SYSTEMS = ["pool_P1", "pool_P2"] + CFGS
EXTRACTION = ("house", "tech", "techwolf", "skillskape")
B, SEED = 10_000, 20261210
PURPOSE = "M3-test-evaluation"


def results(split):
    out = {}
    for cfg, conf in FZ["configs"].items():
        if split == "val":
            out[cfg] = json.load(gzip.open(ROOT / "out" / "m2" / "scores" / f"{conf['scorer']}_{conf['format']}.json.gz"))
        else:
            raw = ROOT / "out" / "m3" / "scores" / f"{cfg}.json"
            # the repository keeps the test scores gzipped; out/m3/scores_sha256.txt hashes the uncompressed JSON
            out[cfg] = json.loads(raw.read_text() if raw.exists() else gzip.open(raw.with_suffix(".json.gz")).read())
    return out


def cand_scores(res, conf, pool_row, qkey):
    cand = candidates(pool_row, conf["K"])
    entry = res["queries"][qkey]
    if conf["scorer"] == "d2":
        b = entry[f"{conf['pool']}-K{conf['K']}"]
        assert b["cand"] == cand.tolist()
        return cand, np.array(b["s"], dtype=np.float64)
    m = dict(zip(entry["union"]["cand"], entry["union"]["s"]))
    return cand, np.array([m[int(c)] for c in cand], dtype=np.float64)


def ap(rank_of, pos, cut=None):
    r = np.sort(rank_of[pos]) + 1  # 1-based ranks of the positives
    if cut is not None:
        r = r[r <= cut]
    if len(pos) == 0:
        return np.nan
    return float(np.sum(np.arange(1, len(r) + 1) / r) / len(pos))


def per_query(split):
    res = results(split)
    rows, ties = [], []
    for task in SPLIT_TASKS[split]:
        rec = load(split, task, labels=True, purpose=PURPOSE)
        g = grade_matrix(rec)
        hum = human_positives(split, task, purpose=PURPOSE) if task in EXTRACTION else None
        P = {"P1": pool_scores("P1", split, task), "P2": pool_scores("P2", split, task)}
        n_t = g.shape[1]
        for i, qid in enumerate(rec["qids"]):
            gi = g[i]
            rankings = {f"pool_{p}": np.argsort(-P[p][i], kind="stable") for p in P}
            for cfg, conf in FZ["configs"].items():
                prow = P[conf["pool"]][i]
                cand, s = cand_scores(res[cfg], conf, prow, f"{task}|{qid}")
                rankings[cfg] = rerank_row(prow, cand, s, conf["lam"], n=n_t)
                _, counts = np.unique(s, return_counts=True)
                ties.append({"task": task, "cfg": cfg, "tied_share": float(counts[counts > 1].sum() / len(s))})
            if hum is not None:
                H = np.array([j for j in hum[qid] if gi[j] == 4], dtype=int)
                J = np.setdiff1d(np.flatnonzero(gi == 4), H)
                pos = np.array(hum[qid], dtype=int)
            for name, order in rankings.items():
                assert len(order) == n_t and len(np.unique(order)) == n_t
                rank_of = np.empty(n_t, dtype=np.int64)
                rank_of[order] = np.arange(n_t)
                top10 = gi[order[:10]]
                row = {"task": task, "qid": qid, "system": name,
                       "ndcg": float(ndcg_from_ranking(order[None, :100], gi[None, :])[0]),
                       "zero10": int((top10 == 0).sum()), "grade10": float(top10.mean())}
                if hum is not None:
                    row["ap"] = ap(rank_of, pos)
                    row["ap100"] = ap(rank_of, pos, 100)
                    if len(H) and len(J):
                        rh, rj = rank_of[H][:, None], rank_of[J][None, :]
                        row["prov"] = float(((rh < rj).sum() + 0.5 * (rh == rj).sum()) / (len(H) * len(J)))
                rows.append(row)
    return pd.DataFrame(rows), pd.DataFrame(ties)


def boot_macro(df, metric, systems, tasks):
    """Bootstrap draws (B x len(systems)) of the macro over tasks, queries resampled within task."""
    rng = np.random.default_rng(SEED)
    acc = np.zeros((B, len(systems)))
    for task in tasks:
        w = df[df.task == task].pivot(index="qid", columns="system", values=metric)[systems].to_numpy(float)
        idx = rng.integers(0, len(w), size=(B, len(w)))
        for c in range(0, B, 500):
            acc[c:c + 500] += np.nanmean(w[idx[c:c + 500]], axis=1)
    return acc / len(tasks)


def point_macro(df, metric, system, tasks):
    d = df[(df.system == system) & df.task.isin(tasks)]
    return float(d.groupby("task")[metric].agg(np.nanmean).mean())


def ci(x):
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


def analyse(split):
    df, ties = per_query(split)
    tasks = SPLIT_TASKS[split]
    ext = [t for t in tasks if t in EXTRACTION]
    out_dir = ROOT / "out" / ("m3" if split == "test" else "m3_dryrun_val")
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "per_query_metrics.csv", index=False)
    pt = df.pivot_table(index="system", columns="task", values="ndcg", aggfunc=np.nanmean)[tasks]
    pt["macro"] = pt.mean(axis=1)
    pt = pt.loc[SYSTEMS]
    draws = boot_macro(df, "ndcg", SYSTEMS, tasks)
    col = {s: k for k, s in enumerate(SYSTEMS)}
    gains = {}
    for cfg, conf in FZ["configs"].items():
        own = f"pool_{conf['pool']}"
        d = draws[:, col[cfg]] - draws[:, col[own]]
        d2 = draws[:, col[cfg]] - draws[:, col["pool_P2"]]
        gains[cfg] = {"macro": float(pt.loc[cfg, "macro"]), "own_pool": own,
                      "gain_own": float(pt.loc[cfg, "macro"] - pt.loc[own, "macro"]), "gain_own_ci": ci(d),
                      "gain_vs_P2": float(pt.loc[cfg, "macro"] - pt.loc["pool_P2", "macro"]), "gain_vs_P2_ci": ci(d2),
                      "val_macro": conf["val_macro"]}
    R = FZ["roles"]
    h1 = gains[R["H1"]]
    gain_draw = {c: draws[:, col[c]] - draws[:, col[f"pool_{FZ['configs'][c]['pool']}"]] for c in CFGS}
    h2 = R["H2"]
    ratio = gains[h2["gen"]]["gain_own"] / gains[h2["gate"]]["gain_own"]
    ratio_d = gain_draw[h2["gen"]] / gain_draw[h2["gate"]]
    ratio_s = gains[h2["gen"]]["gain_own"] / gains["g2_score"]["gain_own"]
    ratio_s_d = gain_draw[h2["gen"]] / gain_draw["g2_score"]
    d2_ratio = gains["d2_gen"]["gain_own"] / gains["d2_gate"]["gain_own"]
    h4 = R["H4"]
    h4d = draws[:, col[h4["decision"]]] - draws[:, col[h4["stock"]]]
    h4diff = float(pt.loc[h4["decision"], "macro"] - pt.loc[h4["stock"], "macro"])
    summary = {"split": split, "n_queries": {t: int(df[(df.task == t) & (df.system == "pool_P1")].ndcg.notna().sum()) for t in tasks},
               "ndcg_table": pt.round(6).to_dict(), "gains": gains,
               "H1": {"config": R["H1"], "gain": h1["gain_own"], "ci": h1["gain_own_ci"],
                      "supported": h1["gain_own_ci"][0] > 0.05},
               "H2": {"ratio_gen_over_gate": ratio, "ci": ci(ratio_d), "supported": ratio >= 0.80,
                      "ratio_gen_over_score": ratio_s, "ci_gen_over_score": ci(ratio_s_d),
                      "d2_ratio_gen_over_gate": d2_ratio},
               "H4": {"decision": h4["decision"], "stock": h4["stock"], "diff": h4diff, "ci": ci(h4d),
                      "supported": ci(h4d)[0] > 0, "refuted": ci(h4d)[1] < 0},
               "pairs": {}}
    for a, b in [("g2_score", "d2_gate"), ("g2_gate", "g2_gen"), ("d2_gate", "d2_gen"), ("g2_score", "g04_gen"),
                 ("g04_gen", "br_rr"), ("qr_rr", "br_rr")]:
        dd = draws[:, col[a]] - draws[:, col[b]]
        summary["pairs"][f"{a} - {b}"] = {"diff": float(pt.loc[a, "macro"] - pt.loc[b, "macro"]), "ci": ci(dd)}
    if ext:
        h1cfg, h1pool = R["H1"], f"pool_{FZ['configs'][R['H1']]['pool']}"
        prov = df[df.task.isin(ext)].pivot_table(index="system", columns="task", values="prov", aggfunc=np.nanmean)[ext]
        prov_med = df[df.task.isin(ext)].pivot_table(index="system", columns="task", values="prov", aggfunc=np.nanmedian)[ext]
        mapf = df[df.task.isin(ext)].pivot_table(index="system", columns="task", values="ap", aggfunc=np.nanmean)[ext]
        mapf["macro"] = mapf.mean(axis=1)
        map100 = df[df.task.isin(ext)].pivot_table(index="system", columns="task", values="ap100", aggfunc=np.nanmean)[ext]
        map100["macro"] = map100.mean(axis=1)
        md = boot_macro(df[df.task.isin(ext)], "ap", [h1cfg, h1pool], ext)
        summary["H3a"] = {"config": h1cfg, "per_task_mean": prov.loc[h1cfg].to_dict(),
                          "per_task_median": prov_med.loc[h1cfg].to_dict(),
                          "n_queries": {t: int(df[(df.task == t) & (df.system == h1cfg)].prov.notna().sum()) for t in ext},
                          "supported": bool(all(0.40 <= v <= 0.70 for v in prov.loc[h1cfg])),
                          "all_systems_mean": prov.round(4).to_dict()}
        summary["H3b"] = {"config": h1cfg, "pool": h1pool, "map": float(mapf.loc[h1cfg, "macro"]),
                          "map_pool": float(mapf.loc[h1pool, "macro"]),
                          "diff": float(mapf.loc[h1cfg, "macro"] - mapf.loc[h1pool, "macro"]),
                          "ci": ci(md[:, 0] - md[:, 1]),
                          "supported": float(mapf.loc[h1cfg, "macro"] - mapf.loc[h1pool, "macro"]) >= -0.02,
                          "map_all": mapf["macro"].round(4).to_dict(), "map100_all": map100["macro"].round(4).to_dict()}
    top = df.groupby("system")[["zero10", "grade10"]].mean().loc[SYSTEMS]
    summary["top10"] = top.round(3).to_dict()
    summary["tie_share"] = ties.groupby("cfg").tied_share.mean().round(4).to_dict()
    (out_dir / "analysis.json").write_text(json.dumps(summary, indent=1, default=float) + "\n")
    pt.round(4).to_csv(out_dir / "ndcg_table.csv")
    show = pd.DataFrame({c: {"macro": g["macro"], "gain_own": g["gain_own"], "ci_lo": g["gain_own_ci"][0],
                             "ci_hi": g["gain_own_ci"][1], "val": g["val_macro"]} for c, g in gains.items()}).T
    print(pt.round(4).to_string())
    print(show.round(4).sort_values("macro", ascending=False).to_string())
    for k in ("H1", "H2", "H4", "H3a", "H3b"):
        if k in summary:
            print(k, json.dumps({a: b for a, b in summary[k].items() if a not in ("all_systems_mean", "map_all", "map100_all")}, default=float))
    print("top10", json.dumps(summary["top10"]))
    print("ties", json.dumps(summary["tie_share"]))


if __name__ == "__main__":
    analyse(sys.argv[1])
