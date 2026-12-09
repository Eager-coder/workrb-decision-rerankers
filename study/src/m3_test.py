"""M3: one test run per frozen configuration (DECISIONS 2026-12-10 FREEZE; out/frozen/FROZEN.json).

score <cfg>  (GPU, no labels): scores all test queries with the M2 batch procedure and writes out/m3/scores/<cfg>.json
             with provenance (code version of the uploaded archive, sha256 of src/*.py, FROZEN.json, machine).
evaluate     (CPU, labels via the guard; refused unless FROZEN.json is committed): per-query nDCG@100 for the pools
             alone and each frozen configuration -> out/m3/per_query.csv, out/m3/test_table.csv.
"""
import argparse
import hashlib
import json
import socket

import numpy as np
import pandas as pd

from data import ROOT, SPLIT_TASKS, load
from rerank import candidates, pool_scores, rerank_row

OUT = ROOT / "out" / "m3"
FROZEN = ROOT / "out" / "frozen" / "FROZEN.json"
FROZEN_SHA = "b7832f1f7e75b22726735af3e9bf5a5900827073daa580e86c59e8c2c1e6908c"
ORDER_DEPENDENT = {"d2"}
KMAX = 300


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def frozen():
    assert sha(FROZEN) == FROZEN_SHA, "FROZEN.json differs from the committed freeze"
    return json.loads(FROZEN.read_text())


def batches(key, conf, p1_row, p2_row):
    if key in ORDER_DEPENDENT:
        row = p1_row if conf["pool"] == "P1" else p2_row
        return {f"{conf['pool']}-K{conf['K']}": candidates(row, conf["K"]).tolist()}
    a = candidates(p2_row, KMAX).tolist()
    seen = set(a)
    return {"union": a + [c for c in candidates(p1_row, KMAX).tolist() if c not in seen]}


def score(cfg):
    from manifest import verify
    from scorers import DEVICE, REGISTERED_DEVICE, fingerprint, load_scorer, score_query, write_atomic
    assert DEVICE == REGISTERED_DEVICE, "registered scoring runs on cuda only"
    fz = frozen()
    conf = fz["configs"][cfg]
    key, fmt = conf["scorer"], conf["format"]
    verify("data/test/")
    verify("data/scores/")
    version_file = ROOT / "out" / "code_version.json"
    prov = {"code_version": json.loads(version_file.read_text()) if version_file.exists() else None,
            "src_sha256": {p.name: sha(p) for p in sorted((ROOT / "src").glob("*.py"))},
            "frozen_sha256": FROZEN_SHA, "host": socket.gethostname()}
    scorer = load_scorer(key)
    out = {"config": cfg, **conf, "device": DEVICE, "provenance": prov, "queries": {}}
    total_s, pairs, n = 0.0, 0, 0
    for task in SPLIT_TASKS["test"]:
        rec = load("test", task)  # no labels
        p1, p2 = pool_scores("P1", "test", task), pool_scores("P2", "test", task)
        for i, qid in enumerate(rec["qids"]):
            entry = {}
            for name, cand in batches(key, conf, p1[i], p2[i]).items():
                fp = fingerprint(key, fmt, f"m3-{name}", KMAX)
                record, _ = score_query(scorer, key, fmt, fp, task, qid, rec["queries"][i], cand)
                entry[name] = {"cand": record["candidates"], "s": record["scores"], "sec": record["inference_s"]}
                total_s += record["inference_s"]
                pairs += len(cand)
            out["queries"][f"{task}|{qid}"] = entry
            n += 1
            if n % 100 == 0:
                print(f"{cfg} {task} {i + 1}/{len(rec['qids'])} total {n}", flush=True)
    out.update(inference_s=total_s, pairs=pairs, pairs_per_s=pairs / total_s, n_queries=n)
    write_atomic(OUT / "scores" / f"{cfg}.json", json.dumps(out) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k not in ("queries", "provenance")}), flush=True)


def final_ranking(res, key, conf, p_row, qkey):
    cand = candidates(p_row, conf["K"])
    entry = res["queries"][qkey]
    if key in ORDER_DEPENDENT:
        b = entry[f"{conf['pool']}-K{conf['K']}"]
        assert b["cand"] == cand.tolist()
        s = np.array(b["s"])
    else:
        m = dict(zip(entry["union"]["cand"], entry["union"]["s"]))
        s = np.array([m[int(c)] for c in cand])
    return rerank_row(p_row, cand, s, conf["lam"])


def evaluate():
    from metrics import grade_matrix, ndcg_from_ranking
    fz = frozen()
    results = {cfg: json.loads((OUT / "scores" / f"{cfg}.json").read_text()) for cfg in fz["configs"]}
    rows = []
    for task in SPLIT_TASKS["test"]:
        rec = load("test", task, labels=True, purpose="M3-test-evaluation")
        g = grade_matrix(rec)
        P = {"P1": pool_scores("P1", "test", task), "P2": pool_scores("P2", "test", task)}
        for i, qid in enumerate(rec["qids"]):
            gi = g[i:i + 1]
            row = {"task": task, "qid": qid}
            for p in P:
                row[f"pool_{p}"] = float(ndcg_from_ranking(np.argsort(-P[p][i], kind="stable")[None, :100], gi)[0])
            for cfg, conf in fz["configs"].items():
                top = final_ranking(results[cfg], conf["scorer"], conf, P[conf["pool"]][i], f"{task}|{qid}")
                row[cfg] = float(ndcg_from_ranking(top[None, :], gi)[0])
            rows.append(row)
    pq = pd.DataFrame(rows)
    pq.to_csv(OUT / "per_query.csv", index=False)
    cols = [c for c in pq.columns if c not in ("task", "qid")]
    per_task = pq.groupby("task")[cols].agg(lambda x: np.nanmean(x))
    n = pq.groupby("task")[cols].agg(lambda x: int(np.isfinite(x).sum()))
    table = per_task.T
    table["macro"] = table.mean(axis=1)
    table["n_min"] = n.T.min(axis=1)
    table.to_csv(OUT / "test_table.csv")
    print(table.round(4).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("score", "evaluate"))
    ap.add_argument("cfg", nargs="?")
    a = ap.parse_args()
    score(a.cfg) if a.cmd == "score" else evaluate()
