"""Run registered validation screens (CUDA, one Brev L40S) and record uncached inference timings; MPS for Mac timing
runs (--limit) only (DECISIONS 2026-12-10)."""
import argparse
import hashlib
import json
import math
import time

import numpy as np
import pandas as pd
import torch

from data import ROOT, SPLIT_TASKS, load
from manifest import HUB, sha
from metrics import grade_matrix, ndcg_from_ranking
from questions import FORMATS
from rerank import candidates, pool_scores, rerank_row
from scorers import DEVICE, REGISTERED_DEVICE, SCORERS, fingerprint, load_scorer, score_query, skills, write_atomic

OUT = ROOT / "out" / "m1"
LAMS = (0.0, 0.3)
N_TEST = 1873
MAX_TEST_HOURS = 14
DECISION_MODELS = ("g04", "g2", "d2")


def formats(key):
    return FORMATS if key in DECISION_MODELS else ("rr",)


def load_subset():
    manifest = json.loads((ROOT / "out" / "manifest.json").read_text())
    subset = json.loads((OUT / "subset_qids.json").read_text())
    if set(subset) != set(SPLIT_TASKS["val"]) or any(len(ids) != 15 or len(set(ids)) != 15 for ids in subset.values()):
        raise ValueError("Expected 15 unique registered IDs for each validation task")
    for repo, revisions in manifest["hf_snapshots"].items():
        if sorted(path.name for path in (HUB / repo / "snapshots").iterdir()) != revisions:
            raise ValueError(f"Snapshot manifest mismatch for {repo}")
    data = {}
    labels, _ = skills()
    for task, qids in subset.items():
        for file in (f"data/val/{task}.json", f"data/scores/cm/val/{task}.npy", f"data/scores/ctx/val/{task}.npy"):
            if sha(ROOT / file) != manifest["files"][file]:
                raise ValueError(f"Validation input hash mismatch for {file}")
        rec = load("val", task, labels=True)
        if rec["targets"] != labels or len(set(rec["qids"])) != len(rec["qids"]):
            raise ValueError(f"Invalid target order or duplicate IDs for {task}")
        pos = {qid: i for i, qid in enumerate(rec["qids"])}
        if not set(qids) <= pos.keys():
            raise ValueError(f"Validation IDs missing for {task}")
        data[task] = (rec, pos, grade_matrix(rec), pool_scores("P2", "val", task))
    return subset, data


def smoke_checks(scorer, key, subset, data):
    """Check order and per-pair versus batched scores with no label-dependent interpretation."""
    tests = []
    with torch.inference_mode():
        for fmt in formats(key):
            upper = {"gate": 3, "score": 4}.get(fmt, 1)
            for task in ("house", "skillnorm"):
                rec, pos, _, pool = data[task]
                qid = subset[task][0]
                i = pos[qid]
                query = rec["queries"][i]
                # Cross the 32-item cross-encoder batches or d1's 16-question sets.
                candidate_count = 17 if key == "d2" else 33
                cand = candidates(pool[i], candidate_count).tolist()
                single_ids = [cand[0], cand[len(cand) // 2], cand[-1]]
                batch, parts = scorer.score(fmt, task, query, cand)
                reverse, _ = scorer.score(fmt, task, query, cand[::-1])
                single = {j: scorer.score(fmt, task, query, [j])[0][j] for j in single_ids}
                if set(batch) != set(reverse) or set(batch) != set(cand):
                    raise ValueError(f"{key}/{fmt} returned the wrong set of candidates")
                if not all(math.isfinite(x) and 0 <= x <= upper for x in (*batch.values(), *reverse.values(), *single.values())):
                    raise ValueError(f"{key}/{fmt} returned values outside its score scale")
                tests.append({
                    "format": fmt, "task": task, "qid": qid, "candidates": cand,
                    "batch": [batch[j] for j in cand], "reverse": [reverse[j] for j in cand],
                    "single_ids": single_ids, "single": [single[j] for j in single_ids], "gate_parts": [parts[j] for j in cand] if parts else [],
                    "max_reverse_delta": max(abs(batch[j] - reverse[j]) for j in cand),
                    "max_single_delta": max(abs(batch[j] - single[j]) for j in single_ids),
                })
                print(f"{key}/{fmt} {task}: {len(cand)}-candidate smoke check recorded", flush=True)
    tag = "" if DEVICE == "mps" else f"_{DEVICE}"
    write_atomic(OUT / "smoke" / f"order_{key}{tag}.json", json.dumps({"device": DEVICE, "checks": tests}, indent=2) + "\n")


def run(scorer, key, fmt, k, subset, data, load_s, limit):
    started = time.perf_counter()
    workload = "registered" if limit is None else f"smoke-{limit}"
    dest = OUT if limit is None and k == 200 else OUT / (f"k{k}" if limit is None else f"{workload}-k{k}-{DEVICE}")
    fingerprint_id = fingerprint(key, fmt, workload, k)
    rows = []
    for task, qids in subset.items():
        rec, pos, grades, pool = data[task]
        for qid in qids[:limit]:
            i = pos[qid]
            cand = candidates(pool[i], k)
            record, hit = score_query(scorer, key, fmt, fingerprint_id, task, qid, rec["queries"][i], cand)
            row = {"task": task, "qid": qid}
            row["pool"] = float(ndcg_from_ranking(cand[:100][None, :], grades[i:i + 1])[0])
            for lam in LAMS:
                top = rerank_row(pool[i], cand, np.array(record["scores"]), lam)[None, :]
                row[f"lam{lam}"] = float(ndcg_from_ranking(top, grades[i:i + 1])[0])
            row.update(inference_s=record["inference_s"], cache_hit=hit)
            rows.append(row)
            print(f"{key}/{fmt} K={k} {task} {qid} {row['inference_s']:.2f}s cache={hit}", flush=True)
    df = pd.DataFrame(rows)
    observed = list(zip(df.task, df.qid))
    expected = [(task, qid) for task, qids in subset.items() for qid in qids[:limit]]
    if observed != expected:
        raise ValueError("Screen output does not match the requested validation query IDs")
    pairs = len(df) * k
    times = df["inference_s"]
    if not all(math.isfinite(seconds) and seconds > 0 for seconds in times):
        raise ValueError("Every query needs a strictly positive inference time")
    seconds = math.fsum(times)
    metrics = ["pool", *(f"lam{lam}" for lam in LAMS)]
    macro = df.groupby("task")[metrics].mean().mean()
    if not np.isfinite(df[metrics].to_numpy()).all() or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("Nonfinite metric or invalid inference time")
    rate = pairs / seconds
    projected = {f"test_hours_K{future}": N_TEST * future / rate / 3600 for future in (100, 200, 300)}
    delta = {f"delta_lam{lam}": float(macro[f"lam{lam}"] - macro["pool"]) for lam in LAMS}
    result = {
        "scorer": key, "format": fmt, "device": DEVICE, "fingerprint": fingerprint_id, "k": k,
        "queries": len(df), "scored_pairs": pairs, "cache_hits": int(df.cache_hit.sum()), "load_s": load_s,
        "runner_wall_s": time.perf_counter() - started, "inference_s": seconds, "pairs_per_s": rate,
        **projected, **{f"macro_{n}": float(v) for n, v in macro.items()}, **delta,
        "g1_threshold_met": limit is None and k == 200 and max(delta.values()) >= 0.03,
        "throughput_threshold_met": limit is None and projected[f"test_hours_K{k}"] <= MAX_TEST_HOURS,
    }
    csv_text = df.to_csv(index=False)
    result["screen_sha256"] = hashlib.sha256(csv_text.encode()).hexdigest()
    write_atomic(dest / f"screen_{key}_{fmt}.csv", csv_text)
    write_atomic(dest / f"timing_{key}_{fmt}.json", json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scorer", choices=SCORERS)
    parser.add_argument("format", choices=(*FORMATS, "rr", "all"))
    parser.add_argument("--limit", type=int, choices=range(1, 16), metavar="1–15")
    parser.add_argument("--k", type=int, choices=(100, 200), default=200)
    parser.add_argument("--check-order", action="store_true")
    args = parser.parse_args()
    selected = formats(args.scorer) if args.format == "all" else (args.format,)
    if not set(selected).issubset(formats(args.scorer)):
        parser.error(f"{args.scorer} supports only {', '.join(formats(args.scorer))}")
    if DEVICE not in ("mps", "cuda"):
        parser.error("a GPU (cuda or mps) is required")
    if args.limit is None and not args.check_order and DEVICE != REGISTERED_DEVICE:
        parser.error(f"registered screens run on {REGISTERED_DEVICE} only (DECISIONS 2026-12-10); use --limit for Mac timing")
    subset, data = load_subset()
    started = time.perf_counter()
    scorer = load_scorer(args.scorer)
    load_s = time.perf_counter() - started
    if args.check_order:
        smoke_checks(scorer, args.scorer, subset, data)
    else:
        for fmt in selected:
            run(scorer, args.scorer, fmt, args.k, subset, data, load_s, args.limit)


if __name__ == "__main__":
    main()
