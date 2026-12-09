"""Recompute M1 G1 and throughput decisions from the registered query rows."""
import csv
import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "out" / "m1"
CONFIGS = {key: ("gen", "gate", "score") for key in ("g04", "g2", "d2")}
CONFIGS.update(br=("rr",), qr=("rr",))
TEST_QUERIES = 1873
MAX_HOURS = 14


def read_result(directory, key, fmt, k, subset):
    path = directory / f"screen_{key}_{fmt}.csv"
    if not path.exists():
        return None
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    expected = {(task, qid) for task, qids in subset.items() for qid in qids}
    if len(rows) != 60 or {(row["task"], row["qid"]) for row in rows} != expected:
        raise ValueError(f"{path} does not contain the 60 registered query rows")
    columns = ("pool", "lam0.0", "lam0.3")
    values = [{column: float(row[column]) for column in columns} for row in rows]
    seconds = math.fsum(float(row["inference_s"]) for row in rows)
    if not all(math.isfinite(v) and 0 <= v <= 1 + 1e-12 for row in values for v in row.values()):
        raise ValueError(f"Invalid nDCG in {path}")
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError(f"Invalid inference timing in {path}")
    macro = {column: statistics.mean(
        statistics.mean(float(row[column]) for row in rows if row["task"] == task)
        for task in subset
    ) for column in columns}
    pairs_per_s = len(rows) * k / seconds
    return {
        "macro": macro,
        "delta": {column: macro[column] - macro["pool"] for column in columns[1:]},
        "pairs_per_s": pairs_per_s,
        "projected_test_hours": {str(n): TEST_QUERIES * n / pairs_per_s / 3600 for n in (100, 200, 300)},
    }


def summarize():
    subset = json.loads((OUT / "subset_qids.json").read_text())
    if len(subset) != 4 or any(len(ids) != 15 or len(set(ids)) != 15 for ids in subset.values()):
        raise ValueError("Invalid registered validation subset")
    missing, passing, results = [], [], {}
    for key, formats in CONFIGS.items():
        for fmt in formats:
            name = f"{key}/{fmt}"
            screen = read_result(OUT, key, fmt, 200, subset)
            if screen is None:
                missing.append(name)
                continue
            screen["g1_gain_met"] = max(screen["delta"].values()) >= 0.03
            if screen["g1_gain_met"]:
                passing.append(name)
            hours = screen["projected_test_hours"]
            if hours["200"] <= MAX_HOURS:
                screen["throughput"] = "eligible through K=300" if hours["300"] <= MAX_HOURS else "eligible through K=200"
            else:
                fallback = read_result(OUT / "k100", key, fmt, 100, subset)
                screen["fallback_k100"] = fallback
                if fallback is None:
                    screen["throughput"] = "K=100 measurement pending"
                else:
                    screen["throughput"] = (
                        "eligible at K=100" if fallback["projected_test_hours"]["100"] <= MAX_HOURS else "drop"
                    )
            results[name] = screen
    return {"g1_quality": "pass" if passing else "pending" if missing else "fail",
            "passing_configurations": passing, "missing_configurations": missing, "results": results}


if __name__ == "__main__":
    print(json.dumps(summarize(), indent=2))
