"""Repeat the measured D2 smoke batches on MPS with the same candidate order."""
import json

import torch

from m1_screen import OUT, candidates, load_subset
from scorers import DEVICE, load_scorer, write_atomic


def main():
    if DEVICE != "mps":
        raise RuntimeError("The repeat uses the same MPS runtime as the smoke checks")
    subset, data = load_subset()
    smoke_path = OUT / "smoke" / "order_d2.json"
    smoke = json.loads(smoke_path.read_text())
    scorer = load_scorer("d2")
    checks = []
    with torch.inference_mode():
        for check in smoke["checks"]:
            task, fmt, qid = (check[name] for name in ("task", "format", "qid"))
            rec, positions, _, pool = data[task]
            index = positions[qid]
            ordered = candidates(pool[index], len(check["candidates"])).tolist()
            if ordered != check["candidates"] or qid != subset[task][0]:
                raise ValueError(f"Candidate order or query ID mismatch in {task}/{fmt}")
            scores, _ = scorer.score(fmt, task, rec["queries"][index], ordered)
            values = [scores[i] for i in ordered]
            delta = max(abs(new - old) for old, new in zip(check["batch"], values, strict=True))
            checks.append({"task": task, "format": fmt, "qid": qid, "candidates": ordered,
                           "repeat": values, "max_repeat_delta": delta})
            print(task, fmt, delta, flush=True)
    result = {"device": DEVICE, "checks": checks}
    write_atomic(OUT / "smoke" / "d2_repeat.json", json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
