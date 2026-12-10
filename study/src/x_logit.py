"""Exploratory † (DECISIONS 2026-12-10 ~12:10): stock rerankers in fp32 weights with the raw logit readout.

GPU:  python src/x_logit.py score <br|qr> <val|test> <batches.json>   batches = {"task|qid": [cand ...]} (union batches)
      -> out/x_logit/<key>_<split>.json  {"task|qid": {"cand": [...], "logit": [...]}}, plus timing.
No labels are read here.
"""
import json
import sys
import time

import torch

from data import ROOT, load
import questions as Q
from scorers import DEVICE, skills, snapshot, write_atomic

OUT = ROOT / "out" / "x_logit"


def score(key, split, batch_file):
    from sentence_transformers import CrossEncoder
    kw = {"max_length": 512} if key == "br" else {}
    model = CrossEncoder(snapshot(key), device=DEVICE, model_kwargs={"dtype": torch.float32}, **kw)
    instr = Q.QR_INSTRUCTION if key == "qr" else {}
    lab, desc = skills()
    batches = json.loads(open(batch_file).read())
    texts = {}
    out, total, pairs = {}, 0.0, 0
    for qk, cand in batches.items():
        task, qid = qk.split("|", 1)
        if task not in texts:
            rec = load(split, task)
            texts[task] = dict(zip(rec["qids"], rec["queries"]))
        docs = [Q.skill_text(lab[i], desc[i]) for i in cand]
        t0 = time.perf_counter()
        z = model.predict([(texts[task][qid], d) for d in docs], batch_size=32, activation_fn=torch.nn.Identity(),
                          prompt=instr.get(Q.kind(task)), show_progress_bar=False)
        torch.cuda.synchronize()
        total += time.perf_counter() - t0
        pairs += len(cand)
        out[qk] = {"cand": cand, "logit": [float(x) for x in z]}
    meta = {"scorer": key, "split": split, "dtype": "float32", "readout": "raw logit", "device": DEVICE,
            "pairs": pairs, "inference_s": total, "pairs_per_s": pairs / total}
    write_atomic(OUT / f"{key}_{split}.json", json.dumps({"meta": meta, "queries": out}) + "\n")
    print(json.dumps(meta), flush=True)


if __name__ == "__main__":
    score(*sys.argv[2:5]) if sys.argv[1] == "score" else sys.exit("usage: score <key> <split> <batches>")
