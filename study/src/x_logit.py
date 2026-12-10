"""Exploratory † (DECISIONS 2026-12-10 ~12:10): stock rerankers in fp32 weights with the raw logit readout.

GPU:  python src/x_logit.py score <br|qr|qv> <val|test> <batches.json> [dtype] [limit]
      qv = Qwen/Qwen3-VL-Reranker-2B (DECISIONS item 4), card's LogitScore head (raw logit)   batches = {"task|qid": [cand ...]} (union batches)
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


QV = ("Qwen/Qwen3-VL-Reranker-2B", "4bd860ac4f15ad1897a214615cccc700f8f71818")


def score(key, split, batch_file, dtype="float32", limit=None):
    from sentence_transformers import CrossEncoder
    kw = {"max_length": 512} if key == "br" else {}
    if key == "qv":
        from huggingface_hub import snapshot_download
        path = snapshot_download(QV[0], revision=QV[1])
    else:
        path = snapshot(key)
    model = CrossEncoder(path, device=DEVICE, model_kwargs={"dtype": getattr(torch, dtype)}, **kw)
    instr = Q.QR_INSTRUCTION if key in ("qr", "qv") else {}
    lab, desc = skills()
    batches = json.loads(open(batch_file).read())
    if limit:
        batches = dict(list(batches.items())[:int(limit)])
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
    meta = {"scorer": key, "split": split, "dtype": dtype, "limit": limit, "readout": "raw logit", "device": DEVICE,
            "pairs": pairs, "inference_s": total, "pairs_per_s": pairs / total}
    name = f"{key}_{split}" + (f"_smoke{limit}_{dtype}" if limit else "")
    write_atomic(OUT / f"{name}.json", json.dumps({"meta": meta, "queries": out}) + "\n")
    print(json.dumps(meta), flush=True)


if __name__ == "__main__":
    score(*sys.argv[2:7]) if sys.argv[1] == "score" else sys.exit("usage: score <key> <split> <batches>")
