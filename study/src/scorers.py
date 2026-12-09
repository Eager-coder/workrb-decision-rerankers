"""Local M1 scorer adapters and fingerprinted per-query inference cache."""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
import platform
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
import torch

import questions as Q
from data import ROOT

CACHE = ROOT / "cache"
HUB = os.environ.get("HF_HUB_CACHE", os.path.expanduser("~/.cache/huggingface/hub"))
REVS = {  # pinned Hugging Face revisions
    "g04": ("fastino/GLiDE-0.4B", "16fb9d63cc34d1b4b5a1fb7cbf2d9d4a3dd5ad71"),
    "g2": ("fastino/GLiDE-2B", "742ba093a930f229c0e01622aa1c421dc9e2b70b"),
    "d2": ("LiquidAI/d1-2B", "8d1a2371d74692795ed438fef5c425f2978c80f0"),
    "br": ("BAAI/bge-reranker-v2-m3", "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"),
    "qr": ("Qwen/Qwen3-Reranker-0.6B", "e61197ed45024b0ed8a2d74b80b4d909f1255473"),
}
DEVICE = os.environ.get("ART3_DEVICE") or ("cuda" if torch.cuda.is_available()
                                            else "mps" if torch.backends.mps.is_available() else "cpu")
REGISTERED_DEVICE = "cuda"  # DECISIONS 2026-12-10: registered scoring on one Brev L40S; Mac (mps) for timing only


def snapshot(key: str) -> str:
    repo, rev = REVS[key]
    p = os.path.join(HUB, "models--" + repo.replace("/", "--"), "snapshots", rev)
    assert os.path.isdir(p), f"{repo}@{rev} not downloaded"
    return p


_SKILLS = None


def skills() -> tuple[list[str], list[str]]:
    """ESCO preferred labels and descriptions in corpus order (same order as the cached target space)."""
    global _SKILLS
    if _SKILLS is None:
        manifest = json.loads((ROOT / "out" / "manifest.json").read_text())
        repo = "datasets--TechWolf--Skill-extraction-House-graded"
        revision, = manifest["hf_snapshots"][repo]
        s = os.path.join(HUB, repo, "snapshots", revision)
        c = pd.read_parquet(os.path.join(s, "corpus", "corpus.parquet"))
        _SKILLS = (c["title"].str.strip().tolist(), c["text"].fillna("").str.strip().tolist())
    return _SKILLS


# ---------------------------------------------------------------------------------------------------------------
class GlideScorer:
    """GLiDE (0.4B encoder / 2B decoder): one request per query holding one question per candidate (and gate)."""

    def __init__(self, key: str):
        path = snapshot(key)
        if "glide" in sys.modules:
            module_path = Path(sys.modules["glide"].__file__).resolve()
            # Cached HF blobs are symlinked. Compare the package directories before resolving.
            if Path(sys.modules["glide"].__file__).parent != Path(path) / "glide":
                raise RuntimeError(f"Run each GLiDE revision in its own process (already loaded {module_path})")
        sys.path.insert(0, path)
        try:
            from glide import Glide
            self.model = Glide.from_pretrained(path, device=DEVICE, dtype=torch.bfloat16)
        finally:
            sys.path.remove(path)

    def score(self, fmt, task, query, cand):
        lab, desc = skills()
        k = Q.kind(task)
        qs = {}
        for i in cand:
            if fmt == "gen":
                qs[f"{i}"] = {"type": "noul", "instructions": Q.instruction(Q.Q_GEN[k], lab[i], desc[i])}
            elif fmt == "gate":
                for g, base in enumerate(Q.Q_GATE[k]):
                    qs[f"{i}_{g}"] = {"type": "noul", "instructions": Q.instruction(base, lab[i], desc[i])}
            elif fmt == "score":
                qs[f"{i}"] = {"type": "score", "instructions": Q.instruction(Q.Q_SCORE[k], lab[i], desc[i]),
                              "criteria": Q.Q_SCORE_LEVELS[k]}
        a = self.model.decide(state=Q.state(query, task), questions=qs)["answers"]
        return _collect(fmt, cand, lambda key: a[key], "glide")


class D1Scorer:
    """Liquid d1: all questions about one state answered in one call."""

    def __init__(self, key: str):
        from transformers import AutoModel
        self.model = AutoModel.from_pretrained(snapshot(key), trust_remote_code=True,
                                               dtype=torch.bfloat16, use_kernels=False).to(DEVICE).eval()

    def score(self, fmt, task, query, cand):
        lab, desc = skills()
        k = Q.kind(task)
        qs = {}
        for i in cand:
            if fmt == "gen":
                qs[f"{i}"] = {"type": "noul", "instructions": Q.instruction(Q.Q_GEN[k], lab[i], desc[i])}
            elif fmt == "gate":
                for g, base in enumerate(Q.Q_GATE[k]):
                    qs[f"{i}_{g}"] = {"type": "noul", "instructions": Q.instruction(base, lab[i], desc[i])}
            elif fmt == "score":
                qs[f"{i}"] = {"type": "score", "instructions": Q.instruction(Q.Q_SCORE[k], lab[i], desc[i]),
                              "criteria": Q.Q_SCORE_LEVELS[k]}
        a = self.model.system_one(Q.state(query, task), qs, score_readout="mean")["answers"]
        return _collect(fmt, cand, lambda key: a[key], "d1")


def _level(ans, family):
    """Expected level of a score answer."""
    if family == "glide":
        return float(ans["expected_level"])
    return float(sum(int(level) * float(p) for level, p in ans["probabilities"].items()))


def _collect(fmt, cand, get, family):
    s, parts = {}, {}
    for i in cand:
        if fmt == "gen":
            s[i] = float(get(f"{i}")["noul"])
        elif fmt == "gate":
            p = [float(get(f"{i}_{g}")["noul"]) for g in range(3)]
            parts[i] = p
            s[i] = Q.gate_score(*p)
        else:
            s[i] = _level(get(f"{i}"), family)
    return s, parts


class CrossScorer:
    """Stock rerankers through sentence-transformers CrossEncoder; scores are probabilities (sigmoid)."""

    def __init__(self, key: str):
        from sentence_transformers import CrossEncoder
        if key == "qr":
            self.model = CrossEncoder(snapshot(key), device=DEVICE, model_kwargs={"dtype": torch.bfloat16})
            self.instructions = Q.QR_INSTRUCTION
        else:
            self.model = CrossEncoder(snapshot(key), device=DEVICE, max_length=512,
                                      model_kwargs={"dtype": torch.float32})
            self.instructions = {}

    def score(self, fmt, task, query, cand):
        lab, desc = skills()
        docs = [Q.skill_text(lab[i], desc[i]) for i in cand]
        p = self.model.predict([(query, d) for d in docs], batch_size=32, activation_fn=torch.nn.Sigmoid(),
                               prompt=self.instructions.get(Q.kind(task)), show_progress_bar=False)
        return {i: float(x) for i, x in zip(cand, p)}, {}


SCORERS = {"g04": GlideScorer, "g2": GlideScorer, "d2": D1Scorer, "br": CrossScorer, "qr": CrossScorer}


def load_scorer(key):
    return SCORERS[key](key)


# ---------------------------------------------------------------------------------------------------------------
def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def fingerprint(key, fmt, workload, k):
    from importlib.metadata import PackageNotFoundError, version

    paths = [Path(__file__), Path(Q.__file__), ROOT / "out" / "manifest.json"]
    versions = {name: version(name) for name in ("torch", "transformers", "sentence-transformers")}
    for name in ("kernels", "torchvision", "Pillow", "flash-linear-attention"):
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = None
    return _digest({
        "model": REVS[key],
        "format": fmt,
        "workload": workload,
        "k": k,
        "device": DEVICE,
        "platform": platform.platform(),
        "versions": versions,
        "mps_cpu_fallback": os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK"),
        "gpu": torch.cuda.get_device_name(0) if DEVICE == "cuda" else None,
        "use_hub_kernels": os.environ.get("USE_HUB_KERNELS"),
        "files": [hashlib.sha256(path.read_bytes()).hexdigest() for path in paths],
    })


def write_atomic(path, contents):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as handle:
        temporary = Path(handle.name)
        try:
            handle.write(contents)
            handle.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def score_query(scorer, key, fmt, fingerprint_id, task, qid, query, candidates):
    """Cache one complete, ordered query batch so retries retain matching scores and inference time."""
    cand = [int(i) for i in candidates]
    batch_id = _digest([qid, query, cand])
    path = CACHE / "m1" / key / fmt / fingerprint_id / task / f"{batch_id}.json"
    if path.exists():
        record = json.loads(path.read_text())
        if record["qid"] != qid or record["candidates"] != cand:
            raise ValueError(f"Wrong query or candidate order in {path}")
        if len(record["scores"]) != len(cand) or not np.isfinite(record["scores"]).all():
            raise ValueError(f"Invalid scores in {path}")
        if not np.isfinite(record["inference_s"]) or record["inference_s"] <= 0:
            raise ValueError(f"Invalid inference duration in {path}")
        return record, True

    started = time.perf_counter()
    with torch.inference_mode():
        scores, parts = scorer.score(fmt, task, query, cand)
    if DEVICE == "mps":
        torch.mps.synchronize()
    elif DEVICE == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    if set(scores) != set(cand) or not np.isfinite(list(scores.values())).all():
        raise ValueError(f"{key}/{fmt} returned missing, extra, or nonfinite scores")
    record = {"qid": qid, "candidates": cand, "scores": [scores[i] for i in cand],
              "gate_parts": {str(i): parts[i] for i in cand} if parts else {}, "inference_s": elapsed}
    write_atomic(path, json.dumps(record, allow_nan=False) + "\n")
    return record, False
