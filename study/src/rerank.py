"""Final ranking (PLAN §4; tie rule DECISIONS 2026-12-09, A0 finding 3).

Top-K candidates of the pool are reordered by s' = s + lam * z(pool score over those K candidates), ties broken by
pool score (desc) then ESCO index (asc); ranks K+1.. keep the pool order. Returns explicit top-n index arrays.
"""
import numpy as np

from metrics import rank


def pool_scores(name: str, split: str, task: str) -> np.ndarray:
    from m0_eval import pool
    return pool(name, split, task)


def candidates(pool_row: np.ndarray, K: int) -> np.ndarray:
    return rank(pool_row[None, :], K)[0]


def rerank_row(pool_row: np.ndarray, cand: np.ndarray, s: np.ndarray, lam: float, n: int = 100) -> np.ndarray:
    ps = pool_row[cand].astype(np.float64)
    sd = ps.std()
    zp = (ps - ps.mean()) / sd if sd > 0 else np.zeros_like(ps)
    final = np.asarray(s, dtype=np.float64) + lam * zp
    order = np.lexsort((cand, -ps, -final))  # last key is primary: final desc, then pool desc, then index asc
    head = cand[order]
    if len(head) >= n:
        return head[:n]
    rest = rank(pool_row[None, :], n + len(cand))[0]
    rest = rest[~np.isin(rest, head)]
    return np.concatenate([head, rest])[:n]
