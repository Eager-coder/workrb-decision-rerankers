"""Own implementation of graded nDCG@k (exponential gain), written independently of WorkRB's.

gain = 2^grade - 1, discount = 1/log2(rank + 1) with rank starting at 1, ideal DCG from the k highest grades
of the query; queries whose grades are all 0 are skipped (WorkRB does the same: idcg = 0).
Ranking ties are broken by target index (stable sort), so results are deterministic.
"""
import numpy as np

from data import SPLIT_TASKS, load


def grade_matrix(rec: dict) -> np.ndarray:
    """Dense (n_queries, n_targets) int8 grade matrix from a cached task record."""
    g = np.zeros((len(rec["queries"]), len(rec["targets"])), dtype=np.int8)
    for i, (idx, rel) in enumerate(zip(rec["pos_idx"], rec["pos_rel"])):
        g[i, idx] = np.asarray(rel, dtype=np.int8)
    return g


def rank(scores: np.ndarray, k: int) -> np.ndarray:
    """Indices of the top-k targets per row, highest score first, ties by lower index."""
    return np.argsort(-scores, axis=1, kind="stable")[:, :k]


def _disc(k: int) -> np.ndarray:
    return 1.0 / np.log2(np.arange(2, k + 2))


def ndcg_from_ranking(top: np.ndarray, grades: np.ndarray, k: int = 100) -> np.ndarray:
    """Per-query nDCG@k given ranked indices `top` (n, >=k); NaN for queries without any graded item."""
    top = top[:, :k]
    d = _disc(k)
    g = np.take_along_axis(grades, top, axis=1).astype(np.float64)
    dcg = ((2.0 ** g - 1.0) * d[: g.shape[1]]).sum(1)
    ideal = -np.sort(-grades, axis=1)[:, :k].astype(np.float64)
    idcg = ((2.0 ** ideal - 1.0) * d).sum(1)
    out = np.full(len(top), np.nan)
    ok = idcg > 0
    out[ok] = dcg[ok] / idcg[ok]
    return out


def ndcg(scores: np.ndarray, grades: np.ndarray, k: int = 100) -> np.ndarray:
    return ndcg_from_ranking(rank(scores, k), grades, k)


def macro(per_task: dict[str, float]) -> float:
    return float(np.mean(list(per_task.values())))


def grades_for(split: str, purpose: str = "") -> dict[str, np.ndarray]:
    return {t: grade_matrix(load(split, t, labels=True, purpose=purpose)) for t in SPLIT_TASKS[split]}
