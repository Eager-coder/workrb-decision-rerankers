"""Load the five WorkRB graded tasks through WorkRB 0.6.0 and cache them as JSON.

Each cached file holds exactly what WorkRB's evaluator sees: query texts (WorkRB orders them alphabetically),
the target space, per-query grades, plus the raw query ids (`qids`, matched by text). Run: python src/data.py
(writes data/<split>/<task>.json). Labels are returned only through load(..., labels=True); test labels go
through the guard in guard.py.
"""
import json
import pathlib
import sys

from datasets import load_dataset

from workrb.tasks.ranking.skill_extraction import (
    HouseGradedSkillExtractRanking,
    SkillSkapeGradedSkillExtractRanking,
    TechGradedSkillExtractRanking,
    TechWolfGradedSkillExtractRanking,
)
from workrb.tasks.ranking.skillnorm import ESCOGradedSkillNormRanking

from guard import check_test_access

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

TASKS = {
    "house": HouseGradedSkillExtractRanking,
    "tech": TechGradedSkillExtractRanking,
    "techwolf": TechWolfGradedSkillExtractRanking,
    "skillskape": SkillSkapeGradedSkillExtractRanking,
    "skillnorm": ESCOGradedSkillNormRanking,
}
# TechWolf publishes no validation split (dataset card); WorkRB exposes only its test split.
SPLIT_TASKS = {"val": ["house", "tech", "skillskape", "skillnorm"], "test": list(TASKS)}


def make_task(name: str, split: str):
    return TASKS[name](languages=["en"], split=split)


def load(split: str, name: str, labels: bool = False, purpose: str = "") -> dict:
    """Cached task. Without labels=True the grades are removed; test labels need a guard purpose."""
    rec = json.loads((DATA / split / f"{name}.json").read_text())
    if not labels:
        rec.pop("pos_idx")
        rec.pop("pos_rel")
    elif split == "test":
        check_test_access(purpose)
    return rec


def main(splits):
    for split in splits:
        (DATA / split).mkdir(parents=True, exist_ok=True)
        for name in SPLIT_TASKS[split]:
            task = make_task(name, split)
            ds = task.datasets["en"]
            raw = load_dataset(task.hf_name, "queries", split=task.split_to_hf_split[task.split]).to_pandas()
            text2id = dict(zip(raw["text"].str.strip(), raw["_id"]))
            assert len(text2id) == len(raw), "duplicate query texts"
            qids = [text2id[q] for q in ds.query_texts]
            rec = {
                "task": name,
                "split": split,
                "qids": qids,
                "queries": ds.query_texts,
                "targets": ds.target_space,
                "pos_idx": ds.target_indices,
                "pos_rel": ds.target_relevance,
            }
            (DATA / split / f"{name}.json").write_text(json.dumps(rec))
            n_nonzero = sum(sum(1 for r in rel if r > 0) for rel in ds.target_relevance)
            print(f"{split:5s} {name:10s} queries={len(ds.query_texts):4d} targets={len(ds.target_space)} "
                  f"judged={sum(map(len, ds.target_indices))} nonzero={n_nonzero}")


if __name__ == "__main__":
    main(sys.argv[1:] or ["val", "test"])
