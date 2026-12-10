"""Original human (binary) positives of the four extraction tasks, aligned to the graded tasks (H3a, H3b).

Loaded through WorkRB 0.6.0's binary tasks (HouseSkillExtractRanking, TechSkillExtractRanking,
TechWolfSkillExtractRanking, SkillSkapeExtractRanking). Queries are matched to the graded records by stripped text,
targets by label (same 13,891 ESCO v1.1.0 labels, different order). Test reads go through the guard.
Cached as data/<split>/human_<task>.json: {qid: [target indices]}.
"""
import json

from data import DATA, load
from guard import check_test_access

BINARY = {
    "house": "HouseSkillExtractRanking",
    "tech": "TechSkillExtractRanking",
    "techwolf": "TechWolfSkillExtractRanking",
    "skillskape": "SkillSkapeExtractRanking",
}


def human_positives(split, task, purpose=""):
    if split == "test":
        check_test_access(purpose)
    path = DATA / split / f"human_{task}.json"
    if path.exists():
        return json.loads(path.read_text())
    import workrb.tasks.ranking.skill_extraction as m
    ds = getattr(m, BINARY[task])(languages=["en"], split=split).datasets["en"]
    graded = load(split, task)
    if sorted(ds.target_space) != sorted(graded["targets"]) or len(set(graded["targets"])) != len(graded["targets"]):
        raise ValueError(f"target space differs for {task}")
    to_graded = {label: i for i, label in enumerate(graded["targets"])}
    text2qid = {q.strip(): qid for q, qid in zip(graded["queries"], graded["qids"])}
    out, missing = {}, 0
    for q, idx in zip(ds.query_texts, ds.target_indices):
        qid = text2qid.get(q.strip())
        if qid is None:
            missing += 1
            continue
        out[qid] = sorted(set(out.get(qid, [])) | set(to_graded[ds.target_space[int(i)]] for i in idx))
    if len(out) != len(graded["qids"]):  # binary sets may hold more sentences than the graded sample (SkillSkape)
        raise ValueError(f"{task}/{split}: only {len(out)} of {len(graded['qids'])} graded queries matched")
    path.write_text(json.dumps(out) + "\n")
    return out
