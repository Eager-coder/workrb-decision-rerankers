"""Independent raw-data check (written by the M0 auditor, see review/CODE_AUDIT_M0.md): raw HF parquet vs cached JSON; own nDCG@100 from scratch; P2 ceiling recompute."""
import glob, json, math, os, sys
import numpy as np
import pandas as pd

HUB = os.path.expanduser("~/.cache/huggingface/hub")
ART = str(__import__("pathlib").Path(__file__).resolve().parents[1])
HF = {"house": "Skill-extraction-House-graded", "tech": "Skill-extraction-Tech-graded",
      "techwolf": "Skill-extraction-TechWolf-graded", "skillskape": "Skill-extraction-SkillSkape-graded",
      "skillnorm": "Skill-normalisation-ESCO-graded"}
SPLITS = {"val": ["house", "tech", "skillskape", "skillnorm"],
          "test": ["house", "tech", "techwolf", "skillskape", "skillnorm"]}


def snap(task):
    return glob.glob(f"{HUB}/datasets--TechWolf--{HF[task]}/snapshots/*")[0]


def raw(task, split):
    s = snap(task)
    hs = "validation" if split == "val" else "test"
    q = pd.read_parquet(f"{s}/queries/{hs}.parquet")
    c = pd.read_parquet(f"{s}/corpus/corpus.parquet")
    r = pd.read_parquet(f"{s}/qrels/{hs}.parquet")
    return q, c, r


def ndcg100(score_row, grade_row, k=100):
    # from scratch: sort descending by score; tie -> lower index first (lexsort)
    order = np.lexsort((np.arange(len(score_row)), -score_row.astype(np.float64)))[:k]
    dcg = 0.0
    for i, j in enumerate(order):
        dcg += (2.0 ** grade_row[j] - 1.0) / math.log2(i + 2)
    ideal = sorted(grade_row.tolist(), reverse=True)[:k]
    idcg = sum((2.0 ** g - 1.0) / math.log2(i + 2) for i, g in enumerate(ideal))
    return None if idcg == 0 else dcg / idcg


def tie_bounds(score_row, grade_row, k=100):
    """count ties straddling or inside top-k that involve different grades"""
    s = score_row
    kth = np.sort(s)[::-1][k - 1]
    n_eq = int((s == kth).sum())
    return n_eq


def main():
    corpora = {}
    report = {}
    for split, tasks in SPLITS.items():
        for t in tasks:
            if split == "test":  # reads test labels directly: log it (guard.py)
                sys.path.insert(0, f"{ART}/src")
                from guard import check_test_access
                check_test_access("P1-baseline-reproduction")
            q, c, r = raw(t, split)
            corpora[t] = c
            rec = json.load(open(f"{ART}/data/{split}/{t}.json"))
            n_t = len(c)
            # duplicates
            dup_qid = q["_id"].duplicated().sum()
            dup_qtext = q["text"].duplicated().sum()
            dup_qtext_strip = q["text"].str.strip().duplicated().sum()
            dup_title = c["title"].duplicated().sum()
            dup_title_strip = c["title"].str.strip().duplicated().sum()
            dup_pair = r.duplicated(["query-id", "corpus-id"]).sum()
            per_q = r.groupby("query-id").size()
            q_no_qrels = len(set(q["_id"]) - set(r["query-id"]))
            qrels_unknown_q = len(set(r["query-id"]) - set(q["_id"]))
            # targets
            tgt_ok = [x.strip() for x in c["title"].tolist()] == rec["targets"]
            # dense grade matrix in raw query order
            uri2i = {u: i for i, u in enumerate(c["_id"])}
            qid2row = {qid: i for i, qid in enumerate(q["_id"])}
            G = np.zeros((len(q), n_t), dtype=np.int8)
            G[r["query-id"].map(qid2row).values, r["corpus-id"].map(uri2i).values] = r["score"].values.astype(np.int8)
            # cached
            Gc = np.zeros((len(rec["queries"]), len(rec["targets"])), dtype=np.int8)
            for i, (idx, rel) in enumerate(zip(rec["pos_idx"], rec["pos_rel"])):
                Gc[i, idx] = np.asarray(rel, dtype=np.int8)
            text2cached = {tx: i for i, tx in enumerate(rec["queries"])}
            raw_texts = [x.strip() for x in q["text"]]
            miss = [tx for tx in raw_texts if tx not in text2cached]
            perm = np.array([text2cached[tx] for tx in raw_texts])
            grade_eq = bool((Gc[perm] == G).all()) if not miss else False
            order_same = raw_texts == rec["queries"]
            qid_ok = [rec["qids"][perm[i]] for i in range(len(q))] == q["_id"].tolist()
            n_nopos = int(((G > 0).sum(1) == 0).sum())
            # own nDCG on raw qrels, per raw query-id, using the npy row of the cached query
            S = np.load(f"{ART}/data/scores/cm/{split}/{t}.npy")
            assert S.shape == Gc.shape, (S.shape, Gc.shape)
            vals = [ndcg100(S[perm[i]], G[i]) for i in range(len(q))]
            vals = [v for v in vals if v is not None]
            p1 = float(np.mean(vals))
            # ties at the top-100 boundary of P1 scores
            n_tie_rows = 0
            for i in range(S.shape[0]):
                row = S[i]
                top = np.sort(row)[::-1]
                if top[99] == top[100] or len(np.unique(top[:100])) < 100:
                    n_tie_rows += 1
            out = dict(n_q=len(q), n_t=n_t, dup_qid=int(dup_qid), dup_qtext=int(dup_qtext),
                       dup_qtext_strip=int(dup_qtext_strip), dup_title=int(dup_title),
                       dup_title_strip=int(dup_title_strip), dup_pair=int(dup_pair),
                       qrels_per_q_min=int(per_q.min()), qrels_per_q_max=int(per_q.max()),
                       q_no_qrels=q_no_qrels, qrels_unknown_q=qrels_unknown_q,
                       targets_match=tgt_ok, missing_texts=len(miss), grades_match=grade_eq,
                       same_query_order=order_same, qids_match=qid_ok, n_cached_q=len(rec["queries"]),
                       queries_all_zero=n_nopos, own_P1_ndcg100=p1, n_q_scored=len(vals),
                       rows_with_top100_ties=n_tie_rows, score_dtype=str(S.dtype))
            report[f"{split}/{t}"] = out
            print(split, t, out, flush=True)
    # corpus identical across tasks?
    base = corpora["house"]
    for t, c in corpora.items():
        print("corpus", t, "same _id order as house:", c["_id"].tolist() == base["_id"].tolist(),
              "same titles:", c["title"].tolist() == base["title"].tolist())
    json.dump(report, open(f"{ART}/out/m0/raw_check.json", "w"), indent=1)


if __name__ == "__main__":
    main()
