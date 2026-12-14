"""LaTeX tables for the paper from committed results (out/m3/analysis.json, out/m3/ndcg_table.csv, out/m1/timing_*)."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT.parents[2] / "papers/article3/tables"
OUT.mkdir(parents=True, exist_ok=True)
A = json.loads((ROOT / "out/m3/analysis.json").read_text())
FZ = json.loads((ROOT / "out/frozen/FROZEN.json").read_text())["configs"]
# full precision from analysis.json (the 4-decimal ndcg_table.csv caused double rounding, e.g. 0.729471 -> 0.7295 -> 0.730)
_nt = A["ndcg_table"]
nd = {s: {t: _nt[t][s] for t in _nt} for s in _nt["house"]}
POOL = {"P1": 0.110, "P2": 0.219}
SIZE = {"g2": 1.882, "d2": 1.918, "g04": 0.395, "qr": 0.596, "br": 0.568, "qv": 2.127}
NAME = {"g2": "GLiDE-2B", "d2": "d1-2B", "g04": "GLiDE-0.4B", "qr": "Qwen3-Rr-0.6B", "br": "bge-Rr-v2-m3", "qv": "Qwen3-VL-Rr-2B"}
FMT = {"gen": "gen", "gate": "gate", "score": "score", "rr": "--"}
TASKS = ["house", "tech", "techwolf", "skillskape", "skillnorm"]
order = sorted(FZ, key=lambda c: -A["gains"][c]["macro"])
rows = []
for p, lab in (("pool_P1", "P1: CurriculumMatch (baseline)"), ("pool_P2", "P2: CM + ConTeXT fusion")):
    r = nd[p]
    rows.append(f"\\multicolumn{{4}}{{l}}{{{lab}}} & {POOL[p[-2:]]:.2f} & " + " & ".join(f"{float(r[t]):.3f}" for t in TASKS)
                + f" & {float(r['macro']):.3f} & -- \\\\")
rows.append("\\midrule")
for c in order:
    f, g, r = FZ[c], A["gains"][c], nd[c]
    size = POOL[f["pool"]] + SIZE[f["scorer"]] + 1e-9  # round half up (0.815 -> 0.82)
    best = c == "g2_score"
    m = f"\\textbf{{{g['macro']:.3f}}}" if best else f"{g['macro']:.3f}"
    rows.append(f"{NAME[f['scorer']]} & {FMT[f['format']]} & {f['pool']}/{f['K']} & {f['lam']:g} & {size:.2f} & "
                + " & ".join(f"{float(r[t]):.3f}" for t in TASKS)
                + f" & {m} & +{g['gain_own']:.3f} \\\\")
(OUT / "main_rows.tex").write_text("\n".join(rows) + "\n")
# throughput (GPU, M1 registered screens)
t = []
for c in order:
    f = FZ[c]
    tm = json.loads((ROOT / f"out/m1/timing_{f['scorer']}_{f['format']}.json").read_text())
    t.append((NAME[f["scorer"]], FMT[f["format"]], tm["pairs_per_s"]))
(OUT / "throughput.json").write_text(json.dumps(t, indent=1))
print("\n".join(rows))
print(t)

# ---- H3 per task (provenance with n; MAP on original human positives, g2_score vs its pool P1, paired bootstrap) --
# Layout since 2026-12-14 (DECISIONS † item 6): tasks as columns, plus GLiDE-2B gen. The registered score - P1 deltas
# use the same rng stream as before (first loop), so their values are unchanged.
import numpy as np
import pandas as pd
pq = pd.read_csv(ROOT / "out/m3/per_query_metrics.csv")
TN = {"house": "House", "tech": "Tech", "techwolf": "TechWolf", "skillskape": "SkillSkape"}
h3 = A["H3a"]
SYS3 = ["pool_P1", "g2_score", "g2_gen"]
W = {t: pq[pq.task == t].pivot(index="qid", columns="system", values="ap")[SYS3].dropna() for t in TN}
rng = np.random.default_rng(20261210)
d_sp, d_gs = {}, {}
for t in TN:  # registered: score - P1, same draws as the original per-task rows
    d = (W[t].g2_score - W[t].pool_P1).to_numpy()
    bs = d[rng.integers(0, len(d), size=(10_000, len(d)))].mean(axis=1)
    d_sp[t] = (d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5))
rng = np.random.default_rng(20261210)
for t in TN:  # † item 6: gen - score
    d = (W[t].g2_gen - W[t].g2_score).to_numpy()
    bs = d[rng.integers(0, len(d), size=(10_000, len(d)))].mean(axis=1)
    d_gs[t] = (d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5))
# over the four tasks: macro of task means; CI as m3_analysis.boot_macro (fresh rng per call, queries within task)
rng = np.random.default_rng(20261210)
acc = np.zeros(10_000)
for t in TN:
    d = (W[t].g2_gen - W[t].g2_score).to_numpy()
    acc += d[rng.integers(0, len(d), size=(10_000, len(d)))].mean(axis=1)
acc /= len(TN)
d_gs["all"] = (np.mean([d_gs[t][0] for t in TN]), np.percentile(acc, 2.5), np.percentile(acc, 97.5))
hb = A["H3b"]
d_sp["all"] = (hb["diff"], hb["ci"][0], hb["ci"][1])
mapm = {s: np.mean([W[t][s].mean() for t in TN]) for s in SYS3}
assert abs(mapm["g2_score"] - hb["map"]) < 1e-9 and abs(mapm["pool_P1"] - hb["map_pool"]) < 1e-9


def f3(x):
    return f"{x:+.3f}".replace("-", "$-$")


def ci3(lo, hi):
    return "{\\scriptsize[" + f"{lo:.3f},{hi:.3f}".replace("0.", ".").replace("-", "$-$") + "]}"


cols = list(TN) + ["all"]
L = []
L.append("$n$ (Prov.) & " + " & ".join(str(h3["n_queries"][t]) for t in TN) + " & -- \\\\")
for s, lab in (("pool_P1", "Prov.\\ P1"), ("g2_score", "\\quad \\emph{score}"), ("g2_gen", "\\quad \\emph{gen}$^\\dagger$")):
    L.append(f"{lab} & " + " & ".join(f"{h3['all_systems_mean'][t][s]:.2f}" for t in TN) + " & -- \\\\")
L.append("\\midrule")
L.append("$N$ (MAP) & " + " & ".join(str(len(W[t])) for t in TN) + f" & {sum(len(W[t]) for t in TN):,} \\\\")
for s, lab in (("pool_P1", "MAP P1"), ("g2_score", "\\quad \\emph{score}"), ("g2_gen", "\\quad \\emph{gen}$^\\dagger$")):
    L.append(f"{lab} & " + " & ".join(f"{W[t][s].mean():.3f}" for t in TN) + f" & {mapm[s]:.3f} \\\\")
L.append("\\midrule")
for dd, lab in ((d_sp, "$\\Delta$ \\emph{score}"), (d_gs, "$\\Delta$ \\emph{gen}$^\\dagger$")):
    L.append(f"{lab} & " + " & ".join(f3(dd[c][0]) for c in cols) + " \\\\")
    L.append(" & " + " & ".join(ci3(dd[c][1], dd[c][2]) for c in cols) + " \\\\")
(OUT / "h3_rows.tex").write_text("\n".join(L) + "\n")
print("\n".join(L))
# regression check against the pre-2026-12-14 per-task rows (registered H3b values)
for t in TN:
    print(t, f"{d_sp[t][0]:+.3f} [{d_sp[t][1]:+.3f}, {d_sp[t][2]:+.3f}]", f"{W[t].pool_P1.mean():.3f} {W[t].g2_score.mean():.3f}")

# ---- cost: test-run throughput on one L40S (out/m3/scores meta), deployment at the frozen K -----------------------
import gzip
PRICE = 1.74  # USD per hour, Brev l40s-48gb.1x (SPEND.md)
rowsc = []
for c in ("g2_score", "g04_gen", "d2_gate", "qr_rr", "br_rr"):
    meta = {k: v for k, v in json.load(gzip.open(ROOT / f"out/m3/scores/{c}.json.gz")).items() if k != "queries"}
    f = FZ[c]
    rate = meta["pairs_per_s"]
    gmin = 1000 * f["K"] / rate / 60
    rowsc.append(f"{NAME[f['scorer']]} {FMT[f['format']] if f['format'] != 'rr' else ''} & {POOL[f['pool']] + SIZE[f['scorer']] + 1e-9:.2f} & "
                 f"{f['K']} & {rate:.0f} & {f['K'] / rate:.1f} & {gmin:.0f} & {gmin / 60 * PRICE:.2f} & "
                 f"{100 * A['tie_share'][c]:.0f} \\\\")
# † Qwen3-VL-Reranker-2B (fp32 weights, DECISIONS item 4): test throughput from out/x_logit meta, setting from selected.csv
_qm = json.loads((ROOT / "out/x_logit/qv_test.json").read_text())["meta"]
_qs = pd.read_csv(ROOT / "out/x_matched/selected.csv").set_index("sys").loc["qv_logit32"]
_K, _rate = int(_qs.K), _qm["pairs_per_s"]
_gmin = 1000 * _K / _rate / 60
rowsc.append(f"Qwen3-VL-Rr-2B$^\\dagger$ & {POOL[_qs.pool] + SIZE['qv'] + 1e-9:.2f} & {_K} & {_rate:.0f} & {_K / _rate:.1f} & "
             f"{_gmin:.0f} & {_gmin / 60 * PRICE:.2f} & {100 * _qs.tie:.0f} \\\\")
(OUT / "cost_rows.tex").write_text("\n".join(rowsc) + "\n")
print("\n".join(rowsc))

# ---- † readout and fusion table (out/x_matched; DECISIONS 2026-12-10 items 2-5) ------------------------------------
D = ROOT / "out/x_matched"
sr, sz = pd.read_csv(D / "selected.csv").set_index("sys"), pd.read_csv(D / "selected_z.csv").set_index("sys")
tg = pd.read_csv(D / "test_grid.csv")
nofus = lambda g, s: g[(g.sys == s) & (g.pool == "P1") & (g.K == 300) & (g.lam == 0.0)].macro.iloc[0]


def sat_share(s):
    """share of test probabilities < 0.01 or > 0.99 (probability readouts only)"""
    if s in ("g04_gen", "qr_rr", "br_rr"):
        q = json.load(gzip.open(ROOT / f"out/m3/scores/{s}.json.gz"))["queries"]
        p = np.concatenate([np.asarray(e["union"]["s"]) for e in q.values()])
    elif s.endswith("_sig32"):
        q = json.loads((ROOT / f"out/x_logit/{s[:2]}_test.json").read_text())["queries"]
        p = 1 / (1 + np.exp(-np.concatenate([np.asarray(e["logit"]) for e in q.values()])))
    else:
        return None
    return float(((p < 0.01) | (p > 0.99)).mean())


RO = [("g2_score", "GLiDE-2B \\emph{score}", "$E$[level]"), ("g04_gen", "GLiDE-0.4B \\emph{gen}", "$P$, bf16"),
      ("qr_rr", "Qwen3-Rr-0.6B", "$P$, bf16"), ("qr_sig32", "Qwen3-Rr-0.6B$^\\dagger$", "$P$, fp32"),
      ("qr_logit32", "Qwen3-Rr-0.6B$^\\dagger$", "logit, fp32"), ("br_rr", "bge-Rr-v2-m3", "$P$, fp32"),
      ("br_logit32", "bge-Rr-v2-m3$^\\dagger$", "logit, fp32"), ("qv_logit32", "Qwen3-VL-Rr-2B$^\\dagger$", "logit, fp32")]
rowsr = []
for s, lab, ro in RO:
    if s not in sr.index:
        continue
    r, sa = sr.loc[s], sat_share(s)
    sat = "--" if sa is None else f"{100 * sa:.0f}"
    rowsr.append(f"{lab} & {ro} & {sat} & {nofus(tg, s):.3f} & {r.val:.3f} & {r.test:.3f} & {sz.loc[s].test:.3f} \\\\")
(OUT / "readout_rows.tex").write_text("\n".join(rowsr) + "\n")
print("\n".join(rowsr))
print("pool P1 test", nd["pool_P1"]["macro"])
for f in ("selected_diffs.csv", "selected_z_diffs.csv"):
    print(f, pd.read_csv(D / f).round(4).query("a=='g04_gen'").to_string(index=False))
print("val z", sz.loc[["g04_gen", "qr_logit32"], ["val", "test"]])
