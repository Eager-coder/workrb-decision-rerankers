"""Figure 1: inference-time size vs test macro nDCG@100. Leaderboard points: challenge paper Table 5 (Veys et al. 2026,
arXiv 2611.03525, p. 10; † = lower bound). Ours: out/m3/analysis.json; parameters from weight files (DECISIONS M2 rules):
pools P1 0.110B, P2 0.219B (CM + ConTeXT).
Needs matplotlib and pandas, which are not in requirements.lock; the committed figure was made with matplotlib
3.11.2 (re-run 2026-12-14: pixel-identical render)."""
import json
import matplotlib
matplotlib.use("pdf")
import matplotlib.pyplot as plt
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]

BOARD = [("thylinao", 13.9, 0.8458, 0), ("qihang-wang", 35.8, 0.8323, 0), ("yeyang", 45.6, 0.8224, 0),
         ("aiden-lee", 243.7, 0.8191, 0), ("elara96", 53.7, 0.8182, 0), ("carolzz", 52.2, 0.8132, 0),
         ("mingc", 9.2, 0.8116, 0), ("pjmathematician", 11.6, 0.8109, 1), ("leonshangguan", 4.6, 0.7821, 1),
         ("ccmike", 8.4, 0.7746, 0), ("zhangguochang", 18.3, 0.6342, 0)]
POOL = {"P1": 0.110, "P2": 0.219}
SIZE = {"g2": 1.882, "d2": 1.918, "g04": 0.395, "qr": 0.596, "br": 0.568, "qv": 2.127}
LABEL = {"g2_score": "GLiDE-2B", "d2_gate": "d1-2B", "g04_gen": "GLiDE-0.4B", "qr_rr": "Qwen3-Rr-0.6B",
         "br_rr": "bge-Rr-m3"}
fz = json.loads((ROOT / "out/frozen/FROZEN.json").read_text())["configs"]
res = json.loads((ROOT / "out/m3/analysis.json").read_text())["gains"]
BLUE, ORANGE, GRAY, INK = "#257de0", "#f47230", "#9a9a9a", "#191919"
plt.rcParams.update({"font.size": 7, "font.family": "serif", "axes.linewidth": 0.5,
                     "pdf.fonttype": 42})  # embed TrueType, not Type 3 (IEEE PDF check)
fig, ax = plt.subplots(figsize=(3.45, 2.45))
for name, p, s, lb in BOARD:
    ax.scatter(p, s, s=14, facecolors="none" if lb else GRAY, edgecolors=GRAY, linewidths=0.8, zorder=2)
ax.scatter([], [], s=14, color=GRAY, label="leaderboard (hollow: size lower bound)")
ax.scatter(0.1095, 0.6292, s=22, marker="D", color=INK, zorder=3)
ax.annotate("CurriculumMatch\n(baseline)", (0.1095, 0.6292), xytext=(4, -9), textcoords="offset points", fontsize=6)
for cfg, lab in LABEL.items():
    c = fz[cfg]
    x = POOL[c["pool"]] + SIZE[c["scorer"]]
    y = res[cfg]["macro"]
    dec = c["scorer"] in ("g2", "d2", "g04")
    ax.scatter(x, y, s=26, marker="o" if dec else "s", color=BLUE if dec else ORANGE, edgecolors="white",
               linewidths=0.8, zorder=4)
    ax.annotate(lab, (x, y), xytext=(-4, 4) if cfg != "d2_gate" else (4, -8), textcoords="offset points",
                fontsize=6, ha="right" if cfg != "d2_gate" else "left")
import pandas as pd
sel = pd.read_csv(ROOT / "out/x_matched/selected.csv").set_index("sys")
LOG = {"qr_logit32": ("qr", "Qwen3-Rr-0.6B$^\\dagger$", (-5, -3), "right"),
       "br_logit32": ("br", "bge-Rr-m3$^\\dagger$", (5, -3), "left"),
       "qv_logit32": ("qv", "Qwen3-VL-Rr-2B$^\\dagger$", (6, 1), "left")}
for key, (sc, lab, off, ha) in LOG.items():
    r = sel.loc[key]
    x = POOL[r.pool] + SIZE[sc]
    ax.scatter(x, r.test, s=18, marker="s", facecolors="white", edgecolors=ORANGE, linewidths=1.0, zorder=4)
    ax.annotate(lab, (x, r.test), xytext=off, textcoords="offset points", fontsize=5.5, ha=ha, color="#555555")
ax.scatter([], [], s=18, marker="s", facecolors="white", edgecolors=ORANGE, linewidths=1.0,
           label="ours: stock reranker, logit readout $\\dagger$")
ax.scatter([], [], s=26, marker="o", color=BLUE, label="ours: decision model")
ax.scatter([], [], s=26, marker="s", color=ORANGE, label="ours: stock reranker")
ax.set_xscale("log")
ax.set_xlim(0.07, 400)
ax.set_ylim(0.60, 0.87)
ax.set_xlabel("parameters at inference (billions, log scale)")
ax.set_ylabel("test macro nDCG@100")
ax.grid(True, which="major", color="#e6e6e6", linewidth=0.4)
ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
h, l = ax.get_legend_handles_labels()
ordr = [l.index(x) for x in sorted(l, key=lambda s: ("decision" not in s, "logits" in s, "leader" in s))]
fig.legend([h[i] for i in ordr], [l[i] for i in ordr], loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=5.5, frameon=False, columnspacing=0.8, handletextpad=0.3, borderaxespad=0.2)
fig.tight_layout(pad=0.3, rect=(0, 0, 1, 0.86))
out = ROOT.parents[2] / "papers/article3/figures/size_score.pdf"
fig.savefig(out)
fig.savefig(out.with_suffix(".png"), dpi=220)
print(out)
