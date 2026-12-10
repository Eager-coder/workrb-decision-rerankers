"""LaTeX tables for the paper from committed results (out/m3/analysis.json, out/m3/ndcg_table.csv, out/m1/timing_*)."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT.parents[2] / "papers/article3/tables"
OUT.mkdir(parents=True, exist_ok=True)
A = json.loads((ROOT / "out/m3/analysis.json").read_text())
FZ = json.loads((ROOT / "out/frozen/FROZEN.json").read_text())["configs"]
nd = {r["system"]: r for r in csv.DictReader(open(ROOT / "out/m3/ndcg_table.csv"))}
POOL = {"P1": 0.110, "P2": 0.219}
SIZE = {"g2": 1.882, "d2": 1.918, "g04": 0.395, "qr": 0.596, "br": 0.568}
NAME = {"g2": "GLiDE-2B", "d2": "d1-2B", "g04": "GLiDE-0.4B", "qr": "Qwen3-Rr-0.6B", "br": "bge-Rr-v2-m3"}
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
    size = POOL[f["pool"]] + SIZE[f["scorer"]]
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
