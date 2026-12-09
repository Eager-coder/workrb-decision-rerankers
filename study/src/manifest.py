"""Pin the inputs that are not in git (review/CODE_AUDIT_M0.md, finding 1).

`python src/manifest.py write` records sha256 of every cached task file and retriever score file, and the Hugging
Face snapshot commits of the five datasets and the two retriever models, in out/manifest.json (committed).
`python src/manifest.py check` (also verify() from code) fails if any file or snapshot differs.
"""
import glob
import hashlib
import json
import os
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
MAN = ROOT / "out" / "manifest.json"
HUB = pathlib.Path(os.environ.get("HF_HUB_CACHE", os.path.expanduser("~/.cache/huggingface/hub")))
REPOS = ["datasets--TechWolf--Skill-extraction-House-graded", "datasets--TechWolf--Skill-extraction-Tech-graded",
         "datasets--TechWolf--Skill-extraction-TechWolf-graded",
         "datasets--TechWolf--Skill-extraction-SkillSkape-graded",
         "datasets--TechWolf--Skill-normalisation-ESCO-graded",
         "models--Aleksandruz--skillmatch-mpnet-curriculum-retriever",
         "models--TechWolf--ConTeXT-Skill-Extraction-base"]


def sha(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def current() -> dict:
    files = sorted(glob.glob(str(ROOT / "data" / "**" / "*.json"), recursive=True)
                   + glob.glob(str(ROOT / "data" / "**" / "*.npy"), recursive=True))
    snaps = {}
    for r in REPOS:
        s = sorted(os.listdir(HUB / r / "snapshots"))
        snaps[r] = s
    return {"files": {str(pathlib.Path(f).relative_to(ROOT)): sha(pathlib.Path(f)) for f in files},
            "hf_snapshots": snaps}


def verify(prefix: str = "") -> None:
    want = json.loads(MAN.read_text())
    have = current()
    bad = [f for f, h in want["files"].items() if f.startswith(prefix) and have["files"].get(f) != h]
    assert not bad, f"files differ from out/manifest.json: {bad[:5]}"
    assert have["hf_snapshots"] == want["hf_snapshots"], "Hugging Face snapshots differ from the manifest"


if __name__ == "__main__":
    if sys.argv[1:] == ["write"]:
        MAN.parent.mkdir(parents=True, exist_ok=True)
        MAN.write_text(json.dumps(current(), indent=1))
        print("written", MAN)
    else:
        verify()
        print("manifest OK")
