"""Test-label guard (review/CODE_AUDIT_M0.md, finding 2).

Test labels may be read only (a) for the purposes in ALLOWED_BEFORE_FREEZE, or (b) after out/frozen/FROZEN.json
exists and is committed (M2 freeze). Every read of test labels is appended to out/test_access.log (committed),
with time, git HEAD, purpose and the calling script, so the order "freeze commit -> first test read" can be checked.
"""
import datetime
import inspect
import pathlib
import subprocess

ROOT = pathlib.Path(__file__).resolve().parents[1]
FROZEN = ROOT / "out" / "frozen" / "FROZEN.json"
LOG = ROOT / "out" / "test_access.log"
ALLOWED_BEFORE_FREEZE = {"P1-baseline-reproduction"}  # published CurriculumMatch baseline only (PLAN §3, DECISIONS M0)


def _git(*args) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def check_test_access(purpose: str) -> None:
    if purpose not in ALLOWED_BEFORE_FREEZE:
        if not FROZEN.exists():
            raise PermissionError(f"test labels requested for '{purpose}' before the freeze (no {FROZEN.name})")
        if _git("status", "--porcelain", "--", str(FROZEN.relative_to(ROOT))):
            raise PermissionError(f"{FROZEN.name} has uncommitted changes; commit the freeze first")
    caller = next((f.filename for f in inspect.stack()[1:] if not f.filename.endswith(("guard.py", "data.py",
                                                                                         "metrics.py"))), "?")
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a") as fh:
        fh.write(f"{datetime.datetime.now().isoformat(timespec='seconds')}\tHEAD={_git('rev-parse', '--short', 'HEAD')}"
                 f"\t{purpose}\t{pathlib.Path(caller).name}\n")
