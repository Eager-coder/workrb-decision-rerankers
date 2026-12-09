"""Send one OpenRouter Decisions request with the registered formats on a synthetic pair."""
import argparse
import json
import math
import os
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import HTTPError

import questions as q

MODEL = "nace-ai/drex-v1.5"
ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-file", type=Path)
    args = parser.parse_args()
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key and args.env_file:
        with args.env_file.open() as lines:
            for line in lines:
                name, sep, value = line.strip().partition("=")
                if name == "OPENROUTER_API_KEY" and sep:
                    key = value.strip().strip("\"'")
                    break
    if not key:
        parser.error("Set OPENROUTER_API_KEY or pass its dotenv file")
    label = "write SQL queries"
    description = "Use Structured Query Language to retrieve records from a database."
    binary = {"gen": q.Q_GEN["text"], **{f"gate_{i}": text for i, text in enumerate(q.Q_GATE["text"], 1)}}
    questions = {
        name: {"type": "noul", "instructions": q.instruction(text, label, description)}
        for name, text in binary.items()
    }
    questions["score"] = {
        "type": "score",
        "instructions": q.instruction(q.Q_SCORE["text"], label, description),
        "criteria": q.Q_SCORE_LEVELS["text"],
    }
    body = {"model": MODEL, "state": q.state("Write SQL queries to retrieve records for reports.", "house"),
            "questions": questions, "provider": {"allow_fallbacks": False}}
    request = Request("https://openrouter.ai/api/alpha/decisions", method="POST",
                      headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                      data=json.dumps(body).encode())
    attempt = ROOT / "cache" / "drex_probe_attempt.json"
    attempt.parent.mkdir(parents=True, exist_ok=True)
    with attempt.open("x") as handle:
        json.dump(body, handle, indent=2)
    try:
        with urlopen(request, timeout=60) as response:
            result = json.load(response)
    except HTTPError as exc:
        error = {"http_status": exc.code, "response": json.loads(exc.read())}
        (ROOT / "cache" / "drex_probe_error.json").write_text(json.dumps(error, indent=2) + "\n")
        raise SystemExit(f"OpenRouter returned HTTP {exc.code}. Response saved in cache.")
    (ROOT / "cache" / "drex_probe_response.json").write_text(json.dumps(result, indent=2) + "\n")
    answers = result["answers"]
    usage = result["usage"]
    checks = {
        "all_answer_ids": set(answers) == set(questions),
        "yes_probabilities": all(0 <= answers[name]["noul"] <= 1 for name in binary),
        "ordinal_answer_fields": sorted(answers["score"]),
        "cost_reported": math.isfinite(usage["cost"]) and usage["cost"] >= 0,
    }
    out = {"request": body, "provider": result.get("provider"), "answers": answers, "usage": usage, "checks": checks}
    (ROOT / "out" / "m1" / "drex_probe.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({"usage": usage, "checks": checks}, indent=2))


if __name__ == "__main__":
    main()
