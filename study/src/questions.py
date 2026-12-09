"""Question wording for all scorers (PLAN §4; DECISIONS 2026-12-09 "M1 questions"). Fixed before any validation run.

Written from the grade definitions published with the benchmark (0 unrelated, 1 plausible in domain, 2 recommendable
but off-granularity, 3 strongly implied, 4 explicitly demonstrated) and the challenge paper's description of gates 1-3;
not copied from the organisers' cascade prompts. Gate 4 (comparison with the gold list) is not used by any system.

Two wordings with the same meaning: job-ad text (four skill-extraction tasks) and skill term (SkillNorm).
The skill is always shown as "<ESCO preferred label>: <ESCO description>".
"""

EXTRACTION_TASKS = {"house", "tech", "techwolf", "skillskape"}


def kind(task: str) -> str:
    return "text" if task in EXTRACTION_TASKS else "term"


def skill_text(label: str, description: str) -> str:
    return f"{label}: {description}"


# ---- decision models: state -------------------------------------------------------------------------------------
def state(query: str, task: str) -> str:
    return f"Job-ad text: {query}" if kind(task) == "text" else f"Skill term: {query}"


# ---- decision models: questions (instructions; the skill is appended as "Skill: <label>: <description>") --------
Q_GEN = {
    "text": "Does this job-ad text require or clearly imply the following skill?",
    "term": "Does this skill term refer to the following skill, or to essentially the same skill?",
}

# Q-gate: gates 1-3 of the label cascade, each a yes/no question; s = p1 + p1*p2 + p1*p2*p3
Q_GATE = {
    "text": [
        "Does the following skill belong to the same occupational field as the work described in this job-ad text?",
        "Is the activity of the following skill mentioned in, or directly implied by, this job-ad text?",
        "Does the following skill match what this job-ad text describes at the right level of detail, "
        "neither much broader nor much narrower?",
    ],
    "term": [
        "Does the following skill belong to the same occupational field as this skill term?",
        "Does the following skill describe the same activity as this skill term?",
        "Does the following skill match this skill term at the right level of detail, "
        "neither much broader nor much narrower?",
    ],
}

# Q-score: one ordered question with five levels (0..4); s = expected level
Q_SCORE = {
    "text": "How well does the following skill match this job-ad text?",
    "term": "How well does the following skill match this skill term?",
}
Q_SCORE_LEVELS = {
    "text": [
        "unrelated: the skill has nothing to do with the work described",
        "plausible: the skill fits the same occupational field, but the text does not point to it",
        "related: the text points to this kind of activity, but the skill is much broader or much narrower",
        "implied: the text strongly implies the skill without stating it",
        "explicit: the text states or clearly demonstrates the skill",
    ],
    "term": [
        "unrelated: the skill has nothing to do with the term",
        "plausible: the skill fits the same occupational field, but is a different activity",
        "related: same kind of activity, but the skill is much broader or much narrower than the term",
        "implied: the skill is very close to the term without being the same",
        "explicit: the skill is what the term names",
    ],
}


def instruction(base: str, label: str, description: str) -> str:
    return f"{base}\nSkill: {skill_text(label, description)}"


# ---- stock rerankers -------------------------------------------------------------------------------------------
# Query = the job-ad text / skill term as is; document = skill_text(label, description).
QR_INSTRUCTION = {  # Qwen3-Reranker instruction slot
    "text": "Given a job-ad text, judge whether the document is a skill that the text requires or clearly implies",
    "term": "Given a skill term, judge whether the document is the same skill as the term",
}
# bge-reranker-v2-m3 takes no instruction.

FORMATS = ("gen", "gate", "score")


def gate_score(p1, p2, p3):
    return p1 + p1 * p2 + p1 * p2 * p3
