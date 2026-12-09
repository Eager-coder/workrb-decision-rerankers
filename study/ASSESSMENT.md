# Article 3 — is the topic worth the risk? (2026-12-09, before any computation)

Sources: challenge paper arXiv 2611.03525 (full text), winner's repository README (thylinao1/workrb-skill-extraction),
graded dataset cards (HF TechWolf), model cards (GLiDE, d1, Clef-flash, Drex), OpenRouter Decisions docs,
OpenAlex/web searches on 2026-12-09. Probabilities below are Claude's judgement, not measurements.

## 1. What we want to achieve

The organisers of the WorkRB challenge say nobody competed at the baselines' scale (109.5M), so no one knows what a
small system reaches on graded skill extraction; every sized system used ≥ 4.6B parameters. We want to measure
that point: **the best graded nDCG@100 a training-free system of ≤ ~2.5B parameters reaches**, and to find out
**which kind of small scorer gets there** — a retrieval-trained reranker or a judge-trained "System One" decision
model. A clear answer to either is useful to anyone who has to run skill extraction cheaply (universities included).

## 2. Closest existing work and what is left

| Work | What it shows | What it leaves open for us |
|---|---|---|
| WorkRB challenge winner (13.9B, 250–300 GPU-h) | 0.8458; candidate pool 0.6·z(CurriculumMatch)+0.4·z(ConTeXT), fine-tuned Qwen3-Reranker 4B/8B + DeBERTa, LightGBM fusion | no small or untrained variant |
| mingc (9.2B, stock Qwen3 + LoRA) | 0.8116 | trained adapters; 9.2B |
| pjmathematician (hosted Claude on top-200, no gradients) | 0.8109 | size unknown (frontier model), paid per call |
| Ablation in the paper: 12 public dense retrievers, equal weights, no training | 0.806 | size not given; retrieval fusion alone is strong → **we must include small retriever fusion as a baseline** |
| Ablation: stock retrieve-then-rerank, no tuning | 0.669 | which models not given |
| Ablation: binary cross-encoders | −0.04 to −0.08 graded | suggests retrieval-trained rerankers mis-order grades 1–3; judge-trained scorers might not |
| Decision models as RAG rerankers (arXiv 2610.34816) | competitive after limiting text length; a tuned reranker stays faster and lighter | generic RAG, binary relevance; no graded or skill task |
| Decision models as LLM judges (arXiv 2611.00505, 2610.17205, 2609.29769) | small decision models can match mid-size LLM judges | not ranking, not skills |
| TalentCLEF 2026 Task B (graded job→skill, best 0.8068) | a second graded ESCO benchmark | possible later extension |

Searches on 2026-12-09 found **no** paper applying decision models to skills/ESCO and **no** post-challenge paper on
small systems for the graded benchmark. The field is moving fast, so this must be re-checked before submission.

**Novelty that survives:** (1) the first measured point at baseline scale on graded skill extraction, which the
organisers explicitly asked for; (2) a controlled comparison of judge-trained vs retrieval-trained small scorers
under graded relevance, which tests the challenge's own explanation of why binary-trained rerankers failed.
"Decision models as rerankers" alone is not novel (2610.34816).

## 3. Risks and how we bound them

| Risk | Likelihood | Effect | Bound |
|---|---|---|---|
| Candidate pool too poor: reranking cannot recover what top-K misses | low–med | caps every reranker | **Milestone 0** computes the oracle ceiling on validation for each pool and K (free, minutes) |
| Small decision models too weak zero-shot | medium | no gain | Milestone 1 tests them on 60 validation queries before anything else |
| Small retriever fusion alone matches the rerankers | medium | decision models add little | it is still the baseline-scale answer the organisers asked for; reported as such |
| Circularity: labels from an LLM judge, scorers distilled from LLM judges | certain (inherent) | inflates "judge-like" scorers | stated; H2 (generic vs gate wording); binary human positives (H3b); the challenge's own leaderboard shares it |
| No human-graded manifest released | certain | no human agreement number | stated limitation |
| Test labels public | certain | doubt about peeking | validation-only tuning, commit before test, single test run, provenance screen |
| Mac throughput (M2, 16 GB) | medium for 2B models | slower runs | measured in M1; drop models over the time limit |
| Scoop | medium | lower novelty | re-check arXiv on 12 Dec and before submission |
| Deadline (8 days, Article 1 due too) | high | rushed paper | two early go/no-go gates; Article 2 remains a valid submission |

Weaknesses that will remain whatever we do: LLM-made labels; one benchmark, English only; post-hoc evaluation on
public test labels; vendor-trained models whose training data we cannot inspect. "Almost no weaknesses" is not
reachable; the aim is that every remaining weakness is stated, bounded and shared with the published leaderboard.

## 4. Chances (judgement)

| Outcome | P |
|---|---|
| M0 ceiling high enough (≥ 0.85 for the chosen pool at K ≤ 200) | ~0.85 |
| A ≤ 2.5B training-free configuration beats the pool baseline by ≥ +0.05 on test (H1) | ~0.6 |
| A decision model beats the same-size stock reranker (H4) | ~0.5 |
| ≥ 0.78 at ≤ 2.5B (memorable headline) | ~0.15–0.2 |
| Paper of DG quality by 17 Dec | ~0.45 |

## 5. Verdict

**Worth starting, with staged gates.** Getting to the first real decision (M0 + M1) costs about one day and $0.
The downside is bounded (Article 2 is a fallback), and the upside is a result the benchmark's organisers asked for.
The topic is not worth pursuing if M0 shows a ceiling below ~0.80 or M1 shows no small scorer above the pool
baseline on validation; in that case we stop and say so.
