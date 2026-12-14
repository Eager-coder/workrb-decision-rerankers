# Article 3 — citation audit (2026-12-10, updated 2026-12-14)

Every sentence of `main.tex` that cites a work, checked against that work's full text (abstract-only marked).
References entered only through `add_bibtex`. `check_bib` 2026-12-14: 20 entries (Ebrahimi2026Jev and Lyu2026Rec added 2026-12-10 after R2), all DOIs resolve,
8 Scopus-indexed (40 %; venue rule ≥ 30 %, i.e. ≥ 6 of 20), 0 self-citations (2026-12-10: 18 entries, 8 Scopus, 44 %).
Rows dated 2026-12-14 were added in the revision after an external review (WorkRB labelling, grade definitions). Readings: challenge paper PDF read directly (pp. 9–13) plus HTML Secs. 1–6 by a reading
agent; others by reading agents on arXiv HTML / ACL PDFs (reports kept in the session log). Rows reused from
`papers/article2/CITATION_AUDIT.md` say so.

| Key | Claim in main.tex | Checked where | Verdict |
|---|---|---|---|
| Veys2026 (arXiv 2611.03525) | graded 0–4 re-annotation of all ESCO skills by an LLM cascade; 154 submissions; nDCG@100 | Abstract; Sec. 1 (Contributions); Sec. 2–3; Sec. 6 | full text |
| Veys2026 | (2026-12-14) ranking over all 13,891 ESCO skills, unsurfaced pairs at grade 0; human gold positives grade 4 by definition; cascade judges the top-2000 candidates of a BGE-M3 prefilter; jury gives grade 4 to (near-)paraphrases of a human positive; other skills outside the window grade 0 | Sec. 2 (gate definitions, Fig. 1 caption); Sec. 3.1 (prefilter, default grade); Table 2 caption (corpus 13,891 ESCO v1.1.0; full query × corpus grid). Note: abstract/Sec. 1/Sec. 3.1 say 13,939 skills, Table 2 says 13,891; our data has 13,891, so the paper cites Table 2 | full text (HTML, verbatim passages read by a reading agent) |
| Veys2026 | every sized system ≥ 42× the 109.5M baseline; "nobody competed at the baselines' scale"; leaves open what a baseline-scale system could reach | Sec. 8.4 "Nobody competed at the baselines' scale" (p. 10); Sec. 10 (p. 11) | full text (PDF) |
| Veys2026 | most documented entries trained on graded validation labels (11 of 13 code submissions) | Sec. 8.3 "Trainings data" (p. 9) | full text (PDF) |
| Veys2026 | Table 5 sizes and scores (thylinao 13.9B 0.8458; leonshangguan 4.6B† 0.7821; ccmike 8.4B 0.7746; 42–2,226× baseline); CurriculumMatch 0.6292, 0.109B | Table 5, Fig. 5 (p. 10) | full text (PDF) |
| Veys2026 | (2026-12-14) in the labelling, grade 4 = human positives plus skills the jury's fourth gate ("Replacement") judged near-paraphrases of a human positive; that gate needs the gold list | Sec. 2 (gate 4 definition: a "yes" means (close to) a paraphrase of a human annotation → grade 4; human gold grade 4 by definition, never reaches the judge); Fig. 1 caption (CADD/CAD example) | full text (HTML, verbatim passages read by a reading agent) |
| footnote (not a bib entry) | `score` levels paraphrase the grade definitions on the released dataset cards: 3 = "more implied than explicitly demonstrated", 4 = "explicitly demonstrated or requested" | Hugging Face dataset cards TechWolf/Skill-extraction-{House,Tech,TechWolf,SkillSkape}-graded, "Score scale" tables (validation and test), local HF cache copies read 2026-12-14; identical wording in all four | full text (dataset card) |
| Veys2026 | provenance statistic: P(4-human item ranked above 4-jury item), 0.5 without access, leaking systems 1.0 | Sec. 7 "Submission filtering" | full text (HTML) |
| Veys2026 | task list and query counts (286 val, 1,873 test; no TechWolf validation) | Sec. 4, Table 2 | full text (HTML) |
| Veys2026 | winner's top-10 holds 0.15 graded-0 items per query (BM25 6.1) | Sec. 8.3 end (p. 10) | full text (PDF) |
| Veys2026 | cascade vs human expert QWK 0.69 | Sec. 3.4; Sec. 10 (p. 11) | full text |
| DeLange2026 (RecSys 2026) | WorkRB = open-source benchmark the challenge is built on | Abstract; Secs. 1–3 (arXiv 2604.13055 HTML) | full text |
| Allahyar2026 (GLiDE) | decision models return a categorical distribution over offered answers in one forward pass, no token generation; distilled from reasoning teachers; sizes 0.4B–27B; LLM teachers | Sec. 2.1 (Eq. 1–3), Fig. 2 caption, Sec. 3.1–3.3, Sec. 6.2 / Table 8 | full text |
| Li2026RAG (arXiv 2610.34816) | decision models tried as RAG rerankers with binary-style relevance; a 27B decision model matched a 0.6B reranker only after limiting candidate length; reranker faster and lighter | Abstract; Secs. III-B, IV-B, VI; Tables I, IV, VII | full text |
| Zhang2025Qwen3 | Qwen3-Reranker: pointwise, P("yes") vs P("no"); 0.6B/4B/8B | Sec. 2 "Reranking Models"; Table 1 | full text |
| Chen2024M3 | BGE-M3 is a multilingual embedding model (bge-reranker-v2-m3 base per model card) | Abstract; model card "Model List" | abstract + model card (descriptive) |
| Nogueira2020 | pointwise reranker reading logits of generated relevance tokens as probabilities | Abstract (ACL Anthology) | abstract-only (descriptive; full text not obtained) |
| Sun2023 (RankGPT) | listwise LLM reranking of a window of passages | Sec. 3 "Instructional Permutation Generation", sliding window | full text (PDF) |
| Clavie2023 | zero-shot LLM reranking of retrieved ESCO candidates | reused from Article 2 audit (Sec. 6, Table 1) | full text |
| Khaouja2021 | survey of skill identification from online job ads (skill bases, methods) | reused from Article 2 audit | full text |
| Zhang2022 (SkillSpan) | span-annotated job postings underlying HOUSE/TECH | reused from Article 2 audit (Sec. 3) | full text |
| Decorte2022 | HOUSE and TECH spans linked to ESCO | reused from Article 2 audit (Sec. 3) | full text |
| Decorte2023 | TechWolf job-ad sentence set | reused from Article 2 audit | full text |
| Decorte2025Encoders | ConTeXT-match bi-encoder | reused from Article 2 audit (Secs. I, V–VI) | full text |
| Magron2024 (JobSkape) | SkillSkape is a synthetic job-posting dataset | Abstract; full PDF obtained (ESCO-based generation, Sec. 3) | full text (descriptive use only) |
| Zhuang2024 (NAACL 2024 short) | zero-shot pointwise LLM ranker asked for one of several relevance levels, ranked by expected level, improved over yes/no on eight BEIR datasets | Sec. 3.2–3.3 (Eq. 2, expected relevance, y_k = k), Sec. 4 (8 BEIR sets, FLAN PaLM2 S), Sec. 5 / Table 2 | full text (PDF) |
| Clarke2024 (arXiv 2412.17156v3) | LLM-judged evaluation can favour LLM-based rankers; re-ranking with the judge inflated nDCG and reordered top systems vs human judgments | Sec. 4.2–4.3 ("Simulation of Circularity": Kendall tau 0.63 overall, −0.40 top 5; inflated NDCG), Sec. 5 | full text (HTML) |
| Jarvelin2002 | (n)DCG with graded relevance and rank discount | ACM page 403 | abstract-only (descriptive); author: AITU library copy if a formula is quoted |
| Ebrahimi2026Jev | Intro: decision models tried as rerankers for document search. Related work: "On 14 retrieval datasets, a proprietary decision model ranked better with a graded question than with a yes/no one, close to GPT-4o-mini, while supervised rerankers kept their lead in domain" | full text (arXiv 2611.37664v1): Abstract; Sec. 3.1 (Jev proprietary, API-only); Sec. 4.1–4.2 (14 datasets; MiniLM, monoT5-3B, Qwen3-Reranker-0.6B baselines); Sec. 5.1 Finding 1 (Score beats Noul on almost all datasets, comparable to or exceeding GPT-4o-mini Score) and Finding 3 (supervised models keep an advantage on in-domain TREC DL) | checked 2026-12-10 |
| Lyu2026Rec | Intro: decision models tried as rerankers for recommendation. Related work: "in recommendation, decision models gave no automatic quality advantage" | full text (arXiv 2609.40241v2): Abstract (Jev and OpenAI Decisions as rerankers, Amazon Reviews, three domains); Sec. 7 Conclusion ("specialization for decision-making does not automatically translate into superior decision quality or robustness") | checked 2026-12-10 |

Not cited from a paper: d1-2B (model card + vendor blog only; footnote URL), Qwen3-Reranker / bge-reranker /
GLiDE model cards (footnote URLs).
