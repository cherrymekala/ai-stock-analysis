# Indian research RAG: retrieval eval

Corpus: PPFAS Mutual Fund factsheets for September and October 2025 (public PDFs, `eval/corpus_in.json`; downloaded with `python cli.py fetch-docs`, not committed). 48 pages over 7 entities (6 schemes + the AMC), each page tagged with its entity and as-of date.

Golden set: `eval/golden_in.jsonl`, 38 questions (exit loads, managers, benchmarks, TER, AUM, holdings, lock-in, tax, riskometer, AMC facts; 6 pinned to September 2025) + 2 out-of-scope. Every expected answer string was checked against the labelled pages.

| Config | hit@5 | MRR | entity purity@5 | out-of-scope abstain |
| --- | --- | --- | --- | --- |
| IN0 hybrid + rerank, no scoping | 0.711 | 0.417 | 0.589 | 0.0 |
| IN1 + entity scoping | 0.842 | 0.573 | 1.000 | 0.0 |
| IN2 + point-in-time (as_of) + abstain on unknown entity | **0.974** | **0.809** | **1.000** | **1.0** |

Exit check (hit@5 ≥ 0.9, purity 1.0): **pass**.

**Reading:**
- Without scoping, 41% of retrieved pages come from the wrong fund, because sibling factsheet pages share templates.
- Without the date filter, September pages compete with October ones for "current" questions.
- The one miss is in19: the 35–65% equity band sits on a marketing page (p21), while retrieval returns the scheme's main page.

**Limits:**
- One fund house and two months only.
- No company documents yet (annual reports, concalls, shareholding pledges). Company IR sites refused automated downloads, so the pledge % and segment revenue questions in the plan are not covered.
