# Evaluation — vector vs hybrid retrieval

Model: Qwen3.5 2B on CPU (no GPU), with Nomic local embeddings. Dataset: 25 questions on the 157-page AICTE AI and Data Science curriculum (10 easy, 10 hard, 5 whose answers are absent). The only changed setting was retrieval: vector search to hybrid BM25 + vector retrieval joined by reciprocal rank fusion.

## Original scored run

| Measure | Vector baseline | Hybrid |
|---|---:|---:|
| Correct | 17/25 (68%) | 18/25 (72%) |
| Easy correct | 9/10 | 8/10 |
| Hard correct | 3/10 | 5/10 |
| Not in document (correct abstention) | 5/5 | 5/5 |
| Wrong (non-hallucination) | 5 | 6 |
| Made up | 3 (12%) | 1 (4%) |
| Mean response time | 20.4 s | 25.1 s |
| Reported Ollama model memory (excludes app; not measured peak) | 2.8 GB | 2.8 GB |

Fixed by the change: Q12, Q18 and Q20. Regressed: Q5 and Q15. Questions were AI-assisted; answers were manually scored in the original benchmark.

## Separate full 25-question rerun

| Measure | Vector | Hybrid |
|---|---:|---:|
| Questions evaluated | 25 | 25 |
| Original labels retained after response/page match | 17 correct (68%) | 18 correct (72%) |
| Made up (matched original labels) | 3 (12%) | 1 (4%) |
| Mean response time | 24.91 s | 28.48 s |
| Approximate peak combined RSS | 3.061 GB | 3.007 GB |
| RSS samples | 2231 | 2522 |
| Sampling interval | 0.25 s | 0.25 s |

All 50 rerun answers, retrieved pages, questions and expected answers were matched against the original evaluated rows after whitespace normalization. The workbook links to the original manual labels because the content reproduced; the raw rerun CSVs are unscored. No separate independent regrade was performed.

Memory is the approximate peak sum of sampled working-set/RSS of the benchmarking Python process and all Ollama processes and descendants, excluding warm-up. Shared memory may be counted multiple times; short spikes may be missed. This is not total laptop RAM. The 0.054 GB difference is too small to establish a reliable memory advantage. Hybrid is approximately 3.57 s slower on this rerun. Its observed accuracy is 4 percentage points higher, and two fewer answers are labelled hallucinations.

Evidence: [original paired score sheet](evaluation_sheet.csv); [full rerun results](part_b_runs/20261227_175025_066603/); [memory summary](part_b_runs/20261227_175025_066603/memory_summary.json).

## Three worst failures (original hybrid run)

1. Q15 — Combined elective credits: answered 24 instead of expected 33 after a contradictory, long reply (86.2 s). Prioritize the category summary on PDF page 15 and constrain answer length; verify arithmetic.
2. Q14 — Highest-credit semester: returned "Not found" instead of Semester III (27.5 credits). Retrieve curriculum tables as coherent page/semester blocks with explicit headings.
3. Q7 — Machine Learning semester: returned "Not found" instead of Semester IV. Index course-code and semester headings; page 26 was not retrieved.

## Limitations and next steps

- Same 25 questions across two runs; retrieval change chosen after seeing them. No held-out evaluation and no independent ground-truth regrade.
- Document has some inconsistent credit tables. Ground-truth evaluation on these cases requires care.
- A one-question gain is not evidence of general superiority, and the follow-up RSS is an approximation.
- Next: improve table-aware chunking and retrieval confidence, constrain long answers, and evaluate on new independently selected questions from actual campus documents.
