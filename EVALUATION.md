# Evaluation

Model: qwen3.5:2b on CPU (no GPU). 25 questions on the AICTE AI and Data Science model curriculum (157 pages).
One change: vector search (baseline) to hybrid keyword plus vector search.

| Measure | Baseline | Hybrid |
|---|---|---|
| Correct | 17/25 (68%) | 18/25 (72%) |
| Easy | 9/10 | 8/10 |
| Hard | 3/10 | 5/10 |
| Not in document | 5/5 | 5/5 |
| Wrong | 5 | 6 |
| Made up | 3 (12%) | 1 (4%) |
| Average response time | 20.4 s | 25.1 s |
| Ollama model memory (excludes app) | 2.8 GB | 2.8 GB |

Fixed by the change: Q12, Q18, Q20. Broken by it: Q5, Q15.

## Three worst failures (hybrid)
1. Q15: answered 24 instead of 33 after a long, self-contradicting reply (86 s).
2. Q14: could not say which semester has the most credits; the semester tables were not retrieved.
3. Q7: said Machine Learning's semester was not in the document; page 26 was not retrieved.

## What I would fix next
- Chunk tables by page and attach the heading (for example "Semester III") to each chunk.
- Limit answer length to stop long, rambling replies.

## Limitations
- One run of 25 questions; a one-question gain is too small to prove an improvement.
- The change was chosen after seeing these questions.
- The document disagrees with itself on some credit values.
- Questions were drafted with AI help and answers scored by hand.
