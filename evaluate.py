"""Run every question in questions.csv. Usage: python evaluate.py baseline"""
import csv
import sys
import ollama
import config
import rag

name = sys.argv[1] if len(sys.argv) > 1 else "baseline"
with open("questions.csv", encoding="utf-8-sig", newline="") as f:
    questions = [q for q in csv.DictReader(f) if q["question"].strip()]

rag.answer("warm up")  # load the models so load time is not counted
rows = []
for q in questions:
    text, passages, seconds = rag.answer(q["question"])
    rows.append({**q, "answer": text,
                 "retrieved_pages": " ".join(str(p) for p, _ in passages),
                 "seconds": round(seconds, 1),
                 "score": ""})  # you fill in: correct, wrong or made up
    print(f"{q['id']}: {seconds:.1f}s  {text[:70]}")

if not rows:
    sys.exit("questions.csv has no questions.")
with open(f"results_{name}.csv", "w", encoding="utf-8-sig", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

print(f"\nModel: {config.MODEL}, questions: {len(rows)}")
print(f"Average time: {sum(r['seconds'] for r in rows) / len(rows):.1f} s")
for m in ollama.ps().models:
    print(f"{m.model}: {m.size / 1e9:.1f} GB in memory, {m.size_vram / 1e9:.1f} GB on GPU")
