"""Run the existing Reducate RAG system with explicit retrieval modes and RAM sampling.

Place this file beside config.py, rag.py and questions.csv in the repository.
Install psutil in the project's Python environment. Start Ollama and ensure the
document index and both models already exist. Run with --sample for a quick
memory-only follow-up or --full for a fresh 25-question comparison. This script
does not modify config.py, the original questions, manual scores or CSV files.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import threading
import time
from datetime import datetime
from pathlib import Path

import psutil


class MemoryMonitor:
    """Approximate combined sampled RSS of this Python process and Ollama.

    RSS is working-set memory on Windows. Shared memory can be double-counted.
    All running Ollama processes are included, so close unrelated Ollama jobs.
    The 250 ms sampling interval may miss short spikes.
    """

    def __init__(self, interval: float = 0.25):
        self.interval = interval
        self.stop_event = threading.Event()
        self.peak_bytes = 0
        self.samples = 0
        self.ollama_seen = False
        self.thread = threading.Thread(target=self._loop, daemon=True)

    def sample(self):
        processes = {os.getpid(): psutil.Process(os.getpid())}
        for p in psutil.process_iter(["pid", "name"]):
            try:
                if (p.info.get("name") or "").lower().startswith("ollama"):
                    processes[p.pid] = p
                    self.ollama_seen = True
                    for child in p.children(recursive=True):
                        processes[child.pid] = child
            except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                continue
        total = 0
        for proc in processes.values():
            try:
                total += proc.memory_info().rss
            except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                continue
        self.peak_bytes = max(self.peak_bytes, total)
        self.samples += 1

    def _loop(self):
        while not self.stop_event.is_set():
            self.sample()
            self.stop_event.wait(self.interval)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.stop_event.set()
        self.thread.join()
        self.sample()


def run_mode(mode, questions, output_dir, config, rag):
    config.RETRIEVAL = mode
    if config.RETRIEVAL != mode:
        raise RuntimeError("Failed to set the retrieval mode")
    print(f"\nRetrieval: {mode}; warm-up (excluded from timing and peak sampling)")
    rag.answer("warm up")
    rows = []
    with MemoryMonitor() as monitor:
        for q in questions:
            answer, passages, seconds = rag.answer(q["question"])
            rows.append({
                **q,
                "retrieval": mode,
                "answer": answer,
                "retrieved_pages": " ".join(str(page) for page, _ in passages),
                "seconds": round(seconds, 1),
                "score": "",  # Score from the public PDF manually; don't reuse old labels.
            })
            print(f"Q{q['id']}: {seconds:.1f}s | {answer[:85]}", flush=True)
    csv_path = output_dir / f"results_{mode}_new.csv"
    with csv_path.open("x", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    result = {
        "retrieval": mode,
        "questions": len(rows),
        "question_ids": [r["id"] for r in rows],
        "average_seconds": round(statistics.mean(r["seconds"] for r in rows), 2),
        "approx_peak_combined_rss_gb": round(monitor.peak_bytes / 1e9, 3) if monitor.ollama_seen else None,
        "python_and_ollama_sampling_interval_seconds": monitor.interval,
        "samples": monitor.samples,
        "ollama_process_detected": monitor.ollama_seen,
        "score_status": "New answers not manually scored",
    }
    if not monitor.ollama_seen:
        print("Warning: no Ollama process detected. Combined memory is unavailable.")
    print(json.dumps(result, indent=2))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    size = parser.add_mutually_exclusive_group(required=True)
    size.add_argument("--sample", action="store_true", help="Three selected questions per mode, memory follow-up only")
    size.add_argument("--full", action="store_true", help="All 25 original questions per mode, manual rescoring required")
    parser.add_argument("--mode", choices=("both", "vector", "hybrid"), default="both")
    args = parser.parse_args()
    import config
    import rag

    with Path("questions.csv").open(encoding="utf-8-sig", newline="") as file:
        all_questions = [q for q in csv.DictReader(file) if q["question"].strip()]
    if len(all_questions) != 25:
        raise SystemExit(f"Expected 25 questions; found {len(all_questions)}. Check questions.csv.")
    if args.sample:
        questions = [q for q in all_questions if q["id"].strip() in {"1", "15", "21"}]
        if len(questions) != 3:
            raise SystemExit("Sample IDs 1, 15 and 21 are not present exactly once.")
    else:
        questions = all_questions
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output = Path("part_b_runs") / run_id
    output.mkdir(parents=True, exist_ok=False)
    modes = ("vector", "hybrid") if args.mode == "both" else (args.mode,)
    old_mode = config.RETRIEVAL
    try:
        measurements = [run_mode(mode, questions, output, config, rag) for mode in modes]
    finally:
        config.RETRIEVAL = old_mode
    report = {
        "run_type": "three-question RAM follow-up (not full accuracy evaluation)" if args.sample else "full 25-question rerun",
        "model": config.MODEL,
        "memory_definition": "Approximate peak sampled combined working-set/RSS of current Python process plus all Ollama processes and their descendants; shared memory may be counted twice. Warm-up excluded.",
        "measurements": measurements,
        "note": "New run; do not combine these times or answers with original benchmark scores. Score new full-run answers manually before reporting accuracy.",
    }
    with (output / "memory_summary.json").open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2)
    print(f"\nNew CSV(s) and memory summary saved to: {output}")


if __name__ == "__main__":
    main()
