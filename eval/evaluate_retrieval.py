"""Measure how well retrieval finds the right passage, for each retrieval mode.

For each test question we know a phrase that the correct passage contains.
  Hit@1 : share of questions where the top result is a correct passage
  Hit@k : share of questions where a correct passage is somewhere in the top k
  MRR   : mean reciprocal rank (1.0 = the correct passage is always ranked first)

Questions are of two types:
  keyword-overlap : uses the same words as the document
  paraphrase      : says it differently ("dorm" for "hostel"), which is harder

Run: python -m eval.evaluate_retrieval
"""
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # also works as: python eval/evaluate_retrieval.py

from rag.config import Settings
from rag.pipeline import RAGPipeline

HERE = Path(__file__).parent
MODES = ["keyword", "dense", "hybrid"]


def rank_of_answer(pipeline: RAGPipeline, case: dict, k: int, mode: str) -> int | None:
    results = pipeline.retrieve(case["question"], k=k, mode=mode)
    for rank, (chunk, _) in enumerate(results, start=1):
        if case["answer_contains"].lower() in chunk.text.lower():
            return rank
    return None


def score(ranks: list[int | None], k: int) -> dict:
    n = len(ranks)
    return {
        "hit@1": round(sum(r == 1 for r in ranks) / n, 3),
        f"hit@{k}": round(sum(r is not None for r in ranks) / n, 3),
        "mrr": round(sum(1 / r for r in ranks if r) / n, 3),
    }


def evaluate(pipeline: RAGPipeline, cases: list[dict], k: int = 4, verbose: bool = False) -> dict:
    report = {}
    for mode in MODES:
        ranks = [rank_of_answer(pipeline, c, k, mode) for c in cases]
        report[mode] = {"all": score(ranks, k)}
        for qtype in sorted({c["type"] for c in cases}):
            subset = [r for r, c in zip(ranks, cases) if c["type"] == qtype]
            report[mode][qtype] = score(subset, k)
        if verbose:
            misses = [c["question"] for r, c in zip(ranks, cases) if r != 1]
            print(f"{mode}: not ranked first -> {misses}")
    return report


def main():
    cases = json.loads((HERE / "questions.json").read_text())
    with tempfile.TemporaryDirectory() as tmp:
        pipeline = RAGPipeline(Settings(index_dir=tmp))  # same settings the app uses
        for doc in sorted((HERE.parent / "sample_docs").iterdir()):
            pipeline.ingest(doc)
        print(f"{len(cases)} questions, {len(pipeline.store)} chunks indexed\n")
        report = evaluate(pipeline, cases, verbose=True)

    print(f"\n{'mode':<8} {'subset':<16} {'hit@1':>6} {'hit@4':>6} {'mrr':>6}")
    for mode, parts in report.items():
        for subset, s in parts.items():
            print(f"{mode:<8} {subset:<16} {s['hit@1']:>6} {s['hit@4']:>6} {s['mrr']:>6}")
    (HERE / "results.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
