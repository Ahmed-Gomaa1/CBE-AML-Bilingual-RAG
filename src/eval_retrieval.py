import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from search_hybrid import search_hybrid
from search_rerank import search_with_rerank
from search_vector import search_similar

QUESTIONS_PATH = r"D:\cbe-aml-rag\eval\questions.csv"


def evaluate(mode: str = "vector", top_k: int = 5) -> None:
    with open(QUESTIONS_PATH, encoding="utf-8-sig") as f:
        questions = [r for r in csv.DictReader(f) if r["answerable"].lower() == "true"]

    doc_hits = 0
    page_hits = 0
    mrr_sum = 0.0
    missed = []

    print(f"Running retrieval evaluation | mode={mode} | top_k={top_k} | questions={len(questions)}\n")

    for q in questions:
        qid = q["id"]
        target_doc = q["doc_id"].strip()
        target_page = int(q["page_number"])

        if mode == "rerank":
            results = search_with_rerank(q["question"], top_k=top_k)
        elif mode == "hybrid":
            results = search_hybrid(q["question"], top_k=top_k)
        else:
            results = search_similar(q["question"], top_k=top_k)

        found_doc = any(r["doc_id"] == target_doc for r in results)
        page_rank = None
        for idx, r in enumerate(results, start=1):
            if r["doc_id"] == target_doc and r["page_number"] == target_page:
                page_rank = idx
                break

        if found_doc:
            doc_hits += 1
        if page_rank is not None:
            page_hits += 1
            mrr_sum += 1.0 / page_rank
            status = f"HIT  (rank #{page_rank})"
        else:
            status = "MISS"
            top1 = f"{results[0]['doc_id']} p.{results[0]['page_number']}" if results else "none"
            missed.append((qid, q["language"], target_doc, target_page, top1, q["question"][:60]))

        print(f"{qid} [{q['language']}] {status:15s} | target={target_doc} p.{target_page}")

    n = len(questions)
    print("\n================ SUMMARY ================")
    print(f"Mode          : {mode}")
    print(f"Doc Recall@{top_k}  : {doc_hits}/{n} ({doc_hits / n * 100:.1f}%)")
    print(f"Page Recall@{top_k} : {page_hits}/{n} ({page_hits / n * 100:.1f}%)")
    print(f"MRR@{top_k}         : {mrr_sum / n:.4f}")

    if missed:
        print(f"\nMissed Questions ({len(missed)}):")
        for qid, lang, tdoc, tpage, top1, qtxt in missed:
            print(f"  - {qid} [{lang}] target={tdoc} p.{tpage} | got #1={top1} | {qtxt}...")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate retrieval on golden questions.")
    parser.add_argument("--mode", default="vector", choices=["vector", "hybrid", "rerank"])
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()
    evaluate(args.mode, args.top_k)
