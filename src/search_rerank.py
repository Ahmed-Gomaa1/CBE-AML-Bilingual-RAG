import argparse
import os
import sys
from sentence_transformers import CrossEncoder

sys.path.insert(0, os.path.dirname(__file__))
from search_hybrid import search_hybrid

RERANK_MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
_RERANKER_CACHE: CrossEncoder | None = None


def get_reranker() -> CrossEncoder:
    global _RERANKER_CACHE
    if _RERANKER_CACHE is None:
        _RERANKER_CACHE = CrossEncoder(RERANK_MODEL)
    return _RERANKER_CACHE


def search_with_rerank(
    query: str,
    top_k: int = 5,
    initial_k: int = 25,
    authority: str | None = None,
) -> list[dict]:
    """Retrieve initial_k candidates via Hybrid Search, then rerank with a Multilingual Cross-Encoder."""
    candidates = search_hybrid(query, top_k=initial_k, candidates=40, authority=authority)
    if not candidates:
        return []

    reranker = get_reranker()
    pairs = [(query, c["text"]) for c in candidates]
    scores = reranker.predict(pairs)

    for c, sc in zip(candidates, scores):
        c["rerank_score"] = round(float(sc), 4)

    candidates.sort(key=lambda x: x["rerank_score"], reverse=True)
    return candidates[:top_k]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Hybrid Search + Cross-Encoder Reranking.")
    parser.add_argument("query", help="Question in Arabic or English")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--authority", default=None)
    args = parser.parse_args()

    results = search_with_rerank(args.query, top_k=args.top_k, authority=args.authority)
    for i, r in enumerate(results, start=1):
        preview = r["text"][:180].replace("\n", " ")
        print(
            f"\n#{i} | rerank={r['rerank_score']} | {r['doc_id']} p.{r['page_number']} "
            f"[{r['language']}]"
        )
        print(f"   {preview}...")
