import argparse
import os
import psycopg2
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

load_dotenv()

EMBED_MODEL = "intfloat/multilingual-e5-small"
_MODEL_CACHE: SentenceTransformer | None = None


def get_model() -> SentenceTransformer:
    global _MODEL_CACHE
    if _MODEL_CACHE is None:
        _MODEL_CACHE = SentenceTransformer(EMBED_MODEL)
    return _MODEL_CACHE


def embed_query(query: str) -> list[float]:
    model = get_model()
    # E5 models require "query: " prefix for search queries
    vec = model.encode(f"query: {query}", normalize_embeddings=True)
    return vec.tolist()


def search_similar(
    query: str, top_k: int = 5, authority: str | None = None
) -> list[dict]:
    q_vec = "[" + ",".join(f"{v:.6f}" for v in embed_query(query)) + "]"

    where_clause = "WHERE authority = %s" if authority else ""
    params: list = [q_vec]
    if authority:
        params.append(authority)
    params.extend([q_vec, top_k])

    sql = f"""
        SELECT
            chunk_id,
            doc_id,
            language,
            page_number,
            article_hint,
            1 - (embedding <=> %s::vector) AS similarity,
            text
        FROM reg_chunks
        {where_clause}
        ORDER BY embedding <=> %s::vector ASC
        LIMIT %s;
    """
    with psycopg2.connect(os.environ["DATABASE_URL"]) as conn:
        with conn.cursor() as cur:
            cur.execute(sql, params)
            rows = cur.fetchall()

    return [
        {
            "chunk_id": r[0],
            "doc_id": r[1],
            "language": r[2],
            "page_number": r[3],
            "article_hint": r[4],
            "similarity": round(float(r[5]), 4),
            "text": r[6],
        }
        for r in rows
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Vector similarity search in pgvector.")
    parser.add_argument("query", help="Question in Arabic or English")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--authority", default=None)
    args = parser.parse_args()

    results = search_similar(args.query, top_k=args.top_k, authority=args.authority)
    for i, r in enumerate(results, start=1):
        preview = r["text"][:180].replace("\n", " ")
        print(
            f"\n#{i} | sim={r['similarity']} | {r['doc_id']} p.{r['page_number']} "
            f"[{r['language']}] {r['article_hint']}"
        )
        print(f"   {preview}...")
