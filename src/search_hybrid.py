import argparse
import os
import re
import sys
import psycopg2
from dotenv import load_dotenv

sys.path.insert(0, os.path.dirname(__file__))
from clean_arabic import normalize_for_search
from search_vector import embed_query

load_dotenv()

STOPWORDS = {
    # Arabic stopwords (normalized)
    "ما", "هي", "هو", "هم", "هل", "من", "في", "علي", "عن", "الي", "او", "ان",
    "التي", "الذي", "الذين", "هذا", "هذه", "تلك", "ذلك", "التى", "الذى",
    "كم", "كيف", "متي", "اين", "لماذا", "وفقا", "وفق", "حسب", "بين", "عند",
    "كل", "اي", "حالة", "بشان", "حول", "تحت", "فوق", "مع", "تم", "يتم",
    "يجب", "يجوز", "سنة", "ال", "فيما", "بها", "لها", "له", "لدي",
    # English stopwords
    "what", "which", "who", "how", "when", "where", "why", "is", "are", "was",
    "were", "do", "does", "did", "the", "a", "an", "of", "in", "on", "at",
    "to", "for", "from", "by", "with", "about", "as", "and", "or", "its",
    "their", "this", "that", "these", "those", "under", "be", "can", "many",
}


def search_hybrid(
    query: str,
    top_k: int = 5,
    candidates: int = 30,
    rrf_k: int = 60,
    vec_weight: float = 0.7,
    kw_weight: float = 0.3,
    authority: str | None = None,
) -> list[dict]:
    """Combine Vector Similarity + Stopword-Filtered Keyword Search via Weighted RRF."""
    q_vec = "[" + ",".join(f"{v:.6f}" for v in embed_query(query)) + "]"
    q_norm = normalize_for_search(query)

    tokens = [
        t for t in re.findall(r"[\u0600-\u06FFa-z0-9]+", q_norm)
        if len(t) > 1 and t not in STOPWORDS
    ]
    or_query = " | ".join(tokens) if tokens else "empty"

    where_auth = "AND authority = %s" if authority else ""

    sql = f"""
        WITH vec_results AS (
            SELECT
                chunk_id,
                ROW_NUMBER() OVER (ORDER BY embedding <=> %s::vector ASC) AS vec_rank
            FROM reg_chunks
            WHERE TRUE {where_auth}
            ORDER BY embedding <=> %s::vector ASC
            LIMIT %s
        ),
        kw_results AS (
            SELECT
                chunk_id,
                ROW_NUMBER() OVER (
                    ORDER BY ts_rank_cd(to_tsvector('simple', search_text), to_tsquery('simple', %s)) DESC
                ) AS kw_rank
            FROM reg_chunks
            WHERE to_tsvector('simple', search_text) @@ to_tsquery('simple', %s)
              {where_auth}
            ORDER BY ts_rank_cd(to_tsvector('simple', search_text), to_tsquery('simple', %s)) DESC
            LIMIT %s
        ),
        fused AS (
            SELECT
                COALESCE(v.chunk_id, k.chunk_id) AS chunk_id,
                COALESCE(%s / (%s + v.vec_rank), 0.0) +
                COALESCE(%s / (%s + k.kw_rank), 0.0) AS rrf_score,
                v.vec_rank,
                k.kw_rank
            FROM vec_results v
            FULL OUTER JOIN kw_results k ON v.chunk_id = k.chunk_id
        )
        SELECT
            c.chunk_id,
            c.doc_id,
            c.language,
            c.page_number,
            c.article_hint,
            f.rrf_score,
            f.vec_rank,
            f.kw_rank,
            c.text
        FROM fused f
        JOIN reg_chunks c ON c.chunk_id = f.chunk_id
        ORDER BY f.rrf_score DESC
        LIMIT %s;
    """

    full_params: list = [q_vec]
    if authority:
        full_params.append(authority)
    full_params.extend([q_vec, candidates, or_query, or_query])
    if authority:
        full_params.append(authority)
    full_params.extend([or_query, candidates, vec_weight, rrf_k, kw_weight, rrf_k, top_k])

    with psycopg2.connect(os.environ["DATABASE_URL"]) as conn:
        with conn.cursor() as cur:
            cur.execute(sql, full_params)
            rows = cur.fetchall()

    return [
        {
            "chunk_id": r[0],
            "doc_id": r[1],
            "language": r[2],
            "page_number": r[3],
            "article_hint": r[4],
            "score": round(float(r[5]), 5),
            "vec_rank": r[6],
            "kw_rank": r[7],
            "text": r[8],
        }
        for r in rows
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Hybrid search (Vector + Keyword Weighted RRF).")
    parser.add_argument("query", help="Question in Arabic or English")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--authority", default=None)
    args = parser.parse_args()

    results = search_hybrid(args.query, top_k=args.top_k, authority=args.authority)
    for i, r in enumerate(results, start=1):
        preview = r["text"][:180].replace("\n", " ")
        print(
            f"\n#{i} | rrf={r['score']} (vec={r['vec_rank']}, kw={r['kw_rank']}) "
            f"| {r['doc_id']} p.{r['page_number']} [{r['language']}]"
        )
        print(f"   {preview}...")
