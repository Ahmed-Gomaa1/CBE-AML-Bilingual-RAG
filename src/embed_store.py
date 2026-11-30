import argparse
import json
import os
import psycopg2
from psycopg2.extras import execute_values
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

load_dotenv(r"D:\cbe-aml-rag\.env")

CHUNKS_PATH = r"D:\cbe-aml-rag\data\processed\chunks.jsonl"
EMBED_MODEL = "intfloat/multilingual-e5-small"


def load_existing_ids(conn) -> set[str]:
    with conn.cursor() as cur:
        cur.execute("SELECT chunk_id FROM reg_chunks;")
        return {row[0] for row in cur.fetchall()}


def main(limit: int | None, batch_size: int) -> None:
    print(f"Loading local embedding model: {EMBED_MODEL}...")
    model = SentenceTransformer(EMBED_MODEL)
    db_url = os.environ["DATABASE_URL"]

    with open(CHUNKS_PATH, encoding="utf-8") as f:
        chunks = [json.loads(line) for line in f]

    if limit:
        chunks = chunks[:limit]

    with psycopg2.connect(db_url) as conn:
        existing = load_existing_ids(conn)
        pending = [c for c in chunks if c["chunk_id"] not in existing]
        print(
            f"Total target: {len(chunks)} | Already in DB: {len(existing)} "
            f"| To embed: {len(pending)}"
        )

        for start in range(0, len(pending), batch_size):
            batch = pending[start : start + batch_size]
            # v5: Prepend deterministic document metadata context before E5 passage embedding
            passages = [
                (
                    f"passage: [{c['authority']} | {c['title']}"
                    f"{' | ' + c['article_hint'] if c.get('article_hint') else ''}] "
                    f"{c['text']}"
                )
                for c in batch
            ]
            vectors = model.encode(
                passages, normalize_embeddings=True, show_progress_bar=False
            )

            rows = [
                (
                    c["chunk_id"], c["doc_id"], c["title"], c["authority"],
                    c["year"], c["doc_type"], c["language"], c["page_number"],
                    c["chunk_index"], c["article_hint"], c["char_count"],
                    c["text"], c["search_text"],
                    "[" + ",".join(f"{v:.6f}" for v in vec.tolist()) + "]",
                )
                for c, vec in zip(batch, vectors)
            ]

            insert_sql = """
                INSERT INTO reg_chunks (
                    chunk_id, doc_id, title, authority, year, doc_type,
                    language, page_number, chunk_index, article_hint,
                    char_count, text, search_text, embedding
                ) VALUES %s
                ON CONFLICT (chunk_id) DO NOTHING;
            """
            with conn.cursor() as cur:
                execute_values(cur, insert_sql, rows)
            conn.commit()
            done = min(start + batch_size, len(pending))
            print(f"Inserted {done}/{len(pending)}")

    print("Done embedding and storing all chunks.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Embed chunks locally and store in pgvector.")
    parser.add_argument("--limit", type=int, default=None, help="Optional limit for small test.")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    main(args.limit, args.batch_size)
