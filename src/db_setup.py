import argparse
import os
import psycopg2
from dotenv import load_dotenv

load_dotenv(r"D:\cbe-aml-rag\.env")

DDL = """
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS reg_chunks (
    chunk_id     TEXT PRIMARY KEY,
    doc_id       TEXT NOT NULL,
    title        TEXT NOT NULL,
    authority    TEXT,
    year         TEXT,
    doc_type     TEXT,
    language     TEXT NOT NULL,
    page_number  INT NOT NULL,
    chunk_index  INT NOT NULL,
    article_hint TEXT,
    char_count   INT NOT NULL,
    text         TEXT NOT NULL,
    search_text  TEXT NOT NULL,
    embedding    VECTOR(384) NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_reg_chunks_doc_id ON reg_chunks (doc_id);
CREATE INDEX IF NOT EXISTS idx_reg_chunks_lang ON reg_chunks (language);
CREATE INDEX IF NOT EXISTS idx_reg_chunks_authority ON reg_chunks (authority);
"""


def main(reset: bool) -> None:
    db_url = os.environ["DATABASE_URL"]
    with psycopg2.connect(db_url) as conn:
        with conn.cursor() as cur:
            if reset:
                cur.execute("DROP TABLE IF EXISTS reg_chunks;")
                print("Dropped existing reg_chunks table.")
            cur.execute(DDL)
            cur.execute("SELECT COUNT(*) FROM reg_chunks;")
            count = cur.fetchone()[0]
        conn.commit()
    print(f"Database ready (VECTOR(384)). Current rows in reg_chunks: {count}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Setup pgvector table in Neon.")
    parser.add_argument("--reset", action="store_true", help="Drop and recreate reg_chunks.")
    args = parser.parse_args()
    main(args.reset)
