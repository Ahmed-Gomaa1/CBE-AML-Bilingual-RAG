import argparse
import json
import os

from chunker import chunk_page_record

DEFAULT_IN = r"D:\cbe-aml-rag\data\processed\pages.jsonl"
DEFAULT_OUT = r"D:\cbe-aml-rag\data\processed\chunks.jsonl"


def build_chunks(
    in_path: str, out_path: str, max_chars: int = 900, overlap_chars: int = 150
) -> None:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    total_pages = 0
    total_chunks = 0
    total_chars = 0

    with (
        open(in_path, encoding="utf-8") as f_in,
        open(out_path, "w", encoding="utf-8") as f_out,
    ):
        for line in f_in:
            page_rec = json.loads(line)
            total_pages += 1
            chunks = chunk_page_record(
                page_rec, max_chars=max_chars, overlap_chars=overlap_chars
            )
            for ch in chunks:
                total_chunks += 1
                total_chars += ch["char_count"]
                f_out.write(json.dumps(ch, ensure_ascii=False) + "\n")

    avg_len = total_chars / total_chunks if total_chunks else 0
    print(f"Pages read   : {total_pages}")
    print(f"Chunks built : {total_chunks}")
    print(f"Avg length   : {avg_len:.0f} chars")
    print(f"Saved to     : {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Chunk cleaned pages into chunks.jsonl")
    parser.add_argument("--inp", default=DEFAULT_IN)
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--max-chars", type=int, default=900)
    parser.add_argument("--overlap", type=int, default=150)
    args = parser.parse_args()
    build_chunks(args.inp, args.out, args.max_chars, args.overlap)
