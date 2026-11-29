import argparse
import csv
import json
import os
import pymupdf

from clean_arabic import (
    check_arabic_quality,
    clean_text,
    detect_language,
    normalize_for_search,
    strip_repeated_headers_footers,
)

DEFAULT_ROOT = r"D:\cbe-aml-rag"


def ingest_documents(root_dir: str, out_dir: str) -> None:
    manifest_path = os.path.join(root_dir, "data", "documents_manifest.csv")
    os.makedirs(out_dir, exist_ok=True)
    pages_out = os.path.join(out_dir, "pages.jsonl")
    quarantine_out = os.path.join(out_dir, "quarantined_pages.jsonl")

    with open(manifest_path, encoding="utf-8-sig") as f:
        manifest = list(csv.DictReader(f))

    total_pages = 0
    clean_pages = 0
    quarantined_pages = 0

    with (
        open(pages_out, "w", encoding="utf-8") as f_clean,
        open(quarantine_out, "w", encoding="utf-8") as f_quarantine,
    ):
        for item in manifest:
            doc_id = item["doc_id"]
            pdf_path = os.path.join(root_dir, item["local_path"])
            doc = pymupdf.open(pdf_path)

            raw_pages = [clean_text(page.get_text("text")) for page in doc]
            stripped_pages = strip_repeated_headers_footers(raw_pages)

            doc_sample = "\n".join(stripped_pages[:3])
            doc_lang = detect_language(doc_sample)

            for idx, page_txt in enumerate(stripped_pages, start=1):
                total_pages += 1
                page_lang = detect_language(page_txt)
                if page_lang == "empty":
                    page_lang = doc_lang

                quality_ok = True
                reason = "ok"

                if len(page_txt) < 30:
                    quality_ok = False
                    reason = "empty_or_cover"
                elif page_lang == "ar":
                    quality_ok, reason = check_arabic_quality(page_txt)

                record = {
                    "doc_id": doc_id,
                    "title": item["title"],
                    "authority": item["authority"],
                    "year": item["year"],
                    "doc_type": item["doc_type"],
                    "language": page_lang,
                    "page_number": idx,
                    "char_count": len(page_txt),
                    "quality_reason": reason,
                    "clean_text": page_txt,
                    "search_text": normalize_for_search(page_txt),
                }

                if quality_ok:
                    clean_pages += 1
                    f_clean.write(json.dumps(record, ensure_ascii=False) + "\n")
                else:
                    quarantined_pages += 1
                    f_quarantine.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"Total pages processed : {total_pages}")
    print(f"Clean pages saved     : {clean_pages} -> {pages_out}")
    print(f"Quarantined pages     : {quarantined_pages} -> {quarantine_out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract and clean PDFs into JSONL.")
    parser.add_argument("--root", default=DEFAULT_ROOT)
    parser.add_argument("--out", default=os.path.join(DEFAULT_ROOT, "data", "processed"))
    args = parser.parse_args()
    ingest_documents(args.root, args.out)
