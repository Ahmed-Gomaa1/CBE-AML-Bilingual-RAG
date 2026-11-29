import csv
import os
import re
import pymupdf

MANIFEST_PATH = r"D:\cbe-aml-rag\data\documents_manifest.csv"
OUT_REPORT = r"D:\cbe-aml-rag\data\processed\pdf_audit_report.csv"


def detect_language(text: str) -> str:
    ar_chars = len(re.findall(r"[\u0600-\u06FF]", text))
    en_chars = len(re.findall(r"[A-Za-z]", text))
    if ar_chars == 0 and en_chars == 0:
        return "empty"
    return "ar" if ar_chars >= en_chars else "en"


def check_arabic_quality(text: str) -> tuple[bool, str]:
    """Heuristic check for broken Arabic font encoding (ToUnicode corruption)."""
    # Common symptoms seen in corrupted CBE PDFs:
    # 1) Excessive 'و' / 'ط' / 'م' / 'ا' gibberish or Arabic Presentation Forms / PUA
    # 2) Missing common Arabic stop words despite long Arabic text
    ar_words = re.findall(r"[\u0600-\u06FF]{2,}", text)
    if len(ar_words) < 15:
        return True, "too_few_words"

    # Common high-frequency Arabic words in banking/law regulations
    common_markers = [
        "في", "من", "على", "إلى", "الى", "أن", "ان", "التي", "الذي",
        "أو", "او", "عن", "مع", "هذا", "هذه", "المادة", "البنك", "العملاء",
        "غسل", "الأموال", "الاموال", "القانون", "العمل", "وفقا", "وفقاً",
    ]
    hits = sum(1 for w in ar_words if w in common_markers)
    hit_ratio = hits / len(ar_words)

    # Also check Private Use Area or replacement chars
    pua_count = len(re.findall(r"[\uE000-\uF8FF\uFFFD]", text))
    if pua_count > 5:
        return False, f"pua_chars={pua_count}"
    if hit_ratio < 0.04:
        return False, f"low_stopword_ratio={hit_ratio:.3f}"
    return True, f"ok(ratio={hit_ratio:.3f})"


def main() -> None:
    os.makedirs(os.path.dirname(OUT_REPORT), exist_ok=True)
    rows = []
    with open(MANIFEST_PATH, encoding="utf-8-sig") as f:
        manifest = list(csv.DictReader(f))

    for item in manifest:
        doc_id = item["doc_id"]
        pdf_path = os.path.join(r"D:\cbe-aml-rag", item["local_path"])
        doc = pymupdf.open(pdf_path)
        total_pages = len(doc)
        empty_pages = 0
        corrupt_pages = 0
        sample_text = ""

        for i, page in enumerate(doc):
            txt = page.get_text("text").strip()
            if i < 3:
                sample_text += txt + "\n"
            if len(txt) < 30:
                empty_pages += 1
                continue
            lang = detect_language(txt)
            if lang == "ar":
                ok, _ = check_arabic_quality(txt)
                if not ok:
                    corrupt_pages += 1

        detected_lang = detect_language(sample_text)
        status = "CLEAN"
        if empty_pages == total_pages:
            status = "SCANNED_ALL"
        elif empty_pages > total_pages * 0.3 or corrupt_pages > total_pages * 0.2:
            status = "NEEDS_OCR_OR_FIX"
        elif empty_pages > 0 or corrupt_pages > 0:
            status = "PARTIAL_ISSUES"

        rows.append({
            "doc_id": doc_id,
            "manifest_lang": item["language"],
            "detected_lang": detected_lang,
            "total_pages": total_pages,
            "empty_pages": empty_pages,
            "corrupt_ar_pages": corrupt_pages,
            "status": status,
        })
        print(
            f"{doc_id:25s} | pages={total_pages:3d} | empty={empty_pages:2d} "
            f"| corrupt_ar={corrupt_pages:2d} | lang={item['language']}->{detected_lang} | {status}"
        )

    with open(OUT_REPORT, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved audit report to {OUT_REPORT}")


if __name__ == "__main__":
    main()
