import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from chunker import chunk_page_record, chunk_page_text, extract_article_hint


def test_extract_article_hint():
    assert "مادة" in extract_article_hint("( مادة 9 ) تلتزم المؤسسات المالية")
    assert extract_article_hint("3-2-1 إنشاء علاقات العمل") == "3-2-1"
    assert extract_article_hint("Plain English introduction text.") == ""


def test_chunk_page_text_splits_on_articles():
    sample = (
        "( مادة 9 )\n" + ("تلتزم المؤسسات المالية بالاحتفاظ بالسجلات. " * 20)
        + "\n\n( مادة 10 )\n" + ("تنتفي المسئولية الجنائية والمدنية عن كل من قام بحسن نية. " * 15)
    )
    chunks = chunk_page_text(sample, max_chars=900, overlap_chars=150)
    assert len(chunks) >= 2
    assert any("مادة 9" in c for c in chunks)
    assert any("مادة 10" in c for c in chunks)


def test_chunk_page_record_preserves_metadata():
    page_rec = {
        "doc_id": "ar_aml_law_80",
        "title": "قانون مكافحة غسل الأموال",
        "authority": "EMLCU",
        "year": "2002",
        "doc_type": "Law",
        "language": "ar",
        "page_number": 10,
        "clean_text": "( مادة 9 )\nنص تجريبي للمادة التاسعة من القانون.",
        "search_text": "( مادة 9 )\nنص تجريبي للمادة التاسعة من القانون.",
    }
    chunks = chunk_page_record(page_rec, max_chars=900, overlap_chars=150)
    assert len(chunks) == 1
    c = chunks[0]
    assert c["chunk_id"] == "ar_aml_law_80_p010_c01"
    assert c["doc_id"] == "ar_aml_law_80"
    assert c["authority"] == "EMLCU"
    assert c["page_number"] == 10
    assert c["language"] == "ar"
