import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from clean_arabic import (
    check_arabic_quality,
    clean_text,
    detect_language,
    normalize_for_search,
    strip_repeated_headers_footers,
)


def test_detect_language():
    assert detect_language("ضوابط البنك المركزي لمكافحة غسل الأموال") == "ar"
    assert detect_language("FATF Recommendations for AML and CFT") == "en"
    assert detect_language("   12345  ") == "empty"


def test_clean_text_removes_tatweel_and_normalizes_whitespace():
    raw = "الفصـــل   الأول\n\n\n\nالبنك    المركزي"
    cleaned = clean_text(raw)
    assert "ـ" not in cleaned
    assert "   " not in cleaned
    assert "\n\n\n" not in cleaned


def test_normalize_for_search_arabic_and_digits():
    raw = "الإرهاب وأموال المادة ٨٠ لسنة ٢٠٠٢ على مدىً"
    norm = normalize_for_search(raw)
    assert "الارهاب" in norm
    assert "واموال" in norm
    assert "80" in norm
    assert "2002" in norm
    assert "علي" in norm


def test_check_arabic_quality_passes_clean_and_catches_corrupt():
    clean_ar = (
        "يتعين على البنك الالتزام بتطبيق إجراءات العناية الواجبة بعملاء البنوك "
        "في إطار قانون مكافحة غسل الأموال وتمويل الإرهاب وفقا للمادة الأولى من القانون."
    )
    ok, _ = check_arabic_quality(clean_ar)
    assert ok is True

    corrupt_ar = (
        "تم إعداد هذه الضووطابم بيت اتطامع يل التمط اي مل الباال التعوو الال "
        "طال ختبال سنو ال وو طاي اليتضووال طبيت اتيتعوم يل التلداني ع م خت طم"
    )
    ok_bad, _ = check_arabic_quality(corrupt_ar)
    assert ok_bad is False


def test_strip_repeated_headers_footers():
    pages = [
        "وحدة مكافحة غسل الأموال\nمحتوى الصفحة الأولى المهم\nصفحة 1",
        "وحدة مكافحة غسل الأموال\nمحتوى الصفحة الثانية المهم\nصفحة 2",
        "وحدة مكافحة غسل الأموال\nمحتوى الصفحة الثالثة المهم\nصفحة 3",
        "وحدة مكافحة غسل الأموال\nمحتوى الصفحة الرابعة المهم\nصفحة 4",
    ]
    stripped = strip_repeated_headers_footers(pages, threshold=0.6)
    for idx, p in enumerate(stripped, start=1):
        assert "وحدة مكافحة غسل الأموال" not in p
        assert "المهم" in p
