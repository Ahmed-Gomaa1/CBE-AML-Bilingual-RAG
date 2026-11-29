import re
import unicodedata
from collections import Counter

TASHKEEL_RE = re.compile(r"[\u064B-\u065F\u0670]")
TATWEEL_RE = re.compile(r"\u0640+")
ALEF_RE = re.compile(r"[أإآ]")
MULTI_SPACE_RE = re.compile(r"[ \t]+")
MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")

COMMON_AR_MARKERS = {
    "في", "من", "على", "إلى", "الى", "أن", "ان", "التي", "الذي",
    "أو", "او", "عن", "مع", "هذا", "هذه", "المادة", "البنك", "العملاء",
    "غسل", "الأموال", "الاموال", "القانون", "العمل", "وفقا", "وفقاً",
}


def detect_language(text: str) -> str:
    """Detect whether text is primarily Arabic ('ar') or English ('en')."""
    ar_chars = len(re.findall(r"[\u0600-\u06FF]", text))
    en_chars = len(re.findall(r"[A-Za-z]", text))
    if ar_chars == 0 and en_chars == 0:
        return "empty"
    return "ar" if ar_chars >= en_chars else "en"


def check_arabic_quality(text: str) -> tuple[bool, str]:
    """Detect broken Arabic font encoding (ToUnicode corruption) or empty pages."""
    ar_words = re.findall(r"[\u0600-\u06FF]{2,}", text)
    if len(ar_words) < 10:
        return False, "too_few_words"

    pua_count = len(re.findall(r"[\uE000-\uF8FF\uFFFD]", text))
    if pua_count > 5:
        return False, f"pua_chars={pua_count}"

    hits = sum(1 for w in ar_words if w in COMMON_AR_MARKERS)
    hit_ratio = hits / len(ar_words)
    if hit_ratio < 0.04:
        return False, f"low_stopword_ratio={hit_ratio:.3f}"
    return True, f"ok({hit_ratio:.3f})"


def clean_text(text: str) -> str:
    """Clean extracted PDF text while preserving readability for LLM citation."""
    # Normalize Unicode presentation forms (e.g., Arabic ligatures) into standard chars
    text = unicodedata.normalize("NFKC", text)
    # Remove Arabic tatweel (kashida)
    text = TATWEEL_RE.sub("", text)
    # Normalize whitespace per line and collapse excessive blank lines
    lines = [MULTI_SPACE_RE.sub(" ", line).strip() for line in text.splitlines()]
    cleaned = "\n".join(lines)
    return MULTI_NEWLINE_RE.sub("\n\n", cleaned).strip()


def normalize_for_search(text: str) -> str:
    """Normalize Arabic and digits for keyword/BM25 matching."""
    text = clean_text(text)
    text = TASHKEEL_RE.sub("", text)
    text = ALEF_RE.sub("ا", text)
    text = text.replace("ى", "ي")
    text = text.translate(ARABIC_DIGITS)
    return text.lower()


def strip_repeated_headers_footers(
    pages_text: list[str], threshold: float = 0.6
) -> list[str]:
    """Remove boilerplate lines appearing in the top/bottom of >= threshold of pages."""
    if len(pages_text) < 4:
        return pages_text

    edge_counts: Counter[str] = Counter()
    for page in pages_text:
        lines = [ln.strip() for ln in page.splitlines() if ln.strip()]
        edges = set(lines[:2] + lines[-2:]) if len(lines) >= 2 else set(lines)
        for line in edges:
            # Skip pure page numbers or very short tokens
            if len(line) > 5 and not line.isdigit():
                edge_counts[line] += 1

    min_pages = max(3, int(len(pages_text) * threshold))
    boilerplate = {line for line, cnt in edge_counts.items() if cnt >= min_pages}
    if not boilerplate:
        return pages_text

    result = []
    for page in pages_text:
        kept = [ln for ln in page.splitlines() if ln.strip() not in boilerplate]
        result.append("\n".join(kept).strip())
    return result
