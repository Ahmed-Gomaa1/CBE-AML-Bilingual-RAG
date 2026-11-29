import re
from typing import Any

# Regex to detect Arabic legal articles or numbered sections (e.g., "(مادة 9)", "3-2-1")
SECTION_SPLIT_RE = re.compile(
    r"(?=(?:^|\n)\s*(?:\(?\s*مادة\s*\(?\s*\d+|المادة\s+\w+|\d+-\d+(?:-\d+)?\b))"
)


def split_into_units(text: str) -> list[str]:
    """Split a page into natural semantic units (articles/sections, then paragraphs)."""
    blocks = SECTION_SPLIT_RE.split(text)
    units: list[str] = []
    for block in blocks:
        block = block.strip()
        if not block:
            continue
        # Further split long blocks on double newlines (paragraphs)
        for para in re.split(r"\n{2,}", block):
            para = para.strip()
            if para:
                units.append(para)
    return units


def chunk_page_text(
    text: str, max_chars: int = 1000, overlap_chars: int = 150
) -> list[str]:
    """Group natural units into chunks up to max_chars with trailing overlap."""
    units = split_into_units(text)
    if not units:
        return []

    chunks: list[str] = []
    current: list[str] = []
    current_len = 0

    for unit in units:
        unit_len = len(unit)
        # If adding this unit exceeds max_chars and we already have content, flush chunk
        if current and (current_len + unit_len + 2 > max_chars):
            chunk_str = "\n\n".join(current)
            chunks.append(chunk_str)

            # Build overlap from trailing units that fit within overlap_chars
            overlap: list[str] = []
            ov_len = 0
            for prev_unit in reversed(current):
                if ov_len + len(prev_unit) <= overlap_chars:
                    overlap.insert(0, prev_unit)
                    ov_len += len(prev_unit) + 2
                else:
                    break
            current = overlap
            current_len = sum(len(u) + 2 for u in current)

        # If a single unit itself is larger than max_chars, split by sentences/lines
        if unit_len > max_chars and not current:
            sentences = re.split(r"(?<=[.!؟\n])\s+", unit)
            buf = ""
            for sent in sentences:
                if buf and len(buf) + len(sent) + 1 > max_chars:
                    chunks.append(buf.strip())
                    buf = buf[-overlap_chars:] + " " + sent if overlap_chars else sent
                else:
                    buf = (buf + " " + sent).strip() if buf else sent
            if buf.strip():
                current = [buf.strip()]
                current_len = len(buf.strip())
        else:
            current.append(unit)
            current_len += unit_len + 2

    if current:
        chunks.append("\n\n".join(current))

    return chunks


def extract_article_hint(text: str) -> str:
    """Extract first article/section number if present for metadata enrichment."""
    m = re.search(r"(?:\(?\s*مادة\s*\(?\s*\d+\)?|\b\d+-\d+(?:-\d+)?\b)", text)
    return m.group(0).strip() if m else ""


def chunk_page_record(
    page_rec: dict[str, Any], max_chars: int = 1000, overlap_chars: int = 150
) -> list[dict[str, Any]]:
    """Convert one page JSONL record into a list of chunk records with full metadata."""
    text_chunks = chunk_page_text(
        page_rec["clean_text"], max_chars=max_chars, overlap_chars=overlap_chars
    )
    search_chunks = chunk_page_text(
        page_rec["search_text"], max_chars=max_chars, overlap_chars=overlap_chars
    )

    out = []
    for idx, ch_text in enumerate(text_chunks, start=1):
        ch_search = search_chunks[idx - 1] if idx - 1 < len(search_chunks) else ch_text
        out.append({
            "chunk_id": f"{page_rec['doc_id']}_p{page_rec['page_number']:03d}_c{idx:02d}",
            "doc_id": page_rec["doc_id"],
            "title": page_rec["title"],
            "authority": page_rec["authority"],
            "year": page_rec["year"],
            "doc_type": page_rec["doc_type"],
            "language": page_rec["language"],
            "page_number": page_rec["page_number"],
            "chunk_index": idx,
            "article_hint": extract_article_hint(ch_text),
            "char_count": len(ch_text),
            "text": ch_text,
            "search_text": ch_search,
        })
    return out
