# Architectural Decisions Log

Document every technical choice here: **what** we chose, **why**, **what alternatives** were considered, and **what failed** during experiments.

---

## ADR-001: Bilingual Scope (Arabic + English)
- **Status:** Accepted
- **Context:** Egyptian banking compliance relies on both Arabic regulations (CBE, EMLCU) and English frameworks/guidelines (FATF, FATCA).
- **Decision:** Support both Arabic and English documents and cross-lingual queries.
- **Implications:**
  - Requires Arabic-aware PDF parsing and text normalization (Alef/Teh Marbuta/diacritics).
  - Requires a multilingual embedding model rather than English-only embeddings.
  - Requires Arabic-aware tokenization for BM25 keyword search.

## ADR-002: Vector Storage — PostgreSQL + `pgvector`
- **Status:** Planned (Phase 4)
- **Context:** Need a vector store that also supports rich SQL metadata filtering (year, authority, language, regulation type) and potentially full-text search.
- **Alternatives Considered:** Qdrant, Chroma, FAISS.
- **Decision:** Start with PostgreSQL + `pgvector` to leverage existing SQL/Postgres expertise and keep metadata + vectors in one transactional store.

## ADR-003: PDF Parsing & Quality-Gate Quarantine (`PyMuPDF` + Arabic Quality Check)
- **Status:** Accepted (Phase 2)
- **Context:** Auditing all 29 PDFs showed:
  1. ~26 PDFs extract cleanly via `PyMuPDF`.
  2. 4 files with English filenames actually contain Arabic text (language must be detected from content, not filename).
  3. 3 Arabic PDFs (`ar_cbe_ch17_01`, `ar_cbe_ch17_03`, `ar_cbe_internal_219`) suffer from broken `ToUnicode` font encoding on some or all pages.
- **Decision:** Build an automated text-quality gate (`check_arabic_quality`) that routes clean pages to `data/processed/pages.jsonl` and quarantines broken/empty pages to `data/processed/quarantined_pages.jsonl`.
- **Alternatives Considered:** Stopping immediately to configure Arabic OCR (Tesseract / Vision LLM) for the 3 corrupted files.
- **Future Work:** Run OCR on `quarantined_pages.jsonl` in a later iteration without blocking Phases 3–7.

## ADR-004: Structure-Aware Chunking (`max_chars=900`, `overlap=150`)
- **Status:** Accepted (Phase 3)
- **Context:** Tested two chunk sizes (`900` vs `1600` chars) on Arabic (`ar_aml_law_80` p.10) and English (`en_fatf_digital_id_brief` p.3) pages, splitting on legal articles (`مادة`) and paragraph boundaries rather than fixed character offsets.
- **Experiment Findings:**
  - `1600` chars merged multiple legal articles into one chunk (`1582` chars) and left a `170`-char orphan footnote chunk.
  - `900` chars produced balanced, single-topic chunks (`895` and `739` chars for Articles 9 and 10; `881` and `854` chars for FATF Digital ID).
- **Decision:** Use structure-aware splitting with `max_chars=900` and `overlap_chars=150`, preserving `doc_id`, `authority`, `year`, `language`, `page_number`, and `article_hint` on every chunk.

## ADR-005: Local Multilingual Embeddings (`intfloat/multilingual-e5-small`) vs Cloud Embedding API
- **Status:** Accepted (Phase 4)
- **Context:** Initial ingestion with `gemini-embedding-001` hit Gemini Free Tier daily quota (`1,000` requests/day) after 1,000 of 2,564 chunks, blocking both indexing and query-time search.
- **Decision:** Decouple embeddings from cloud rate limits by using `intfloat/multilingual-e5-small` (`384` dims, `passage:` / `query:` asymmetric prefixes, L2-normalized) locally on CPU, while reserving Gemini LLM for Phase 6 answer generation.
- **Alternatives Considered:** Waiting 3 days for Free Tier daily resets or enabling paid billing for embeddings.

## ADR-006: Retrieval Iteration — Vector → Hybrid (Weighted RRF) → Cross-Encoder Reranking
- **Status:** Accepted (Phase 5)
- **Context:** Measured retrieval on 25 golden answerable questions (`eval/questions.csv`) across 4 iterations:
  - **v1 (Vector-Only):** Doc Recall@5 = `88.0%`, Page Recall@5 = `52.0%`, MRR@5 = `0.3580`.
  - **v2 (Naive Hybrid 50/50 with stopwords):** Dropped to Page Recall@5 = `44.0%`, MRR@5 = `0.2493` because Arabic/English stopwords polluted `ts_rank_cd` keyword scores.
  - **v3 (Clean Hybrid: Stopwords removed + 70/30 Weighted RRF):** Improved to Page Recall@5 = `56.0%`, MRR@5 = `0.4000`.
  - **v4 (Hybrid top-25 + Multilingual Cross-Encoder `mmarco-mMiniLMv2-L12-H384-v1`):** Jumped to **Doc Recall@5 = `96.0%`**, **Page Recall@5 = `72.0%` (+20 pts)**, **MRR@5 = `0.5180` (+44.7% relative)**.
- **Decision:** Adopt v4 (`search_rerank.py`: Hybrid top-25 → Cross-Encoder top-5) as the production retriever.



