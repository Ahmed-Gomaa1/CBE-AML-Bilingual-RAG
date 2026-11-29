# CBE & AML Bilingual Regulatory RAG Assistant (AR + EN)

An end-to-end, citation-grounded Retrieval-Augmented Generation (RAG) system for **Central Bank of Egypt (CBE)**, **Egyptian Money Laundering Combating Unit (EMLCU)**, **FATF**, and **FATCA** public regulations in **Arabic and English**.

Built with a **Data Engineering-first** mindset: automated PDF quality gating & quarantine, dual-column Arabic normalization, structure-aware chunking, `pgvector` hybrid retrieval + cross-encoder reranking, Pydantic structured citations, and end-to-end evaluation from Day 1.

---

## Architecture

```mermaid
flowchart LR
    subgraph Offline["Offline ETL Pipeline"]
        A["29 Public PDFs (AR + EN, 883 pages)"] --> B["PyMuPDF + Quality Gate"]
        B -->|806 clean pages| C["Structure-Aware Chunker (900 chars, 150 overlap)"]
        B -->|77 corrupt/empty| Q["quarantined_pages.jsonl"]
        C --> D["2,564 Chunks + Metadata"]
        D --> E["intfloat/multilingual-e5-small (384d)"]
        E --> F[("Neon PostgreSQL + pgvector")]
    end

    subgraph Online["Online Query Pipeline"]
        U["User Question (AR / EN)"] --> H["Hybrid Search (Vector + Keyword Weighted RRF, top-25)"]
        H --> RR["Cross-Encoder Reranker (mmarco-mMiniLMv2, top-5)"]
        RR --> LLM["Gemini LLM + Pydantic Structured Output"]
        LLM --> OUT["Grounded Answer + doc_id + page_number + Quote (or Refusal)"]
    end
```

---

## Evaluation Results (30 Golden Questions: AR, EN, Cross-Lingual & Unanswerable)

### 1. Retrieval Progression (`eval/questions.csv` — 25 Answerable Questions)

| Iteration | Strategy | Doc Recall@5 | Page Recall@5 | MRR@5 | Key Finding |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **v1** | Vector-Only (`multilingual-e5-small`) | 88.0% (22/25) | 52.0% (13/25) | 0.3580 | Strong doc recall; missed exact legal terms |
| **v2** | Naive Hybrid (50/50 RRF + stopwords) | 72.0% (18/25) | 44.0% (11/25) | 0.2493 | Arabic/English stopwords polluted keyword rank |
| **v3** | Clean Hybrid (Stopwords removed + 70/30 RRF) | 80.0% (20/25) | 56.0% (14/25) | 0.4000 | +4 pts Page Recall, +11.7% MRR |
| **v4** | **Hybrid top-25 + Cross-Encoder Reranker** | **96.0% (24/25)** | **72.0% (18/25)** | **0.5180** | **+20 pts Page Recall, +44.7% MRR vs Baseline** |

### 2. End-to-End RAG Evaluation (`src/eval_e2e.py` — 30 Questions)

| Metric | Score | Notes |
| :--- | :---: | :--- |
| **Answer Correctness** | **80.0%** (20/25) | Bilingual AR, EN, and Cross-Lingual queries |
| **Faithfulness (No Hallucination)** | **100.0%** (25/25) | Strictly grounded in retrieved chunks |
| **Refusal Accuracy (Unanswerable)** | **100.0%** (5/5) | Correctly refused Basel III LCR, VAT, Pub 5118, EU MiCA, FATF Rec 41 |
| **Found Rate** | **84.0%** (21/25) | Refused rather than guessed when retrieval missed |
| **Exact Doc Citation Rate** | **64.0%** (16/25) | 4 additional correct answers cited equivalent alternate editions in corpus |

---

## Project Structure
```text
cbe-aml-rag/
├── data/
│   ├── raw/ar/ & en/           # 29 public regulatory PDFs (gitignored)
│   ├── processed/              # pages.jsonl, quarantined_pages.jsonl, chunks.jsonl
│   └── documents_manifest.csv  # Source catalog
├── docs/
│   └── rag_course_notes.md     # Technical study guide
├── eval/
│   ├── questions.csv           # 30 golden Q&A pairs (AR, EN, cross-lingual, unanswerable)
│   └── eval_results.csv        # Full per-question E2E evaluation output
├── src/
│   ├── audit_pdfs.py           # Corpus-wide PDF text/encoding audit
│   ├── clean_arabic.py         # Quality gate, Unicode NFKC, Arabic normalization, header stripping
│   ├── ingest.py               # PDF -> pages.jsonl + quarantined_pages.jsonl
│   ├── chunker.py              # Structure-aware legal article/paragraph chunker
│   ├── build_chunks.py         # pages.jsonl -> chunks.jsonl
│   ├── db_setup.py             # Neon Postgres + pgvector DDL
│   ├── embed_store.py          # Idempotent batch embedding & upsert (multilingual-e5-small)
│   ├── search_vector.py        # Cosine similarity search
│   ├── search_hybrid.py        # Stopword-filtered Weighted RRF (Vector + Postgres FTS)
│   ├── search_rerank.py        # Multilingual Cross-Encoder reranking
│   ├── eval_retrieval.py       # Retrieval benchmark (Recall@5, MRR@5)
│   ├── rag_answer.py           # Grounded Gemini + Pydantic JSON generation with citations
│   └── eval_e2e.py             # End-to-end LLM-as-a-Judge evaluation
├── DECISIONS.md                # Architectural Decision Records (ADR-001 to ADR-006)
└── README.md
```

---

## Quick Start
```powershell
# 1. Configure .env (see .env.example)
# 2. Run ingestion & chunking
.\.venv\Scripts\python.exe src\ingest.py
.\.venv\Scripts\python.exe src\build_chunks.py

# 3. Setup pgvector & embed chunks
.\.venv\Scripts\python.exe src\db_setup.py
.\.venv\Scripts\python.exe src\embed_store.py

# 4. Ask a question (AR or EN)
.\.venv\Scripts\python.exe src\rag_answer.py "How many digits is the Global PIN?"

# 5. Run benchmarks
.\.venv\Scripts\python.exe src\eval_retrieval.py --mode rerank --top-k 5
.\.venv\Scripts\python.exe src\eval_e2e.py
```

## Phases Checklist
- [x] **Phase 1:** Collect 29 public AR/EN documents + build `documents_manifest.csv` & 30 `eval/questions.csv`
- [x] **Phase 2:** PDF parsing, Arabic quality gate & quarantine, dual-text normalization
- [x] **Phase 3:** Structure-aware chunking (`900` chars, `150` overlap) + metadata enrichment
- [x] **Phase 4:** Local multilingual embeddings (`multilingual-e5-small`) + Neon `pgvector`
- [x] **Phase 5:** Retrieval iteration (Vector → Clean Hybrid RRF → Cross-Encoder Reranking)
- [x] **Phase 6:** Citation-grounded Gemini + Pydantic structured JSON + refusal handling
- [x] **Phase 7:** Full 30-question E2E evaluation (`100%` Faithfulness, `100%` Refusal, `80%` Correctness)
- [ ] **Phase 8:** FastAPI / Web UI + Deploy on Hugging Face Spaces
- [ ] **Phase 9:** Push to GitHub & add to CV
