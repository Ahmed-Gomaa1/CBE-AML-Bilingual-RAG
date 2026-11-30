# CBE & AML Bilingual Regulatory RAG Assistant (Arabic + English)

[![CI](https://github.com/Ahmed-Gomaa1/-CBE-AML-Bilingual-RAG-/actions/workflows/ci.yml/badge.svg)](https://github.com/Ahmed-Gomaa1/-CBE-AML-Bilingual-RAG-/actions/workflows/ci.yml)
[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://cbe-aml-bilingual-rag.streamlit.app/)

**Live Demo:** [CBE & AML Regulatory RAG · Streamlit](https://cbe-aml-bilingual-rag.streamlit.app/)

A production-style, citation-grounded **Retrieval-Augmented Generation (RAG)** system for **Central Bank of Egypt (CBE)**, **Egyptian Money Laundering Combating Unit (EMLCU)**, **FATF**, and **FATCA** public regulations.

Built with a **Data Engineering-first** architecture: automated PDF text-quality gating & quarantine, dual-column Arabic normalization, structure-aware legal chunking, `pgvector` hybrid retrieval + cross-encoder reranking, Pydantic structured citations, and end-to-end evaluation.

---

## Key Highlights
* **Bilingual & Cross-Lingual:** Supports Arabic, English, and cross-lingual queries (e.g., English question → Arabic CBE regulation with verbatim quote & page number).
* **Zero-Hallucination Refusal:** Strictly grounded in retrieved passages; explicitly refuses out-of-scope or adversarial questions (`100%` Refusal Accuracy on `5/5` traps).
* **Measured Retrieval Gains:** Iterated from Vector-Only → Stopword-Filtered Weighted RRF Hybrid → Multilingual Cross-Encoder Reranking, lifting **Page Recall@5 from 52% to 72% (+20 pts)** and **MRR@5 by +44.7%**.

---

## Regulatory Scope & Topics Covered

The knowledge base covers **publicly published** banking and financial compliance regulations across three core domains (29 documents, 883 pages):

1. **Egyptian AML/CFT & Customer Due Diligence (CBE & EMLCU)**
   * Anti-Money Laundering Law & Executive Regulations
   * Customer Due Diligence (CDD / KYC) for banks and periodic customer data updates
   * Beneficial Ownership (UBO) identification guidelines
   * Politically Exposed Persons (PEPs) and Negative / Sanctions Lists
   * AML/CFT controls for money exchange companies and remittance providers

2. **Digital Banking, Payments & Financial Inclusion (CBE & EMLCU)**
   * Electronic KYC (E-KYC) & Digital Financial Identity (DFI / Global PIN) rules
   * CDD procedures for Mobile Payments, Prepaid Cards, and Financial Inclusion products
   * Agent Banking regulations
   * Governance and Internal Control frameworks for Payment Service Providers (PSPs) and Payment System Operators (PSOs)

3. **International AML/CFT & Tax Compliance Standards (FATF & IRS FATCA)**
   * FATF 40 Recommendations
   * FATF Risk-Based Approach (RBA) guidance for effective supervision and enforcement
   * FATF Guidance on Digital Identity
   * FATCA XML Schema v2.0 reporting rules (Form 8966) and Intergovernmental Agreements (IGAs)

---

## Architecture

```mermaid
flowchart LR
    subgraph Offline["Offline Data Pipeline"]
        A["29 Public PDFs (AR + EN, 883 pages)"] --> B["PyMuPDF + Arabic Quality Gate"]
        B -->|806 clean pages| C["Structure-Aware Chunker (900 chars, 150 overlap)"]
        B -->|77 corrupt/empty| Q["Quarantine Log (for OCR)"]
        C --> D["2,564 Chunks + Metadata"]
        D --> E["intfloat/multilingual-e5-small (384d)"]
        E --> F[("Neon PostgreSQL + pgvector")]
    end

    subgraph Online["Online Query Pipeline"]
        U["User Question (AR / EN)"] --> H["Weighted RRF Hybrid Search (top-25)"]
        H --> RR["Cross-Encoder Reranker (top-5)"]
        RR --> LLM["Gemini LLM + Pydantic JSON Schema"]
        LLM --> OUT["Grounded Answer + doc_id + Page + Quote"]
    end
```

---

## Evaluation Benchmarks (30 Golden Questions)

### 1. Retrieval Progression (`eval/questions.csv` — 25 Answerable Questions)

| Iteration | Strategy | Doc Recall@5 | Page Recall@5 | MRR@5 | Key Finding |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **v1** | Vector-Only (`multilingual-e5-small`) | 88.0% (22/25) | 52.0% (13/25) | 0.3580 | Strong doc recall; missed exact legal terms |
| **v2** | Naive Hybrid (50/50 RRF + stopwords) | 72.0% (18/25) | 44.0% (11/25) | 0.2493 | Arabic/English stopwords polluted keyword rank |
| **v3** | Clean Hybrid (No stopwords + 70/30 RRF) | 80.0% (20/25) | 56.0% (14/25) | 0.4000 | +4 pts Page Recall, +11.7% MRR |
| **v4** | **Hybrid top-25 + Cross-Encoder Reranker** | **96.0% (24/25)** | **72.0% (18/25)** | **0.5180** | **+20 pts Page Recall, +44.7% MRR vs Baseline** |
| **v5** | v4 + Metadata-Prepended Contextual Embedding | 96.0% (24/25) | 72.0% (18/25) | 0.5033 | Fixed cross-lingual `Q22`; slight MRR drop (-0.015) from repeated doc titles |

### 2. End-to-End RAG Evaluation (`eval/eval_results.csv` — 30 Questions)

| Metric | Score | Notes |
| :--- | :---: | :--- |
| **Faithfulness (No Hallucination)** | **100.0%** (25/25) | Strictly grounded in retrieved context |
| **Refusal Accuracy (Unanswerable)** | **100.0%** (5/5) | Refused Basel III LCR, VAT, Pub 5118, EU MiCA, FATF Rec 41 |
| **Answer Correctness** | **80.0%** (20/25) | Bilingual AR, EN, and Cross-Lingual queries |
| **Found Rate** | **84.0%** (21/25) | Refused rather than guessed when retrieval missed |

---

## Tech Stack
* **Database & Vector Search:** PostgreSQL + `pgvector` (Neon), Postgres Full-Text Search (`ts_rank_cd`)
* **Embeddings & Reranking:** `intfloat/multilingual-e5-small` (384d), `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`
* **LLM & Structured Output:** Google Gemini (`google-genai` SDK) + Pydantic schema validation
* **Serving & UI:** Streamlit (`app.py`), FastAPI (`src/api.py`), Docker (`Dockerfile`)

---

## Repository Structure
```text
├── app.py                      # Streamlit web UI (deployed on Streamlit Community Cloud)
├── Dockerfile                  # Container image for FastAPI serving
├── requirements.txt            # Python dependencies
├── data/
│   └── documents_manifest.csv  # Catalog of the 29 public regulatory PDFs
├── eval/
│   ├── questions.csv           # 30 golden Q&A pairs (AR, EN, cross-lingual, unanswerable)
│   └── eval_results.csv        # Per-question E2E evaluation results
├── tests/
│   ├── test_clean_arabic.py    # Unit tests for Arabic normalization, quality gate & headers
│   └── test_chunker.py         # Unit tests for structure-aware chunking & metadata
├── .github/workflows/ci.yml    # GitHub Actions CI running pytest on push/PR
└── src/
    ├── clean_arabic.py         # Arabic quality gate, NFKC, normalization, header stripping
    ├── ingest.py               # PDF -> cleaned pages.jsonl + quarantined_pages.jsonl
    ├── chunker.py              # Structure-aware legal article/paragraph chunker
    ├── build_chunks.py         # pages.jsonl -> chunks.jsonl
    ├── db_setup.py             # PostgreSQL + pgvector DDL
    ├── embed_store.py          # Idempotent batch embedding & upsert
    ├── search_vector.py        # Cosine similarity search
    ├── search_hybrid.py        # Stopword-filtered Weighted RRF (Vector + Keyword)
    ├── search_rerank.py        # Multilingual Cross-Encoder reranking
    ├── rag_answer.py           # Grounded Gemini + Pydantic citation generator
    ├── eval_retrieval.py       # Retrieval benchmark (Recall@5, MRR@5)
    ├── eval_e2e.py             # End-to-end LLM-as-a-Judge evaluation
    └── api.py                  # FastAPI REST API + Swagger UI
```

---

## Run Locally
```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Configure environment variables (.env)
# GEMINI_API_KEY=...
# DATABASE_URL=postgresql://...

# 3. Run Streamlit UI
streamlit run app.py

# Or run FastAPI server
uvicorn src.api:app --host 127.0.0.1 --port 7860
```
