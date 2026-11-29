# Technical Guide: How Computers Read Text & Core RAG Engineering Concepts

> **Purpose of this guide:** A clear, simple-English, textbook-style reference covering:
> 1. How computers evolved from reading raw bytes to understanding meaning with modern AI models.
> 2. Every core data engineering and technical concept behind **RAG (Retrieval-Augmented Generation)**—from raw documents to vector databases.

---

## High-Level Picture: What a RAG System Actually Is

A RAG system is made of **two separate pipelines**, just like a standard data platform:

```mermaid
flowchart LR
    subgraph Offline["1. Offline Data Pipeline (ETL for Text)"]
        A["Raw Files (PDF, DOCX, HTML)"] --> B["Parse & Clean"]
        B --> C["Split into Chunks + Metadata"]
        C --> D["Create Embeddings (Vectors)"]
        D --> E[("Vector Database")]
    end

    subgraph Online["2. Online Query Pipeline (Serving Layer)"]
        U["User Question"] --> QE["Embed Question"]
        QE --> E
        E --> R["Top-K Relevant Chunks"]
        R --> LLM["LLM Generates Grounded Answer"]
    end
```

* **Offline Pipeline:** Runs in the background whenever documents are added or updated. It turns messy files into searchable vectors.
* **Online Pipeline:** Runs in real time when a user asks a question. It finds the best matching chunks and feeds them to an LLM to write an answer.

---

# Part 1: How Computers Read Text (From Old Methods to Modern AI)

Computers only understand numbers (`0` and `1`). They cannot "read" letters or words directly. Over the last 60 years, engineers built **6 layers of techniques** to turn human text into numbers that computers can compute on.

```mermaid
flowchart TD
    S1["1. Character Encoding (ASCII -> Unicode / UTF-8)"] --> S2["2. Counting Words (One-Hot / Bag-of-Words)"]
    S2 --> S3["3. Word Importance (TF-IDF / BM25)"]
    S3 --> S4["4. Static Word Meaning (Word2Vec / GloVe)"]
    S4 --> S5["5. Subword Splitting (Tokenization: BPE / WordPiece)"]
    S5 --> S6["6. Context Meaning (Transformers + Pooling + Normalization)"]
```

### 1. Character Encoding (`ASCII` → `Unicode / UTF-8`)
* **ASCII (1963):** A small table mapping 128 English characters and symbols to numbers (`'A' = 65`, `'B' = 66`). It could not represent other languages.
* **Unicode & UTF-8:** A universal table giving every character in every language a unique ID (called a **Code Point**).
  * **Normalization (`NFKC`):** Some fonts store special combined characters (called *ligatures* or *presentation forms*, like `ﬁ` instead of `f` + `i`). Running `NFKC` Unicode normalization converts visual variants back into standard characters so search works reliably.

### 2. One-Hot Encoding & Bag-of-Words (`Sparse Vectors`)
Suppose your dictionary has `50,000` unique words. You create a table with `50,000` columns—one column per word:
* `"bank"` = `[1, 0, 0, 0, ..., 0]` (49,999 zeros!)
* `"lender"` = `[0, 1, 0, 0, ..., 0]`

**Why this fails:**
1. **Huge & Sparse:** Mostly zeros, wasting memory.
2. **No Understanding of Meaning:** `"bank"` and `"lender"` share zero columns, so the computer thinks their similarity is `0%`.
3. **No Word Order:** `"dog bites man"` and `"man bites dog"` look identical in Bag-of-Words.

### 3. Statistical Weighting (`TF-IDF` & `BM25`)
Instead of putting `1` for every word, we score how **important** each word is:
* **TF (Term Frequency):** How often does the word appear in *this* document? (More = more relevant).
* **IDF (Inverse Document Frequency):** How rare is the word across *all* documents?
  * Common words like `"the"`, `"is"`, `"and"` appear everywhere → weight near `0`.
  * Rare words like `"Form-8966"` or `"PIN"` appear in only a few pages → very high weight.
* **BM25 (Best Matching 25):** An improved version of TF-IDF that prevents long documents from unfairly beating short documents. **BM25 is still heavily used today** in Hybrid Search!

### 4. Static Word Embeddings (`Word2Vec` / `GloVe` — 2013)
Instead of `50,000` sparse columns, neural networks learned to represent each word as a short list of **300 decimal numbers** (a **Dense Vector**) by looking at which words appear near each other in billions of sentences.
* Words used in similar contexts get similar numbers (`"car"` is close to `"truck"`, far from `"banana"`).
* **Limitation:** Each word gets **only one fixed vector**, no matter how it is used. `"bank"` in *"river bank"* gets the exact same numbers as `"bank"` in *"bank account"*.

### 5. Subword Tokenization (`BPE` / `WordPiece` / `SentencePiece`)
Modern AI models do not split text by spaces alone. First, a **Tokenizer** breaks text into smaller pieces called **Tokens**:
* Common words stay whole (`"payment"` → `1 token`).
* Rare or long words are split into pieces (`"authentication"` → `"authent"` + `"ication"`).
* Non-English languages often split into **2 to 3 tokens per word**, meaning non-English text hits model length limits faster than English!

### 6. Contextual Embeddings (`Transformers + Self-Attention + Pooling`)
This is how modern embedding models work today:

```mermaid
flowchart LR
    T["Input Text"] --> TOK["Tokenizer (Subword IDs)"]
    TOK --> TR["Transformer Layers (Self-Attention)"]
    TR --> M["Matrix of Token Vectors (N x D)"]
    M --> P["Mean Pooling (Average all N vectors)"]
    P --> N["L2 Normalization (Length = 1.0)"]
    N --> V["Single Dense Vector (D floats)"]
```

1. **Self-Attention:** Every token looks at all other tokens in the sentence to understand context. Now `"bank"` near `"deposit"` gets a completely different vector than `"bank"` near `"river"`.
2. **Mean Pooling:** The model averages all token vectors in the passage into **one fixed-size vector** (e.g., `384`, `768`, or `1024` floats), whether the input was 5 words or 200 words.
3. **L2 Normalization:** The vector is scaled so its total length equals `1.0`.

---

# Part 2: Document Parsing & Data Cleaning (Ingestion Stage)

### 1. Why PDFs Are Hard to Parse
A PDF is **not** a structured text file like CSV or JSON. Internally, a PDF is a list of **visual drawing commands** (*"draw glyph X at position x=120, y=450"*). Because of this, you will run into **3 types of PDFs**:

| PDF Type | Looks Normal on Screen? | What Text Extractors Read | Engineering Solution |
| :--- | :---: | :--- | :--- |
| **Clean Text Layer** | Yes | Clean readable text | Standard text extraction + cleaning |
| **Broken Font Map (`ToUnicode`)** | Yes | Garbled characters / gibberish | Detect via quality check, route to OCR |
| **Scanned / Image PDF** | Yes | Empty (`0` characters) | Must run OCR (e.g., Tesseract or Vision LLM) |

### 2. Quality Gate & Quarantine Pattern
Never feed raw extracted text straight into a RAG database. **Garbage In = Hallucination Out.**

```mermaid
flowchart LR
    RAW["Raw PDFs"] --> EXT["Extract Page by Page"]
    EXT --> HF["Strip Repeated Headers & Footers"]
    HF --> QG{"Quality Gate: Enough text? Valid words?"}
    QG -->|Pass| CLEAN["Clean Pages Dataset"]
    QG -->|Fail| QUAR["Quarantine Log (Needs OCR)"]
```

* Just like an error table in an ETL pipeline, failed pages are isolated into a **quarantine file** instead of polluting the search index.
* **Content-Based Language Detection:** Never trust a filename to tell you a file's language or topic—inspect the actual extracted text.

### 3. Provenance (Tracking Where Text Came From)
When extracting a PDF, always store **page-level records** with `doc_id` and `page_number`. If you merge all pages into one `.txt` file, you permanently lose the page number and can never show accurate citations to the user.

### 4. Dual Text Columns (`clean_text` vs `search_text`)
Keep two versions of the text for every record:
* **`clean_text`:** Well-formatted, readable text (whitespace fixed, ligatures normalized) for the **LLM to read and quote**.
* **`search_text`:** Aggressively standardized text (lowercased, punctuation/accents stripped, uniform digits) for **keyword search (BM25)**—similar to normalizing join keys in SQL without changing the display column.

### 5. Boilerplate Stripping
Headers, footers, and page numbers repeat on almost every page. If left in, they add noise to embeddings and confuse keyword search. A standard rule is to detect lines appearing at the top or bottom of **≥ 60% of pages** in a document and remove them.

---

# Part 3: Chunking & Metadata Modeling

### 1. Why We Split Documents Into Chunks
1. **Model Token Limits (Silent Truncation Trap):** Embedding models have a hard input limit (often `512 tokens`). If you send a `3,000`-token page, the model silently cuts off and ignores everything after token `512`.
2. **Search Precision:** A 10-page document covers many topics. A single vector for 10 pages becomes a blurry average. A small, focused chunk (1–2 paragraphs) gives a sharp, accurate vector.
3. **LLM Context & Cost:** Sending only the top 5 relevant chunks instead of entire documents keeps answers fast, cheap, and accurate.

### 2. Fixed-Size vs Structure-Aware Chunking + Overlap
* **Bad (Fixed-Size):** Cutting every `500` characters blindly slices sentences, tables, and rules in half.
* **Good (Structure-Aware):** Split at natural boundaries first (headings, sections, paragraphs), then group small paragraphs up to a target limit (e.g., `800–1,000` characters).
* **Chunk Overlap:** Repeat the last `100–150` characters of Chunk 1 at the start of Chunk 2 so ideas crossing a boundary aren't cut off:

```text
[======== Chunk 1 (~900 chars) ========]
                    [== Overlap (150) ==]
                    [======== Chunk 2 (~900 chars) ========]
```

### 3. Metadata Enrichment
Every chunk should carry structured columns alongside its text (`chunk_id`, `doc_id`, `source`, `year`, `language`, `page_number`, `section_title`). This enables **SQL-style filtering** during search and **exact citations** in the answer.

---

# Part 4: Embeddings & Vector Databases (`pgvector`)

### 1. What a Dense Vector Is & Memory Math
An embedding model converts each chunk into a fixed-length array of floating-point numbers (e.g., `384` or `1024` dimensions).
* Each `float32` takes **4 bytes**.
* A `384`-dimension vector = `384 × 4 = 1,536 bytes` (~1.5 KB per chunk).
* `10,000` chunks = ~15 MB. `10,000,000` chunks = ~15 GB of RAM/disk.

### 2. Asymmetric Retrieval (`passage:` vs `query:`)
In RAG, **documents** (long, detailed paragraphs) and **queries** (short, direct questions) have very different styles.
Many embedding models (such as the E5 family, or cloud APIs with `task_type`) expect you to label them differently:
* When indexing chunks: `"passage: " + chunk_text`
* When searching: `"query: " + user_question`

### 3. Vector Math: L2 Normalization & Distance Metrics
If every vector is **L2-normalized** (`length = 1.0`), all vectors sit on the surface of a unit sphere. Measuring similarity becomes purely about the **angle** between them, ignoring text length:

| Metric | SQL Operator (`pgvector`) | Formula / Meaning | Sort Order |
| :--- | :---: | :--- | :---: |
| **Cosine Distance** | `<=>` | $1 - \cos(\theta)$ (0 = identical, 2 = opposite) | `ASC` (smallest first) |
| **Euclidean (L2)** | `<->` | Straight-line distance between vector tips | `ASC` (smallest first) |
| **Inner Product** | `<#>` | Negative dot product `-(A · B)` | `ASC` (most negative = closest) |

In SQL, we convert Cosine Distance back to a human-readable similarity score (`0` to `1`) using:
`1 - (embedding <=> query_vector) AS similarity`

### 4. Database Schema (`pgvector` Table)
```mermaid
erDiagram
    CHUNKS {
        text chunk_id PK
        text doc_id
        text source
        int year
        text language
        int page_number
        text clean_text
        text search_text
        vector_384 embedding
    }
```

### 5. Exact Search vs Approximate Nearest Neighbor (ANN) Indexes
* **Exact Search (Sequential Scan):** Compares the query vector against every single row. **100% accuracy**, no index needed. Very fast (under ~15ms) for up to ~50,000 rows.
* **ANN Indexes (For 100k–100M+ rows):** Trade 1–2% accuracy for 50–100x speed:
  1. **IVFFlat:** Groups vectors into `K` clusters (buckets). At query time, only searches the closest few buckets. Faster to build, less RAM, slightly lower recall.
  2. **HNSW (Hierarchical Navigable Small World):** Builds a multi-layer proximity graph—top layers make long jumps across the vector space, bottom layers walk to exact neighbors:

```mermaid
flowchart TD
    L2["Layer 2 (Expressways): Long jumps across space"] --> L1["Layer 1 (Main Roads): Medium-range hops"]
    L1 --> L0["Layer 0 (Local Streets): Exact nearest neighbors"]
```

### 6. The Filtering Trap (`Pre-filtering` vs `Post-filtering`)
When combining SQL filters with vector search:
```sql
SELECT chunk_id, clean_text
FROM chunks
WHERE year = 2026 AND language = 'en'
ORDER BY embedding <=> $query_vec
LIMIT 5;
```
* If an ANN index runs **first** (post-filtering), it might grab the top 20 global matches, then apply `WHERE year = 2026`—leaving only 1 surviving row instead of 5!
* Solutions: Use **Exact Scan** for small/medium datasets (filters first, 100% accurate), or enable iterative index scans (`hnsw.iterative_scan`) in newer `pgvector` versions.

### 7. Production Pipeline Rules for Embeddings
1. **Batching:** Encode chunks in batches (e.g., `64` at a time) for CPU/GPU parallelism, and insert in batches (`execute_values`) to avoid thousands of network round-trips.
2. **Idempotency:** Use `ON CONFLICT (chunk_id) DO NOTHING` and skip already-indexed IDs so failed jobs resume cleanly without duplicates.
3. **Model Lock-In:** Vectors from two different models live in completely different coordinate systems. If you switch embedding models, you **must** re-embed and replace the entire table.

---

# Quick Self-Check (Test Your Understanding)

1. Why do `One-Hot` and `Bag-of-Words` fail to match `"bank"` and `"financial institution"`?
2. Why is **BM25** still useful even though we have modern Transformer embeddings?
3. What is the difference between a **broken `ToUnicode` PDF** and a **scanned PDF**?
4. Why do we keep both `clean_text` and `search_text`?
5. What happens if you pass a `2,000`-token chunk into a `512`-token embedding model?
6. Why must you use the **exact same embedding model** for both indexing chunks and embedding user queries?
7. What is the difference between **Exact Scan**, **IVFFlat**, and **HNSW**?
