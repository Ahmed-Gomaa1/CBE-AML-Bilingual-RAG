import os
import sys
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

# Bridge Streamlit Cloud Secrets into os.environ for src modules
for key in ("GEMINI_API_KEY", "DATABASE_URL"):
    if key in st.secrets and not os.environ.get(key):
        os.environ[key] = st.secrets[key]

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from rag_answer import answer_question
from search_rerank import get_reranker
from search_vector import get_model

st.set_page_config(
    page_title="CBE & AML Regulatory RAG",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
  .hero {
    background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 100%);
    color: #f8fafc;
    padding: 1.5rem 1.8rem;
    border-radius: 14px;
    margin-bottom: 1.2rem;
    border: 1px solid #334155;
  }
  .hero h1 { margin: 0 0 0.35rem 0; font-size: 1.75rem; font-weight: 700; color: #f8fafc; }
  .hero p { margin: 0; color: #cbd5e1; font-size: 0.96rem; line-height: 1.5; }
  .pill-row { display: flex; gap: 8px; flex-wrap: wrap; margin-top: 0.8rem; }
  .pill {
    background: rgba(56, 189, 248, 0.14);
    color: #7dd3fc;
    border: 1px solid rgba(56, 189, 248, 0.3);
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
  }
  .cite-card {
    background: #f8fafc;
    border-left: 4px solid #0284c7;
    border-radius: 8px;
    padding: 10px 14px;
    margin-top: 8px;
    color: #0f172a;
  }
  .cite-title { font-weight: 700; font-size: 0.86rem; color: #0369a1; margin-bottom: 4px; }
  .cite-quote { font-size: 0.9rem; color: #334155; font-style: italic; line-height: 1.55; }
  .rtl-box { direction: auto; unicode-bidi: plaintext; font-size: 1.02rem; line-height: 1.7; }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading multilingual embedding & reranker models...")
def warm_models() -> bool:
    get_model()
    get_reranker()
    return True


warm_models()

# --- Sidebar: Controls & Live Evaluation Benchmarks ---
with st.sidebar:
    st.markdown("### ⚙️ Search Controls")
    authority = st.selectbox(
        "Filter by Authority",
        ["ALL", "CBE", "EMLCU", "FATF", "IRS"],
        help="Restrict retrieval to a specific regulatory body.",
    )
    top_k = st.slider("Retrieved Chunks (Top-K)", min_value=3, max_value=8, value=5)

    if st.button("🗑️ Clear Conversation", use_container_width=True):
        st.session_state["messages"] = []
        st.rerun()

    st.divider()
    st.markdown("### 📊 Verified Benchmarks")
    c1, c2 = st.columns(2)
    c1.metric("Faithfulness", "100%")
    c2.metric("Refusal Acc.", "100%")
    c3, c4 = st.columns(2)
    c3.metric("Doc Recall@5", "96%")
    c4.metric("Correctness", "80%")

    st.caption(
        "**Stack:** `pgvector` (Neon) · `multilingual-e5-small` · "
        "Weighted RRF Hybrid Search · `mmarco` Cross-Encoder · Gemini + Pydantic"
    )
    st.caption("📚 Corpus: 29 public PDFs · 2,564 chunks (AR + EN)")
    st.markdown(
        "[GitHub Repository](https://github.com/Ahmed-Gomaa1/-CBE-AML-Bilingual-RAG-)"
    )

# --- Hero Header ---
st.markdown(
    """
    <div class="hero">
      <h1>🏦 CBE & AML Bilingual Regulatory RAG</h1>
      <p>
        Citation-grounded Arabic &amp; English Q&amp;A over public <b>Central Bank of Egypt (CBE)</b>,
        <b>EMLCU</b>, <b>FATF</b>, and <b>FATCA</b> regulations. Answers strictly from retrieved
        passages with exact page citations — refuses when no evidence exists.
      </p>
      <div class="pill-row">
        <span class="pill">Arabic + English + Cross-Lingual</span>
        <span class="pill">Hybrid Search + Cross-Encoder Rerank</span>
        <span class="pill">Zero-Hallucination Refusal</span>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- Example Prompts ---
EXAMPLES = [
    ("🇪🇬 مصاريف تحديث البيانات", "هل يجوز للبنك تحميل العميل مصاريف في حالة تأخره عن تحديث بياناته؟"),
    ("🔐 Global PIN (Cross-Lingual)", "How many digits is the Global PIN?"),
    ("🇺🇸 FATCA XML Schema", "Which IRS form does the FATCA XML Schema v2.0 govern?"),
    ("🚫 Out-of-Scope Trap", "What does FATF Recommendation 41 require regarding quantum encryption?"),
]

if "messages" not in st.session_state:
    st.session_state["messages"] = []

st.markdown("**Quick Examples:**")
ex_cols = st.columns(4)
clicked_prompt = None
for idx, (label, full_q) in enumerate(EXAMPLES):
    if ex_cols[idx].button(label, key=f"ex_{idx}", use_container_width=True):
        clicked_prompt = full_q


def render_assistant_payload(payload: dict) -> None:
    resp = payload["response"]
    if resp["found"]:
        st.success(f"Grounded Answer · Confidence: **{resp['confidence'].upper()}**")
    else:
        st.warning("No Sufficient Evidence Found in Corpus")

    st.markdown(f'<div class="rtl-box">{resp["answer"]}</div>', unsafe_allow_html=True)

    citations = resp.get("citations") or []
    if citations:
        st.markdown("**Sources & Page Citations:**")
        for c in citations:
            st.markdown(
                f"""
                <div class="cite-card">
                  <div class="cite-title">📄 {c['doc_id']} — Page {c['page_number']}</div>
                  <div class="cite-quote" dir="auto">"{c['quote']}"</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    retrieved = payload.get("retrieved_chunks") or []
    if retrieved:
        with st.expander("🔍 Inspect Top Retrieved Chunks & Rerank Scores"):
            for i, rc in enumerate(retrieved, start=1):
                st.markdown(
                    f"`#{i}` **{rc['doc_id']}** (Page {rc['page_number']}) — "
                    f"Rerank Score: `{rc['rerank_score']}`"
                )


# --- Render Chat History ---
for msg in st.session_state["messages"]:
    with st.chat_message(msg["role"]):
        if msg["role"] == "user":
            st.markdown(f'<div class="rtl-box">{msg["content"]}</div>', unsafe_allow_html=True)
        else:
            render_assistant_payload(msg["content"])

# --- Chat Input ---
typed_prompt = st.chat_input("Ask a regulatory question in Arabic or English...")
active_prompt = clicked_prompt or typed_prompt

if active_prompt:
    st.session_state["messages"].append({"role": "user", "content": active_prompt})
    with st.chat_message("user"):
        st.markdown(f'<div class="rtl-box">{active_prompt}</div>', unsafe_allow_html=True)

    auth_filter = None if authority == "ALL" else authority
    with st.chat_message("assistant"):
        with st.spinner("Searching pgvector, reranking top-25 → top-K, and verifying citations..."):
            try:
                result = answer_question(active_prompt, top_k=top_k, authority=auth_filter)
                render_assistant_payload(result)
                st.session_state["messages"].append({"role": "assistant", "content": result})
            except Exception as exc:
                st.error(f"Error: {exc}")
