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
    layout="centered",
)


@st.cache_resource(show_spinner="Loading multilingual embedding & reranker models...")
def warm_models() -> bool:
    get_model()
    get_reranker()
    return True


st.title("🏦 CBE & AML Bilingual Regulatory RAG")
st.caption(
    "Citation-grounded Arabic & English Q&A over public **CBE, EMLCU, FATF, and FATCA** regulations. "
    "Answers strictly from retrieved passages with exact page citations — refuses when no evidence exists."
)

warm_models()

EXAMPLES = [
    "هل يجوز للبنك تحميل العميل مصاريف في حالة تأخره عن تحديث بياناته؟",
    "How many digits is the Global PIN?",
    "Which IRS form does the FATCA XML Schema v2.0 govern?",
    "What does FATF Recommendation 41 require regarding quantum encryption?",
]

if "question" not in st.session_state:
    st.session_state["question"] = ""

st.markdown("**Try an example:**")
cols = st.columns(2)
for i, ex in enumerate(EXAMPLES):
    if cols[i % 2].button(ex, key=f"ex_{i}", use_container_width=True):
        st.session_state["question"] = ex

question = st.text_area(
    "Ask a regulatory question (Arabic or English):",
    value=st.session_state["question"],
    height=90,
    placeholder="e.g., How many digits is the Global PIN? / ما هي القوائم السلبية؟",
)

col1, col2 = st.columns([2, 1])
authority = col1.selectbox(
    "Filter by Authority (optional):",
    ["ALL", "CBE", "EMLCU", "FATF", "IRS"],
)
ask_clicked = col2.button("Ask", type="primary", use_container_width=True)

if ask_clicked and question.strip():
    auth_filter = None if authority == "ALL" else authority
    with st.spinner("Searching pgvector, reranking, and generating grounded answer..."):
        try:
            result = answer_question(question.strip(), top_k=5, authority=auth_filter)
            resp = result["response"]

            if resp["found"]:
                st.success(f"Grounded Answer (Confidence: {resp['confidence']})")
            else:
                st.warning("No Evidence Found in Corpus")

            st.markdown(f"### Answer\n{resp['answer']}")

            citations = resp.get("citations") or []
            if citations:
                st.markdown("### Citations")
                for c in citations:
                    with st.expander(f"📄 {c['doc_id']} — Page {c['page_number']}", expanded=True):
                        st.markdown(f"> {c['quote']}")
        except Exception as exc:
            st.error(f"Error: {exc}")
