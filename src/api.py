import os
import sys
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

sys.path.insert(0, os.path.dirname(__file__))
from rag_answer import answer_question
from search_rerank import get_reranker
from search_vector import get_model


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Preload embedding & reranker models once on startup so queries stay fast (~1-2s)
    get_model()
    get_reranker()
    yield


app = FastAPI(
    title="CBE & AML Bilingual Regulatory RAG Assistant",
    description="Citation-grounded Arabic & English Q&A over public CBE, EMLCU, FATF, and FATCA regulations.",
    version="1.0.0",
    lifespan=lifespan,
)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=600)
    top_k: int = Field(default=5, ge=1, le=10)
    authority: str | None = Field(default=None, description="Optional filter: CBE, EMLCU, FATF, IRS")


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/api/ask")
def ask_endpoint(req: AskRequest) -> dict:
    auth = req.authority if req.authority and req.authority != "ALL" else None
    try:
        return answer_question(req.question.strip(), top_k=req.top_k, authority=auth)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


UI_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>CBE & AML Regulatory RAG Assistant</title>
  <style>
    :root { --bg: #0f172a; --card: #1e293b; --text: #f8fafc; --muted: #94a3b8; --accent: #38bdf8; --ok: #22c55e; --warn: #f59e0b; }
    * { box-sizing: border-box; font-family: system-ui, -apple-system, Segoe UI, sans-serif; }
    body { margin: 0; background: var(--bg); color: var(--text); min-height: 100vh; display: flex; justify-content: center; padding: 24px 16px; }
    .container { width: 100%; max-width: 820px; }
    h1 { margin: 0 0 6px; font-size: 1.6rem; color: var(--accent); }
    p.sub { margin: 0 0 20px; color: var(--muted); font-size: 0.95rem; }
    .card { background: var(--card); border-radius: 12px; padding: 18px; margin-bottom: 16px; border: 1px solid #334155; }
    .row { display: flex; gap: 10px; flex-wrap: wrap; margin-bottom: 12px; }
    textarea { width: 100%; min-height: 80px; border-radius: 8px; border: 1px solid #475569; background: #0f172a; color: var(--text); padding: 12px; font-size: 1rem; resize: vertical; }
    select, button { border-radius: 8px; padding: 10px 14px; font-size: 0.95rem; border: 1px solid #475569; }
    select { background: #0f172a; color: var(--text); }
    button { background: var(--accent); color: #0f172a; font-weight: 700; cursor: pointer; border: none; }
    button:disabled { opacity: 0.5; cursor: not-allowed; }
    .chips { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 8px; }
    .chip { background: #0f172a; color: var(--muted); border: 1px solid #334155; border-radius: 999px; padding: 6px 12px; font-size: 0.85rem; cursor: pointer; }
    .chip:hover { color: var(--text); border-color: var(--accent); }
    .badge { display: inline-block; padding: 3px 10px; border-radius: 999px; font-size: 0.8rem; font-weight: 700; margin-bottom: 10px; }
    .badge.ok { background: rgba(34,197,94,0.15); color: var(--ok); }
    .badge.no { background: rgba(245,158,11,0.15); color: var(--warn); }
    .answer { font-size: 1.05rem; line-height: 1.65; white-space: pre-wrap; }
    .cite { background: #0f172a; border-left: 3px solid var(--accent); padding: 10px 12px; border-radius: 6px; margin-top: 10px; font-size: 0.9rem; }
    .cite-head { font-weight: 700; color: var(--accent); margin-bottom: 4px; }
    .quote { color: var(--muted); font-style: italic; }
  </style>
</head>
<body>
  <div class="container">
    <h1>CBE & AML Bilingual Regulatory RAG</h1>
    <p class="sub">Ask in Arabic or English — grounded strictly in public CBE, EMLCU, FATF & FATCA regulations with page citations. (<a href="/docs" style="color:#38bdf8;">API Docs</a>)</p>

    <div class="card">
      <textarea id="q" dir="auto" placeholder="Ask a question in Arabic or English..."></textarea>
      <div class="row" style="margin-top:10px; align-items:center;">
        <select id="auth">
          <option value="ALL">All Authorities</option>
          <option value="CBE">CBE (Central Bank of Egypt)</option>
          <option value="EMLCU">EMLCU (AML Unit)</option>
          <option value="FATF">FATF</option>
          <option value="IRS">IRS (FATCA)</option>
        </select>
        <button id="btn" onclick="ask()">Ask</button>
        <span id="status" style="color:#94a3b8; font-size:0.9rem;"></span>
      </div>
      <div class="chips">
        <span class="chip" onclick="setQ(this.innerText)">هل يجوز للبنك تحميل العميل مصاريف في حالة تأخره عن تحديث بياناته؟</span>
        <span class="chip" onclick="setQ(this.innerText)">How many digits is the Global PIN?</span>
        <span class="chip" onclick="setQ(this.innerText)">Which IRS form does the FATCA XML Schema v2.0 govern?</span>
        <span class="chip" onclick="setQ(this.innerText)">What does FATF Recommendation 41 require?</span>
      </div>
    </div>

    <div id="out" class="card" style="display:none;"></div>
  </div>

  <script>
    function setQ(text) { document.getElementById('q').value = text; }
    async function ask() {
      const q = document.getElementById('q').value.trim();
      if (!q) return;
      const btn = document.getElementById('btn');
      const status = document.getElementById('status');
      const out = document.getElementById('out');
      btn.disabled = true; status.innerText = 'Searching & generating...'; out.style.display = 'none';
      try {
        const res = await fetch('/api/ask', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ question: q, authority: document.getElementById('auth').value })
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || 'Request failed');
        const r = data.response;
        const badgeClass = r.found ? 'ok' : 'no';
        const badgeText = r.found ? `Grounded (${r.confidence} confidence)` : 'No Evidence Found';
        let citesHtml = '';
        for (const c of (r.citations || [])) {
          citesHtml += `<div class="cite"><div class="cite-head">${c.doc_id} — Page ${c.page_number}</div><div class="quote" dir="auto">"${c.quote}"</div></div>`;
        }
        out.innerHTML = `<span class="badge ${badgeClass}">${badgeText}</span><div class="answer" dir="auto">${r.answer}</div>${citesHtml}`;
        out.style.display = 'block';
      } catch (e) {
        out.innerHTML = `<span class="badge no">Error</span><div class="answer">${e.message}</div>`;
        out.style.display = 'block';
      } finally {
        btn.disabled = false; status.innerText = '';
      }
    }
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def home() -> str:
    return UI_HTML
