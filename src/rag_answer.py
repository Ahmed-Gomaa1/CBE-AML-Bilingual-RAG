import argparse
import json
import os
import sys
import time
from typing import Literal
from dotenv import load_dotenv
from google import genai
from google.genai import errors, types
from pydantic import BaseModel, Field

sys.path.insert(0, os.path.dirname(__file__))
from search_rerank import search_with_rerank

load_dotenv()

LLM_MODELS = ["gemini-3.5-flash-lite", "gemini-3.5-flash", "gemini-4-hydrogen", "gemini-3.8-flash"]

SYSTEM_PROMPT = """You are a strict banking regulatory compliance assistant for Egyptian (CBE, EMLCU) and international (FATF, FATCA) regulations.

STRICT RULES:
1. Answer ONLY using the provided CONTEXT CHUNKS below. Do NOT use outside or pre-trained knowledge.
2. Answer in the SAME language as the user's question (Arabic if the question is Arabic, English if the question is English).
3. Every factual claim MUST be supported by a citation (doc_id, page_number, and a short exact quote from the chunk).
4. If the provided chunks do NOT contain sufficient evidence to answer the question—or if the question asks about a regulation/article/topic not present in the chunks—you MUST set found=false, citations=[], confidence="low", and reply:
   - In Arabic: "لا يوجد دليل كافٍ في المستندات المتاحة للإجابة على هذا السؤال."
   - In English: "No sufficient evidence was found in the provided documents to answer this question."
"""


class Citation(BaseModel):
    doc_id: str = Field(description="Exact doc_id from the context chunk header")
    page_number: int = Field(description="Exact page_number from the context chunk header")
    quote: str = Field(description="Short verbatim supporting snippet from the chunk")


class RagResponse(BaseModel):
    found: bool = Field(description="True only if the context chunks directly answer the question")
    answer: str = Field(description="Concise grounded answer in the question's language, or refusal message")
    citations: list[Citation] = Field(default_factory=list)
    confidence: Literal["high", "medium", "low"]


def format_context(chunks: list[dict]) -> str:
    blocks = []
    for i, c in enumerate(chunks, start=1):
        blocks.append(
            f"[Chunk {i} | doc_id={c['doc_id']} | page_number={c['page_number']} | lang={c['language']}]\n"
            f"{c['text']}"
        )
    return "\n\n---\n\n".join(blocks)


def answer_question(
    question: str, top_k: int = 5, authority: str | None = None
) -> dict:
    t0 = time.time()
    print("[1/2] Retrieving & reranking chunks...", file=sys.stderr, flush=True)
    chunks = search_with_rerank(question, top_k=top_k, authority=authority)
    print(f"      Retrieved {len(chunks)} chunks in {time.time() - t0:.1f}s", file=sys.stderr, flush=True)
    context_str = format_context(chunks)

    client = genai.Client(
        api_key=os.environ["GEMINI_API_KEY"],
        http_options=types.HttpOptions(timeout=30_000),
    )
    user_prompt = f"CONTEXT CHUNKS:\n{context_str}\n\nUSER QUESTION:\n{question}"

    resp = None
    last_err = None
    for attempt in range(2):
        for model_name in LLM_MODELS:
            try:
                t1 = time.time()
                print(f"[2/2] Calling {model_name}...", file=sys.stderr, flush=True)
                resp = client.models.generate_content(
                    model=model_name,
                    contents=user_prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=SYSTEM_PROMPT,
                        temperature=0.0,
                        response_mime_type="application/json",
                        response_schema=RagResponse,
                    ),
                )
                print(f"      Answered by {model_name} in {time.time() - t1:.1f}s", file=sys.stderr, flush=True)
                break
            except Exception as exc:
                last_err = exc
                print(f"      {model_name} failed ({type(exc).__name__}), trying fallback...", file=sys.stderr, flush=True)
                time.sleep(1.5)
                continue
        if resp is not None:
            break
        time.sleep(4)
    if resp is None:
        raise last_err

    parsed = RagResponse.model_validate_json(resp.text)
    return {
        "question": question,
        "response": parsed.model_dump(),
        "retrieved_chunks": [
            {"doc_id": c["doc_id"], "page_number": c["page_number"], "rerank_score": c["rerank_score"]}
            for c in chunks
        ],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ask a grounded regulatory question.")
    parser.add_argument("question", help="Question in Arabic or English")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--authority", default=None)
    args = parser.parse_args()

    result = answer_question(args.question, top_k=args.top_k, authority=args.authority)
    print(json.dumps(result["response"], ensure_ascii=False, indent=2))
