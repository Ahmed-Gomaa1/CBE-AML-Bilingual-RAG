import csv
import os
import sys
import time
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel

sys.path.insert(0, os.path.dirname(__file__))
from rag_answer import answer_question

load_dotenv(r"D:\cbe-aml-rag\.env")

QUESTIONS_PATH = r"D:\cbe-aml-rag\eval\questions.csv"
OUT_CSV = r"D:\cbe-aml-rag\eval\eval_results.csv"
JUDGE_MODELS = ["gemini-3.5-flash-lite", "gemini-4-hydrogen", "gemini-3.8-flash"]


class JudgeVerdict(BaseModel):
    correct: bool
    faithful: bool
    reason: str


def judge_answer(
    client: genai.Client,
    question: str,
    expected: str,
    actual: str,
    answerable: bool,
) -> JudgeVerdict:
    prompt = (
        f"Question: {question}\n"
        f"Answerable in corpus: {answerable}\n"
        f"Expected Answer: {expected}\n"
        f"Actual System Answer: {actual}\n\n"
        "Evaluate:\n"
        "- correct: True if Actual conveys the same key facts as Expected (or correctly refuses when Answerable=False).\n"
        "- faithful: True if Actual does not invent unsupported facts or hallucinate.\n"
        "- reason: Short 1-sentence explanation."
    )
    for model_name in JUDGE_MODELS:
        try:
            resp = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0.0,
                    response_mime_type="application/json",
                    response_schema=JudgeVerdict,
                ),
            )
            return JudgeVerdict.model_validate_json(resp.text)
        except Exception:
            time.sleep(1)
            continue
    return JudgeVerdict(correct=False, faithful=False, reason="Judge API failed")


def main() -> None:
    with open(QUESTIONS_PATH, encoding="utf-8-sig") as f:
        questions = list(csv.DictReader(f))

    client = genai.Client(
        api_key=os.environ["GEMINI_API_KEY"],
        http_options=types.HttpOptions(timeout=30_000),
    )

    ans_total = 0
    ans_found = 0
    ans_doc_cited = 0
    ans_page_cited = 0
    ans_correct = 0
    ans_faithful = 0

    unans_total = 0
    unans_refused = 0

    records = []
    print(f"Running End-to-End Evaluation on {len(questions)} questions...\n")

    for q in questions:
        qid = q["id"]
        is_answerable = q["answerable"].lower() == "true"
        target_doc = q["doc_id"].strip()
        target_page = int(q["page_number"]) if q["page_number"].strip() else None

        res = answer_question(q["question"], top_k=5)
        rag = res["response"]
        found = rag["found"]
        actual_answer = rag["answer"]
        citations = rag["citations"]

        cited_docs = {c["doc_id"] for c in citations}
        cited_pages = {(c["doc_id"], c["page_number"]) for c in citations}

        doc_ok = (target_doc in cited_docs) if is_answerable else (len(citations) == 0)
        page_ok = ((target_doc, target_page) in cited_pages) if is_answerable else (len(citations) == 0)

        verdict = judge_answer(client, q["question"], q["expected_answer"], actual_answer, is_answerable)

        if is_answerable:
            ans_total += 1
            if found:
                ans_found += 1
            if doc_ok:
                ans_doc_cited += 1
            if page_ok:
                ans_page_cited += 1
            if verdict.correct:
                ans_correct += 1
            if verdict.faithful:
                ans_faithful += 1
            tag = "OK  " if verdict.correct else "FAIL"
        else:
            unans_total += 1
            if not found:
                unans_refused += 1
            tag = "REFUSED" if not found else "HALLUC!"

        print(
            f"{qid} [{q['language']}] {tag:7s} | found={str(found):5s} "
            f"| doc_cite={str(doc_ok):5s} | page_cite={str(page_ok):5s} "
            f"| correct={str(verdict.correct):5s} | {verdict.reason[:65]}"
        )

        records.append({
            "id": qid,
            "language": q["language"],
            "answerable": is_answerable,
            "found": found,
            "doc_cited": doc_ok,
            "page_cited": page_ok,
            "correct": verdict.correct,
            "faithful": verdict.faithful,
            "judge_reason": verdict.reason,
            "question": q["question"],
            "expected_answer": q["expected_answer"],
            "actual_answer": actual_answer,
            "citations": "; ".join(f"{c['doc_id']} p.{c['page_number']}" for c in citations),
        })

    with open(OUT_CSV, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)

    print("\n================ E2E EVALUATION SUMMARY ================")
    print(f"Answerable Questions ({ans_total}):")
    print(f"  Found Rate         : {ans_found}/{ans_total} ({ans_found / ans_total * 100:.1f}%)")
    print(f"  Answer Correctness : {ans_correct}/{ans_total} ({ans_correct / ans_total * 100:.1f}%)")
    print(f"  Faithfulness       : {ans_faithful}/{ans_total} ({ans_faithful / ans_total * 100:.1f}%)")
    print(f"  Doc Citation Rate  : {ans_doc_cited}/{ans_total} ({ans_doc_cited / ans_total * 100:.1f}%)")
    print(f"  Page Citation Rate : {ans_page_cited}/{ans_total} ({ans_page_cited / ans_total * 100:.1f}%)")
    print(f"Unanswerable Questions ({unans_total}):")
    print(f"  Refusal Accuracy   : {unans_refused}/{unans_total} ({unans_refused / unans_total * 100:.1f}%)")
    print(f"\nDetailed CSV saved to: {OUT_CSV}")


if __name__ == "__main__":
    main()
