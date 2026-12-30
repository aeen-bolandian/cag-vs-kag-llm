import json
import re
from typing import Dict, List, Optional

from src.llm_client import GeminiClient
from src.optimization.retriever import RetrievedDoc, tokenize


def _heuristic_relevance_score(question: str, doc: RetrievedDoc) -> float:
    q_tokens = set(tokenize(question)) if tokenize(question) else set()
    if not q_tokens:
        return doc.score

    title_tokens = set(tokenize(doc.title))
    body_tokens = set(tokenize(doc.text))

    title_overlap = len(q_tokens & title_tokens) / len(q_tokens)
    body_overlap = len(q_tokens & body_tokens) / len(q_tokens)

    return round(
        0.4 * doc.score + 0.35 * title_overlap + 0.25 * body_overlap, 4
    )


def _parse_scores_json(raw_text: str) -> Dict[str, float]:
    match = re.search(r"\{.*\}", raw_text, flags=re.DOTALL)
    if not match:
        return {}
    try:
        parsed = json.loads(match.group(0))
        return {str(k): float(v) for k, v in parsed.items()}
    except (json.JSONDecodeError, ValueError, TypeError):
        return {}


def rerank_documents(
    question: str,
    candidate_docs: List[RetrievedDoc],
    top_k: int = 3,
    llm_client: Optional[GeminiClient] = None,
) -> List[RetrievedDoc]:
    if not candidate_docs:
        return []

    client = llm_client or GeminiClient()

    docs_block = "\n".join(
        f"- {d.doc_id} | عنوان: {d.title} | متن: {d.text}"
        for d in candidate_docs
    )

    prompt = (
        "به هر یک از اسناد زیر بر اساس میزان ارتباط مستقیم و دقیق آن با پرسش کاربر، "
        "امتیازی بین 0 تا 10 بده.\n"
        "خروجی را فقط به صورت یک آبجکت JSON معتبر با کلید doc_id و مقدار عددی امتیاز برگردان.\n"
        'مثال: {"doc_01": 2.0, "doc_03": 9.5}\n\n'
        f"پرسش: {question.strip()}\n\n"
        f"اسناد نامزد:\n{docs_block}"
    )

    scores_map: Dict[str, float] = {}
    try:
        resp = client.generate(
            prompt=prompt,
            system_instruction="تو یک رتبه‌بند دقیق بازیابی اطلاعات هستی که فقط JSON امتیازها را خروجی می‌دهی.",
        )
        scores_map = _parse_scores_json(resp.text)
    except Exception:
        scores_map = {}

    reranked: List[RetrievedDoc] = []
    for doc in candidate_docs:
        new_score = scores_map.get(doc.doc_id)
        if new_score is None:
            new_score = _heuristic_relevance_score(question, doc)
        reranked.append(
            RetrievedDoc(
                doc_id=doc.doc_id,
                title=doc.title,
                text=doc.text,
                score=round(float(new_score), 4),
            )
        )

    reranked.sort(key=lambda d: d.score, reverse=True)
    return reranked[:top_k]