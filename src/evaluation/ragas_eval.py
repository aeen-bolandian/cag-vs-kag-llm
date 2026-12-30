from dataclasses import dataclass
from typing import Dict, List, Optional

from src.evaluation.metrics import normalize_answer
from src.llm_client import GeminiClient


@dataclass
class RagasScores:
    faithfulness: float
    context_recall: float
    answer_relevancy: float


def compute_context_recall(
    retrieved_contexts: List[str],
    supporting_evidence: List[str],
) -> float:
    if not supporting_evidence:
        return 1.0
    if not retrieved_contexts:
        return 0.0

    joined_context = normalize_answer(" ".join(retrieved_contexts))
    context_tokens = set(joined_context.split())

    stopwords = {
        "است",
        "در",
        "به",
        "از",
        "با",
        "که",
        "را",
        "این",
        "آن",
        "و",
        "یا",
        "شده",
        "شد",
        "می",
        "شود",
        "های",
        "بود",
        "دارد",
        "کرده",
        "دهند",
        "دارند",
        "برای",
        "یک",
    }

    covered = 0
    for ev in supporting_evidence:
        ev_tokens = set(normalize_answer(ev).split())
        ev_keywords = {
            t for t in ev_tokens if len(t) > 1 and t not in stopwords
        }
        if not ev_keywords:
            continue
        overlap_ratio = len(ev_keywords & context_tokens) / len(ev_keywords)
        if overlap_ratio >= 0.45:
            covered += 1

    return round(covered / len(supporting_evidence), 4)


def compute_faithfulness_heuristic(
    answer: str, retrieved_contexts: List[str]
) -> float:
    ans_norm = normalize_answer(answer)
    if not ans_norm:
        return 0.0

    if "اطلاعات کافی" in ans_norm:
        return 1.0
    if not retrieved_contexts:
        return 0.0

    ctx_tokens = set(
        normalize_answer(" ".join(retrieved_contexts)).split()
    )

    stopwords = {
        "است",
        "در",
        "به",
        "از",
        "با",
        "که",
        "را",
        "این",
        "آن",
        "و",
        "یا",
        "بله",
        "خیر",
        "شده",
        "می",
        "شود",
        "های",
        "شرکت",
    }

    ans_tokens = [
        t for t in ans_norm.split() if len(t) > 1 and t not in stopwords
    ]
    if not ans_tokens:
        return 1.0

    supported = sum(1 for t in ans_tokens if t in ctx_tokens)
    return round(supported / len(ans_tokens), 4)


def compute_answer_relevancy_heuristic(question: str, answer: str) -> float:
    ans_norm = normalize_answer(answer)
    if not ans_norm:
        return 0.0

    if "اطلاعات کافی" in ans_norm:
        return 1.0

    q_tokens = set(normalize_answer(question).split())
    a_tokens = set(ans_norm.split())
    if not q_tokens:
        return 0.0

    overlap = len(q_tokens & a_tokens) / len(q_tokens)
    return round(min(1.0, 0.5 + overlap), 4)


def evaluate_ragas_style(
    question: str,
    answer: str,
    retrieved_contexts: List[str],
    supporting_evidence: List[str],
    llm_client: Optional[GeminiClient] = None,
    use_llm_judge: bool = False,
) -> RagasScores:
    recall = compute_context_recall(retrieved_contexts, supporting_evidence)
    faithfulness = compute_faithfulness_heuristic(answer, retrieved_contexts)
    relevancy = compute_answer_relevancy_heuristic(question, answer)

    if use_llm_judge and llm_client is not None and retrieved_contexts:
        prompt = (
            "به عنوان داور ارزیابی RAGAS، وفاداری پاسخ به زمینۀ زیر را با یک عدد بین 0.0 تا 1.0 امتیاز بده "
            "(1.0 یعنی تمام ادعاهای پاسخ کاملاً در زمینه وجود دارد و 0.0 یعنی توهم).\n"
            "فقط یک عدد اعشاری بنویس.\n\n"
            f"زمینه: {' | '.join(retrieved_contexts)}\n"
            f"پاسخ: {answer}\n"
            "امتیاز:"
        )
        try:
            resp = llm_client.generate(prompt=prompt)
            val = float(resp.text.strip().split()[0])
            if 0.0 <= val <= 1.0:
                faithfulness = round(val, 4)
        except Exception:
            pass

    return RagasScores(
        faithfulness=faithfulness,
        context_recall=recall,
        answer_relevancy=relevancy,
    )