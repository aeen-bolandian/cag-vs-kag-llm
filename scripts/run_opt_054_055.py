import json
from typing import Any, Dict, List

from src.config import BASE_DIR
from src.llm_client import GeminiClient
from src.optimization.adaptive import AdaptiveRAGPipeline
from src.optimization.compression import compress_context
from src.optimization.reranker import rerank_documents
from src.optimization.retriever import SimpleDocumentRetriever


def run_compression_experiment(
    llm: GeminiClient, retriever: SimpleDocumentRetriever
) -> List[Dict[str, Any]]:
    questions = [
        "سامانۀ آوا با چه زبانی توسعه داده می‌شود؟",
        "مدیر تیم هوش مصنوعی کیست و چه وظیفه‌ای دارد؟",
        "تمامی محصولات نرم‌افزاری آریا پیش از انتشار چطور بررسی می‌شوند؟",
    ]

    rows: List[Dict[str, Any]] = []

    for q in questions:
        initial = retriever.retrieve(q, top_k=6)
        top3 = rerank_documents(q, initial, top_k=3, llm_client=llm)
        comp = compress_context(
            q, top3, llm_client=llm, use_abstractive=True
        )

        print(f"\n[فشرده‌سازی] پرسش: {q}")
        print(
            f"  توکن قبل={comp.original_tokens_est} | "
            f"استخراجی={comp.extractive_tokens_est} | "
            f"چکیده‌ای={comp.abstractive_tokens_est}"
        )
        print(f"  متن استخراجی: {comp.extractive_text}")
        print(f"  متن چکیده‌ای: {comp.abstractive_text}")

        rows.append(
            {
                "question": q,
                "original_tokens_est": comp.original_tokens_est,
                "extractive_tokens_est": comp.extractive_tokens_est,
                "abstractive_tokens_est": comp.abstractive_tokens_est,
                "extractive_text": comp.extractive_text,
                "abstractive_text": comp.abstractive_text,
            }
        )

    return rows


def run_adaptive_experiment(llm: GeminiClient) -> List[Dict[str, Any]]:
    pipeline = AdaptiveRAGPipeline(llm_client=llm)

    cases = [
        ("سلام", "simple"),
        ("شرکت آریا در چه سالی تأسیس شده است؟", "factual"),
        (
            "مدیر تیم توسعه‌دهندۀ آوا در کدام دانشگاه تحصیل کرده است؟",
            "multi_hop",
        ),
        ("تعداد کارمندان شعبۀ اصفهان چند نفر است؟", "out_of_knowledge"),
    ]

    rows: List[Dict[str, Any]] = []

    for q, expected_type in cases:
        res = pipeline.answer_with_meta(q)

        print(f"\n[مسیریاب تطبیقی] ({expected_type}) پرسش: {q}")
        print(
            f"  مسیر انتخاب‌شده: {res.route} | "
            f"اصلاح‌شده: {res.revised_query} | "
            f"خودداری: {res.abstained}"
        )
        print(f"  پاسخ: {res.answer}")
        print(f"  شواهد: {res.evidence_used}")

        rows.append(
            {
                "question": q,
                "expected_type": expected_type,
                "route": res.route,
                "revised_query": res.revised_query,
                "abstained": res.abstained,
                "evidence_used": res.evidence_used,
                "answer": res.answer,
                "latency_sec": res.latency_sec,
                "input_tokens": res.input_tokens,
            }
        )

    return rows


def main() -> None:
    llm = GeminiClient()
    retriever = SimpleDocumentRetriever()

    comp_rows = run_compression_experiment(llm, retriever)
    adaptive_rows = run_adaptive_experiment(llm)

    out_path = BASE_DIR / "results" / "opt_054_055_results.json"
    out_path.parent.mkdir(exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {"compression": comp_rows, "adaptive": adaptive_rows},
            f,
            ensure_ascii=False,
            indent=2,
        )

    print(f"\nنتایج در {out_path} ذخیره شد.")


if __name__ == "__main__":
    main()