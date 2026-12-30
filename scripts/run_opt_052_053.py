import json
from typing import Any, Dict, List

from src.config import BASE_DIR
from src.llm_client import GeminiClient
from src.optimization.multi_query import multi_query_retrieve_with_stats
from src.optimization.reranker import rerank_documents
from src.optimization.retriever import SimpleDocumentRetriever

EVAL_CASES: List[Dict[str, str]] = [
    {
        "id": "mq_1",
        "question": "سامانۀ هوشمند آوا با چه زبانی توسعه داده می‌شود؟",
        "expected_doc_id": "doc_03",
    },
    {
        "id": "mq_2",
        "question": "چه تیمی مسئول ساخت محصول شرکت آریا است و مدیرش کیست؟",
        "expected_doc_id": "doc_05",
    },
    {
        "id": "mq_3",
        "question": "سوابق تحصیلی مدیر تیم هوش مصنوعی در کدام دانشگاه است؟",
        "expected_doc_id": "doc_06",
    },
    {
        "id": "mq_4",
        "question": "محصولات نرم‌افزاری آریا قبل از انتشار چطور بررسی می‌شوند؟",
        "expected_doc_id": "doc_07",
    },
    {
        "id": "mq_5",
        "question": "آوا برای حفاظت از اطلاعات کاربران چه روشی دارد؟",
        "expected_doc_id": "doc_09",
    },
]


def main() -> None:
    llm = GeminiClient()
    retriever = SimpleDocumentRetriever()

    report: List[Dict[str, Any]] = []

    for case in EVAL_CASES:
        q = case["question"]
        target = case["expected_doc_id"]

        single_docs = retriever.retrieve(q, top_k=5)
        merged_docs, mq_stats = multi_query_retrieve_with_stats(
            question=q,
            retriever=retriever,
            llm=llm,
            top_k=5,
        )

        initial_10 = retriever.retrieve(q, top_k=10)
        initial_10_ids = [d.doc_id for d in initial_10]

        reranked_3 = rerank_documents(
            question=q,
            candidate_docs=initial_10,
            top_k=3,
            llm_client=llm,
        )
        reranked_3_ids = [d.doc_id for d in reranked_3]

        print(f"\n[{case['id']}] {q}")
        print(f"  پرسش‌های جایگزین: {mq_stats.generated_queries}")
        print(
            f"  Multi-Query: تک‌پرسش={len(single_docs)} سند | "
            f"خام کل={mq_stats.total_raw_hits} | "
            f"یکتا پس از ادغام={mq_stats.unique_merged_count}"
        )
        print(f"  Re-Rank (سند هدف={target}):")
        print(f"  ترتیب اولیه (تا ۱۰): {initial_10_ids}")
        print(f"  ۳ سند برتر پس از Re-Rank: {reranked_3_ids}")

        report.append(
            {
                "id": case["id"],
                "question": q,
                "expected_doc_id": target,
                "multi_query": {
                    "variants": mq_stats.generated_queries,
                    "single_query_count": len(single_docs),
                    "total_raw_hits": mq_stats.total_raw_hits,
                    "unique_merged_count": mq_stats.unique_merged_count,
                    "target_in_single": target in [d.doc_id for d in single_docs],
                    "target_in_merged": target in [d.doc_id for d in merged_docs],
                },
                "reranking": {
                    "initial_10_ids": initial_10_ids,
                    "initial_top3_ids": initial_10_ids[:3],
                    "reranked_top3_ids": reranked_3_ids,
                    "reranked_scores": {d.doc_id: d.score for d in reranked_3},
                },
            }
        )

    out_path = BASE_DIR / "results" / "opt_052_053_results.json"
    out_path.parent.mkdir(exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"\nنتایج در {out_path} ذخیره شد.")


if __name__ == "__main__":
    main()