import json
from typing import Any, Dict, List

from src.config import BASE_DIR
from src.llm_client import GeminiClient
from src.optimization.retriever import SimpleDocumentRetriever
from src.optimization.rewriting import expand_query, rewrite_query

TEST_CASES: List[Dict[str, Any]] = [
    {
        "id": "opt_q1",
        "raw_question": "با چه زبانی پیاده‌سازی شده؟",
        "history": [
            {"role": "user", "content": "محصول شرکت آریا چیست؟"},
            {"role": "assistant", "content": "سامانۀ هوشمند آوا."},
        ],
        "expected_doc_id": "doc_03",
    },
    {
        "id": "opt_q2",
        "raw_question": "مدیرش کیست؟",
        "history": [
            {"role": "user", "content": "مسئول توسعۀ آوا کیست؟"},
            {"role": "assistant", "content": "تیم هوش مصنوعی."},
        ],
        "expected_doc_id": "doc_05",
    },
    {
        "id": "opt_q3",
        "raw_question": "ایشون کجا درس خوندن؟",
        "history": [
            {"role": "user", "content": "مدیر تیم هوش مصنوعی کیست؟"},
            {"role": "assistant", "content": "خانم نادری."},
        ],
        "expected_doc_id": "doc_06",
    },
    {
        "id": "opt_q4",
        "raw_question": "این مجموعه از کی شروع به کار کرد؟",
        "history": [
            {"role": "user", "content": "دربارۀ شرکت آریا توضیح بده."},
            {"role": "assistant", "content": "شرکت آریا در حوزۀ نرم‌افزار کار می‌کند."},
        ],
        "expected_doc_id": "doc_01",
    },
    {
        "id": "opt_q5",
        "raw_question": "بخش نگهداری رمزنگاری اطلاعات چه نام دارد؟",
        "history": [],
        "expected_doc_id": "doc_09",
    },
]


def main() -> None:
    llm = GeminiClient()
    retriever = SimpleDocumentRetriever()

    results: List[Dict[str, Any]] = []

    for case in TEST_CASES:
        raw_q = case["raw_question"]
        history = case["history"]

        rewritten = rewrite_query(raw_q, history, llm_client=llm)
        expansions = expand_query(rewritten, llm_client=llm)
        expanded_query = f"{rewritten} " + " ".join(expansions)

        raw_top3 = retriever.retrieve(raw_q, top_k=3)
        opt_top3 = retriever.retrieve(expanded_query, top_k=3)

        raw_ids = [d.doc_id for d in raw_top3]
        opt_ids = [d.doc_id for d in opt_top3]

        print(f"\n[{case['id']}] خام: {raw_q}")
        print(f"  بازنویسی‌شده: {rewritten}")
        print(f"  گسترش‌یافته: {expansions}")
        print(
            f"  سند هدف: {case['expected_doc_id']} | قبل: {raw_ids} | بعد: {opt_ids}"
        )

        results.append(
            {
                "id": case["id"],
                "raw_question": raw_q,
                "rewritten_question": rewritten,
                "expansions": expansions,
                "expected_doc_id": case["expected_doc_id"],
                "raw_top3_ids": raw_ids,
                "optimized_top3_ids": opt_ids,
                "improved_hit": case["expected_doc_id"] in opt_ids
                and (
                    case["expected_doc_id"] not in raw_ids
                    or opt_ids.index(case["expected_doc_id"])
                    <= raw_ids.index(case["expected_doc_id"])
                ),
            }
        )

    out_path = BASE_DIR / "results" / "opt_051_rewriting.json"
    out_path.parent.mkdir(exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"\nنتایج در {out_path} ذخیره شد.")


if __name__ == "__main__":
    main()