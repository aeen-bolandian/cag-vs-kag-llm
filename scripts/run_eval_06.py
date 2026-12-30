import argparse
import csv
import json
from dataclasses import asdict
from typing import Any, Dict, List

from src.config import BASE_DIR
from src.evaluation.benchmark import (
    QuestionEvalRecord,
    build_default_systems,
    evaluate_all_systems,
    load_eval_dataset,
    summarize_results,
)


def export_human_eval_sheet(records: List[QuestionEvalRecord]) -> None:
    sorted_recs = sorted(records, key=lambda r: (r.f1, r.question_type))
    selected = sorted_recs[:15]

    csv_path = BASE_DIR / "results" / "human_eval_sheet_064.csv"
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "question_id",
                "system",
                "type",
                "question",
                "reference_answer",
                "prediction",
                "auto_f1",
                "score_factual_1_to_5",
                "score_relevancy_1_to_5",
                "score_evidence_1_to_5",
                "error_category",
                "notes",
            ]
        )
        for r in selected:
            writer.writerow(
                [
                    r.question_id,
                    r.system_name,
                    r.question_type,
                    r.question,
                    r.reference_answer,
                    r.prediction,
                    r.f1,
                    "",
                    "",
                    "",
                    "",
                    "",
                ]
            )

    print(f"کاربرگ ارزیابی انسانی (۱۵ نمونه) در {csv_path} ذخیره شد.")


def print_final_table(summary: Dict[str, Any]) -> None:
    ov = summary["overall"]
    cag = ov.get("CAG", {})
    kag = ov.get("KAG", {})
    opt = ov.get("Optimized", {})

    print("\n================ جدول نهایی گزارش ارزیابی (بخش ۰.۶) ================")
    print(f"{'معیار':<26} | {'CAG':<12} | {'KAG':<12} | {'نسخۀ بهینه':<12}")
    print("-" * 70)

    rows = [
        ("Exact Match", "exact_match"),
        ("F1", "f1"),
        ("Faithfulness", "faithfulness"),
        ("Context Recall", "context_recall"),
        ("میانگین زمان (ثانیه)", "mean_latency_sec"),
        ("انحراف معیار زمان (ثانیه)", "std_latency_sec"),
        ("میانگین توکن ورودی", "mean_input_tokens"),
    ]

    for label, key in rows:
        print(
            f"{label:<26} | "
            f"{str(cag.get(key, '-')):<12} | "
            f"{str(kag.get(key, '-')):<12} | "
            f"{str(opt.get(key, '-')):<12}"
        )

    print("\n--- تفکیک F1 بر اساس نوع پرسش (0.6.2) ---")
    bt = summary["by_type"]
    for sys_name in ["CAG", "KAG", "Optimized"]:
        if sys_name not in bt:
            continue
        d_f1 = bt[sys_name].get("direct", {}).get("f1", "-")
        m_f1 = bt[sys_name].get("multi_hop", {}).get("f1", "-")
        o_f1 = bt[sys_name].get("out_of_knowledge", {}).get("f1", "-")
        print(
            f"  {sys_name:<10} -> direct: {d_f1} | "
            f"multi_hop: {m_f1} | out_of_knowledge: {o_f1}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="اجرای ارزیابی بخش ۰.۶ تکلیف")
    parser.add_argument(
        "--repeats",
        type=int,
        default=3,
        help="تعداد تکرار برای هر پرسش (حداقل ۳)",
    )
    args = parser.parse_args()

    dataset = load_eval_dataset()
    cag, kag, optimized, cag_ctx, doc_lookup = build_default_systems()

    checkpoint_path = BASE_DIR / "results" / "eval_06_checkpoint.json"

    records = evaluate_all_systems(
        dataset=dataset,
        cag=cag,
        kag=kag,
        optimized=optimized,
        cag_context_text=cag_ctx,
        doc_lookup=doc_lookup,
        repeats=args.repeats,
        checkpoint_path=checkpoint_path,
    )

    summary = summarize_results(records)

    out_path = BASE_DIR / "results" / "eval_06_final_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "repeats": args.repeats,
                "dataset_size": len(dataset),
                "summary": summary,
                "records": [asdict(r) for r in records],
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    export_human_eval_sheet(records)
    print_final_table(summary)

    print(f"\nگزارش کامل در {out_path} ذخیره شد.")


if __name__ == "__main__":
    main()