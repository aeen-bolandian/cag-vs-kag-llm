import json
import statistics
from pathlib import Path
from typing import Any, Dict, List

from src.cag.cag import CAGSystem
from src.config import BASE_DIR
from src.kag.kag import KAGSystem

BASELINE_QUESTIONS: List[Dict[str, str]] = [
    {
        "id": "q1",
        "category": "direct",
        "question": "شرکت آریا چه زمانی تأسیس شد؟",
        "reference": "۱۳۹۵",
    },
    {
        "id": "q2",
        "category": "direct",
        "question": "محصول شرکت چیست؟",
        "reference": "سامانۀ هوشمند آوا",
    },
    {
        "id": "q3",
        "category": "direct",
        "question": "مدیر تیم هوش مصنوعی کیست؟",
        "reference": "خانم نادری",
    },
    {
        "id": "q4",
        "category": "multi_hop",
        "question": "مدیر تیم توسعه‌دهندۀ آوا کجا تحصیل کرده است؟",
        "reference": "دانشگاه تهران",
    },
    {
        "id": "q5",
        "category": "multi_hop",
        "question": "آیا شرکت آریا محصول مبتنی بر Python دارد؟",
        "reference": "بله، سامانۀ هوشمند آوا با زبان Python توسعه داده می‌شود.",
    },
    {
        "id": "q6",
        "category": "complex",
        "question": "چه کسی مسئول توسعۀ آواست و مدیر او کیست؟",
        "reference": "تیم هوش مصنوعی مسئول توسعۀ آواست و مدیر آن خانم نادری است.",
    },
    {
        "id": "q7",
        "category": "out_of_knowledge",
        "question": "نام شعبۀ شرکت در کدام شهر است؟",
        "reference": "اطلاعات کافی در دانش موجود نیست.",
    },
]


def run_comparison(
    cag_system: CAGSystem,
    kag_system: KAGSystem,
    num_runs: int = 3,
) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []

    for item in BASELINE_QUESTIONS:
        q = item["question"]
        print(f"\nدر حال اجرای {item['id']}: {q}", flush=True)

        cag_latencies: List[float] = []
        cag_in_tokens: List[int] = []
        cag_out_tokens: List[int] = []
        cag_answer_text = ""

        kag_latencies: List[float] = []
        kag_in_tokens: List[int] = []
        kag_out_tokens: List[int] = []
        kag_answer_text = ""
        kag_evidence_path: List[str] = []

        for run_idx in range(num_runs):
            print(f"  تکرار {run_idx + 1}/{num_runs} ...", flush=True)

            c_res = cag_system.answer_with_meta(q)
            cag_answer_text = c_res.text
            cag_latencies.append(c_res.latency_sec)
            cag_in_tokens.append(c_res.input_tokens)
            cag_out_tokens.append(c_res.output_tokens)

            k_res = kag_system.answer_with_meta(q)
            kag_answer_text = k_res.answer
            kag_evidence_path = k_res.evidence_path
            kag_latencies.append(k_res.latency_sec)
            kag_in_tokens.append(k_res.input_tokens)
            kag_out_tokens.append(k_res.output_tokens)

        rows.append(
            {
                "id": item["id"],
                "category": item["category"],
                "question": q,
                "reference": item["reference"],
                "cag": {
                    "answer": cag_answer_text,
                    "avg_latency_sec": round(statistics.mean(cag_latencies), 4),
                    "avg_input_tokens": round(statistics.mean(cag_in_tokens), 1),
                    "avg_output_tokens": round(statistics.mean(cag_out_tokens), 1),
                },
                "kag": {
                    "answer": kag_answer_text,
                    "evidence_path": kag_evidence_path,
                    "avg_latency_sec": round(statistics.mean(kag_latencies), 4),
                    "avg_input_tokens": round(statistics.mean(kag_in_tokens), 1),
                    "avg_output_tokens": round(statistics.mean(kag_out_tokens), 1),
                },
            }
        )

    return {
        "num_runs_per_question": num_runs,
        "cag_startup_time_sec": cag_system.knowledge.startup_time_sec,
        "kag_startup_time_sec": kag_system.startup_time_sec,
        "results": rows,
    }


def save_markdown_report(report: Dict[str, Any], out_md: Path) -> None:
    lines = [
        "# جدول مقایسۀ تجربی پایۀ CAG و KAG (بخش ۰.۴)\n",
        f"- زمان آماده‌سازی اولیه (Startup) در CAG: `{report['cag_startup_time_sec']}s`",
        f"- زمان آماده‌سازی اولیه (Startup) در KAG: `{report['kag_startup_time_sec']}s`",
        f"- تعداد تکرار برای هر پرسش: `{report['num_runs_per_question']}`\n",
        "| شناسه | دسته | پرسش | پاسخ CAG | میانگین زمان CAG | میانگین توکن ورودی CAG | پاسخ KAG | میانگین زمان KAG | میانگین توکن ورودی KAG | مسیر شواهد KAG |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]

    for row in report["results"]:
        cag = row["cag"]
        kag = row["kag"]
        path_str = " / ".join(kag["evidence_path"]) if kag["evidence_path"] else "—"
        lines.append(
            f"| {row['id']} | {row['category']} | {row['question']} | "
            f"{cag['answer']} | {cag['avg_latency_sec']}s | {cag['avg_input_tokens']} | "
            f"{kag['answer']} | {kag['avg_latency_sec']}s | {kag['avg_input_tokens']} | {path_str} |"
        )

    out_md.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    cag = CAGSystem()
    kag = KAGSystem()

    print("در حال گرم‌کردن اتصال اولیه (Warmup)...", flush=True)
    _ = cag.answer_with_meta("شرکت آریا چه زمانی تأسیس شد؟")

    report = run_comparison(cag, kag, num_runs=3)

    out_dir = BASE_DIR / "results"
    out_dir.mkdir(exist_ok=True)
    out_json = out_dir / "baseline_comparison.json"
    out_md = out_dir / "baseline_comparison.md"

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    save_markdown_report(report, out_md)

    print(
        f"\nCAG Startup: {report['cag_startup_time_sec']}s | "
        f"KAG Startup: {report['kag_startup_time_sec']}s"
    )
    for r in report["results"]:
        print(f"\n[{r['id']}] {r['question']}")
        print(
            f"  CAG: {r['cag']['answer']} "
            f"({r['cag']['avg_latency_sec']}s | in:{r['cag']['avg_input_tokens']})"
        )
        print(
            f"  KAG: {r['kag']['answer']} "
            f"({r['kag']['avg_latency_sec']}s | in:{r['kag']['avg_input_tokens']})"
        )
        print(f"  مسیر KAG: {r['kag']['evidence_path']}")

    print(f"\nنتایج در {out_json} و {out_md} ذخیره شد.")


if __name__ == "__main__":
    main()