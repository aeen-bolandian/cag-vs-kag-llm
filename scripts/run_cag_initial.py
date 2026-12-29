import json
from pathlib import Path

from src.cag.cag import get_default_cag_system
from src.config import BASE_DIR

INITIAL_QUESTIONS = [
    "شرکت آریا در چه سالی تاسیس شده است؟",
    "محصول اصلی شرکت چیست؟",
    "سامانه آوا با چه زبانی توسعه داده شده است؟",
    "مدیر تیم هوش مصنوعی چه کسی است؟",
    "خانم نادری در کدام دانشگاه تحصیل کرده است؟"
]

def main() -> None:
    cag = get_default_cag_system()
    print(f"زمان آماده سازی اولیه دانش (Startup): {cag.knowledge.startup_time_sec} ثانیه\n")

    results = []
    for idx, question in enumerate(INITIAL_QUESTIONS, start=1):
        resp = cag.answer_with_meta(question)
        print(f"{idx} پرسش: {question}")
        print(f"پاسخ: {resp.text}")
        print(
            f"زمان: {resp.latency_sec}s | توکن ورودی: {resp.input_tokens} | توکن خروجی: {resp.output_tokens}\n"
        )
        results.append(
            {
                "id": idx,
                "question": question,
                "answer": resp.text,
                "latency_sec": resp.latency_sec,
                "input_tokens": resp.input_tokens,
                "output_tokens": resp.output_tokens,
                "total_tokens": resp.total_tokens,
            }
        )
    out_dir = BASE_DIR / "results"
    out_dir.mkdir(exist_ok=True)
    out_file = out_dir / "cag_initial_test.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(
            {
                "startup_time_sec": cag.knowledge.startup_time_sec,
                "results": results,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    print(f"نتایج در {out_file} ذخیره شد.")

if __name__ == "__main__":
    main()
