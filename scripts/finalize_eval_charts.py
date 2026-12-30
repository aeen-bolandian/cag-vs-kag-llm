import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.cag.loader import load_company_knowledge
from src.config import BASE_DIR
from src.evaluation.ragas_eval import evaluate_ragas_style


def main() -> None:
    eval_path = BASE_DIR / "results" / "eval_06_final_results.json"
    data = json.loads(eval_path.read_text(encoding="utf-8"))
    records = data["records"]

    loaded_knowledge = load_company_knowledge()
    if isinstance(loaded_knowledge, str):
        cag_knowledge_text = loaded_knowledge
    else:
        cag_knowledge_text = (
            getattr(loaded_knowledge, "context_text", None)
            or getattr(loaded_knowledge, "text", None)
            or getattr(loaded_knowledge, "content", None)
            or str(loaded_knowledge)
        )

    for rec in records:
        if rec["system_name"] == "CAG" and not rec["retrieved_contexts"]:
            rec["retrieved_contexts"] = [cag_knowledge_text]

    dataset_path = BASE_DIR / "data" / "eval_dataset_20.jsonl"
    ev_map = {}
    for line in dataset_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            ev_map[row["id"]] = row.get("supporting_evidence", [])

    for rec in records:
        if rec["system_name"] == "CAG":
            ragas = evaluate_ragas_style(
                question=rec["question"],
                answer=rec["prediction"],
                retrieved_contexts=rec["retrieved_contexts"],
                supporting_evidence=ev_map.get(rec["question_id"], []),
            )
            rec["faithfulness"] = ragas.faithfulness
            rec["context_recall"] = ragas.context_recall

    systems = ["CAG", "KAG", "Optimized"]
    summary_overall = {}

    for sys_name in systems:
        sr = [r for r in records if r["system_name"] == sys_name]
        all_lats = [lat for r in sr for lat in r["latencies_sec"]]
        summary_overall[sys_name] = {
            "exact_match": round(
                statistics.mean(r["exact_match"] for r in sr), 4
            ),
            "f1": round(statistics.mean(r["f1"] for r in sr), 4),
            "rouge_l": round(statistics.mean(r["rouge_l"] for r in sr), 4),
            "faithfulness": round(
                statistics.mean(r["faithfulness"] for r in sr), 4
            ),
            "context_recall": round(
                statistics.mean(r["context_recall"] for r in sr), 4
            ),
            "mean_latency_sec": round(statistics.mean(all_lats), 4),
            "std_latency_sec": round(statistics.stdev(all_lats), 4),
            "mean_input_tokens": round(
                statistics.mean(r["mean_input_tokens"] for r in sr), 2
            ),
        }

    data["summary"]["overall"] = summary_overall

    fixed_path = BASE_DIR / "results" / "eval_06_final_results_fixed.json"
    fixed_path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("=== جدول نهایی اصلاح‌شده ===")
    for s in systems:
        print(s, summary_overall[s])

    charts_dir = BASE_DIR / "results" / "charts"
    charts_dir.mkdir(parents=True, exist_ok=True)

    metrics = ["exact_match", "f1", "rouge_l", "faithfulness", "context_recall"]
    labels = ["Exact Match", "F1", "ROUGE-L", "Faithfulness", "Context Recall"]
    x = range(len(metrics))
    width = 0.25

    fig, ax = plt.subplots(figsize=(10, 5))
    for i, sys_name in enumerate(systems):
        vals = [summary_overall[sys_name][m] for m in metrics]
        ax.bar([p + i * width for p in x], vals, width=width, label=sys_name)
    ax.set_xticks([p + width for p in x])
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Score")
    ax.set_title("Comparison of Accuracy & RAGAS Metrics (21 Questions)")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(charts_dir / "metrics_comparison.png", dpi=200)
    plt.close()

    q_types = ["direct", "multi_hop", "out_of_knowledge"]
    fig, ax = plt.subplots(figsize=(8, 5))
    x2 = range(len(q_types))
    for i, sys_name in enumerate(systems):
        vals = [
            round(
                statistics.mean(
                    r["f1"]
                    for r in records
                    if r["system_name"] == sys_name
                    and r["question_type"] == qt
                ),
                4,
            )
            for qt in q_types
        ]
        ax.bar([p + i * width for p in x2], vals, width=width, label=sys_name)
    ax.set_xticks([p + width for p in x2])
    ax.set_xticklabels(["Direct", "Multi-Hop", "Out-of-Knowledge"])
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Mean F1 Score")
    ax.set_title("F1 Score by Question Category")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(charts_dir / "f1_by_question_type.png", dpi=200)
    plt.close()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.5))
    lats = [summary_overall[s]["mean_latency_sec"] for s in systems]
    stds = [summary_overall[s]["std_latency_sec"] for s in systems]
    toks = [summary_overall[s]["mean_input_tokens"] for s in systems]

    ax1.bar(
        systems,
        lats,
        yerr=stds,
        capsize=5,
        color=["#4C78A8", "#F58518", "#54A24B"],
    )
    ax1.set_ylabel("Seconds")
    ax1.set_title("Mean Response Latency (± Std)")
    ax1.grid(axis="y", linestyle="--", alpha=0.5)

    ax2.bar(systems, toks, color=["#4C78A8", "#F58518", "#54A24B"])
    ax2.set_ylabel("Tokens")
    ax2.set_title("Mean Input Tokens per Query")
    ax2.grid(axis="y", linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(charts_dir / "latency_and_tokens.png", dpi=200)
    plt.close()

    print(f"نمودارها در {charts_dir} ذخیره شدند.")


if __name__ == "__main__":
    main()