import json

from src.config import BASE_DIR
from src.evaluation.metrics import (
    exact_match_score,
    normalize_answer,
    rouge_l_f1,
    token_f1_score,
)
from src.evaluation.ragas_eval import compute_context_recall, evaluate_ragas_style


def test_eval_dataset_jsonl_has_at_least_20_questions() -> None:
    path = BASE_DIR / "data" / "eval_dataset_20.jsonl"
    assert path.exists()

    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(rows) >= 20

    types = {r["type"] for r in rows}
    assert {"direct", "multi_hop", "out_of_knowledge"}.issubset(types)


def test_normalization_and_metrics() -> None:
    assert normalize_answer("سامانۀ هوشمند آوا!") == normalize_answer(
        "سامانه هوشمند آوا"
    )
    assert exact_match_score("۱۳۹۵.", "1395") == 1.0
    assert token_f1_score("مدیر تیم خانم نادری است", "خانم نادری") > 0.5
    assert (
        rouge_l_f1(
            "شرکت آریا در سال ۱۳۹۵ تأسیس شد",
            "در سال ۱۳۹۵ تأسیس شد",
        )
        > 0.7
    )


def test_ragas_metrics_behavior() -> None:
    scores = evaluate_ragas_style(
        question="مدیر تیم هوش مصنوعی کیست؟",
        answer="خانم نادری",
        retrieved_contexts=["مدیر تیم هوش مصنوعی، خانم نادری است."],
        supporting_evidence=["مدیر تیم هوش مصنوعی، خانم نادری است."],
    )
    assert scores.context_recall == 1.0
    assert scores.faithfulness == 1.0

    abstain_scores = evaluate_ragas_style(
        question="شعبۀ شرکت کجاست؟",
        answer="اطلاعات کافی در دانش موجود نیست.",
        retrieved_contexts=[],
        supporting_evidence=[],
    )
    assert abstain_scores.faithfulness == 1.0
    assert compute_context_recall(["متن نامرتبط"], ["شاهد موردنیاز"]) == 0.0