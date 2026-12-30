from types import SimpleNamespace

from src.evaluation.benchmark import evaluate_all_systems, summarize_results
from src.llm_client import LLMResponse


class MockCAG:
    def answer_with_meta(self, question: str) -> LLMResponse:
        return LLMResponse("۱۳۹۵", 0.20, 120, 5, 125)


class MockKAG:
    def answer_with_meta(self, question: str) -> SimpleNamespace:
        return SimpleNamespace(
            answer="۱۳۹۵",
            evidence_path=["(آریا --[تأسیس]--> (۱۳۹۵))"],
            latency_sec=0.35,
            input_tokens=60,
            output_tokens=5,
        )


class MockOptimized:
    def answer_with_meta(self, question: str) -> SimpleNamespace:
        return SimpleNamespace(
            answer="۱۳۹۵",
            route="factual_single_step",
            evidence_used=["doc_01"],
            revised_query=None,
            abstained=False,
            latency_sec=0.40,
            input_tokens=50,
            output_tokens=5,
        )


def test_evaluate_all_systems_and_summarize() -> None:
    dataset = [
        {
            "id": "q1",
            "type": "direct",
            "answer_style": "short",
            "question": "شرکت آریا چه زمانی تأسیس شد؟",
            "reference_answer": "۱۳۹۵",
            "supporting_evidence": [
                "شرکت آریا در سال ۱۳۹۵ تأسیس شده است."
            ],
        }
    ]
    doc_lookup = {
        "doc_01": "تأسیس شرکت آریا: شرکت آریا در سال ۱۳۹۵ تأسیس شده است."
    }

    records = evaluate_all_systems(
        dataset=dataset,
        cag=MockCAG(),
        kag=MockKAG(),
        optimized=MockOptimized(),
        cag_context_text="شرکت آریا در سال ۱۳۹۵ تأسیس شده است.",
        doc_lookup=doc_lookup,
        repeats=3,
    )

    assert len(records) == 3
    for rec in records:
        assert len(rec.latencies_sec) == 3
        assert rec.exact_match == 1.0
        assert rec.context_recall == 1.0

    summary = summarize_results(records)
    assert summary["overall"]["CAG"]["mean_input_tokens"] == 120
    assert summary["overall"]["Optimized"]["mean_input_tokens"] == 50
    assert summary["by_type"]["KAG"]["direct"]["f1"] == 1.0