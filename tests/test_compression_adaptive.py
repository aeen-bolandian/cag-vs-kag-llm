from src.kag.graph import build_knowledge_graph
from src.kag.kag import KAGSystem
from src.llm_client import LLMResponse
from src.optimization.adaptive import (
    AdaptiveRAGPipeline,
    classify_question_complexity,
    evaluate_evidence_quality,
)
from src.optimization.compression import compress_context, extractive_compress
from src.optimization.retriever import RetrievedDoc


class MockAdaptiveLLM:
    def generate(self, prompt: str, system_instruction: str = "") -> LLMResponse:
        if "JSON" in prompt:
            return LLMResponse('{"doc_03": 9.5, "doc_01": 1.0}', 0.01, 20, 10, 30)
        if "صورت‌بندی" in prompt:
            return LLMResponse("پرسش جایگزین ۱\nپرسش جایگزین ۲", 0.01, 20, 10, 30)
        if "خلاصه" in prompt:
            return LLMResponse("آوا با زبان Python توسعه داده می‌شود.", 0.01, 30, 10, 40)
        if "دانشگاه تهران" in prompt:
            return LLMResponse("دانشگاه تهران", 0.01, 30, 5, 35)
        return LLMResponse("پاسخ آزمایشی", 0.01, 25, 8, 33)


def test_extractive_and_abstractive_compression() -> None:
    docs = [
        RetrievedDoc(
            doc_id="doc_03",
            title="فناوری ساخت آوا",
            text=(
                "شرکت آریا پروژه‌های متعددی دارد. "
                "سامانۀ آوا با زبان Python توسعه داده می‌شود. "
                "دفتر مرکزی تیم‌ها منظم است."
            ),
            score=0.9,
        )
    ]
    res = compress_context(
        question="آوا با چه زبانی توسعه داده می‌شود؟",
        docs=docs,
        llm_client=MockAdaptiveLLM(),
        use_abstractive=True,
    )
    assert "Python" in res.extractive_text
    assert res.extractive_tokens_est <= res.original_tokens_est
    assert res.abstractive_tokens_est <= res.original_tokens_est


def test_complexity_classifier() -> None:
    assert classify_question_complexity("سلام") == "simple"
    assert (
        classify_question_complexity("شرکت آریا چه زمانی تأسیس شد؟")
        == "factual"
    )
    assert (
        classify_question_complexity(
            "مدیر تیم توسعه‌دهندۀ آوا کجا تحصیل کرده است؟"
        )
        == "multi_hop"
    )


def test_adaptive_pipeline_abstains_on_out_of_knowledge() -> None:
    mock_llm = MockAdaptiveLLM()
    graph, _ = build_knowledge_graph()
    kag = KAGSystem(llm_client=mock_llm, graph=graph)
    pipeline = AdaptiveRAGPipeline(llm_client=mock_llm, kag_system=kag)
    res = pipeline.answer_with_meta("بودجۀ سالیانۀ شعبۀ شیراز چند میلیارد است؟")
    assert res.abstained is True
    assert "اطلاعات کافی" in res.answer


def test_evidence_quality_evaluator() -> None:
    is_good, _ = evaluate_evidence_quality("قیمت بلیت هواپیما", [], min_score=0.15)
    assert is_good is False