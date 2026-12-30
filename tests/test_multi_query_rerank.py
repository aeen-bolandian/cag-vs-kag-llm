from src.llm_client import LLMResponse
from src.optimization.multi_query import multi_query_retrieve_with_stats
from src.optimization.reranker import rerank_documents
from src.optimization.retriever import RetrievedDoc, SimpleDocumentRetriever


class MockMultiQueryLLM:
    def generate(self, prompt: str, system_instruction: str = "") -> LLMResponse:
        return LLMResponse(
            text=(
                "فناوری ساخت سامانۀ آوا چیست؟\n"
                "آوا با چه زبان برنامه‌نویسی پیاده‌سازی شده است؟\n"
                "زبان توسعۀ محصول شرکت آریا کدام است؟"
            ),
            latency_sec=0.01,
            input_tokens=40,
            output_tokens=25,
            total_tokens=65,
        )


class MockRerankLLM:
    def generate(self, prompt: str, system_instruction: str = "") -> LLMResponse:
        return LLMResponse(
            text='{"doc_09": 1.0, "doc_02": 3.0, "doc_03": 9.8, "doc_01": 0.5}',
            latency_sec=0.01,
            input_tokens=100,
            output_tokens=20,
            total_tokens=120,
        )


def test_multi_query_removes_duplicates() -> None:
    retriever = SimpleDocumentRetriever()
    docs, stats = multi_query_retrieve_with_stats(
        question="زبان برنامه‌نویسی آوا چیست؟",
        retriever=retriever,
        llm=MockMultiQueryLLM(),
        top_k=4,
    )
    doc_ids = [d.doc_id for d in docs]
    assert len(doc_ids) == len(set(doc_ids))
    assert stats.unique_merged_count == len(docs)
    assert stats.total_raw_hits >= stats.unique_merged_count
    assert "doc_03" in doc_ids


def test_reranker_selects_top3_in_correct_order() -> None:
    candidates = [
        RetrievedDoc("doc_09", "امنیت داده", "رمزنگاری داده", 0.51),
        RetrievedDoc("doc_02", "معرفی آوا", "پردازش داده", 0.49),
        RetrievedDoc("doc_03", "فناوری ساخت آوا", "زبان Python", 0.45),
        RetrievedDoc("doc_01", "تأسیس آریا", "سال ۱۳۹۵", 0.20),
    ]
    top3 = rerank_documents(
        question="آوا با چه زبانی توسعه داده می‌شود؟",
        candidate_docs=candidates,
        top_k=3,
        llm_client=MockRerankLLM(),
    )
    assert len(top3) == 3
    assert top3[0].doc_id == "doc_03"
    assert top3[0].score == 9.8