from src.llm_client import LLMResponse
from src.optimization.retriever import SimpleDocumentRetriever
from src.optimization.rewriting import expand_query, rewrite_query


class MockRewriteLLM:
    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.last_prompt = ""

    def generate(self, prompt: str, system_instruction: str = "") -> LLMResponse:
        self.last_prompt = prompt
        return LLMResponse(
            text=self.reply,
            latency_sec=0.01,
            input_tokens=30,
            output_tokens=10,
            total_tokens=40,
        )


def test_query_rewriting() -> None:
    mock_llm = MockRewriteLLM(
        reply="سامانۀ هوشمند آوا با چه زبانی توسعه داده می‌شود؟"
    )
    history = [
        {"role": "user", "content": "محصول شرکت آریا چیست؟"},
        {"role": "assistant", "content": "سامانۀ هوشمند آوا."},
    ]
    rewritten = rewrite_query(
        "با چه زبانی ساخته شده؟", history, llm_client=mock_llm
    )
    assert "آوا" in rewritten
    assert "محصول شرکت آریا" in mock_llm.last_prompt


def test_query_expansion() -> None:
    mock_llm = MockRewriteLLM(
        reply="1. Python\n2. زبان برنامه‌نویسی\n3. پیاده‌سازی نرم‌افزار"
    )
    terms = expand_query("تکنولوژی ساخت آوا چیست؟", llm_client=mock_llm)
    assert len(terms) == 3
    assert "Python" in terms
    assert "زبان برنامه‌نویسی" in terms


def test_retriever_returns_relevant_doc() -> None:
    retriever = SimpleDocumentRetriever()
    raw_docs = retriever.retrieve("با چه زبانی ساخته شده است؟", top_k=3)
    rewritten_docs = retriever.retrieve(
        "سامانۀ هوشمند آوا با چه زبانی توسعه داده می‌شود؟", top_k=3
    )

    rewritten_ids = [d.doc_id for d in rewritten_docs]
    assert "doc_03" in rewritten_ids
    raw_top_score = raw_docs[0].score if raw_docs else 0.0
    assert rewritten_docs[0].score >= raw_top_score