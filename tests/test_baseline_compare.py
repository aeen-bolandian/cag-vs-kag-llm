from scripts.run_baseline_comparison import BASELINE_QUESTIONS, run_comparison
from src.cag.cag import CAGSystem
from src.kag.graph import build_knowledge_graph
from src.kag.kag import KAGSystem
from src.llm_client import LLMResponse

class MockCompareLLM:
    def generate(self, prompt: str, system_instruction: str = "") -> LLMResponse:
        return LLMResponse(
            text="پاسخ آزمایشی",
            latency_sec=0.1,
            input_tokens=50,
            output_tokens=10,
            total_tokens=60
        )

def test_baseline_comparison_structure() -> None:
    mock_llm = MockCompareLLM()
    cag = CAGSystem(llm_client=mock_llm)
    graph, _ = build_knowledge_graph()
    kag = KAGSystem(llm_client=mock_llm, graph=graph)

    report = run_comparison(cag, kag, num_runs=2)

    assert len(BASELINE_QUESTIONS) == 7
    assert len(report["results"]) == 7
    assert report["num_runs_per_question"] == 2
    for row in report["results"]:
        assert "cag" in row and "kag" in row
        assert row["cag"]["avg_latency_sec"] >= 0
        assert row["kag"]["avg_latency_sec"] >= 0