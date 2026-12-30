from src.kag.graph import build_knowledge_graph
from src.kag.kag import KAGSystem, NO_INFO_MESSAGE
from src.kag.reasoning import find_multi_hop_path
from src.llm_client import LLMResponse


class MockKAGLLMClient:
    def __init__(self, reply: str = "دانشگاه تهران") -> None:
        self.reply = reply
        self.last_prompt = ""
        self.last_system_instruction = ""

    def generate(self, prompt: str, system_instruction: str = "") -> LLMResponse:
        self.last_prompt = prompt
        self.last_system_instruction = system_instruction
        return LLMResponse(
            text=self.reply,
            latency_sec=0.01,
            input_tokens=80,
            output_tokens=4,
            total_tokens=84,
        )


def test_multi_hop() -> None:
    graph, _ = build_knowledge_graph()
    path = find_multi_hop_path(
        graph,
        start_entity="آوا",
        expected_relations=["توسعه‌دهندۀ", "مدیر", "تحصیلکرده در"],
    )
    assert len(path) == 3
    assert (
        path[0].source == "تیم هوش مصنوعی"
        and path[0].relation == "توسعه‌دهندۀ"
        and path[0].target == "آوا"
    )
    assert (
        path[1].source == "نادری"
        and path[1].relation == "مدیر"
        and path[1].target == "تیم هوش مصنوعی"
    )
    assert (
        path[2].source == "نادری"
        and path[2].relation == "تحصیلکرده در"
        and path[2].target == "دانشگاه تهران"
    )


def test_kag_answer_multihop() -> None:
    graph, _ = build_knowledge_graph()
    mock_llm = MockKAGLLMClient(reply="دانشگاه تهران")
    kag = KAGSystem(llm_client=mock_llm, graph=graph)
    question = "مدیر تیم توسعه‌دهندۀ محصول آوا در کدام دانشگاه تحصیل کرده است؟"
    answer, evidence_path = kag.answer(question)
    assert answer == "دانشگاه تهران"
    assert len(evidence_path) == 3
    assert "تحصیلکرده در" in mock_llm.last_prompt
    assert "دانشگاه تهران" in mock_llm.last_prompt


def test_out_of_knowledge_kag() -> None:
    graph, _ = build_knowledge_graph()
    mock_llm = MockKAGLLMClient(reply="نباید فراخوانی شود")
    kag = KAGSystem(llm_client=mock_llm, graph=graph)
    answer, evidence_path = kag.answer(
        "شعبۀ اروپایی این استارتاپ در چه کشوری است؟"
    )
    assert answer == NO_INFO_MESSAGE
    assert evidence_path == []
    assert mock_llm.last_prompt == ""