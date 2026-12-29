from src.cag.cag import CAGSystem
from src.cag.loader import load_company_knowledge
from src.llm_client import LLMResponse

class MockLLMClient:

    def __init__(self) -> None:
        self.last_prompt = ""
        self.last_system_instruction = ""

    def generate(self, prompt: str, system_instruction: str = "") -> LLMResponse:
        self.last_prompt = prompt
        self.last_system_instruction = system_instruction
        return LLMResponse(
            text = "۱۳۹۵",
            latency_sec=0.01,
            input_tokens=100,
            output_tokens=5,
            total_tokens=105
        )

def test_cag_answer() -> None:
    knowledge = load_company_knowledge()
    mock_client = MockLLMClient()
    cag = CAGSystem(llm_client=mock_client, knowledge=knowledge)

    question = "شرکت آریا در چه سالی تاسیس شده است؟"
    answer = cag.answer(question)

    assert answer == "۱۳۹۵"
    assert knowledge.facts[0] in mock_client.last_system_instruction
    assert question in mock_client.last_prompt