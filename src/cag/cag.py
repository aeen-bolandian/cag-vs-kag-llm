from typing import Optional

from src.cag.loader import PreloadedKnowledge, load_company_knowledge
from src.llm_client import GeminiClient, LLMResponse

CAG_SYSTEM_TEMPLATE = """ تو یک دستیار هومشند و دقیق هستی که فقط بر اساس دانش پایه ی شرکت زیر به پرسش ها پاسخ میدهی 

قوانین اکید:
۱. پاسخ را کوتاه دقیق و فقط بر پایه اطلاعات موجود در زمینه زیر بنویس
۲. از دانش بیرونی یا حدس و گمان استفاده نکن
۳. اگر پاسخ پرسش در زمینه زیر وجود ندارد دقیق بنویس : اطلاعات کافی در دانش موجود نیست

{fixed_context}
"""

class CAGSystem:

    def __init__(
            self,
            llm_client: Optional[GeminiClient] = None,
            knowledge: Optional[PreloadedKnowledge] = None,
    ) -> None:
        self.knowledge = knowledge or load_company_knowledge()
        self.llm_client = llm_client or GeminiClient()
        self.system_prompt = CAG_SYSTEM_TEMPLATE.format(
            fixed_context=self.knowledge.fixed_context
        )

    def answer_with_meta(self, question: str) -> LLMResponse:

        if not question or not question.strip():
            raise ValueError("input question can't be empty")

        user_prompt = f"پرسش کاربر: {question.strip()}\nپاسخ دقیق:"
        return self.llm_client.generate(
            prompt=user_prompt,
            system_instruction=self.system_prompt,
        )

    def answer(self, question: str) -> str:
        return self.answer_with_meta(question).text

_default_cag_system: Optional[CAGSystem] = None

def get_default_cag_system() -> CAGSystem:

    global _default_cag_system
    if _default_cag_system is None:
        _default_cag_system = CAGSystem()
    return _default_cag_system

def cag_answer(question: str) -> str:
    system = get_default_cag_system()
    return system.answer(question)