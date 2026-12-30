from typing import Any, List, Optional, Sequence

from src.llm_client import GeminiClient


def _format_history(history: Sequence[Any]) -> str:
    if not history:
        return "تاریخچۀ گفتگویی وجود ندارد."

    lines: List[str] = []
    for item in history:
        if isinstance(item, dict):
            role = item.get("role", "user")
            content = item.get("content", "")
            lines.append(f"{role}: {content}")
        else:
            lines.append(str(item))
    return "\n".join(lines)


def rewrite_query(
    question: str,
    history: Sequence[Any],
    llm_client: Optional[GeminiClient] = None,
) -> str:
    if not question or not question.strip():
        raise ValueError("پرسش ورودی نمی‌تواند خالی باشد.")

    client = llm_client or GeminiClient()
    history_text = _format_history(history)

    prompt = (
        "با توجه به تاریخچۀ گفتگوی زیر، پرسش آخر کاربر را به یک پرسش کاملاً مستقل، "
        "دقیق و بدون ضمایر مبهم بازنویسی کن.\n"
        "فقط خودِ پرسش بازنویسی‌شده را بدون هیچ توضیح اضافه‌ای بنویس.\n\n"
        f"تاریخچۀ گفتگو:\n{history_text}\n\n"
        f"پرسش فعلی کاربر: {question.strip()}\n"
        "پرسش مستقل:"
    )

    resp = client.generate(
        prompt=prompt,
        system_instruction="تو یک متخصص پردازش پرسش هستی که فقط پرسش را مستقل و شفاف بازنویسی می‌کنی.",
    )
    return resp.text.strip().strip('"').strip("«»")


def expand_query(
    question: str,
    llm_client: Optional[GeminiClient] = None,
) -> List[str]:
    if not question or not question.strip():
        raise ValueError("پرسش ورودی نمی‌تواند خالی باشد.")

    client = llm_client or GeminiClient()

    prompt = (
        "برای پرسش زیر، ۴ عبارت یا واژۀ کلیدی مرتبط و جایگزین (فارسی یا انگلیسی در صورت نیاز) "
        "تولید کن که به پیدا شدن اسناد مرتبط‌تر کمک کند.\n"
        "هر عبارت را در یک خط جداگانه و بدون شماره‌گذاری یا توضیح بنویس.\n\n"
        f"پرسش: {question.strip()}"
    )

    resp = client.generate(
        prompt=prompt,
        system_instruction="تو یک متخصص بازیابی اطلاعات هستی که فقط واژگان و عبارت‌های مرتبط تولید می‌کنی.",
    )

    expansions: List[str] = []
    for line in resp.text.splitlines():
        cleaned = line.strip().lstrip("-•*۰۱۲۳۴۵۶۷۸۹0123456789.) ").strip()
        if cleaned and cleaned not in expansions:
            expansions.append(cleaned)

    return expansions[:5]