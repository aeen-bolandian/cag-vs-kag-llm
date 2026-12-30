import re
from dataclasses import dataclass
from typing import List, Optional

from src.llm_client import GeminiClient
from src.optimization.retriever import RetrievedDoc, tokenize


@dataclass
class CompressionResult:
    original_text: str
    extractive_text: str
    abstractive_text: str
    original_tokens_est: int
    extractive_tokens_est: int
    abstractive_tokens_est: int


def estimate_tokens(text: str) -> int:
    if not text.strip():
        return 0
    words = text.strip().split()
    return max(1, round(len(words) * 1.4))


def _split_sentences(text: str) -> List[str]:
    parts = re.split(r"(?<=[.!؟])\s+|\n+", text.strip())
    return [p.strip() for p in parts if p.strip()]


def extractive_compress(
    question: str,
    docs: List[RetrievedDoc],
    max_sentences_per_doc: int = 1,
) -> str:
    if not docs:
        return ""

    q_tokens = set(tokenize(question))
    selected_sentences: List[str] = []

    for doc in docs:
        sentences = _split_sentences(doc.text)
        if not sentences:
            continue

        scored: List[tuple[float, str]] = []
        for sent in sentences:
            s_tokens = set(tokenize(sent))
            overlap = len(q_tokens & s_tokens) / max(1, len(q_tokens))
            scored.append((overlap, sent))

        scored.sort(key=lambda x: x, reverse=True)
        for _, sent in scored[:max_sentences_per_doc]:
            if sent not in selected_sentences:
                selected_sentences.append(sent)

    return "\n".join(selected_sentences)


def abstractive_compress(
    question: str,
    docs: List[RetrievedDoc],
    llm_client: Optional[GeminiClient] = None,
) -> str:
    if not docs:
        return ""

    raw_context = "\n".join(f"- {d.text}" for d in docs)
    client = llm_client or GeminiClient()

    prompt = (
        "متن اسناد زیر را به صورت بسیار کوتاه و فشرده (حداکثر ۱ تا ۲ جملۀ کوتاه) طوری خلاصه کن "
        "که فقط اطلاعات ضروری برای پاسخ به پرسش زیر حفظ شود و هیچ نکتۀ اضافه‌ای نماند.\n"
        "هیچ اطلاعاتی از خودت اضافه نکن.\n\n"
        f"پرسش: {question.strip()}\n\n"
        f"اسناد:\n{raw_context}\n\n"
        "خلاصۀ فشرده:"
    )

    resp = client.generate(
        prompt=prompt,
        system_instruction="تو یک فشرده‌ساز دقیق زمینه هستی که فقط حقیقت‌های مرتبط با پرسش را در کوتاه‌ترین حالت نگه می‌داری.",
    )
    return resp.text.strip()


def compress_context(
    question: str,
    docs: List[RetrievedDoc],
    llm_client: Optional[GeminiClient] = None,
    use_abstractive: bool = True,
) -> CompressionResult:
    original_text = "\n".join(f"{d.title}: {d.text}" for d in docs)
    ext_text = extractive_compress(question, docs)
    abs_text = (
        abstractive_compress(question, docs, llm_client=llm_client)
        if (use_abstractive and docs)
        else ""
    )

    return CompressionResult(
        original_text=original_text,
        extractive_text=ext_text,
        abstractive_text=abs_text,
        original_tokens_est=estimate_tokens(original_text),
        extractive_tokens_est=estimate_tokens(ext_text),
        abstractive_tokens_est=estimate_tokens(abs_text),
    )