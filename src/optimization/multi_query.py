from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from src.llm_client import GeminiClient
from src.optimization.retriever import (
    RetrievedDoc,
    SimpleDocumentRetriever,
    normalize_text,
)


@dataclass
class MultiQueryStats:
    generated_queries: List[str]
    total_raw_hits: int
    unique_merged_count: int
    per_query_counts: Dict[str, int]


def generate_query_variants(
    question: str,
    llm_client: Optional[GeminiClient] = None,
    num_variants: int = 3,
) -> List[str]:
    client = llm_client or GeminiClient()

    prompt = (
        f"برای پرسش زیر دقیقاً {num_variants} صورت‌بندی متفاوت و مترادف به زبان فارسی بنویس "
        "تا جنبه‌های واژگانی مختلف آن برای جست‌وجو پوشش داده شود.\n"
        "هر صورت‌بندی را در یک خط جداگانه و بدون شماره‌گذاری بنویس.\n\n"
        f"پرسش اصلی: {question.strip()}"
    )

    resp = client.generate(
        prompt=prompt,
        system_instruction="تو یک متخصص بازیابی اطلاعات هستی و فقط صورت‌بندی‌های جایگزین پرسش را تولید می‌کنی.",
    )

    variants: List[str] = []
    for line in resp.text.splitlines():
        cleaned = line.strip().lstrip("-•*۰۱۲۳۴۵۶۷۸۹0123456789.) ").strip()
        if cleaned and cleaned not in variants:
            variants.append(cleaned)

    return variants[:num_variants]


def multi_query_retrieve_with_stats(
    question: str,
    retriever: SimpleDocumentRetriever,
    llm: Optional[GeminiClient] = None,
    top_k: int = 5,
) -> Tuple[List[RetrievedDoc], MultiQueryStats]:
    variants = generate_query_variants(
        question, llm_client=llm, num_variants=3
    )
    all_queries = [question.strip()] + [
        v for v in variants if v != question.strip()
    ]

    seen_ids: set[str] = set()
    seen_texts: set[str] = set()
    best_by_id: Dict[str, RetrievedDoc] = {}
    per_query_counts: Dict[str, int] = {}
    total_raw_hits = 0

    for q in all_queries:
        docs = retriever.retrieve(q, top_k=top_k)
        per_query_counts[q] = len(docs)
        total_raw_hits += len(docs)

        for doc in docs:
            norm_txt = normalize_text(doc.text)

            if doc.doc_id in seen_ids or norm_txt in seen_texts:
                if (
                    doc.doc_id in best_by_id
                    and doc.score > best_by_id[doc.doc_id].score
                ):
                    best_by_id[doc.doc_id] = doc
                continue

            seen_ids.add(doc.doc_id)
            seen_texts.add(norm_txt)
            best_by_id[doc.doc_id] = doc

    merged_docs = sorted(
        best_by_id.values(), key=lambda d: d.score, reverse=True
    )

    stats = MultiQueryStats(
        generated_queries=variants,
        total_raw_hits=total_raw_hits,
        unique_merged_count=len(merged_docs),
        per_query_counts=per_query_counts,
    )

    return merged_docs, stats


def multi_query_retrieve(
    question: str,
    retriever: SimpleDocumentRetriever,
    llm: Optional[GeminiClient] = None,
    top_k: int = 5,
) -> List[RetrievedDoc]:
    merged_docs, _ = multi_query_retrieve_with_stats(
        question=question,
        retriever=retriever,
        llm=llm,
        top_k=top_k,
    )
    return merged_docs