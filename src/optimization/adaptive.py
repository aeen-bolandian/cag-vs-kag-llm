from dataclasses import dataclass
from typing import List, Optional, Tuple

from src.kag.graph import build_knowledge_graph
from src.kag.kag import KAGSystem
from src.llm_client import GeminiClient, LLMResponse
from src.optimization.compression import extractive_compress
from src.optimization.multi_query import multi_query_retrieve
from src.optimization.reranker import rerank_documents
from src.optimization.retriever import (
    RetrievedDoc,
    SimpleDocumentRetriever,
    tokenize,
)


@dataclass
class AdaptiveResult:
    answer: str
    route: str
    evidence_used: List[str]
    revised_query: Optional[str]
    abstained: bool
    latency_sec: float
    input_tokens: int
    output_tokens: int
    total_tokens: int


def classify_question_complexity(question: str) -> str:
    q = question.strip()

    simple_triggers = (
        "سلام",
        "درود",
        "خداحافظ",
        "حالت چطوره",
        "ممنون",
        "تشکر",
    )
    if (
        any(q.startswith(t) or q == t for t in simple_triggers)
        and len(q.split()) <= 5
    ):
        return "simple"

    multi_hop_cues = (
        "توسعه‌دهندۀ",
        "توسعه دهندۀ",
        "توسعه‌دهنده",
        "مبتنی بر",
        "مدیر تیم",
        "و مدیر",
        "مسئول توسعه",
        "کجا تحصیل",
        "کدام دانشگاه",
    )

    cue_hits = sum(1 for cue in multi_hop_cues if cue in q)
    if cue_hits >= 2 or (
        "مدیر" in q and ("توسعه" in q or "دانشگاه" in q or "تحصیل" in q)
    ):
        return "multi_hop"

    if "آیا" in q and "محصول" in q and "Python" in q:
        return "multi_hop"

    return "factual"


def evaluate_evidence_quality(
    question: str,
    docs: List[RetrievedDoc],
    min_score: float = 0.15,
) -> Tuple[bool, float]:
    if not docs:
        return False, 0.0

    q_tokens = set(tokenize(question))
    top_doc = docs[0]
    doc_tokens = set(tokenize(f"{top_doc.title} {top_doc.text}"))
    overlap = len(q_tokens & doc_tokens) / max(1, len(q_tokens))

    combined = round(max(top_doc.score, overlap), 4)
    return combined >= min_score and overlap > 0.0, combined


class AdaptiveRAGPipeline:
    ABSTAIN_MESSAGE = "اطلاعات کافی در دانش موجود نیست."

    def __init__(
        self,
        llm_client: Optional[GeminiClient] = None,
        retriever: Optional[SimpleDocumentRetriever] = None,
        kag_system: Optional[KAGSystem] = None,
        min_evidence_score: float = 0.18,
    ) -> None:
        self.llm_client = llm_client or GeminiClient()
        self.retriever = retriever or SimpleDocumentRetriever()

        if kag_system is not None:
            self.kag_system = kag_system
        else:
            graph, _ = build_knowledge_graph()
            self.kag_system = KAGSystem(
                llm_client=self.llm_client, graph=graph
            )

        self.min_evidence_score = min_evidence_score

    def _simple_answer(self, question: str) -> AdaptiveResult:
        resp: LLMResponse = self.llm_client.generate(
            prompt=question,
            system_instruction="پاسخ کوتاه و مودبانه به زبان فارسی بده.",
        )
        return AdaptiveResult(
            answer=resp.text,
            route="simple_no_retrieval",
            evidence_used=[],
            revised_query=None,
            abstained=False,
            latency_sec=resp.latency_sec,
            input_tokens=resp.input_tokens,
            output_tokens=resp.output_tokens,
            total_tokens=resp.total_tokens,
        )

    def _multi_hop_answer(self, question: str) -> AdaptiveResult:
        kag_res = self.kag_system.answer_with_meta(question)

        if kag_res.evidence_path and self.ABSTAIN_MESSAGE not in kag_res.answer:
            return AdaptiveResult(
                answer=kag_res.answer,
                route="multi_hop_graph",
                evidence_used=kag_res.evidence_path,
                revised_query=None,
                abstained=False,
                latency_sec=kag_res.latency_sec,
                input_tokens=kag_res.input_tokens,
                output_tokens=kag_res.output_tokens,
                total_tokens=kag_res.total_tokens,
            )

        return self._factual_answer(
            question, route_override="multi_hop_fallback_docs"
        )

    def _factual_answer(
        self,
        question: str,
        route_override: Optional[str] = None,
    ) -> AdaptiveResult:
        route = route_override or "factual_single_step"

        candidates = self.retriever.retrieve(question, top_k=10)
        is_good, _ = evaluate_evidence_quality(
            question, candidates, min_score=self.min_evidence_score
        )

        revised_q: Optional[str] = None
        if not is_good:
            revised_q = f"multi_query({question})"
            candidates = multi_query_retrieve(
                question=question,
                retriever=self.retriever,
                llm=self.llm_client,
                top_k=5,
            )
            is_good, _ = evaluate_evidence_quality(
                question, candidates, min_score=self.min_evidence_score
            )

        if not is_good or not candidates:
            return AdaptiveResult(
                answer=self.ABSTAIN_MESSAGE,
                route=route,
                evidence_used=[],
                revised_query=revised_q,
                abstained=True,
                latency_sec=0.0,
                input_tokens=0,
                output_tokens=0,
                total_tokens=0,
            )

        top3 = rerank_documents(
            question=question,
            candidate_docs=candidates,
            top_k=3,
            llm_client=self.llm_client,
        )
        compressed = extractive_compress(
            question, top3, max_sentences_per_doc=1
        )

        prompt = (
            "فقط بر اساس شواهد فشرده‌شدۀ زیر به پرسش پاسخ بده.\n"
            f"اگر پاسخ در شواهد نیست، دقیقاً بگو: «{self.ABSTAIN_MESSAGE}»\n\n"
            f"شواهد:\n{compressed}\n\n"
            f"پرسش: {question.strip()}\n"
            "پاسخ کوتاه و دقیق:"
        )

        resp: LLMResponse = self.llm_client.generate(
            prompt=prompt,
            system_instruction="تو یک دستیار دقیق هستی که فقط بر اساس شواهد ارائه‌شده پاسخ می‌دهی و از حدس زدن پرهیز می‌کنی.",
        )

        abstained = self.ABSTAIN_MESSAGE in resp.text

        return AdaptiveResult(
            answer=resp.text,
            route=route,
            evidence_used=[d.doc_id for d in top3],
            revised_query=revised_q,
            abstained=abstained,
            latency_sec=resp.latency_sec,
            input_tokens=resp.input_tokens,
            output_tokens=resp.output_tokens,
            total_tokens=resp.total_tokens,
        )

    def answer_with_meta(self, question: str) -> AdaptiveResult:
        if not question or not question.strip():
            raise ValueError("پرسش ورودی نمی‌تواند خالی باشد.")

        complexity = classify_question_complexity(question)

        if complexity == "simple":
            return self._simple_answer(question)
        if complexity == "multi_hop":
            return self._multi_hop_answer(question)
        return self._factual_answer(question)


def adaptive_answer(question: str) -> str:
    pipeline = AdaptiveRAGPipeline()
    return pipeline.answer_with_meta(question).answer