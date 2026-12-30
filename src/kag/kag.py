from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
from itertools import permutations

import networkx as nx

from src.kag.graph import build_knowledge_graph
from src.kag.reasoning import (
    ReasoningStep,
    find_multi_hop_path,
    retrieve_entity_context,
)
from src.llm_client import GeminiClient, LLMResponse

NO_INFO_MESSAGE = "اطلاعات کافی در دانش موجود نیست."

KAG_SYSTEM_TEMPLATE = """تو یک دستیار هوشمند و دقیق هستی که فقط بر اساس «شواهد استخراج‌شده از گراف دانش» به پرسش‌ها پاسخ می‌دهی.
قوانین اکید:
1. پاسخ را کوتاه، دقیق و فقط بر پایۀ شواهد زیر بنویس.
2. از هیچ دانش بیرونی یا حدس و گمان استفاده نکن.
3. اگر شواهد برای پاسخ به پرسش کافی نیست، دقیقاً بنویس: «اطلاعات کافی در دانش موجود نیست.»
"""

ENTITY_ALIASES: Dict[str, str] = {
    "آریا": "آریا",
    "شرکت آریا": "آریا",
    "شرکت": "آریا",
    "آوا": "آوا",
    "سامانه هوشمند آوا": "آوا",
    "سامانۀ هوشمند آوا": "آوا",
    "python": "Python",
    "پایتون": "Python",
    "تیم هوش مصنوعی": "تیم هوش مصنوعی",
    "هوش مصنوعی": "تیم هوش مصنوعی",
    "نادری": "نادری",
    "خانم نادری": "نادری",
    "دانشگاه تهران": "دانشگاه تهران",
}

RELATION_KEYWORDS: List[Tuple[str, str]] = [
    ("توسعه دهنده", "توسعه‌دهندۀ"),
    ("توسعه‌دهنده", "توسعه‌دهندۀ"),
    ("مسئول توسعه", "توسعه‌دهندۀ"),
    ("مسئول توسعۀ", "توسعه‌دهندۀ"),
    ("زبان", "توسعه‌یافته با"),
    ("مبتنی بر", "توسعه‌یافته با"),
    ("توسعه داده", "توسعه‌یافته با"),
    ("محصول", "دارای محصول"),
    ("مدیر", "مدیر"),
    ("تحصیل", "تحصیلکرده در"),
    ("دانشگاه", "تحصیلکرده در"),
]


@dataclass
class KAGResult:
    answer: str
    evidence_path: List[str]
    evidence_text: str
    latency_sec: float
    input_tokens: int
    output_tokens: int
    total_tokens: int


def normalize_persian(text: str) -> str:
    return (
        text.lower()
        .replace("ي", "ی")
        .replace("ك", "ک")
        .replace("ۀ", "ه")
        .replace("\u200c", " ")
        .strip()
    )


def identify_entities_and_relations(
    question: str, graph: nx.MultiDiGraph
) -> Tuple[List[str], List[str]]:
    norm_q = normalize_persian(question)

    matched_entities: List[str] = []
    for alias, canonical in sorted(
        ENTITY_ALIASES.items(), key=lambda x: len(x), reverse=True
    ):
        if normalize_persian(alias) in norm_q and graph.has_node(canonical):
            if canonical not in matched_entities:
                matched_entities.append(canonical)

    matched_relations: List[str] = []
    found_with_pos: List[Tuple[int, str]] = []
    for keyword, relation_label in RELATION_KEYWORDS:
        pos = norm_q.find(normalize_persian(keyword))
        if pos != -1:
            found_with_pos.append((pos, relation_label))

    for _, rel in sorted(found_with_pos, key=lambda x: x):
        if rel not in matched_relations:
            matched_relations.append(rel)

    return matched_entities, matched_relations


class KAGSystem:
    def __init__(
        self,
        llm_client: Optional[GeminiClient] = None,
        graph: Optional[nx.MultiDiGraph] = None,
    ) -> None:
        if graph is None:
            self.graph, self.startup_time_sec = build_knowledge_graph()
        else:
            self.graph = graph
            self.startup_time_sec = 0.0
        self.llm_client = llm_client or GeminiClient()

    def _retrieve_evidence(self, question: str) -> Tuple[str, List[str]]:
        entities, relations = identify_entities_and_relations(question, self.graph)
        if not entities:
            return "", []

        multi_hop_steps: List[ReasoningStep] = []
        if len(relations) >= 2:
            for start_ent in reversed(entities):
                for r_len in range(len(relations), 1, -1):
                    for order in permutations(relations, r_len):
                        steps = find_multi_hop_path(self.graph, start_ent, list(order))
                        if steps:
                            multi_hop_steps = steps
                            break
                        if multi_hop_steps:
                            break
                    if multi_hop_steps:
                        break

        if multi_hop_steps:
            path_strings = [s.format_triple() for s in multi_hop_steps]
            evidence_text = "مسیر استدلال چندجهشی یافت‌شده در گراف:\n" + "\n".join(
                f"{idx}. {p}" for idx, p in enumerate(path_strings, start=1)
            )
            return evidence_text, path_strings

        fact_lines, graph_steps = retrieve_entity_context(
            self.graph, entities, max_hops=2
        )
        path_strings = [s.format_triple() for s in graph_steps]
        evidence_parts: List[str] = []
        if fact_lines:
            evidence_parts.append(
                "ویژگی‌های موجودیت‌ها:\n" + "\n".join(fact_lines)
            )
        if path_strings:
            evidence_parts.append(
                "روابط بازیابی‌شده از گراف:\n"
                + "\n".join(f"- {p}" for p in path_strings)
            )
        return "\n\n".join(evidence_parts), path_strings

    def answer_with_meta(self, question: str) -> KAGResult:
        if not question or not question.strip():
            raise ValueError("پرسش ورودی نمی‌تواند خالی باشد.")

        evidence_text, evidence_path = self._retrieve_evidence(question)

        if not evidence_text:
            return KAGResult(
                answer=NO_INFO_MESSAGE,
                evidence_path=[],
                evidence_text="",
                latency_sec=0.0,
                input_tokens=0,
                output_tokens=0,
                total_tokens=0,
            )

        user_prompt = (
            f"شواهد بازیابی‌شده از گراف دانش:\n{evidence_text}\n\n"
            f"پرسش کاربر: {question.strip()}\n"
            f"پاسخ دقیق فقط بر اساس شواهد بالا:"
        )

        llm_resp: LLMResponse = self.llm_client.generate(
            prompt=user_prompt,
            system_instruction=KAG_SYSTEM_TEMPLATE,
        )

        return KAGResult(
            answer=llm_resp.text,
            evidence_path=evidence_path,
            evidence_text=evidence_text,
            latency_sec=llm_resp.latency_sec,
            input_tokens=llm_resp.input_tokens,
            output_tokens=llm_resp.output_tokens,
            total_tokens=llm_resp.total_tokens,
        )

    def answer(self, question: str) -> Tuple[str, List[str]]:
        res = self.answer_with_meta(question)
        return res.answer, res.evidence_path


_default_kag_system: Optional[KAGSystem] = None


def get_default_kag_system() -> KAGSystem:
    global _default_kag_system
    if _default_kag_system is None:
        _default_kag_system = KAGSystem()
    return _default_kag_system


def kag_answer(question: str) -> Tuple[str, List[str]]:
    """Retrieve graph evidence, then generate a grounded answer."""
    system = get_default_kag_system()
    return system.answer(question)