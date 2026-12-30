import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

from src.config import BASE_DIR

@dataclass(frozen=True)
class RetrievedDoc:
    doc_id: str
    title: str
    text: str
    score: float


def normalize_text(text: str) -> str:
    cleaned = (
        text.lower()
        .replace("ی", "ي")
        .replace("ك", "ک")
        .replace("ۀ", "ه")
        .replace("\\u200c", " ")
    )
    tokens = re.findall(r"\w+", cleaned)
    return " ".join(tokens)


def tokenize(text: str) -> List[str]:
    stopwords = {
        "است", "در", "به", "از", "با", "که", "را", "این", "آن", "و", "یا", "چه", "کدام", "کیست", "چیست", "آیا", "می", "شود", "های",
    }
    tokens = normalize_text(text).split()
    return [t for t in tokens if len(t) > 1 and t not in stopwords]


class SimpleDocumentRetriever:
    def __init__(self, docs_path: Optional[Path] = None) -> None:
        self.docs_path = docs_path or (BASE_DIR / "data" / "documents_05.json")
        if not self.docs_path.exists():
            raise FileNotFoundError(
                f"فایل اسناد بخش ۰.۵ یافت نشد: {self.docs_path}"
            )
        with open(self.docs_path, "r", encoding="utf-8") as f:
            self.documents: List[Dict[str, str]] = json.load(f)

        self._doc_tokens: List[Counter[str]] = []
        self._idf: Dict[str, float] = {}
        self._build_index()

    def _build_index(self) -> None:
        df: Counter[str] = Counter()
        num_docs = len(self.documents)

        for doc in self.documents:
            full_text = f"{doc.get('title', '')} {doc.get('text', '')}"
            tokens = tokenize(full_text)
            tf = Counter(tokens)
            self._doc_tokens.append(tf)
            for term in tf.keys():
                df[term] += 1

        self._idf = {
            term: math.log((num_docs + 1) / (freq + 1)) + 1.0
            for term, freq in df.items()
        }

    def retrieve(self, query: str, top_k: int = 5) -> List[RetrievedDoc]:
        q_tokens = tokenize(query)
        if not q_tokens:
            return []

        q_tf = Counter(q_tokens)
        q_vec = {t: cnt * self._idf.get(t, 1.0) for t, cnt in q_tf.items()}
        q_norm = math.sqrt(sum(v * v for v in q_vec.values())) or 1.0

        scored: List[RetrievedDoc] = []

        for doc, d_tf in zip(self.documents, self._doc_tokens):
            d_vec = {t: cnt * self._idf.get(t, 1.0) for t, cnt in d_tf.items()}
            d_norm = math.sqrt(sum(v * v for v in d_vec.values())) or 1.0
            dot = sum(q_vec[t] * d_vec.get(t, 0.0) for t in q_vec)
            score = round(dot / (q_norm * d_norm), 4)
            scored.append(
                RetrievedDoc(
                    doc_id=doc["id"],
                    title=doc["title"],
                    text=doc["text"],
                    score=score,
                )
            )

        scored.sort(key=lambda x: x.score, reverse=True)
        return scored[:top_k]