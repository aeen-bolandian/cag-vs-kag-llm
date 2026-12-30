import json
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.cag.cag import CAGSystem
from src.config import BASE_DIR
from src.evaluation.metrics import compute_all_text_metrics
from src.evaluation.ragas_eval import evaluate_ragas_style
from src.kag.graph import build_knowledge_graph
from src.kag.kag import KAGSystem
from src.llm_client import GeminiClient
from src.optimization.adaptive import AdaptiveRAGPipeline
from src.optimization.retriever import SimpleDocumentRetriever


@dataclass
class QuestionEvalRecord:
    question_id: str
    question_type: str
    answer_style: str
    system_name: str
    question: str
    reference_answer: str
    prediction: str
    retrieved_contexts: List[str]
    exact_match: float
    f1: float
    rouge_l: float
    faithfulness: float
    context_recall: float
    answer_relevancy: float
    mean_latency_sec: float
    std_latency_sec: float
    latencies_sec: List[float]
    mean_input_tokens: float
    mean_output_tokens: float


def load_eval_dataset(path: Optional[Path] = None) -> List[Dict[str, Any]]:
    dataset_path = path or (BASE_DIR / "data" / "eval_dataset_20.jsonl")
    if not dataset_path.exists():
        raise FileNotFoundError(
            f"فایل مجموعه‌دادۀ ارزیابی یافت نشد: {dataset_path}"
        )

    rows: List[Dict[str, Any]] = []
    with open(dataset_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _resolve_evidence_texts(
    evidence_items: List[str],
    doc_lookup: Dict[str, str],
) -> List[str]:
    resolved: List[str] = []
    for item in evidence_items:
        if item in doc_lookup:
            resolved.append(doc_lookup[item])
        else:
            resolved.append(item)
    return resolved


def _run_single_system_once(
    system_name: str,
    question: str,
    cag: CAGSystem,
    kag: KAGSystem,
    optimized: AdaptiveRAGPipeline,
    cag_context_text: str,
    doc_lookup: Dict[str, str],
) -> Dict[str, Any]:
    t0 = time.perf_counter()

    if system_name == "CAG":
        res = cag.answer_with_meta(question)
        elapsed = (
            res.latency_sec
            if res.latency_sec > 0
            else round(time.perf_counter() - t0, 4)
        )
        return {
            "answer": res.text,
            "contexts": [cag_context_text] if cag_context_text else [],
            "latency_sec": elapsed,
            "input_tokens": res.input_tokens,
            "output_tokens": res.output_tokens,
        }

    if system_name == "KAG":
        res = kag.answer_with_meta(question)
        elapsed = (
            res.latency_sec
            if res.latency_sec > 0
            else round(time.perf_counter() - t0, 4)
        )
        return {
            "answer": res.answer,
            "contexts": list(res.evidence_path),
            "latency_sec": elapsed,
            "input_tokens": res.input_tokens,
            "output_tokens": res.output_tokens,
        }

    if system_name == "Optimized":
        res = optimized.answer_with_meta(question)
        elapsed = (
            res.latency_sec
            if res.latency_sec > 0
            else round(time.perf_counter() - t0, 4)
        )
        return {
            "answer": res.answer,
            "contexts": _resolve_evidence_texts(res.evidence_used, doc_lookup),
            "latency_sec": elapsed,
            "input_tokens": res.input_tokens,
            "output_tokens": res.output_tokens,
        }

    raise ValueError(f"نام سامانۀ نامعتبر: {system_name}")


def evaluate_all_systems(
    dataset: List[Dict[str, Any]],
    cag: CAGSystem,
    kag: KAGSystem,
    optimized: AdaptiveRAGPipeline,
    cag_context_text: str,
    doc_lookup: Dict[str, str],
    repeats: int = 3,
    checkpoint_path: Optional[Path] = None,
) -> List[QuestionEvalRecord]:
    systems = ["CAG", "KAG", "Optimized"]
    records: List[QuestionEvalRecord] = []
    total_steps = len(dataset) * len(systems)
    step = 0

    for row in dataset:
        q_id = row["id"]
        q_type = row["type"]
        ans_style = row.get("answer_style", "short")
        question = row["question"]
        reference = row["reference_answer"]
        supporting_ev = row.get("supporting_evidence", [])

        for sys_name in systems:
            step += 1
            print(
                f"[{step}/{total_steps}] {sys_name} | {q_id} ({q_type}): {question}",
                flush=True,
            )

            runs: List[Dict[str, Any]] = []
            for _ in range(repeats):
                run_out = _run_single_system_once(
                    system_name=sys_name,
                    question=question,
                    cag=cag,
                    kag=kag,
                    optimized=optimized,
                    cag_context_text=cag_context_text,
                    doc_lookup=doc_lookup,
                )
                runs.append(run_out)

            primary = runs[0]

            latencies = [float(x["latency_sec"]) for x in runs]
            mean_lat = round(statistics.mean(latencies), 4)
            std_lat = (
                round(statistics.stdev(latencies), 4)
                if len(latencies) > 1
                else 0.0
            )
            mean_in_tok = round(
                statistics.mean(x["input_tokens"] for x in runs), 2
            )
            mean_out_tok = round(
                statistics.mean(x["output_tokens"] for x in runs), 2
            )

            text_metrics = compute_all_text_metrics(
                primary["answer"], reference
            )
            ragas_scores = evaluate_ragas_style(
                question=question,
                answer=primary["answer"],
                retrieved_contexts=primary["contexts"],
                supporting_evidence=supporting_ev,
            )

            rec = QuestionEvalRecord(
                question_id=q_id,
                question_type=q_type,
                answer_style=ans_style,
                system_name=sys_name,
                question=question,
                reference_answer=reference,
                prediction=primary["answer"],
                retrieved_contexts=primary["contexts"],
                exact_match=text_metrics["exact_match"],
                f1=text_metrics["f1"],
                rouge_l=text_metrics["rouge_l"],
                faithfulness=ragas_scores.faithfulness,
                context_recall=ragas_scores.context_recall,
                answer_relevancy=ragas_scores.answer_relevancy,
                mean_latency_sec=mean_lat,
                std_latency_sec=std_lat,
                latencies_sec=latencies,
                mean_input_tokens=mean_in_tok,
                mean_output_tokens=mean_out_tok,
            )
            records.append(rec)

            if checkpoint_path is not None:
                checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
                with open(checkpoint_path, "w", encoding="utf-8") as cf:
                    json.dump(
                        [asdict(r) for r in records],
                        cf,
                        ensure_ascii=False,
                        indent=2,
                    )

    return records


def summarize_results(
    records: List[QuestionEvalRecord],
) -> Dict[str, Any]:
    systems = ["CAG", "KAG", "Optimized"]
    q_types = ["direct", "multi_hop", "out_of_knowledge"]

    overall: Dict[str, Dict[str, float]] = {}
    by_type: Dict[str, Dict[str, Dict[str, float]]] = {}

    for sys_name in systems:
        sys_recs = [r for r in records if r.system_name == sys_name]
        if not sys_recs:
            continue

        all_lats = [lat for r in sys_recs for lat in r.latencies_sec]

        overall[sys_name] = {
            "exact_match": round(
                statistics.mean(r.exact_match for r in sys_recs), 4
            ),
            "f1": round(statistics.mean(r.f1 for r in sys_recs), 4),
            "rouge_l": round(
                statistics.mean(r.rouge_l for r in sys_recs), 4
            ),
            "faithfulness": round(
                statistics.mean(r.faithfulness for r in sys_recs), 4
            ),
            "context_recall": round(
                statistics.mean(r.context_recall for r in sys_recs), 4
            ),
            "answer_relevancy": round(
                statistics.mean(r.answer_relevancy for r in sys_recs), 4
            ),
            "mean_latency_sec": round(statistics.mean(all_lats), 4),
            "std_latency_sec": (
                round(statistics.stdev(all_lats), 4)
                if len(all_lats) > 1
                else 0.0
            ),
            "mean_input_tokens": round(
                statistics.mean(r.mean_input_tokens for r in sys_recs), 2
            ),
            "mean_output_tokens": round(
                statistics.mean(r.mean_output_tokens for r in sys_recs), 2
            ),
        }

        by_type[sys_name] = {}
        for qt in q_types:
            qt_recs = [r for r in sys_recs if r.question_type == qt]
            if not qt_recs:
                continue
            by_type[sys_name][qt] = {
                "count": len(qt_recs),
                "exact_match": round(
                    statistics.mean(r.exact_match for r in qt_recs), 4
                ),
                "f1": round(statistics.mean(r.f1 for r in qt_recs), 4),
                "rouge_l": round(
                    statistics.mean(r.rouge_l for r in qt_recs), 4
                ),
                "faithfulness": round(
                    statistics.mean(r.faithfulness for r in qt_recs), 4
                ),
                "context_recall": round(
                    statistics.mean(r.context_recall for r in qt_recs), 4
                ),
                "mean_latency_sec": round(
                    statistics.mean(r.mean_latency_sec for r in qt_recs), 4
                ),
            }

    return {"overall": overall, "by_type": by_type}


def build_default_systems(
    llm_client: Optional[GeminiClient] = None,
) -> tuple[CAGSystem, KAGSystem, AdaptiveRAGPipeline, str, Dict[str, str]]:
    llm = llm_client or GeminiClient()

    cag = CAGSystem(llm_client=llm)
    cag_context_text = getattr(cag, "knowledge_text", "")

    graph, _ = build_knowledge_graph()
    kag = KAGSystem(llm_client=llm, graph=graph)

    retriever = SimpleDocumentRetriever()
    doc_lookup = {
        d["id"]: f"{d['title']}: {d['text']}" for d in retriever.documents
    }

    optimized = AdaptiveRAGPipeline(
        llm_client=llm, retriever=retriever, kag_system=kag
    )

    return cag, kag, optimized, cag_context_text, doc_lookup