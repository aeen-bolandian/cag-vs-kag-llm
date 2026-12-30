import json
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import networkx as nx

from src.config import settings

def build_knowledge_graph(
        data_path: Path = settings.data_path,
) -> Tuple[nx.MultiDiGraph, float]:
    start_time = time.perf_counter()

    if not data_path.exists():
        raise (f"فایل داده شرکت یافت نشد: {data_path}")

    with open(data_path, "r", encoding="utf-8") as f:
        data: Dict[str, Any] = json.load(f)

    graph = nx.MultiDiGraph()

    triples: List[Dict[str, str]] = data.get("triples", [])
    for item in triples:
        source = item["source"]
        target = item["target"]
        relation = item["relation"]
        source_type = item.get("source_type", "نامشخص")
        target_type = item.get("target_type", "نامشخص")

        if not graph.has_node(source):
            graph.add_node(source, node_type=source_type)
        if not graph.has_node(target):
            graph.add_node(target, note_type=target_type)

        graph.add_edge(source, target, relation=relation)

    if graph.has_node("آریا"):
        graph.nodes["آریا"]["founded_year"] = "۱۳۹۵"
        graph.nodes["آریا"]["domain"] = "توسعه نرم افزار"

    if graph.has_node("آوا"):
        graph.nodes["آوا"]["full_name"] = "سامانه هوشمند آوا"

    build_time = round(time.perf_counter() - start_time, 6)
    return graph, build_time


def format_graph_summary(graph: nx.MultiDiGraph) -> str:
    lines = [
        f"تعداد گره ها: {graph.number_of_nodes()} | تعداد یال ها: {graph.number_of_edges}", "\n--- گره ها ---",
    ]
    for node, attrs in graph.nodes(data=True):
        lines.append(f"• {node}: {attrs}")
    lines.append("\n--- (سه تایی ها) یال ها ---")
    for u, v, data in graph.edges(data=True):
        lines.append(f"• ({u}) --[{data.get('relation', '')}]--&gt; ({v})")
        return "\n".join(lines)