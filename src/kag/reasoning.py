from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

import networkx as nx

@dataclass(frozen=True)
class ReasoningStep:
    source: str
    relation: str
    target: str
    direction: str

    def format_triple(self) -> str:
        return f"({self.source} --[{self.relation}]--> ({self.target}))"

def find_multi_hop_path(
        graph: nx.MultiDiGraph,
        start_entity: str,
        expected_relations: List[str]
) -> List[ReasoningStep]:
    if not start_entity or not expected_relations or not graph.has_node(start_entity):
        return []

    queue: deque[Tuple[str, int, List[ReasoningStep]]] = deque(
        [(start_entity, 0, [])]
    )

    while queue:
        current_node, rel_idx, path = queue.popleft()

        if rel_idx == len(expected_relations):
            return path

        target_relation = expected_relations[rel_idx]
        visited_in_path: Set[str] = {start_entity}
        for step in path:
            visited_in_path.add(step.source)
            visited_in_path.add(step.target)

        for _, neighbor, edge_data in graph.out_edges(current_node, data=True):
            if edge_data.get("relation") == target_relation and neighbor not in visited_in_path:
                step = ReasoningStep(
                    source=current_node,
                    relation=target_relation,
                    target=neighbor,
                    direction="forward"
                )
                queue.append((neighbor, rel_idx + 1, path + [step]))

        for neighbor, _, edge_dadta in graph.in_edges(current_node, data=True):
            if edge_dadta.get("relation") == target_relation and neighbor not in visited_in_path:
                step = ReasoningStep(
                    source=neighbor,
                    relation=target_relation,
                    target=current_node,
                    direction="inverse",
                )
                queue.append((neighbor, rel_idx + 1, path + [step]))

    return []


def retrieve_entity_context(
    graph: nx.MultiDiGraph,
    entities: List[str],
    max_hops: int = 2,
) -> Tuple[List[str], List[ReasoningStep]]:
    fact_lines: List[str] = []
    collected_steps: List[ReasoningStep] = []
    seen_triples: Set[Tuple[str, str, str]] = set()
    visited_nodes: Set[str] = set()
    queue: deque[Tuple[str, int]] = deque()

    for ent in entities:
        if graph.has_node(ent):
            queue.append((ent, 0))
            visited_nodes.add(ent)

    attr_labels: Dict[str, str] = {
        "founded_year": "سال تأسیس",
        "domain": "حوزۀ فعالیت",
        "full_name": "نام کامل",
        "title": "عنوان",
    }

    while queue:
        node, depth = queue.popleft()
        node_attrs = graph.nodes[node]
        node_type = node_attrs.get("node_type", "")

        if node_type:
            fact_lines.append(
                f"- موجودیت «{node}» از نوع «{node_type}» است."
            )

        for key, label in attr_labels.items():
            if key in node_attrs:
                fact_lines.append(
                    f"- {label} «{node}»: {node_attrs[key]}"
                )

        if depth >= max_hops:
            continue

        for u, v, data in graph.out_edges(node, data=True):
            rel = data.get("relation", "")
            triple = (u, rel, v)
            if triple not in seen_triples:
                seen_triples.add(triple)
                collected_steps.append(
                    ReasoningStep(
                        source=u, relation=rel, target=v, direction="forward"
                    )
                )
                if v not in visited_nodes:
                    visited_nodes.add(v)
                    queue.append((v, depth + 1))

        for u, v, data in graph.in_edges(node, data=True):
            rel = data.get("relation", "")
            triple = (u, rel, v)
            if triple not in seen_triples:
                seen_triples.add(triple)
                collected_steps.append(
                    ReasoningStep(
                        source=u, relation=rel, target=v, direction="inverse"
                    )
                )
                if u not in visited_nodes:
                    visited_nodes.add(u)
                    queue.append((u, depth + 1))

    return fact_lines, collected_steps