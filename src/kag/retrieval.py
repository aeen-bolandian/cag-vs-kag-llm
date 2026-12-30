from typing import List
import networkx as nx

def search_relation(
    graph: nx.MultiDiGraph, entity: str, relation: str
) -> List[str]:
    """Return neighbors connected by the requested relation."""
    if not entity or not relation:
        return []

    if not graph.has_node(entity):
        return []

    results: List[str] = []

    for _, target, edge_data in graph.out_edges(entity, data=True):
        if edge_data.get("relation") == relation:
            if target not in results:
                results.append(target)

    return results