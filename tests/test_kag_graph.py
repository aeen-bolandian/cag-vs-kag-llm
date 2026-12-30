import networkx as nx

from src.kag.graph import build_knowledge_graph
from src.kag.retrieval import search_relation

def test_graph_creation() -> None:
    graph, build_time = build_knowledge_graph()

    assert isinstance(graph, nx.MultiDiGraph)
    assert build_time >= 0
    assert graph.number_of_nodes() == 6
    assert graph.number_of_edges() == 5

    assert graph.nodes["آریا"]["node_type"] == "شرکت"
    assert graph.nodes["آریا"]["founded_year"] == "۱۳۹۵"
    assert graph.nodes["نادری"]["node_type"] == "شخص"


def test_search_relation() -> None:
    graph, _ = build_knowledge_graph()

    assert search_relation(graph, "آریا", "دارای محصول") == ["آوا"] 
    assert search_relation(graph, "آوا", "توسعه‌یافته با") == ["Python"] 
    assert search_relation(graph, "نادری", "مدیر") == ["تیم هوش مصنوعی"] 
    assert search_relation(graph, "نادری", "تحصیلکرده در") == ["دانشگاه تهران"]
    assert search_relation(graph, "آریا", "شعبۀ خارجی") == [] 
    assert search_relation(graph, "شرکت ناشناس", "دارای محصول") == []