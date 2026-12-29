import json
from src.config import settings

def test_data_loading():
    assert settings.data_path.exists(), f"Data file not found at {settings.data_path}"

    with open(settings.data_path, "r", encoding="utf-8") as f:
        data = json.load(f)

        assert "facts" in data and isinstance(data["facts"], list)
        assert "triples" in data and isinstance(data["triples"], list)
        assert len(data["facts"]) == 7, f"Expected 7 facts, found {len(data['facts'])}"
        assert len(data["triples"]) == 5, f"Expected 5 triples, found {len(data['triples'])}"

        for triple in data["triples"]:
            assert {"source", "relation", "target"}.issubset(triple.keys())