import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List

from src.config import settings

@dataclass(frozen=True)
class PreloadedKnowledge:

    company_name: str
    facts: List[str]
    fixed_context: str
    startup_time_sec: float


def load_company_knowledge(data_path: Path = settings.data_path) -> PreloadedKnowledge:
    start_time = time.perf_counter()

    if not data_path.exists():
        raise FileNotFoundError(
            f"Data file not found at {data_path}. Please ensure the file exists."
        )
    with open(data_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    company_name = data.get("company_name", "شرکت")
    facts: List[str] = data.get("facts", [])
    if not facts:
        raise ValueError(f"No facts found in the data file at {data_path}.")

    formatted_facts = "\n".join(f"- {fact}" for fact in facts)
    fixed_context = (
        f"اطلاعات زیر مربوط به شرکت {company_name} است:\n"
        f"{formatted_facts}\n"
        "لطفاً از این اطلاعات برای پاسخ به سوالات استفاده کنید."
    )

    startup_time = round(time.perf_counter() - start_time, 6)
    return PreloadedKnowledge(
        company_name=company_name,
        facts=facts,
        fixed_context=fixed_context,
        startup_time_sec=startup_time,
    )