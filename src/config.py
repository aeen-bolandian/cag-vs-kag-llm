import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

@dataclass(frozen=True)
class Settings:

    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "")
    gemini_model: str = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    temperature: float = float(os.getenv("LLM_TEMPRATURE", 0.0))
    max_output_tokens: int = int(os.getenv("LLM_MAX_TOKENS", 512))
    data_path: Path = BASE_DIR / "data" / "company.json"

    def validate(self) -> None:
        if not self.gemini_api_key:
            raise ValueError(
                "GEMINI_API_KEY is not set. Please set it in the .env file or as an environment variable."
            )
        if not self.data_path.exists():
            raise FileNotFoundError(
                f"Data file not found at {self.data_path}. Please ensure the file exists."
            )

settings = Settings()