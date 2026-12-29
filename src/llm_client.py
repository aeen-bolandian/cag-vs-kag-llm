import time
from dataclasses import dataclass
from typing import Optional

from google import genai
from google.genai import types

from src.config import settings

@dataclass
class LLMResponse:

    text: str
    latency_sec: float
    input_tokens: int
    output_tokens: int
    total_tokens: int

class GeminiClient:
    
    def __init__(self) -> None:
        settings.validate()
        self.client = genai.Client(api_key=settings.gemini_api_key)
        self.model_name = settings.gemini_model
        self.generation_config = types.GenerateContentConfig(
            temperature=settings.temperature,
            max_output_tokens=settings.max_output_tokens,
        )

    def generate(
            self, prompt: str, system_instruction: Optional[str] = None
    ) -> LLMResponse:
        config = types.GenerateContentConfig(
            temperature=settings.temperature,
            max_output_tokens=settings.max_output_tokens,
            system_instruction=system_instruction,
        )

        start_time = time.perf_counter()
        try:
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=prompt,
                config=config,
            )
        except Exception as exc:
            raise RuntimeError(f"Error connecting to Gemini API: {exc}") from exc
        elapsed = time.perf_counter() - start_time

        usage = response.usage_metadata
        input_tokens = getattr(usage, "prompt_token_count", 0) or 0
        output_tokens = getattr(usage, "candidates_token_count", 0) or 0
        total_tokens = getattr(usage, "total_token_count", 0) or (
            input_tokens + output_tokens
        )

        return LLMResponse(
            text=(response.text or "").strip(),
            latency_sec=round(elapsed, 4),
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
        )