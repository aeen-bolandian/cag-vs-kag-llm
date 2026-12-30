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
    def __init__(
        self,
        model_name: Optional[str] = None,
        api_key: Optional[str] = None,
        min_interval_sec: float = 4.2,
    ) -> None:
        self.api_key = api_key or settings.gemini_api_key
        if not self.api_key:
            raise ValueError("کلید GEMINI_API_KEY در فایل .env تنظیم نشده است.")
        self.model_name = model_name or settings.gemini_model
        self.client = genai.Client(api_key=self.api_key)
        self._min_interval_sec = min_interval_sec
        self._last_request_time: float = 0.0

    def generate(self, prompt: str, system_instruction: str = "") -> LLMResponse:
        elapsed_since_last = time.perf_counter() - self._last_request_time
        if (
            self._last_request_time > 0
            and elapsed_since_last < self._min_interval_sec
        ):
            time.sleep(self._min_interval_sec - elapsed_since_last)

        max_retries = 3
        response = None
        latency = 0.0

        for attempt in range(max_retries):
            start_time = time.perf_counter()
            try:
                self._last_request_time = start_time
                response = self.client.models.generate_content(
                    model=self.model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=system_instruction or None,
                        temperature=settings.temperature,
                        max_output_tokens=settings.max_output_tokens,
                    ),
                )
                latency = round(time.perf_counter() - start_time, 4)
                break
            except Exception as exc:
                err_msg = str(exc)
                is_transient_error = (
                    "429" in err_msg
                    or "RESOURCE_EXHAUSTED" in err_msg
                    or "503" in err_msg
                    or "UNAVAILABLE" in err_msg
                )
                if is_transient_error and attempt < max_retries - 1:
                    err_code = "429" if ("429" in err_msg or "RESOURCE_EXHAUSTED" in err_msg) else "503"
                    print(
                        f"  [API Retry] خطای موقت ({err_code}) مکث ۲۰ ثانیه ای پیش از تلاش مجدد: ({attempt + 1}/{max_retries})...",
                        flush=True
                    )
                    time.sleep(20)
                    continue
                raise RuntimeError(
                    f"Error connecting to Gemini API: {exc}"
                ) from exc

        text = (response.text or "").strip() if response else ""
        usage = getattr(response, "usage_metadata", None)
        input_tokens = (
            (getattr(usage, "prompt_token_count", 0) or 0) if usage else 0
        )
        output_tokens = (
            (getattr(usage, "candidates_token_count", 0) or 0) if usage else 0
        )
        total_tokens = (
            (getattr(usage, "total_token_count", 0) or (input_tokens + output_tokens))
            if usage
            else 0
        )

        return LLMResponse(
            text=text,
            latency_sec=latency,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
        )