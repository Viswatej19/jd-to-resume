"""Shared OpenAI structured-output client with explicit API selection, retries, and redacted logs."""
from __future__ import annotations

import logging
import time
from typing import Any, Dict, Optional, Tuple, Type, TypeVar

from openai import APIConnectionError, APITimeoutError, InternalServerError, OpenAI, RateLimitError
from pydantic import BaseModel, ValidationError

from src.schemas import LLMStageLog

logger = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)

# Verified USD pricing per 1M tokens (input, output)
MODEL_PRICING_PER_1M: Dict[str, Tuple[float, float]] = {
    "gpt-6.2-sol": (2.00, 10.00),
    "gpt-4.1": (2.00, 8.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1-nano": (0.10, 0.40),
    "gpt-4o": (2.50, 10.00),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-5": (1.25, 10.00),
    "gpt-5-mini": (0.25, 2.00),
    "o4-mini": (1.10, 4.40),
    "o3": (2.00, 8.00),
}


def redact_api_key(api_key: str) -> str:
    """Redact API keys before writing any logs."""
    k = api_key.strip()
    if len(k) <= 10:
        return "***"
    return f"{k[:6]}...{k[-4:]}"


def supports_temperature(model: str) -> bool:
    """Only legacy GPT-3.5 / GPT-4 / GPT-4o / GPT-4.1 models accept explicit temperature."""
    m = model.strip().lower()
    return m.startswith(("gpt-4", "gpt-3.5"))


def estimate_api_cost(
    model: str, prompt_tokens: int, completion_tokens: int
) -> Tuple[float, bool]:
    """Return (estimated_cost_usd, is_fallback_rate)."""
    normalized = model.strip().lower()
    pricing = MODEL_PRICING_PER_1M.get(normalized)
    is_fallback = False
    if pricing is None:
        for prefix, rates in MODEL_PRICING_PER_1M.items():
            if normalized.startswith(prefix):
                pricing = rates
                break
    if pricing is None:
        pricing = (2.00, 10.00)
        is_fallback = True
    in_rate, out_rate = pricing
    cost = round((prompt_tokens * in_rate + completion_tokens * out_rate) / 1_000_000, 6)
    return cost, is_fallback


def _call_with_temperature_fallback(parse_fn, kwargs: Dict[str, Any]):
    """Invoke parse_fn and automatically retry without temperature if rejected by the model."""
    try:
        return parse_fn(**kwargs)
    except Exception as exc:
        if "temperature" in kwargs and "temperature" in str(exc).lower():
            retry_kwargs = {k: v for k, v in kwargs.items() if k != "temperature"}
            return parse_fn(**retry_kwargs)
        raise


def call_structured_openai(
    *,
    stage: str,
    response_model: Type[T],
    system_prompt: str,
    user_prompt: str,
    api_key: str,
    model: str = "gpt-4.1",
    base_url: Optional[str] = None,
    use_responses_api: Optional[bool] = None,
    temperature: float = 0.1,
    max_retries: int = 3,
    client: Optional[OpenAI] = None,
) -> Tuple[T, LLMStageLog]:
    """Call OpenAI Structured Outputs with explicit API mode, exponential backoff, and logging."""
    if not client:
        if not api_key or not api_key.strip():
            raise ValueError("Missing OPENAI_API_KEY.")
        client_kwargs: Dict[str, Any] = {"api_key": api_key.strip()}
        if base_url and base_url.strip():
            client_kwargs["base_url"] = base_url.strip()
        client = OpenAI(**client_kwargs)

    # Explicit API mode selection rather than brittle exception-string inspection
    if use_responses_api is None:
        use_responses = not bool(base_url and base_url.strip())
    else:
        use_responses = use_responses_api

    last_exc: Optional[Exception] = None
    t0 = time.perf_counter()

    for attempt in range(max_retries):
        try:
            prompt_tokens = 0
            completion_tokens = 0
            total_tokens = 0
            request_id: Optional[str] = None
            parsed: Optional[T] = None

            if use_responses:
                resp_kwargs: Dict[str, Any] = {
                    "model": model,
                    "instructions": system_prompt,
                    "input": user_prompt,
                    "text_format": response_model,
                    "store": False,
                }
                if supports_temperature(model):
                    resp_kwargs["temperature"] = temperature
                resp = _call_with_temperature_fallback(client.responses.parse, resp_kwargs)
                request_id = getattr(resp, "_request_id", None) or getattr(resp, "id", None)
                parsed = getattr(resp, "output_parsed", None)
                if getattr(resp, "usage", None) is not None:
                    prompt_tokens = int(getattr(resp.usage, "input_tokens", 0) or 0)
                    completion_tokens = int(getattr(resp.usage, "output_tokens", 0) or 0)
                    total_tokens = int(
                        getattr(resp.usage, "total_tokens", prompt_tokens + completion_tokens)
                        or (prompt_tokens + completion_tokens)
                    )
            else:
                chat_kwargs: Dict[str, Any] = {
                    "model": model,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    "response_format": response_model,
                }
                if supports_temperature(model):
                    chat_kwargs["temperature"] = temperature
                comp = _call_with_temperature_fallback(client.chat.completions.parse, chat_kwargs)
                request_id = getattr(comp, "_request_id", None) or getattr(comp, "id", None)
                msg = comp.choices[0].message
                if getattr(msg, "refusal", None):
                    raise RuntimeError(f"OpenAI refused structured output in {stage}: {msg.refusal}")
                parsed = getattr(msg, "parsed", None)
                if getattr(comp, "usage", None) is not None:
                    prompt_tokens = int(getattr(comp.usage, "prompt_tokens", 0) or 0)
                    completion_tokens = int(getattr(comp.usage, "completion_tokens", 0) or 0)
                    total_tokens = int(
                        getattr(comp.usage, "total_tokens", prompt_tokens + completion_tokens)
                        or (prompt_tokens + completion_tokens)
                    )

            if parsed is None:
                raise RuntimeError(f"OpenAI returned empty parsed payload in stage '{stage}'.")

            validated = response_model.model_validate(parsed)
            latency = round(time.perf_counter() - t0, 2)
            api_mode = "responses" if use_responses else "chat.completions"
            logger.info(
                "LLM stage=%s model=%s mode=%s req_id=%s key=%s tokens=%d/%d latency=%.2fs",
                stage,
                model,
                api_mode,
                request_id,
                redact_api_key(api_key or "mock"),
                prompt_tokens,
                completion_tokens,
                latency,
            )
            log = LLMStageLog(
                stage=stage,
                model=model,
                request_id=request_id,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens or (prompt_tokens + completion_tokens),
                latency_seconds=latency,
                api_mode=api_mode,
            )
            return validated, log

        except (
            RateLimitError,
            APIConnectionError,
            APITimeoutError,
            InternalServerError,
            ValidationError,
        ) as exc:
            last_exc = exc
            if attempt + 1 >= max_retries:
                break
            sleep_s = min(8.0, 1.5 * (2**attempt))
            logger.warning(
                "Retrying stage=%s after %s (attempt %d/%d in %.1fs)",
                stage,
                type(exc).__name__,
                attempt + 1,
                max_retries,
                sleep_s,
            )
            time.sleep(sleep_s)

    raise RuntimeError(f"Stage '{stage}' failed after {max_retries} attempts: {last_exc}") from last_exc
