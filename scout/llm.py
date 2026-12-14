"""Gemini models: a primary model with a fallback model, and a structured-output call that retries on bad output."""

import logging
import re
import time
from typing import TypeVar

from langchain_core.messages import BaseMessage, HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel

from scout.config import get_settings

log = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)


class LLMError(RuntimeError):
    """Both models failed to return valid output."""


class LLMConfigError(RuntimeError):
    """The API key was rejected. Not transient, so the run stops instead of falling back."""


def raise_if_auth_error(e: BaseException) -> None:
    text = str(e)
    if any(t in text for t in ("API key not valid", "API_KEY_INVALID", "API key expired", "PERMISSION_DENIED",
                               "API key required")):
        raise LLMConfigError("Gemini rejected the API key. Check GOOGLE_API_KEY in .env (see README > Setup).") from e


def short_error(e: BaseException) -> str:
    """One readable line for run notes, e.g. '503 UNAVAILABLE (model overloaded)'."""
    text = str(e)
    if "RESOURCE_EXHAUSTED" in text or "429" in text[:40]:
        return "429 rate limit (Gemini free tier)"
    if "UNAVAILABLE" in text or "503" in text[:40]:
        return "503 model overloaded"
    if "DEADLINE" in text or "imeout" in text:
        return "timeout"
    return f"{type(e).__name__}: {text[:120]}"


def _rate_limit_wait(e: BaseException, attempt: int) -> float:
    """Seconds to wait before retrying after a 429/503; 0 for other errors (e.g. malformed output)."""
    text = str(e)
    if "RESOURCE_EXHAUSTED" in text or "429" in text[:40]:
        m = re.search(r"retry in ([\d.]+)s", text)  # the API says how long to wait
        return min(float(m.group(1)) + 1, 45) if m else 20
    if "UNAVAILABLE" in text or "503" in text[:40] or "DEADLINE" in text:
        return (10, 25)[min(attempt, 1)]  # overloaded: back off longer each time
    return 0


def chat_model(model: str, temperature: float = 0.0) -> ChatGoogleGenerativeAI:
    s = get_settings()
    return ChatGoogleGenerativeAI(
        model=model,
        temperature=temperature,
        google_api_key=s.google_api_key or None,
        max_retries=1,  # one quick client retry; structured_call handles longer rate-limit waits
        timeout=60,
    )


def models(temperature: float = 0.0) -> tuple[ChatGoogleGenerativeAI, ChatGoogleGenerativeAI]:
    s = get_settings()
    return chat_model(s.gemini_model, temperature), chat_model(s.gemini_fallback_model, temperature)


def structured_call(schema: type[T], messages: list[BaseMessage], temperature: float = 0.0, attempts: int = 3) -> T:
    """Ask for `schema`. The primary model falls back to the second model. If both fail: on malformed output,
    retry with the error fed back; on a rate limit / overload, wait as the API suggests, then retry."""
    msgs = list(messages)
    last_error: Exception | None = None
    for attempt in range(attempts):
        try:
            primary, fallback = models(temperature)
            runnable = primary.with_structured_output(schema).with_fallbacks([fallback.with_structured_output(schema)])
            result = runnable.invoke(msgs)
            if result is None:
                raise ValueError("model returned no structured output")
            return result if isinstance(result, schema) else schema.model_validate(result)
        except Exception as e:  # malformed output, validation error, API error
            raise_if_auth_error(e)
            last_error = e
            log.warning("structured_call %s attempt %d failed: %s", schema.__name__, attempt + 1, short_error(e))
            wait = _rate_limit_wait(e, attempt)
            if wait and attempt < attempts - 1:
                time.sleep(wait)
                continue
            msgs = list(messages) + [HumanMessage(
                f"Your previous answer was rejected: {str(e)[:300]}. "
                f"Answer again with valid output for the {schema.__name__} schema."
            )]
    raise LLMError(short_error(last_error) if last_error else "no output")
