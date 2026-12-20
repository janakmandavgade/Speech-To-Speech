"""Answer a question with an LLM: OpenRouter (free models), then Groq, then Gemini."""

import logging
import re
from functools import lru_cache
from typing import Callable

from utils import config
from utils.http import session

log = logging.getLogger(__name__)


class LLMError(RuntimeError):
    pass


@lru_cache(maxsize=1)
def system_prompt() -> str:
    try:
        return config.SYSTEM_PROMPT_FILE.read_text(encoding="utf-8").strip()
    except OSError:
        log.warning("System prompt file %s not found; using a generic prompt.", config.SYSTEM_PROMPT_FILE)
        return "You are a helpful assistant."


def _user_message(question: str) -> str:
    return (
        f"Answer in at most {config.ANSWER_WORDS} words, in plain spoken sentences "
        f"(no markdown, lists or emojis; the answer is read aloud).\nQuery: {question}"
    )


def _chat_completion(base_url: str, api_key: str, model: str, question: str, extra_headers=None) -> tuple[str, str]:
    """Call an OpenAI-compatible /chat/completions endpoint. Return (text, model that answered)."""
    response = session().post(
        f"{base_url}/chat/completions",
        headers={"Authorization": f"Bearer {api_key}", **(extra_headers or {})},
        json={
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt()},
                {"role": "user", "content": _user_message(question)},
            ],
        },
        timeout=config.LLM_TIMEOUT,
    )
    try:
        body = response.json()
    except ValueError:
        raise LLMError(f"HTTP {response.status_code}, non-JSON body") from None
    if response.status_code != 200 or "error" in body:
        error = body.get("error")
        message = error.get("message") if isinstance(error, dict) else error
        raise LLMError(f"HTTP {response.status_code}: {message or body}")
    choices = body.get("choices") or []
    text = (choices[0].get("message", {}).get("content") if choices else None) or ""
    if not text.strip():
        raise LLMError("empty answer")
    return text, body.get("model", model)


def _query_openrouter(question: str, model: str) -> str:
    headers = {}
    if config.OPENROUTER_SITE_URL:
        headers["HTTP-Referer"] = config.OPENROUTER_SITE_URL
    if config.OPENROUTER_APP_NAME:
        headers["X-Title"] = config.OPENROUTER_APP_NAME
    text, used = _chat_completion(config.OPENROUTER_BASE_URL, config.OPENROUTER_API_KEY, model, question, headers)
    log.info("OpenRouter answered with %s", used)
    return text


def _query_groq(question: str, model: str) -> str:
    text, _ = _chat_completion(config.GROQ_BASE_URL, config.GROQ_API_KEY, model, question)
    return text


@lru_cache(maxsize=1)
def _gemini_client():
    from google import genai
    from google.genai import types

    return genai.Client(
        api_key=config.GEMINI_API_KEY,
        http_options=types.HttpOptions(timeout=config.LLM_TIMEOUT * 1000),
    )


def _query_gemini(question: str, model: str) -> str:
    from google.genai import types

    response = _gemini_client().models.generate_content(
        model=model,
        config=types.GenerateContentConfig(system_instruction=system_prompt()),
        contents=_user_message(question),
    )
    if not (response.text or "").strip():
        raise LLMError("empty answer")
    return response.text


def clean_for_speech(text: str) -> str:
    """Drop reasoning blocks and markdown so TTS reads clean sentences."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S | re.I)
    text = re.sub(r"[*_`#>]+", "", text)
    text = re.sub(r"\[(.*?)\]\(.*?\)", r"\1", text)
    return re.sub(r"\s+", " ", text).strip()


def answer(question: str) -> tuple[str, str]:
    """Return (answer, "provider/model"). Raises LLMError when every provider fails."""
    providers = {
        "openrouter": (config.OPENROUTER_API_KEY, config.OPENROUTER_MODELS, _query_openrouter),
        "groq": (config.GROQ_API_KEY, config.GROQ_MODELS, _query_groq),
        "gemini": (config.GEMINI_API_KEY, config.GEMINI_MODELS, _query_gemini),
    }
    attempts: list[tuple[str, str, Callable[[str, str], str]]] = []
    for name in config.LLM_ORDER:
        if name not in providers:
            log.warning("Unknown LLM provider %r in LLM_ORDER", name)
            continue
        key, models, fn = providers[name]
        if key:
            attempts += [(name, m, fn) for m in models]
    if not attempts:
        raise LLMError("No LLM configured: set OPENROUTER_API_KEY, GROQ_API_KEY and/or GEMINI_API_KEY in .env.")

    errors = []
    for provider, model, fn in attempts:
        try:
            text = clean_for_speech(fn(question, model))
            if text:
                return text, f"{provider}/{model}"
            raise LLMError("empty answer")
        except Exception as exc:  # noqa: BLE001 - any failure moves on to the next provider
            log.warning("LLM %s/%s failed: %s", provider, model, str(exc) or type(exc).__name__)
            errors.append(f"{provider}/{model}: {(str(exc) or type(exc).__name__)[:200]}")
    raise LLMError("All LLM providers failed. " + " | ".join(errors))
