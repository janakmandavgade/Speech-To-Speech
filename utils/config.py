"""Central settings, read once from the environment (and .env when present)."""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent


def _str(name: str, default: str = "") -> str:
    value = os.environ.get(name, default)
    return value.strip() if value else default


def _list(name: str, default: str) -> list[str]:
    return [item.strip() for item in _str(name, default).split(",") if item.strip()]


def _int(name: str, default: int) -> int:
    try:
        return int(_str(name, str(default)))
    except ValueError:
        return default


# LLM: OpenRouter first, then Groq, then Gemini.
OPENROUTER_API_KEY = _str("OPENROUTER_API_KEY")
OPENROUTER_MODELS = _list("OPENROUTER_MODELS", "openrouter/free")
OPENROUTER_BASE_URL = _str("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
OPENROUTER_SITE_URL = _str("OPENROUTER_SITE_URL")
OPENROUTER_APP_NAME = _str("OPENROUTER_APP_NAME", "DarkHorse Speech-to-Speech")
# Free audio-capable model; OpenRouter still requires a $0.50 credit balance for any audio request.
OPENROUTER_STT_MODELS = _list("OPENROUTER_STT_MODELS", "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free")

GROQ_API_KEY = _str("GROQ_API_KEY")
GROQ_MODELS = _list("GROQ_MODELS", "openai/gpt-oss-120b,openai/gpt-oss-20b")
GROQ_BASE_URL = _str("GROQ_BASE_URL", "https://api.groq.com/openai/v1")
GROQ_STT_MODEL = _str("GROQ_STT_MODEL", "whisper-large-v3-turbo")
# Needs a one-time terms acceptance in the Groq console (playground) before it answers.
GROQ_TTS_MODEL = _str("GROQ_TTS_MODEL", "canopylabs/orpheus-v1-english")
GROQ_TTS_VOICE = _str("GROQ_TTS_VOICE", "troy")

GEMINI_API_KEY = _str("GEMINI_API_KEY")
GEMINI_MODELS = _list("GEMINI_MODELS", "gemini-2.5-flash,gemini-3.5-flash-lite")

LLM_ORDER = _list("LLM_ORDER", "openrouter,groq,gemini")
LLM_TIMEOUT = _int("LLM_TIMEOUT", 60)
ANSWER_WORDS = _int("ANSWER_WORDS", 50)
SYSTEM_PROMPT_FILE = Path(_str("SYSTEM_PROMPT_FILE", str(ROOT / "prompts" / "system_prompt.txt")))

# Speech-to-text: Groq Whisper, OpenRouter audio model, Gemini, local faster-whisper (Hugging Face optional).
HF_TOKEN = _str("HF_TOKEN")
HF_STT_MODEL = _str("HF_STT_MODEL", "openai/whisper-large-v3")
HF_STT_PROVIDER = _str("HF_STT_PROVIDER", "hf-inference")
LOCAL_STT_MODEL = _str("LOCAL_STT_MODEL", "base.en")  # empty disables the local fallback
STT_ORDER = _list("STT_ORDER", "groq,gemini,local")

# Text-to-speech: edge-tts (free, no key), Groq Orpheus, espeak-ng (Hugging Face optional, paid).
EDGE_TTS_VOICE = _str("EDGE_TTS_VOICE", "en-US-AndrewNeural")
EDGE_TTS_TIMEOUT = _int("EDGE_TTS_TIMEOUT", 6)  # seconds per attempt; 2 attempts, then the next provider
HF_TTS_MODEL = _str("HF_TTS_MODEL", "hexgrad/Kokoro-82M")
HF_TTS_PROVIDER = _str("HF_TTS_PROVIDER", "auto")
TTS_ORDER = _list("TTS_ORDER", "edge,groq,espeak")

# Files
DATA_DIR = Path(_str("DATA_DIR", str(ROOT / "data")))
MAX_AUDIO_SECONDS = _int("MAX_AUDIO_SECONDS", 120)
KEEP_FILES_MINUTES = _int("KEEP_FILES_MINUTES", 60)


def hf_error(exc: Exception) -> Exception:
    """Turn huggingface_hub's 401 ("Repository Not Found ...") into a readable message."""
    response = getattr(exc, "response", None)
    status = getattr(response, "status_code", None)
    if status == 401:
        return RuntimeError("HF_TOKEN was rejected (expired, or missing the 'Inference Providers' permission)")
    if status == 402:
        return RuntimeError("Hugging Face inference credits are used up for this account (HTTP 402)")
    return exc
