"""Speech-to-text with fallbacks: Groq Whisper, OpenRouter, Gemini, local faster-whisper (Hugging Face optional)."""

import logging
import threading
from functools import lru_cache
from pathlib import Path

from utils import config

log = logging.getLogger(__name__)


class STTError(RuntimeError):
    pass


def _groq(path: Path) -> str:
    if not config.GROQ_API_KEY:
        raise STTError("GROQ_API_KEY not set")
    from utils.http import session

    with path.open("rb") as audio:
        response = session().post(
            f"{config.GROQ_BASE_URL}/audio/transcriptions",
            headers={"Authorization": f"Bearer {config.GROQ_API_KEY}"},
            files={"file": (path.name, audio, "audio/flac")},
            data={"model": config.GROQ_STT_MODEL, "response_format": "json"},
            timeout=120,
        )
    if response.status_code != 200:
        raise STTError(f"HTTP {response.status_code}: {response.text[:200]}")
    return response.json().get("text", "")


def _openrouter(path: Path) -> str:
    if not config.OPENROUTER_API_KEY:
        raise STTError("OPENROUTER_API_KEY not set")
    import base64

    from utils.http import session

    audio = base64.b64encode(path.read_bytes()).decode()
    errors = []
    for model in config.OPENROUTER_STT_MODELS:
        response = session().post(
            f"{config.OPENROUTER_BASE_URL}/chat/completions",
            headers={"Authorization": f"Bearer {config.OPENROUTER_API_KEY}"},
            json={
                "model": model,
                "messages": [{"role": "user", "content": [
                    {"type": "text", "text": "Transcribe this audio verbatim. Reply with the transcript only."},
                    {"type": "input_audio", "input_audio": {"data": audio, "format": path.suffix.lstrip(".") or "flac"}},
                ]}],
            },
            timeout=120,
        )
        try:
            body = response.json()
        except ValueError:
            body = {}
        if response.status_code == 200 and body.get("choices"):
            text = body["choices"][0].get("message", {}).get("content") or ""
            if text.strip():
                return text
            errors.append(f"{model}: empty transcript")
            continue
        error = body.get("error")
        message = error.get("message") if isinstance(error, dict) else error or response.text[:200]
        errors.append(f"{model}: HTTP {response.status_code}: {message}")
    raise STTError("; ".join(errors))


def _huggingface(path: Path) -> str:
    if not config.HF_TOKEN:
        raise STTError("HF_TOKEN not set")
    from huggingface_hub import InferenceClient

    client = InferenceClient(provider=config.HF_STT_PROVIDER, api_key=config.HF_TOKEN, timeout=120)
    try:
        result = client.automatic_speech_recognition(str(path), model=config.HF_STT_MODEL)
    except Exception as exc:
        raise config.hf_error(exc) from exc
    return result.text if hasattr(result, "text") else result.get("text", "")


def _gemini(path: Path) -> str:
    if not config.GEMINI_API_KEY:
        raise STTError("GEMINI_API_KEY not set")
    from google.genai import types

    from utils.llm import _gemini_client

    audio = types.Part.from_bytes(data=path.read_bytes(), mime_type="audio/flac")
    response = _gemini_client().models.generate_content(
        model=config.GEMINI_MODELS[0],
        contents=[audio, "Transcribe this audio verbatim. Reply with the transcript only."],
    )
    return response.text or ""


_local_lock = threading.Lock()


@lru_cache(maxsize=1)
def _local_model():
    from faster_whisper import WhisperModel
    from faster_whisper.utils import _MODELS
    from huggingface_hub import snapshot_download

    name = config.LOCAL_STT_MODEL
    log.info("Loading local faster-whisper model %s (first use downloads it)", name)
    if name in _MODELS:
        # The model is public: download anonymously, so an expired HF_TOKEN cannot break the fallback.
        name = snapshot_download(
            _MODELS[name],
            token=False,
            allow_patterns=["config.json", "preprocessor_config.json", "model.bin", "tokenizer.json", "vocabulary.*"],
        )
    return WhisperModel(name, device="cpu", compute_type="int8")


def _local(path: Path) -> str:
    if not config.LOCAL_STT_MODEL:
        raise STTError("LOCAL_STT_MODEL is empty (local fallback disabled)")
    try:
        import faster_whisper  # noqa: F401
    except ImportError:
        raise STTError("faster-whisper is not installed") from None
    import numpy as np
    import soundfile as sf

    # Decode here instead of letting faster-whisper use PyAV, whose newer releases break its decoder.
    samples, rate = sf.read(str(path), dtype="float32", always_2d=True)
    samples = samples.mean(axis=1)
    if rate != 16000:
        target = np.arange(0, len(samples) / rate, 1 / 16000)
        samples = np.interp(target, np.arange(len(samples)) / rate, samples).astype(np.float32)
    with _local_lock:  # the CPU model is not meant for parallel calls
        segments, _ = _local_model().transcribe(samples, beam_size=1, vad_filter=True)
        return " ".join(segment.text for segment in segments)


PROVIDERS = {"groq": _groq, "openrouter": _openrouter, "huggingface": _huggingface, "gemini": _gemini, "local": _local}


def transcribe(path: Path) -> tuple[str, str]:
    """Return (transcript, provider). Raises STTError when every provider fails."""
    errors = []
    for name in config.STT_ORDER:
        fn = PROVIDERS.get(name)
        if fn is None:
            log.warning("Unknown STT provider %r in STT_ORDER", name)
            continue
        try:
            text = (fn(path) or "").strip()
            if text:
                return text, name
            raise STTError("empty transcript")
        except Exception as exc:  # noqa: BLE001 - any failure moves on to the next provider
            log.warning("STT %s failed: %s", name, str(exc) or type(exc).__name__)
            errors.append(f"{name}: {(str(exc) or type(exc).__name__)[:200]}")
    raise STTError("Could not transcribe the audio. " + " | ".join(errors))
