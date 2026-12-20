"""Text-to-speech with fallbacks: edge-tts (free, no key), Groq Orpheus, espeak-ng (Hugging Face optional)."""

import asyncio
import logging
import shutil
import subprocess
import time
from pathlib import Path

from utils import config

log = logging.getLogger(__name__)


class TTSError(RuntimeError):
    pass


def _edge(text: str, out_base: Path) -> Path:
    import edge_tts

    out = out_base.with_suffix(".mp3")

    async def run():
        # A hung connection should hand over to the next provider, not stall the request.
        await asyncio.wait_for(edge_tts.Communicate(text, config.EDGE_TTS_VOICE).save(str(out)), config.EDGE_TTS_TIMEOUT)

    # The service sometimes drops a connection before sending audio; one quick retry is
    # much faster than falling back to the next provider.
    for attempt in range(2):
        try:
            asyncio.run(run())  # gradio runs sync handlers in worker threads, so no loop is running here
            return out
        except Exception as exc:  # noqa: BLE001
            if attempt == 1:
                raise
            log.info("edge-tts attempt failed (%s); retrying once", str(exc)[:120] or type(exc).__name__)
            time.sleep(0.5)
    return out


def _groq(text: str, out_base: Path) -> Path:
    if not config.GROQ_API_KEY:
        raise TTSError("GROQ_API_KEY not set")
    from utils.http import session

    response = session().post(
        f"{config.GROQ_BASE_URL}/audio/speech",
        headers={"Authorization": f"Bearer {config.GROQ_API_KEY}"},
        json={"model": config.GROQ_TTS_MODEL, "input": text, "voice": config.GROQ_TTS_VOICE, "response_format": "wav"},
        timeout=120,
    )
    if response.status_code != 200:
        try:
            message = response.json()["error"]["message"]
        except (ValueError, KeyError, TypeError):
            message = response.text[:200]
        raise TTSError(f"HTTP {response.status_code}: {message}")
    out = out_base.with_suffix(".wav")
    out.write_bytes(response.content)
    return out


def _huggingface(text: str, out_base: Path) -> Path:
    if not config.HF_TOKEN:
        raise TTSError("HF_TOKEN not set")
    from huggingface_hub import InferenceClient

    client = InferenceClient(provider=config.HF_TTS_PROVIDER, api_key=config.HF_TOKEN, timeout=120)
    try:
        audio = client.text_to_speech(text, model=config.HF_TTS_MODEL)
    except Exception as exc:
        raise config.hf_error(exc) from exc
    suffix = ".wav" if audio[:4] == b"RIFF" else ".flac" if audio[:4] == b"fLaC" else ".mp3"
    out = out_base.with_suffix(suffix)
    out.write_bytes(audio)
    return out


def _espeak(text: str, out_base: Path) -> Path:
    binary = shutil.which("espeak-ng") or shutil.which("espeak")
    if not binary:
        raise TTSError("espeak-ng is not installed")
    out = out_base.with_suffix(".wav")
    subprocess.run([binary, "-w", str(out), text], check=True, timeout=60, capture_output=True)
    return out


PROVIDERS = {"edge": _edge, "groq": _groq, "huggingface": _huggingface, "espeak": _espeak}


def synthesize(text: str, out_base: Path) -> tuple[Path, str]:
    """Write speech for text next to out_base. Return (file, provider). Raises TTSError."""
    errors = []
    for name in config.TTS_ORDER:
        fn = PROVIDERS.get(name)
        if fn is None:
            log.warning("Unknown TTS provider %r in TTS_ORDER", name)
            continue
        try:
            out = fn(text, out_base)
            if out.exists() and out.stat().st_size > 0:
                return out, name
            raise TTSError("empty audio")
        except Exception as exc:  # noqa: BLE001 - any failure moves on to the next provider
            log.warning("TTS %s failed: %s", name, str(exc) or type(exc).__name__)
            errors.append(f"{name}: {(str(exc) or type(exc).__name__)[:200]}")
    raise TTSError("Could not generate speech. " + " | ".join(errors))
