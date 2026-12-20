"""Speech-to-speech: record or upload a question, hear an LLM's answer.

Run locally:   python app.py            (http://127.0.0.1:7860)
In Docker:     uvicorn app:app --host 0.0.0.0 --port 7860
"""

import logging
import os
import time
import uuid

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import gradio as gr  # noqa: E402
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
from fastapi import FastAPI  # noqa: E402

from utils import config  # noqa: E402
from utils.llm import LLMError, answer  # noqa: E402
from utils.stt import STTError, transcribe  # noqa: E402
from utils.tts import TTSError, synthesize  # noqa: E402

logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("app")

config.DATA_DIR.mkdir(parents=True, exist_ok=True)


def _prune_old_files() -> None:
    """Keep the data folder from growing forever (recordings and answers are throwaway)."""
    cutoff = time.time() - config.KEEP_FILES_MINUTES * 60
    for path in config.DATA_DIR.iterdir():
        try:
            if path.is_file() and path.stat().st_mtime < cutoff:
                path.unlink()
        except OSError:
            pass


def save_recording(audio) -> "os.PathLike":
    """Write gradio's (rate, samples) tuple as mono FLAC and return the path."""
    if audio is None:
        raise gr.Error("No audio received. Record or upload a clip first.")
    rate, samples = audio
    samples = np.asarray(samples)
    if samples.size == 0 or not rate:
        raise gr.Error("The recording is empty. Check microphone permissions and try again.")
    if samples.ndim > 1:  # stereo uploads: average the channels
        samples = samples.mean(axis=1).astype(samples.dtype)
    seconds = len(samples) / rate
    if seconds < 0.3:
        raise gr.Error("The clip is too short. Speak for at least a second.")
    if seconds > config.MAX_AUDIO_SECONDS:
        raise gr.Error(f"The clip is {seconds:.0f}s long; the limit is {config.MAX_AUDIO_SECONDS}s.")
    if samples.dtype not in (np.int16, np.int32, np.float32, np.float64):
        samples = samples.astype(np.float32)

    path = config.DATA_DIR / f"question_{uuid.uuid4().hex}.flac"
    sf.write(path, samples, rate, format="FLAC")
    return path


def process_audio(audio):
    """Full pipeline: save audio, speech-to-text, LLM answer, text-to-speech."""
    _prune_old_files()
    started = time.perf_counter()
    question_path = save_recording(audio)
    try:
        t = time.perf_counter()
        question, stt_by = transcribe(question_path)
        stt_s = time.perf_counter() - t
        log.info("Transcript (%s, %.2fs): %s", stt_by, stt_s, question)

        t = time.perf_counter()
        reply, llm_by = answer(question)
        llm_s = time.perf_counter() - t
        log.info("Answer (%s, %.2fs): %s", llm_by, llm_s, reply)

        t = time.perf_counter()
        speech_path, tts_by = synthesize(reply, config.DATA_DIR / f"answer_{uuid.uuid4().hex}")
        tts_s = time.perf_counter() - t
        log.info("Speech (%s, %.2fs): %s", tts_by, tts_s, speech_path)
    except (STTError, LLMError, TTSError) as exc:
        log.error("Pipeline failed: %s", exc)
        raise gr.Error(str(exc), duration=None) from exc
    finally:
        question_path.unlink(missing_ok=True)

    total_s = time.perf_counter() - started
    log.info("Timing stt=%.2fs llm=%.2fs tts=%.2fs total=%.2fs", stt_s, llm_s, tts_s, total_s)
    summary = (
        f"STT: {stt_by} ({stt_s:.1f}s) · LLM: {llm_by} ({llm_s:.1f}s) · "
        f"TTS: {tts_by} ({tts_s:.1f}s) · total {total_s:.1f}s"
    )
    return str(speech_path), question, reply, summary


demo = gr.Interface(
    fn=process_audio,
    inputs=gr.Audio(sources=["microphone", "upload"], type="numpy", label="Your question"),
    outputs=[
        gr.Audio(type="filepath", label="AI response audio", autoplay=True),
        gr.Textbox(label="What you said"),
        gr.Textbox(label="AI response text"),
        gr.Textbox(label="Providers used and time per stage"),
    ],
    title="Janak Mandavgade's Assistant",
    description="Ask it something about Janak! Speak or upload an audio file to get a spoken answer.",
    flagging_mode="never",
)
demo.queue(default_concurrency_limit=int(os.environ.get("CONCURRENCY_LIMIT", "4")))

app = FastAPI()


@app.get("/health")
async def health():
    """Health check for app."""
    return {"status": "ok"}


app = gr.mount_gradio_app(app, demo, path="/", allowed_paths=[str(config.DATA_DIR)])


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host=os.environ.get("HOST", "127.0.0.1"),
        port=int(os.environ.get("PORT", "7860")),
        proxy_headers=True,
        forwarded_allow_ips="*",
    )
