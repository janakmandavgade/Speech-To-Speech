# syntax=docker/dockerfile:1
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    GRADIO_ANALYTICS_ENABLED=False \
    HF_HOME=/cache/huggingface \
    DATA_DIR=/app/data

# ffmpeg: gradio decodes uploaded mp3/m4a/ogg with it.
# espeak-ng: offline last-resort text-to-speech.
RUN apt-get update \
 && apt-get install -y --no-install-recommends ffmpeg espeak-ng curl \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

RUN useradd --create-home --uid 1000 app \
 && mkdir -p /app/data /cache/huggingface \
 && chown -R app:app /app /cache
COPY --chown=app:app app.py ./
COPY --chown=app:app utils ./utils
COPY --chown=app:app prompts ./prompts

USER app
EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
  CMD curl -fsS "http://127.0.0.1:${PORT:-7860}/health" || exit 1

# PORT lets hosts such as Render choose the port.
CMD ["sh", "-c", "exec uvicorn app:app --host 0.0.0.0 --port ${PORT:-7860} --proxy-headers --forwarded-allow-ips '*'"]
