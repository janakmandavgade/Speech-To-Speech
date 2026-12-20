# Speech-to-Speech & Text Pipeline

Record or upload a spoken question and hear an LLM's answer. The app is a Gradio UI mounted on FastAPI.

**Live:** https://speech-to-speech.janakmandavgade.dedyn.io


```
audio (mic / upload)
  └─> save as mono FLAC
        └─> speech-to-text   Groq Whisper ─> Gemini ─> local faster-whisper
              └─> LLM        OpenRouter (free models) ─> Groq ─> Gemini
                    └─> text-to-speech   edge-tts ─> Groq Orpheus ─> espeak-ng
                          └─> audio + transcript + answer + "providers used"
```

The defaults use only free services. Each stage tries its providers in order and moves to the next one on any error, so one expired key or retired model no longer breaks the whole pipeline. The UI shows which provider handled each stage, and when every provider of a stage fails it shows the real reason instead of a bare "Error".

## Features

- **Audio input:** record in the browser or upload a file (wav, flac, mp3, m4a, ogg; stereo is mixed down).
- **Speech-to-text:** Whisper large-v3 turbo on Groq's free tier, then Gemini, then an offline faster-whisper model. OpenRouter's free audio model and Hugging Face Whisper are available but off by default: OpenRouter accepts audio only with at least $0.50 of credit on the account, and Hugging Face needs paid credits.
- **LLM:** OpenRouter's free router (`openrouter/free`) first, then Groq's free tier, then Gemini. The answer is written to be spoken: short, no markdown.
- **Text-to-speech:** Microsoft Edge neural voices through `edge-tts` (free, no key), then Groq's Orpheus voice (free tier; accept its terms once in the Groq console), then offline `espeak-ng`. Hugging Face TTS is available but off by default (paid). OpenRouter has no free speech-output model.
- **Deployment:** Docker image (amd64 and arm64) with two compose files, plain HTTP or behind Caddy with automatic HTTPS, plus an overlay for joining a Caddy that already runs on the server.

## What was broken, and the fix

| Symptom | Cause | Fix |
|---|---|---|
| Gradio shows "Error" after every request | TTS returned raw bytes but the output was `gr.Audio(type="numpy")`, which expects `(rate, array)` | TTS now writes a file and the output uses `type="filepath"` |
| No speech ever comes back | `facebook/mms-tts-eng` is no longer served by any Hugging Face inference provider | `edge-tts` is the main TTS, with fallbacks |
| LLM call fails with 404 | `gemini-2.0-flash` was retired by Google | Default is `gemini-2.5-flash`, configurable with `GEMINI_MODELS`; OpenRouter is tried first |
| Transcription fails with 401 / 402 | The Hugging Face token had expired, and the account has no inference credits left | Groq, OpenRouter, Gemini and local Whisper are used instead; Hugging Face is opt-in |
| The app crashes on start without `GEMINI_API_KEY` | `genai.Client` was built at import time | Clients are created on first use and only when their key is set |
| Running locally or deployed needed code edits | `demo.launch()` and `mount_gradio_app` had to be toggled by hand | One entry point: `python app.py` locally, `uvicorn app:app` in Docker |
| UI broken (mixed content) behind an HTTPS proxy | uvicorn ignored `X-Forwarded-Proto`, so Gradio built `http://` URLs | uvicorn runs with `--proxy-headers` |
| Empty, too short or stereo recordings failed | No input checks | Validated and mixed down to mono, with clear messages |
| Random `SSL: UNEXPECTED_EOF_WHILE_READING` on uploads | Dropped connections (seen on WSL/Docker) | API calls retry dropped connections and 502/503/504; edge-tts retries once and gives up after `EDGE_TTS_TIMEOUT` seconds per attempt |
| `audio/` grew forever | Every recording was kept | Files live in `data/` and are pruned after `KEEP_FILES_MINUTES` |
| Legacy helpers | The original Cohere, Gemini, Mistral, Parakeet, wav2vec, Whisper, MMS TTS and UAE wrappers target retired endpoints or models (`api-inference.huggingface.co`, `gemini-2.0-flash`, `mms-tts-eng`; wav2vec also never sends its token) | Kept in `utils/` for reference; the app no longer imports them |

## Configuration

Copy the example and fill in what you have:

```bash
cp .env.example .env
```

At least one LLM key is required. Everything else is optional.

| Variable | Default | Meaning |
|---|---|---|
| `OPENROUTER_API_KEY` | empty | [OpenRouter key](https://openrouter.ai/keys). Tried first. |
| `OPENROUTER_MODELS` | `openrouter/free` | Comma-separated models, tried in order (e.g. `openrouter/free,google/gemma-4-31b-it:free`) |
| `OPENROUTER_STT_MODELS` | `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free` | Free audio model for speech-to-text, off by default. OpenRouter accepts audio requests only when the account holds at least $0.50 in credits, even for free models; add `openrouter` to `STT_ORDER` to use it. |
| `GROQ_API_KEY` | empty | [Groq key](https://console.groq.com/keys), free tier. LLM fallback and the first speech-to-text provider. |
| `GROQ_MODELS` | `openai/gpt-oss-120b,openai/gpt-oss-20b` | Groq chat models, tried in order |
| `GROQ_STT_MODEL` | `whisper-large-v3-turbo` | Groq speech-to-text model |
| `GROQ_TTS_MODEL` / `GROQ_TTS_VOICE` | `canopylabs/orpheus-v1-english` / `troy` | Groq text-to-speech. Male voices: `troy`, `austin`, `daniel`; female: `autumn`, `diana`, `hannah`. Accept the model's terms once in the [Groq playground](https://console.groq.com/playground?model=canopylabs%2Forpheus-v1-english). |
| `LLM_ORDER` | `openrouter,groq,gemini` | LLM provider order (Groq is the fastest; see Performance) |
| `GEMINI_API_KEY` | empty | [Gemini key](https://aistudio.google.com/apikey). LLM fallback and STT fallback. |
| `GEMINI_MODELS` | `gemini-2.5-flash,gemini-3.5-flash-lite` | Gemini models, tried in order |
| `HF_TOKEN` | empty | Hugging Face token with the "Make calls to Inference Providers" permission. Needs credits; add `huggingface` to `STT_ORDER` / `TTS_ORDER` to use it. |
| `HF_STT_MODEL` / `HF_STT_PROVIDER` | `openai/whisper-large-v3` / `hf-inference` | Hugging Face speech-to-text |
| `LOCAL_STT_MODEL` | `base.en` | Offline faster-whisper model (`tiny.en`, `small.en`, ...). Empty disables it. Downloaded on first use. |
| `STT_ORDER` | `groq,gemini,local` | Speech-to-text order |
| `EDGE_TTS_VOICE` | `en-US-AndrewNeural` | Voice (male). Other male voices: `en-US-ChristopherNeural`, `en-US-GuyNeural`, `en-IN-PrabhatNeural`. List all with `python -m edge_tts --list-voices`. |
| `EDGE_TTS_TIMEOUT` | `6` | Seconds per edge-tts attempt; after 2 attempts the next TTS provider runs |
| `HF_TTS_MODEL` / `HF_TTS_PROVIDER` | `hexgrad/Kokoro-82M` / `auto` | Hugging Face TTS (paid providers) |
| `TTS_ORDER` | `edge,groq,espeak` | Text-to-speech order |
| `ANSWER_WORDS` | `50` | Target answer length |
| `SYSTEM_PROMPT_FILE` | `prompts/system_prompt.txt` | The LLM's persona |
| `MAX_AUDIO_SECONDS` | `120` | Longest accepted clip |
| `KEEP_FILES_MINUTES` | `60` | How long recordings and answers stay in `data/` |
| `CONCURRENCY_LIMIT` | `4` | Requests processed at once |
| `APP_BIND` / `APP_PORT` | `127.0.0.1` / `7860` | Where `docker-compose.yml` publishes the app |
| `DOMAIN` | empty | Public name(s) for `docker-compose.caddy.yml` |

The persona the LLM answers as lives in `prompts/system_prompt.txt`. Edit that file to change it.

## Run with Docker (recommended)

### Local PC, no reverse proxy

```bash
cp .env.example .env            # add your keys
docker compose up -d --build
docker compose logs -f speech-to-speech
```

Open http://127.0.0.1:7860. Set `APP_BIND=0.0.0.0` in `.env` to reach it from other devices on your network. Browsers only allow the microphone on `localhost` or over HTTPS, so on other devices use upload, or use the Caddy setup.

Stop it with `docker compose down`.

### Server with a domain: Caddy and automatic HTTPS

1. Point a DNS `A` record for your name (for example `speech-to-speech.<yourname>.dedyn.io`) at the server, and open ports 80 and 443 in the cloud firewall and in the server's own firewall. On Oracle Cloud Ubuntu images that means `iptables` as well:

   ```bash
   sudo iptables -I INPUT 6 -m state --state NEW -p tcp --dport 80 -j ACCEPT
   sudo iptables -I INPUT 6 -m state --state NEW -p tcp --dport 443 -j ACCEPT
   sudo iptables -I INPUT 6 -m state --state NEW -p udp --dport 443 -j ACCEPT
   sudo netfilter-persistent save
   ```

2. Set the name in `.env`:

   ```dotenv
   DOMAIN=speech-to-speech.<yourname>.dedyn.io
   ```

3. Start the stack:

   ```bash
   docker compose -f docker-compose.caddy.yml up -d --build
   docker compose -f docker-compose.caddy.yml logs -f caddy    # wait for "certificate obtained successfully"
   ```

4. Open `https://speech-to-speech.<yourname>.dedyn.io`.

In this stack the app port is not published; only Caddy (80/443) is reachable. To try it on a PC without a domain, set `DOMAIN=localhost`: Caddy then uses its own local certificate, which your browser will warn about.

**Other apps on the same server.** Copy `deploy/caddy/sites/example.caddy.sample` to `deploy/caddy/sites/<name>.caddy`, edit it, and reload Caddy:

```bash
docker compose -f docker-compose.caddy.yml exec caddy caddy reload --config /etc/caddy/Caddyfile
```

### Oracle Cloud VM that already runs Caddy (File Vault stack)

This is how the app runs on the Oracle Cloud Ampere VM (arm64, Ubuntu), next to the File Vault stack. File Vault's Caddy already owns ports 80 and 443 on its `filevault_edge` network. So this app starts no Caddy of its own: it joins that network as `darkhorse`, and a site file tells the existing Caddy to proxy to it.

The same image builds natively on arm64 and amd64.

1. **DNS.** In deSEC, add a record set to `<yourname>.dedyn.io`: type `A`, subname `speech-to-speech`, value the VM's public IP. Check it:

   ```bash
   dig +short speech-to-speech.<yourname>.dedyn.io      # must print the VM's IP
   ```

2. **Copy the project to the VM** (from your PC, in the project folder). `git clone` works too, but `.env` is not in git, so copy that file separately:

   ```bash
   tar czf - --exclude=.git --exclude=venv --exclude=data --exclude=audio --exclude='*.docx' . \
     | ssh <vm> 'mkdir -p ~/darkhorse && tar xzf - -C ~/darkhorse'
   ```

3. **Configure it on the VM.** Strip Windows line endings if `.env` was edited on Windows, protect it, and turn on the network overlay:

   ```bash
   cd ~/darkhorse
   sed -i 's/\r$//' .env && chmod 600 .env
   cat >> .env <<'ENV'
   COMPOSE_FILE=docker-compose.yml:docker-compose.edge.yml
   EDGE_NETWORK=filevault_edge
   ENV
   ```

   With `COMPOSE_FILE` set, a plain `docker compose ...` in `~/darkhorse` uses both files. The service is named `speech-to-speech`, not `app`: on a shared network Docker resolves every service name, and File Vault's Caddy proxies to its own `app`, so two services called `app` would split File Vault's traffic between them. `docker-compose.edge.yml` adds the app to `filevault_edge` with the alias `darkhorse`. Keep `APP_BIND=127.0.0.1`, so port 7860 is only reachable from the VM itself.

4. **Build and start:**

   ```bash
   docker compose up -d --build                  # first build on the Ampere VM takes a few minutes
   docker compose ps                             # speech-to-speech should become "healthy"
   ```

5. **Add the site to File Vault's Caddy and reload it.** Edit the hostname in `deploy/caddy/darkhorse.caddy` first:

   ```bash
   cp ~/darkhorse/deploy/caddy/darkhorse.caddy ~/filevault/deploy/caddy/sites/darkhorse.caddy
   cd ~/filevault && docker compose exec caddy caddy reload --config /etc/caddy/Caddyfile
   docker compose logs -f caddy                  # wait for "certificate obtained successfully"
   ```

6. Open `https://speech-to-speech.<yourname>.dedyn.io`.

**Update after a code change:** copy the files again (step 2), then run `cd ~/darkhorse && docker compose up -d --build`. Caddy needs no reload.

**Logs:** `cd ~/darkhorse && docker compose logs -f speech-to-speech`.

**Remove it:** `cd ~/darkhorse && docker compose down -v`, then delete `~/filevault/deploy/caddy/sites/darkhorse.caddy` and reload Caddy.

### Render.com and similar hosts

Deploy the `Dockerfile` as a web service and add the `.env` values as environment variables. The container listens on `$PORT` when the host sets it, otherwise on 7860. Use `/health` as the health check path.

## Performance (measured 20 Dec 2026)

Measured on the live deployment: an Oracle Cloud Always Free Ampere A1 VM (arm64, shared with three other apps), with OpenRouter, then Groq, then Gemini for the LLM, Groq Whisper for STT and edge-tts for TTS. The questions were short (about 3 s of audio) and the answers about 50 words. The UI's "Providers used and time per stage" box shows the same per-stage timings for every request.

**Whole pipeline** (gradio client through an SSH tunnel; server-side time per stage):

| Run | Requests | Errors | STT p50 | LLM p50 / p90 | TTS p50 / p90 | Total p50 / p90 |
|---|---|---|---|---|---|---|
| Sequential | 20 | 0 | 0.2 s | 6.6 s / 10.8 s | 4.1 s / 5.5 s | 11.3 s / 15.1 s |
| 5 in parallel | 10 | 0 | 0.2 s | 5.9 s / 17.1 s | 4.2 s / 7.8 s | 12.0 s / 21.4 s |

All 30 requests went Groq Whisper, then OpenRouter `openrouter/free`, then edge-tts.

**Each provider on its own** (same VM, 8 LLM calls and 6 TTS calls each):

| Stage | Provider | p50 | p90 |
|---|---|---|---|
| LLM | OpenRouter `openrouter/free` | 3.22 s | 11.37 s |
| LLM | Groq `openai/gpt-oss-120b` | 0.32 s | 0.68 s |
| LLM | Groq `openai/gpt-oss-20b` | 0.38 s | 0.54 s |
| LLM | Gemini `gemini-2.5-flash` | 0.77 s | 1.09 s |
| TTS (35 words) | edge-tts | 1.02 s | 8.17 s |
| TTS (35 words) | Groq Orpheus | 1.91 s | 3.14 s |
| TTS (35 words) | espeak-ng | 0.02 s | 0.03 s |

`openrouter/free` routes each call to whichever free model is available, so its latency varies the most and it sets most of the total. For the fastest answers, put Groq first with `LLM_ORDER=groq,openrouter,gemini`.

**Footprint:** the app container uses 113 to 151 MB of RAM (limit 2 GB) and about 2% CPU at idle. The image is 1.62 GB on arm64, mostly the offline faster-whisper fallback.

## Run without Docker

Needs Python 3.11+. `ffmpeg` is required to upload mp3/m4a/ogg files, and `espeak-ng` is optional (the last TTS fallback).

```bash
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env            # add your keys
python app.py
```

Open http://127.0.0.1:7860. `gradio app.py` also works, with hot reload.

## Using the app

1. Record with the microphone or upload an audio file.
2. Click **Submit**.
3. The app shows what you said and the answer, plays the answer aloud, and lists the providers it used.

The health check is at `/health`.

## Troubleshooting

- **`All LLM providers failed`**: the message lists each provider's error. Check the keys in `.env`. `HTTP 401` means a wrong key; `429` means a free-tier rate limit, so add a second model to `OPENROUTER_MODELS` or rely on Gemini.
- **`HTTP 402` from OpenRouter speech-to-text** (`requires at least $0.50 in balance for audio`): you added `openrouter` to `STT_ORDER` without credits. Remove it, or add $0.50.
- **Groq TTS `requires terms acceptance`**: open the Groq playground link in the table above once and accept the terms.
- **Groq `model ... does not exist`**: Groq retires models often. List the ones your key can use with `curl -H "Authorization: Bearer $GROQ_API_KEY" https://api.groq.com/openai/v1/models` and update `GROQ_MODELS`.
- **`Hugging Face inference credits are used up`** or **`HF_TOKEN was rejected`**: Hugging Face is opt-in; remove `huggingface` from `STT_ORDER` / `TTS_ORDER`, or add credits / create a new token.
- **The first answer through local Whisper is slow**: the model (about 150 MB for `base.en`) downloads on first use and is kept in the `hfcache` volume.
- **The microphone button does nothing**: the page must be served from `localhost` or over HTTPS.
- **Logs**: `docker compose logs -f speech-to-speech`. Each request logs its transcript, answer, and the provider for each stage.

## Project layout

```
app.py                     FastAPI + Gradio UI, input checks, pipeline
utils/config.py            settings from the environment / .env
utils/http.py              HTTP session with retries
utils/stt.py               Groq -> Gemini -> local Whisper (OpenRouter, Hugging Face opt-in)
utils/llm.py               OpenRouter -> Groq -> Gemini
utils/tts.py               edge-tts -> Groq Orpheus -> espeak-ng (Hugging Face opt-in)
utils/<legacy>.py          original single-provider wrappers (cohere, gemini, mistral, spch_*, tts_fbookmms, uae_large), not used
prompts/system_prompt.txt  the LLM persona
Dockerfile                 python:3.12-slim + ffmpeg + espeak-ng, non-root
docker-compose.yml         app only, http://127.0.0.1:7860
docker-compose.caddy.yml   app + Caddy (automatic HTTPS)
docker-compose.edge.yml    overlay: join another stack's Caddy network (e.g. filevault_edge)
deploy/caddy/              Caddyfile, per-site snippets, darkhorse.caddy for an existing Caddy
```

## Contact

For questions or feedback, contact janakmandavgade27@gmail.com.
