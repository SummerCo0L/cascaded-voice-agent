# Voice Bot with SER and llama.cpp

This is the local demo for a cascaded voice agent designed to simulate an audience Q&A session after a student oral presentation. The agent plays the role of a virtual audience member: it listens to the presenter, asks one grounded follow-up question, probes vague answers, and closes the exchange at the right moment — following a structured four-state dialogue policy enforced through LoRA fine-tuning on a purpose-built dataset.

What makes it distinct from a plain chat bot:

- **Affect-sensitive responses** — MERaLiON SER (Speech Emotion Recognition) analyses the presenter's voice at the end of each turn and injects the detected emotional state into the system prompt. The LLM uses this to modulate its tone (e.g. more encouraging when nervousness is detected).
- **Policy-driven dialogue** — the LLM is fine-tuned to reliably follow a finite-state conversation policy, not just generate fluent text.
- **Fully local, no API keys** — the entire pipeline (STT, SER, LLM, TTS) runs on CPU with no cloud dependency, targeting the memory constraints of standalone VR headsets.

The recommended model is **Granite 4.1-3B** (Q4_K_M quantised), which achieves 89% policy adherence and stable multi-turn latency on CPU.

## Pipeline

```
Mic → Whisper STT → User Aggregator → Rolling SER → SER Gate → Pre-LLM Tagger → llama.cpp LLM → Piper TTS → Speaker
```

| Stage | Role |
|---|---|
| **Whisper** | Local speech-to-text |
| **Silero VAD** | Detects end of user turn |
| **Rolling SER** | Runs emotion recognition on a ring buffer of user audio; caches result during long turns (zero latency) or runs on-demand for short turns |
| **SER Gate** | Holds the LLM context frame until SER has annotated the system prompt |
| **Pre-LLM Tagger** | Increments `user_turn` counter and writes `<session_state>` into the system prompt before each LLM call |
| **llama.cpp** | Serves the LLM via an OpenAI-compatible HTTP API (`llama-server`) |
| **Piper TTS** | Local text-to-speech |

Before every LLM call the system prompt receives a `<session_state>` block:

```xml
<session_state>
  <user_turn>3</user_turn>
  <emotional_state>happy</emotional_state>
</session_state>
```

The LLM uses this to adapt its tone and turn-management behaviour.

---

## Prerequisites

- **Python 3.10+** and [uv](https://docs.astral.sh/uv/getting-started/installation/)
- **llama-server** binary on your `PATH` — download a pre-built release for your platform:
  👉 https://github.com/ggml-org/llama.cpp/releases
  (pick the Windows x64 CPU build for safety, or the CUDA build for NVIDIA GPU)
- **A GGUF model** in `models/` — the default config expects `granite-4.1-3b-Q4_K_M.gguf`

### Download an instruction tuned model in gguf format

```bash
# requires huggingface_hub: uv add huggingface_hub
huggingface-cli download ibm-granite/granite-4.1-3b-GGUF \
  granite-4.1-3b-Q4_K_M.gguf \
  --local-dir models/
```

This saves the file to `models/granite-4.1-3b-Q4_K_M.gguf` (~2 GB).

---

## Setup

```bash
# 1. Copy the config
cp env.example_cpp .env

# 2. Install Python dependencies
uv sync

# 3. Download the Piper TTS voice (one-time, ~65 MB)
uv run python -m piper.download_voices en_US-lessac-medium --download-dir models/

# 4. Download and export the SER model (one-time; downloads ~1.5 GB from HuggingFace, saves ~330 MB ONNX to models/meralion-ser-onnx/)
uv run scripts/export_meralion_ser_model.py
```

Key `.env` settings:

```ini
LLAMACPP_BASE_URL=http://127.0.0.1:8080/v1
LLAMACPP_MODEL=granite
LLAMACPP_SYSTEM_PROMPT_FILE=prompt/PROMPT_TEMPLATE_v5.md
SER_ENABLED=true
SER_MODEL=meralion
```

---

## Running the Bot

You need **three terminals** running simultaneously.

**Terminal 1 — llama-server**

   ```powershell
   llama-server `
    -m "models\granite-4.1-3b-Q4_K_M.gguf" `
    --port 8080 `
    --ctx-size 4096 `
    --batch-size 256 `
    --ubatch-size 256 `
    --threads 8 `
    --reasoning off
   ```

Verify it is up:
```powershell
Invoke-RestMethod -Uri "http://127.0.0.1:8080/v1/models"
```

**Terminal 2 — Piper TTS server** *(open a new terminal)*

```bash
uv run python -m piper.http_server -m models/en_US-lessac-medium
```

**Terminal 3 — Bot** *(open a new terminal)*

```bash
uv run -m bots.basic_bot_and_ser_cpp
```

Open **http://localhost:7860** in your browser and click **Connect**.

> First run may take 20–30 s while Pipecat downloads Whisper and Silero VAD weights.

---
