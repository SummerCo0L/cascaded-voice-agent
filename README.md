# Cascaded STT–SER–LLM–TTS Voice Agent implemented for Classroom Presentation

This is the local demo for a cascaded voice agent designed to simulate an audience Q&A session after a student oral presentation. The agent plays the role of a virtual audience member: it listens to the presenter, asks one grounded follow-up question, probes vague answers, and closes the exchange at the right moment — following a structured four-state dialogue policy enforced through LoRA fine-tuning on a purpose-built dataset.

What makes it distinct from a plain chat bot:

- **Affect-sensitive responses** — MERaLiON SER (Speech Emotion Recognition) analyses the presenter's voice at the end of each turn and injects the detected emotional state into the system prompt. The LLM uses this to modulate its tone (e.g. more encouraging when nervousness is detected).
- **Policy-driven dialogue** — the LLM is fine-tuned to reliably follow a finite-state conversation policy, not just generate fluent text.
- **Fully local, no API keys** — the entire pipeline (STT, SER, LLM, TTS) runs on CPU with no cloud dependency, targeting the memory constraints of standalone VR headsets.

## Architecture

All components run locally on CPU — no cloud APIs are required at any stage. The software stack (ONNX Runtime for SER, llama.cpp for LLM serving, Piper for TTS) was deliberately chosen to support ARM64/Android targets, so actual headset deployment requires cross-compilation rather than a framework change.

### Pipeline

```
Mic → Whisper STT → User Aggregator → Rolling SER → SER Gate → Pre-LLM Tagger → llama.cpp LLM → Piper TTS → Speaker
```

The pipeline is orchestrated by the [Pipecat](https://github.com/pipecat-ai/pipecat) framework. For interactive testing, the browser-based WebRTC interface provided by Pipecat is used — no bespoke front-end is required.

| Stage | Role |
|---|---|
| **Whisper STT** | Local speech-to-text via `faster-whisper`, running in-process as a Pipecat processor |
| **Silero VAD** | Detects end-of-turn from the audio stream to drive turn-taking in the Pipecat loop |
| **User Aggregator** | Collects transcribed text fragments into a complete user utterance |
| **Rolling SER** | Maintains a ring buffer of recent audio and runs MERaLiON-SER in-process via ONNX Runtime; caches the result during long turns (zero latency on response) or runs on-demand for short turns |
| **SER Gate** | Holds the LLM context frame until the latest emotion label from Rolling SER has been written into the session state; falls back after a timeout to avoid blocking if SER is delayed |
| **Pre-LLM Tagger** | Increments the `user_turn` counter and rewrites the `<session_state>` block in the system prompt before each LLM call |
| **llama.cpp LLM** | `llama-server` serving the fine-tuned GGUF model via an OpenAI-compatible HTTP endpoint; swappable by restarting with a different GGUF file |
| **Piper TTS** | Local neural text-to-speech served as an HTTP server; streams synthesised audio back to the browser |

---

### Speech Input: STT and SER in Parallel

User speech is handled by two parallel input components:

**Speech-to-Text (Whisper + Silero VAD):** Whisper transcribes audio in real time via `faster-whisper`. Silero VAD detects when the presenter has stopped speaking, triggering the downstream LLM response. Both run in-process inside the Pipecat pipeline.

**Speech Emotion Recognition (Rolling SER):** A `RollingSerProcessor` maintains a short buffer of recent audio frames and runs MERaLiON-SER (a 309M-parameter model exported to ONNX) to predict one of seven emotion classes. The detected emotion is injected into the dialogue state before response generation. To avoid blocking fast turns, the SER Gate enforces a timeout fallback: if SER has not returned a result within the latency budget, the previous emotion label is reused.

MERaLiON-SER was chosen for its multilingual coverage (English, Chinese, Malay, Tamil — including Singaporean speech patterns), which aligns with the target user population.

---

### LLM: Session-State Injection

The fine-tuned LLM is exported as a `Q4_K_M` GGUF file (~2 GB on disk) and served out-of-process by `llama-server`, which exposes an OpenAI-compatible HTTP endpoint at `http://127.0.0.1:8080/v1`. The Pipecat pipeline connects to this endpoint as its LLM stage.

Before every LLM call, the `Pre-LLM Tagger` increments `user_turn` and rewrites a `<session_state>` block directly into the system prompt:

```xml
<session_state>
  <user_turn>3</user_turn>
  <emotional_state>happy</emotional_state>
</session_state>
```

The two fields serve distinct roles in the FSM dialogue policy:

- `user_turn` — triggers the global turn-limit override (G2): if `user_turn ≥ 5`, the agent closes the conversation regardless of state.
- `emotional_state` — triggers emotion-conditioned behaviour (G3): if `angry`, the agent de-escalates before ending; for other states it modulates tone (e.g. more encouraging when nervousness is detected).

State is injected into the system prompt rather than the conversation history, keeping the dialogue context clean while making FSM-relevant variables explicit to the LLM.

---

### Dialogue Policy: FSM in the System Prompt

The agent's behaviour is governed by a Finite State Machine (FSM) dialogue policy, encoded entirely in the system prompt (`prompt/PROMPT_TEMPLATE_v5_slim.md`). The prompt instructs the LLM to identify the current state from the conversation history and apply the appropriate rule at each turn.

The FSM has four states:

| State | Description |
|---|---|
| **S0 — Awaiting Presentation** | No content shared yet; re-invite the presenter |
| **S1 — Awaiting Response** | First question asked; assess answer quality and transition accordingly |
| **S2 — Awaiting Clarification** | Clarifying follow-up asked; accept any non-question response and close |
| **S3 — End** | Conversation closed; no further questions |

Three **global overrides** are checked before any state rule on every turn: an explicit stop request (G1), `user_turn ≥ 5` (G2), and `emotional_state == angry` (G3) — all route directly to S3. This policy-in-prompt approach is what the LoRA fine-tuning reinforces: base models at the 2–4B scale cannot reliably follow it through prompting alone.

---

### Speech Output: Piper TTS

The LLM's text response is converted back to speech using [Piper TTS](https://github.com/rhasspy/piper), served locally as an HTTP server with the `en_US-lessac-medium` voice. Piper streams audio back to the browser via the Pipecat WebRTC interface.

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
# Point to your running llama-server instance
LLAMACPP_BASE_URL=http://127.0.0.1:8080/v1

# v5_fewshots for base/untuned models; v5_slim for fine-tuned models
LLAMACPP_SYSTEM_PROMPT_FILE=prompt/PROMPT_TEMPLATE_v5_fewshots.md

# Set to false to disable emotion recognition
SER_ENABLED=true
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
