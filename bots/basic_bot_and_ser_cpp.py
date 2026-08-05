#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Pipecat Quickstart — Voice bot with Speech Emotion Recognition (SER).

Extends basic_bot.py by adding a per-turn SER pass using the
superb/wav2vec2-base-superb-er model (ONNX INT8, ~95 MB, ~150-200 ms on CPU).

After each user speaking turn the detected emotion is injected into the LLM
context as a system message before the LLM generates its reply:

    [User emotional state: happy]

Required AI services (same as basic_bot.py):
 - Whisper (Speech-to-Text)
 - llama.cpp server (LLM) — served via OpenAI-compatible HTTP API
 - Piper (Text-to-Speech)

Additional requirement — export the SER model once before running:

    uv run scripts/export_ser_model.py

Run the bot using::

    uv run bots/basic_bot_and_ser_cpp.py

Pipeline::

    transport.input()
        ↓
    stt (WhisperSTTService)
        ↓
    user_aggregator (LLMUserAggregator)
        ↓
    audio_buffer (AudioBufferProcessor)   ← SER runs here on turn end
        ↓
    pre_llm_tagger (UserTurnPreLLMTagger)
        ↓
    llm (OpenAILLMService → llama.cpp)
        ↓
    tts (PiperTTSService)
        ↓
    transport.output()
        ↓
    assistant_aggregator (LLMAssistantAggregator)

Set SER_ENABLED=false in .env to disable SER without changing code.
"""

import asyncio
import os
import re
import subprocess
import sys
import urllib.parse
import urllib.request
from pathlib import Path

# Ensure UTF-8 output on Windows (avoids UnicodeEncodeError for non-ASCII in logs).
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# Ensure the project root (pipecat-quickstart/) is on sys.path so local
# packages such as `processors/` are importable regardless of how the bot
# is launched (uv run, python -m, direct script invocation, etc.).
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from dotenv import load_dotenv
from loguru import logger

print("Starting Pipecat bot (with SER)...")
print("Loading models and imports (20 seconds, first run only)\n")

logger.info("Loading Silero VAD model...")
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams

logger.info("✅ Silero VAD model loaded")

from pipecat.frames.frames import (
    InputAudioRawFrame,
    LLMContextFrame,
    LLMRunFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
)

logger.info("Loading pipeline components...")
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineParams, PipelineTask
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    AssistantTurnStoppedMessage,
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
    UserTurnStoppedMessage,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.runner.types import RunnerArguments
from pipecat.runner.utils import create_transport
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.services.piper.tts import PiperTTSService
from pipecat.services.whisper.stt import Model as WhisperModel
from pipecat.services.whisper.stt import WhisperSTTService
from pipecat.transports.base_transport import BaseTransport, TransportParams
from pipecat.turns.user_start import (
    TranscriptionUserTurnStartStrategy,
    VADUserTurnStartStrategy,
)
from pipecat.turns.user_stop import (
    SpeechTimeoutUserTurnStopStrategy,
)
from pipecat.turns.user_turn_strategies import UserTurnStrategies

if os.name != "nt":
    try:
        from pipecat.transports.daily.transport import DailyParams
    except ModuleNotFoundError:
        DailyParams = None
else:
    DailyParams = None

logger.info("✅ All components loaded successfully!")

ENV_PATH = Path(__file__).resolve().parents[1] / ".env"
load_dotenv(dotenv_path=ENV_PATH, override=True)


def _resolve_llamacpp_model() -> str:
    """Return model name for the llama.cpp request (server-side this is usually ignored).

    Falls back to LLAMACPP_FINETUNED_MODEL name when LLAMACPP_MODEL is not set.
    """
    explicit = (os.getenv("LLAMACPP_MODEL") or "").strip()
    if explicit:
        return explicit
    finetuned = (os.getenv("LLAMACPP_FINETUNED_MODEL") or "").strip()
    if finetuned:
        return finetuned
    return "granite"


def _resolve_whisper_model() -> WhisperModel:
    env_value = os.getenv("WHISPER_MODEL")
    if not env_value:
        return WhisperModel.DISTIL_MEDIUM_EN

    try:
        return WhisperModel(env_value)
    except ValueError:
        normalized = env_value.upper().replace("-", "_")
        if normalized in WhisperModel.__members__:
            return WhisperModel[normalized]

        logger.warning(
            "Unknown WHISPER_MODEL '%s'; falling back to %s",
            env_value,
            WhisperModel.DISTIL_MEDIUM_EN.value,
        )
        return WhisperModel.DISTIL_MEDIUM_EN


def _env_float(name: str, default: float) -> float:
    raw_value = os.getenv(name)
    if raw_value is None:
        return default
    try:
        return float(raw_value)
    except ValueError:
        logger.warning("Invalid %s='%s'; falling back to %s", name, raw_value, default)
        return default


def _env_int(name: str, default: int | None = None) -> int | None:
    raw_value = os.getenv(name)
    if raw_value is None:
        return default
    try:
        return int(raw_value)
    except ValueError:
        logger.warning("Invalid %s='%s'; falling back to %s", name, raw_value, default)
        return default


def _env_bool(name: str, default: bool) -> bool:
    raw_value = os.getenv(name)
    if raw_value is None:
        return default

    normalized = raw_value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False

    logger.warning("Invalid %s='%s'; falling back to %s", name, raw_value, default)
    return default


def _env_optional_float(name: str) -> float | None:
    raw_value = os.getenv(name)
    if raw_value is None or not raw_value.strip():
        return None
    try:
        return float(raw_value)
    except ValueError:
        logger.warning("Invalid %s='%s'; ignoring value", name, raw_value)
        return None


def _find_finetuned_model_path(model_name: str) -> Path:
    """Return the .gguf path for a finetuned model stored in training/outputs/<model_name>/."""
    base = _PROJECT_ROOT / "training" / "outputs" / model_name
    if not base.is_dir():
        raise FileNotFoundError(
            f"Finetuned model directory not found: {base}\n"
            f"Expected: training/outputs/{model_name}/"
        )
    exact = base / f"{model_name}.gguf"
    if exact.exists():
        return exact
    gguf_files = sorted(base.glob("*.gguf"))
    if not gguf_files:
        raise FileNotFoundError(f"No .gguf file found in {base}")
    if len(gguf_files) > 1:
        logger.warning(
            "Multiple .gguf files in {}; using {}",
            base,
            gguf_files[0].name,
        )
    else:
        logger.warning(
            "Expected {}.gguf; using {} instead",
            model_name,
            gguf_files[0].name,
        )
    return gguf_files[0]


def _server_is_up(base_url: str) -> bool:
    """Return True if the llama-server health endpoint responds successfully."""
    try:
        parsed = urllib.parse.urlparse(base_url)
        health_url = f"{parsed.scheme}://{parsed.netloc}/health"
        with urllib.request.urlopen(health_url, timeout=2) as resp:
            return resp.status == 200
    except Exception:
        return False


async def _autostart_llama_server() -> "subprocess.Popen | None":
    """Start llama-server as a subprocess when LLAMACPP_FINETUNED_MODEL is set.

    Resolves the GGUF from training/outputs/<name>/, checks whether a server is
    already listening, and if not starts one.  Returns the Popen object so the
    caller can terminate it on exit, or None if no auto-start was needed.
    """
    finetuned_name = (os.getenv("LLAMACPP_FINETUNED_MODEL") or "").strip()
    if not finetuned_name:
        return None

    model_path = _find_finetuned_model_path(finetuned_name)
    logger.info("Finetuned model resolved: {}", model_path)

    base_url = os.getenv("LLAMACPP_BASE_URL", "http://127.0.0.1:8080/v1")
    if await asyncio.to_thread(_server_is_up, base_url):
        logger.info(
            "llama-server already running at {} — skipping auto-start", base_url
        )
        return None

    parsed = urllib.parse.urlparse(base_url)
    host = parsed.hostname or "127.0.0.1"
    port = str(parsed.port or 8080)

    server_bin = os.getenv("LLAMACPP_SERVER_BIN", "llama-server")
    ctx_size = os.getenv("LLAMACPP_SERVER_CTX_SIZE", "4096")
    threads = os.getenv("LLAMACPP_SERVER_THREADS", "8")
    gpu_layers = os.getenv("LLAMACPP_SERVER_GPU_LAYERS", "0")
    reasoning = os.getenv("LLAMACPP_SERVER_REASONING", "off")

    cmd = [
        server_bin,
        "-m", str(model_path),
        "--host", host,
        "--port", port,
        "--ctx-size", ctx_size,
        "--threads", threads,
        "--n-gpu-layers", gpu_layers,
        "--reasoning", reasoning,
    ]
    logger.info("Auto-starting llama-server: {}", " ".join(cmd))

    proc = await asyncio.to_thread(
        subprocess.Popen,
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )

    # Poll until ready (up to 120 s — first load of a large GGUF can be slow).
    for attempt in range(60):
        await asyncio.sleep(2)
        if await asyncio.to_thread(_server_is_up, base_url):
            logger.info("✅ llama-server ready at {} (waited ~{}s)", base_url, (attempt + 1) * 2)
            return proc
        if attempt % 5 == 4:
            logger.info("Still waiting for llama-server... ({}/120 s)", (attempt + 1) * 2)

    logger.warning(
        "llama-server did not become ready within 120 s — proceeding anyway"
    )
    return proc


def _build_llamacpp_settings() -> dict:
    """Collect generation parameters supported by the llama.cpp OpenAI-compatible API."""
    settings: dict = {}

    temperature = _env_optional_float("LLAMACPP_TEMPERATURE")
    if temperature is not None:
        settings["temperature"] = temperature

    top_p = _env_optional_float("LLAMACPP_TOP_P")
    if top_p is not None:
        settings["top_p"] = top_p

    max_tokens = _env_int("LLAMACPP_MAX_TOKENS")
    if max_tokens is not None:
        settings["max_tokens"] = max_tokens

    presence_penalty = _env_optional_float("LLAMACPP_PRESENCE_PENALTY")
    if presence_penalty is not None:
        settings["presence_penalty"] = presence_penalty

    frequency_penalty = _env_optional_float("LLAMACPP_FREQUENCY_PENALTY")
    if frequency_penalty is not None:
        settings["frequency_penalty"] = frequency_penalty

    return settings


def _resolve_system_prompt() -> str:
    system_prompt_file = (os.getenv("LLAMACPP_SYSTEM_PROMPT_FILE") or "").strip()
    inline_prompt = (os.getenv("LLAMACPP_SYSTEM_PROMPT") or "").strip()

    if system_prompt_file:
        prompt_path = Path(system_prompt_file).expanduser()
        if not prompt_path.is_absolute():
            prompt_path = (ENV_PATH.parent / prompt_path).resolve()

        try:
            prompt_from_file = prompt_path.read_text(encoding="utf-8").strip()
        except OSError as exc:
            logger.warning(
                "Unable to load LLAMACPP_SYSTEM_PROMPT_FILE='{}': {}",
                prompt_path,
                exc,
            )
            return inline_prompt

        if not prompt_from_file:
            logger.warning(
                "LLAMACPP_SYSTEM_PROMPT_FILE='{}' is empty; falling back to LLAMACPP_SYSTEM_PROMPT",
                prompt_path,
            )
            return inline_prompt

        if inline_prompt:
            logger.warning(
                "Both LLAMACPP_SYSTEM_PROMPT_FILE and LLAMACPP_SYSTEM_PROMPT are set; using file prompt"
            )

        logger.info("Loaded system prompt from file: {}", prompt_path)
        return prompt_from_file

    return inline_prompt


class SERGate(FrameProcessor):
    """Holds LLMContextFrame until SER has annotated the current user message.

    The gate is armed in ``on_user_turn_stopped`` (which fires before
    ``user_aggregator`` pushes ``LLMContextFrame``) and released in
    ``on_user_turn_audio_data`` after the emotion tag has been injected.
    This guarantees the LLM always sees the emotion annotation.
    """

    def __init__(self, timeout: float = 5.0):
        super().__init__()
        self._timeout = timeout
        self._event = asyncio.Event()
        self._event.set()  # Open by default — transparent until armed.

    def arm(self):
        """Close the gate; call when a user turn ends."""
        self._event.clear()

    def release(self):
        """Open the gate; call after SER completes (or fails)."""
        self._event.set()

    async def process_frame(self, frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if direction == FrameDirection.DOWNSTREAM and isinstance(frame, LLMContextFrame):
            try:
                await asyncio.wait_for(self._event.wait(), timeout=self._timeout)
            except asyncio.TimeoutError:
                logger.warning(
                    "SERGate timed out — forwarding LLMContextFrame without emotion tag"
                )
        await self.push_frame(frame, direction)


class RollingSERProcessor(FrameProcessor):
    """Maintains a rolling ring buffer of user audio and runs SER periodically.

    During a long speaking turn, SER is run every ``window_secs`` seconds in
    the background so the latest emotion is ready (or nearly ready) when the
    turn ends. On ``UserStoppedSpeakingFrame``:

    - Cached result (turn >= window_secs): emotion injected immediately,
      ``SERGate`` released with **zero latency**.
    - Short turn (< window_secs): SER runs on-demand on the ring buffer;
      gate released when inference completes (~150-200 ms).

    This replaces ``AudioBufferProcessor`` + ``on_user_turn_audio_data`` and
    eliminates the race condition where ``LLMContextFrame`` reached the LLM
    before SER completed.
    """

    def __init__(
        self,
        context: LLMContext,
        ser_gate: SERGate,
        ser_func,  # run_ser_sync callable, or None when SER is disabled
        *,
        window_secs: float = 5.0,
        sample_rate: int = 16000,
    ):
        super().__init__()
        self._context = context
        self._ser_gate = ser_gate
        self._ser_func = ser_func
        self._window_secs = window_secs
        self._sample_rate = sample_rate
        self._ring_buffer: bytearray = bytearray()
        self._actual_sample_rate: int = sample_rate
        self._user_speaking: bool = False
        self._emotion_votes: list[str] = []  # one entry per periodic window
        self._last_turn_emotion: str | None = None  # finalized emotion of most recent real audio stream
        self._periodic_task = None
        self._pending_injection: bool = False  # set True only when tagged=True

    def request_injection(self) -> None:
        """Signal that the next _finalize_ser should inject the emotion tag."""
        self._pending_injection = True

    # Matches only the live <session_state> block (no attributes).
    # Does NOT match <session_state at="example-N"> blocks in the examples section.
    _LIVE_STATE_RE = re.compile(r'<session_state>(.*?)</session_state>', re.DOTALL)

    def _inject_emotion(self, emotion: str) -> None:
        """Atomically replace the live <session_state> block with updated emotional_state."""
        messages = self._context.get_messages()
        for i in range(len(messages)):
            if messages[i].get("role") == "system":
                content = messages[i]["content"]
                m = self._LIVE_STATE_RE.search(content)
                if m:
                    # Preserve existing <user_turn> if present.
                    turn_match = re.search(r'<user_turn>\d+</user_turn>', m.group(1))
                    turn_part = f"\n  {turn_match.group(0)}" if turn_match else ""
                    new_block = (
                        f"<session_state>{turn_part}"
                        f"\n  <emotional_state>{emotion}</emotional_state>"
                        f"\n</session_state>"
                    )
                    messages[i]["content"] = self._LIVE_STATE_RE.sub(new_block, content, count=1)
                else:
                    new_block = (
                        f"<session_state>"
                        f"\n  <emotional_state>{emotion}</emotional_state>"
                        f"\n</session_state>"
                    )
                    messages[i]["content"] = content.rstrip("\n") + f"\n\n{new_block}"
                logger.debug("_inject_emotion: set emotional_state='{}' in live session_state", emotion)
                return
        # No system message found — create one.
        self._context.add_message(
            {"role": "system", "content": f"<session_state>\n  <emotional_state>{emotion}</emotional_state>\n</session_state>"}
        )
        logger.debug("_inject_emotion: created system message with emotional_state='{}'", emotion)

    async def process_frame(self, frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        if isinstance(frame, UserStartedSpeakingFrame):
            self._user_speaking = True
            self._ring_buffer.clear()
            self._emotion_votes = []
            self._actual_sample_rate = self._sample_rate
            if self._ser_func is not None:
                self._periodic_task = self.create_task(self._periodic_ser_loop())

        elif isinstance(frame, UserStoppedSpeakingFrame):
            self._user_speaking = False
            if self._periodic_task is not None:
                await self.cancel_task(self._periodic_task)
                self._periodic_task = None
            if self._ser_func is not None:
                self.create_task(self._finalize_ser())

        elif isinstance(frame, InputAudioRawFrame) and self._user_speaking:
            # First real audio frame of a new turn — invalidate the previous
            # turn's emotion so it cannot bleed into this turn's tag.
            if not self._ring_buffer:
                self._last_turn_emotion = None
            # Keep only the last window_secs of speech audio (ring buffer).
            self._actual_sample_rate = frame.sample_rate
            self._ring_buffer.extend(frame.audio)
            max_bytes = int(self._window_secs * self._actual_sample_rate * 2)
            if len(self._ring_buffer) > max_bytes:
                excess = len(self._ring_buffer) - max_bytes
                del self._ring_buffer[:excess]

        await self.push_frame(frame, direction)

    async def _periodic_ser_loop(self) -> None:
        """Run SER every window_secs while the user is speaking."""
        while True:
            await asyncio.sleep(self._window_secs)
            if len(self._ring_buffer) < 320:  # < 10 ms — too short
                continue
            try:
                emotion = await asyncio.to_thread(
                    self._ser_func,
                    bytes(self._ring_buffer),
                    self._actual_sample_rate,
                    self._window_secs,
                )
                self._emotion_votes.append(emotion)
                logger.debug("SER (periodic): {} | votes so far: {}", emotion, self._emotion_votes)
            except Exception as exc:
                logger.warning("Periodic SER failed: {}", exc)

    async def _finalize_ser(self) -> None:
        """Inject majority-vote emotion into context and release the SERGate."""
        try:
            if self._emotion_votes:
                # Majority vote over all periodic windows of this turn's audio.
                # Ties broken by the most recent vote (last in list).
                from collections import Counter
                counts = Counter(self._emotion_votes)
                emotion = max(self._emotion_votes, key=lambda e: (counts[e], self._emotion_votes[::-1].index(e) == 0))
                logger.info(
                    "SER result (majority vote): {} | votes: {}",
                    emotion,
                    dict(counts),
                )
                self._last_turn_emotion = emotion
            elif len(self._ring_buffer) >= 320:
                # Genuine short turn: run on-demand on this turn's audio.
                emotion = await asyncio.to_thread(
                    self._ser_func,
                    bytes(self._ring_buffer),
                    self._actual_sample_rate,
                    self._window_secs,
                )
                logger.info("SER result (on-demand): {}", emotion)
                self._last_turn_emotion = emotion
            elif self._last_turn_emotion is not None:
                # Spurious sub-turn with no new audio (TranscriptionUserTurnStartStrategy
                # fired UserStartedSpeakingFrame and wiped the buffer/votes).
                # Reuse the already-finalized emotion from the same real audio stream.
                emotion = self._last_turn_emotion
                logger.info("SER result (reused from prior audio stream): {}", emotion)
            else:
                emotion = "neutral"
                logger.debug("SER: audio too short and no prior emotion, defaulting to neutral")

            if self._pending_injection:
                self._inject_emotion(emotion)
        except Exception as exc:
            logger.warning("SER finalization failed — skipping emotion tag: {}", exc)
        finally:
            self._pending_injection = False
            self._ser_gate.release()


async def run_bot(transport: BaseTransport, runner_args: RunnerArguments):
    logger.info("Starting bot")
    logger.info("Loaded env from: {}", ENV_PATH)

    server_proc = await _autostart_llama_server()

    llamacpp_model = _resolve_llamacpp_model()
    llamacpp_base_url = os.getenv("LLAMACPP_BASE_URL", "http://127.0.0.1:8080/v1")
    logger.info("Using llama.cpp model: {} @ {}", llamacpp_model, llamacpp_base_url)
    llamacpp_settings = _build_llamacpp_settings()
    logger.info("llama.cpp generation settings: {}", llamacpp_settings)
    system_prompt = _resolve_system_prompt()
    if system_prompt:
        logger.info("Custom system prompt enabled")

    user_turn_count = 0
    _last_counted_msg_index: int = -1
    _conversation_started = False
    vad_stop_secs = _env_float("VAD_STOP_SECS", 0.8)
    user_turn_stop_timeout = _env_float("USER_TURN_STOP_TIMEOUT", 10.0)
    user_speech_timeout = _env_float("USER_SPEECH_TIMEOUT", 4.5)

    stt_kwargs: dict = dict(
        model=_resolve_whisper_model(),
        device=os.getenv("WHISPER_DEVICE", "auto"),
        compute_type=os.getenv("WHISPER_COMPUTE_TYPE", "default"),
        no_speech_prob=_env_float("WHISPER_NO_SPEECH_PROB", 0.4),
    )
    whisper_ttfs = _env_optional_float("WHISPER_TTFS_P99_LATENCY")
    if whisper_ttfs is not None:
        stt_kwargs["ttfs_p99_latency"] = whisper_ttfs
        logger.info("Whisper TTFS P99 override: {}s", whisper_ttfs)
    stt = WhisperSTTService(**stt_kwargs)

    tts = PiperTTSService(
        voice_id=os.getenv("PIPER_VOICE_ID", "en_US-lessac-medium"),
        download_dir=Path("./models"),
        sample_rate=_env_int("PIPER_SAMPLE_RATE"),
    )

    llm = OpenAILLMService(
        api_key=os.getenv("LLAMACPP_API_KEY", "no-key"),
        base_url=llamacpp_base_url,
        model=llamacpp_model,
        params=OpenAILLMService.InputParams(**llamacpp_settings) if llamacpp_settings else None,
    )

    context = LLMContext()
    user_aggregator, assistant_aggregator = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(
            vad_analyzer=SileroVADAnalyzer(params=VADParams(stop_secs=vad_stop_secs)),
            user_turn_stop_timeout=user_turn_stop_timeout,
            user_turn_strategies=UserTurnStrategies(
                start=[VADUserTurnStartStrategy(), TranscriptionUserTurnStartStrategy()],
                stop=[
                    SpeechTimeoutUserTurnStopStrategy(
                        user_speech_timeout=user_speech_timeout,
                    )
                ],
            ),
        ),
    )

    logger.info(
        "Turn detection config | vad_stop_secs={} | user_speech_timeout={} | user_turn_stop_timeout={}",
        vad_stop_secs,
        user_speech_timeout,
        user_turn_stop_timeout,
    )

    # ── SER setup ────────────────────────────────────────────────────────────
    ser_enabled = _env_bool("SER_ENABLED", True)
    ser_gate = None  # initialised after reading SER_GATE_TIMEOUT below
    ser_func = None

    # SER_MODEL selects which model backs run_ser_sync:
    #   wav2vec  (default) — superb/wav2vec2-base-superb-er ONNX INT8, ~95 MB,
    #                        4 emotions, ~150-200 ms CPU
    #   meralion           — MERaLiON-SER-v1 ONNX INT8, ~330 MB,
    #                        7 emotions, ~1-3 s CPU (Whisper Medium backbone)
    ser_model_name = os.getenv("SER_MODEL", "wav2vec").strip().lower()

    if ser_enabled:
        if ser_model_name == "meralion":
            from processors.meralion_ser_processor import preload_ser_model, run_ser_sync
        else:
            if ser_model_name != "wav2vec":
                logger.warning(
                    "Unknown SER_MODEL='{}'; falling back to wav2vec", ser_model_name
                )
            from processors.superb_er_ser_processor import preload_ser_model, run_ser_sync

        logger.info("Pre-loading SER model '{}' (first run may take a moment)...", ser_model_name)
        await asyncio.to_thread(preload_ser_model)
        logger.info("✅ SER model '{}' ready", ser_model_name)
        ser_func = run_ser_sync
    else:
        logger.info("SER disabled (SER_ENABLED=false)")

    # RollingSERProcessor maintains a rolling ring buffer of user audio and
    # runs SER every window_secs in the background. On turn end:
    #   - long turns (>= window_secs): cached result injected immediately (0 ms latency)
    #   - short turns (< window_secs): on-demand inference on ring buffer (~150-200 ms)
    ser_window_secs = _env_float("SER_WINDOW_SECS", 5.0)
    ser_gate_timeout = _env_float("SER_GATE_TIMEOUT", 5.0)
    logger.info(
        "SER window: {} s | gate timeout: {} s | model: {}",
        ser_window_secs,
        ser_gate_timeout,
        ser_model_name if ser_enabled else "disabled",
    )
    ser_gate = SERGate(timeout=ser_gate_timeout)
    rolling_ser = RollingSERProcessor(context, ser_gate, ser_func, window_secs=ser_window_secs)
    # ─────────────────────────────────────────────────────────────────────────

    def _update_system_turn_metadata(turn: int) -> None:
        """Atomically replace the live <session_state> block with updated user_turn.

        Uses a regex that only matches <session_state> with NO attributes, so it
        never touches the <session_state at="example-N"> blocks in the few-shot
        examples section.
        """
        _live_re = re.compile(r'<session_state>(.*?)</session_state>', re.DOTALL)
        messages = context.get_messages()
        for i in range(len(messages)):
            if messages[i].get("role") == "system":
                content = messages[i]["content"]
                m = _live_re.search(content)
                if m:
                    # Preserve existing <emotional_state> if already injected.
                    emotion_match = re.search(
                        r'<emotional_state>[^<]*</emotional_state>', m.group(1)
                    )
                    emotion_part = f"\n  {emotion_match.group(0)}" if emotion_match else ""
                    new_block = (
                        f"<session_state>"
                        f"\n  <user_turn>{turn}</user_turn>"
                        f"{emotion_part}"
                        f"\n</session_state>"
                    )
                    messages[i]["content"] = _live_re.sub(new_block, content, count=1)
                else:
                    new_block = (
                        f"<session_state>"
                        f"\n  <user_turn>{turn}</user_turn>"
                        f"\n</session_state>"
                    )
                    messages[i]["content"] = content.rstrip("\n") + f"\n\n{new_block}"
                return
        # No system message found — create one.
        context.add_message(
            {"role": "system", "content": f"<session_state>\n  <user_turn>{turn}</user_turn>\n</session_state>"}
        )

    def _tag_latest_user_message_if_needed() -> tuple[bool, str]:
        nonlocal user_turn_count, _last_counted_msg_index
        messages = context.get_messages()
        for i in range(len(messages) - 1, -1, -1):
            if messages[i].get("role") != "user":
                continue

            content = messages[i].get("content", "")
            if i == _last_counted_msg_index:
                return False, content

            user_turn_count += 1
            _last_counted_msg_index = i
            _update_system_turn_metadata(user_turn_count)
            return True, content

        return False, ""

    class UserTurnPreLLMTagger(FrameProcessor):
        """Ensures latest user message is tagged before LLM consumes context."""

        async def process_frame(self, frame, direction: FrameDirection):
            await super().process_frame(frame, direction)

            if direction != FrameDirection.DOWNSTREAM:
                await self.push_frame(frame, direction)
                return

            # Chat transports can enqueue text and trigger the LLM quickly.
            # Tag here so the same-turn LLM request includes [UserTurn N].
            tagged, tagged_content = _tag_latest_user_message_if_needed()
            if tagged:
                logger.info(
                    "User turn metadata updated in system prompt | count={} | text='{}'",
                    user_turn_count,
                    tagged_content.replace("\n", " ")[:120],
                )

            await self.push_frame(frame, direction)

    pre_llm_tagger = UserTurnPreLLMTagger()

    @user_aggregator.event_handler("on_user_turn_stopped")
    async def on_user_turn_stopped(
        aggregator, strategy, message: UserTurnStoppedMessage
    ):
        tagged, tagged_content = _tag_latest_user_message_if_needed()
        # Only arm the SERGate when there is a new user message to annotate.
        # When strategy=None fires before the transcription is committed to
        # context, tagged=False and the latest message is the previous turn's
        # (already emotion-tagged) entry. Arming the gate in that case would
        # hold the stale LLMContextFrame and cause _finalize_ser to inject into
        # the wrong message.
        if ser_enabled and tagged:
            rolling_ser.request_injection()
            ser_gate.arm()

        logger.info(
            "User turn stop event | tagged={} | count={} | text='{}'",
            tagged,
            user_turn_count,
            (tagged_content or message.content or "").replace("\n", " ")[:120],
        )

    @assistant_aggregator.event_handler("on_assistant_turn_started")
    async def on_assistant_turn_started(aggregator):
        # Fallback for transports where typed chat does not fire user turn stop.
        tagged, tagged_content = _tag_latest_user_message_if_needed()
        if not tagged:
            # Some transports append chat text to context slightly after this event.
            await asyncio.sleep(0)
            tagged, tagged_content = _tag_latest_user_message_if_needed()

        if not tagged:
            return

        logger.info(
            "User turn fallback tag applied before assistant response | count={} | text='{}'",
            user_turn_count,
            tagged_content.replace("\n", " ")[:120],
        )

    @assistant_aggregator.event_handler("on_assistant_turn_stopped")
    async def on_assistant_turn_stopped(
        aggregator, message: AssistantTurnStoppedMessage
    ):
        # Final fallback for typed chat that lands in context after turn start.
        tagged, tagged_content = _tag_latest_user_message_if_needed()
        if not tagged:
            return

        logger.info(
            "User turn late fallback tag applied after assistant response | count={} | text='{}'",
            user_turn_count,
            tagged_content.replace("\n", " ")[:120],
        )

    pipeline = Pipeline(
        [
            transport.input(),   # Transport user input
            stt,                 # Speech-to-Text
            user_aggregator,     # Aggregate user speech into context
            rolling_ser,         # SER: rolling ring buffer + periodic inference
            ser_gate,            # Hold LLMContextFrame until SER annotates user message
            pre_llm_tagger,      # Ensure [UserTurn N] tag exists before LLM request
            llm,                 # LLM
            tts,                 # TTS
            transport.output(),  # Transport bot output
            assistant_aggregator,  # Assistant spoken responses
        ]
    )

    task = PipelineTask(
        pipeline,
        params=PipelineParams(
            enable_metrics=True,
            enable_usage_metrics=True,
        ),
    )

    @transport.event_handler("on_client_connected")
    async def on_client_connected(transport, client):
        nonlocal _conversation_started
        logger.info("Client connected")
        if _conversation_started:
            # WebRTC renegotiation fires on_client_connected again on the same
            # session. Skip re-initialization so the pipeline continues without
            # restarting the conversation.
            logger.info("WebRTC renegotiation detected — skipping re-initialization")
            return
        _conversation_started = True
        if system_prompt:
            context.add_message({"role": "system", "content": system_prompt})
        # Kick off the conversation.
        context.add_message(
            {
                "role": "user",
                "content": (
                    "Say hello and ask the user to give their presentation in one "
                    "uninterrupted flow, either by voice or typing, so you can ask "
                    "follow up questions based on what they said."
                ),
            }
        )
        await task.queue_frames([LLMRunFrame()])

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(transport, client):
        logger.info("Client disconnected")
        await task.cancel()

    runner = PipelineRunner(handle_sigint=runner_args.handle_sigint)

    try:
        await runner.run(task)
    finally:
        if server_proc is not None:
            logger.info(
                "Terminating auto-started llama-server (PID {})", server_proc.pid
            )
            server_proc.terminate()
            try:
                await asyncio.to_thread(server_proc.wait, 8)
            except Exception:
                server_proc.kill()


async def bot(runner_args: RunnerArguments):
    """Main bot entry point for the bot starter."""

    transport_params = {
        "webrtc": lambda: TransportParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
        ),
    }

    if DailyParams is not None:
        transport_params["daily"] = lambda: DailyParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
        )
    else:
        logger.warning(
            "Daily transport is unavailable in this environment. "
            "Use -t webrtc or run in WSL/Linux for Daily."
        )

    transport = await create_transport(runner_args, transport_params)

    await run_bot(transport, runner_args)


if __name__ == "__main__":
    from pipecat.runner.run import main

    main()
