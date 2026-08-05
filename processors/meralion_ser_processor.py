"""Speech Emotion Recognition inference using MERaLiON-SER-v1 ONNX model.

Model: MERaLiON/MERaLiON-SER-v1 (exported to ONNX INT8, ~330 MB)
Supported emotions: neutral, happy, sad, angry, fearful, disgusted, surprised
Inference time: ~1-3 s on CPU (Whisper Medium backbone, fixed 30s input window)

Before using this module, export the model once:

    uv run scripts/export_meralion_ser_model.py

This module exposes the same interface as superb_er_ser_processor.py so it can be
swapped in via the SER_MODEL env variable without changing any other code.
"""

import json
import struct
from pathlib import Path

import numpy as np
from loguru import logger

MODEL_DIR = Path(__file__).resolve().parents[1] / "models" / "meralion-ser-onnx"

# Lazy-loaded singletons.
_feature_extractor = None
_ort_session = None
_id2label: dict[int, str] = {}


def preload_ser_model() -> None:
    """Eagerly load the SER model into memory.

    Call this from an asyncio.to_thread() call during bot startup to avoid a
    cold-start delay on the first user turn.
    """
    _load_model()


def _load_model():
    global _feature_extractor, _ort_session, _id2label

    if _ort_session is not None:
        return _feature_extractor, _ort_session, _id2label

    if not MODEL_DIR.exists():
        raise FileNotFoundError(
            f"MERaLiON SER ONNX model not found at {MODEL_DIR}. "
            "Export it first by running:  uv run scripts/export_meralion_ser_model.py"
        )

    logger.info("Loading MERaLiON SER model from {}...", MODEL_DIR)

    import os

    import onnxruntime as ort
    from transformers import WhisperFeatureExtractor

    _feature_extractor = WhisperFeatureExtractor.from_pretrained(str(MODEL_DIR))

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = os.cpu_count()
    opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

    _ort_session = ort.InferenceSession(
        str(MODEL_DIR / "model.onnx"),
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )

    config = json.loads((MODEL_DIR / "config.json").read_text())
    _id2label = {int(k): v for k, v in config["id2label"].items()}

    logger.info("✅ MERaLiON SER model loaded | emotions: {}", list(_id2label.values()))
    return _feature_extractor, _ort_session, _id2label


def run_ser_sync(
    audio_bytes: bytes,
    sample_rate: int = 16000,
    classify_last_secs: float = 5.0,
) -> str:
    """Run SER on raw PCM audio. Blocking — wrap with asyncio.to_thread().

    Parameters
    ----------
    audio_bytes:
        Raw 16-bit little-endian mono PCM bytes at ``sample_rate`` Hz.
    sample_rate:
        Sample rate of the input audio (Hz). Resampled to 16 kHz internally
        if it differs.
    classify_last_secs:
        Only the final ``classify_last_secs`` seconds of audio are passed to
        the model. Regardless of this value the WhisperFeatureExtractor always
        pads/truncates to a fixed 30-second window (3000 frames) — this is a
        property of the Whisper backbone, not this wrapper.

    Returns
    -------
    str
        Full emotion label (e.g. "neutral", "happy", "sad", "angry").
        Returns "neutral" for empty or very short audio (< 10 ms).
    """
    num_samples = len(audio_bytes) // 2
    if num_samples < 160:  # less than 10 ms at 16 kHz — too short to classify
        return "neutral"

    # Trim to the last classify_last_secs of audio.
    max_samples = int(classify_last_secs * sample_rate)
    if num_samples > max_samples:
        audio_bytes = audio_bytes[-(max_samples * 2):]
        num_samples = max_samples
        logger.debug(
            "MERaLiON SER: audio trimmed to last {:.1f}s ({} samples)",
            classify_last_secs,
            num_samples,
        )

    feature_extractor, session, id2label = _load_model()

    # Raw 16-bit LE PCM → float32 numpy array in [-1, 1]
    samples = struct.unpack(f"<{num_samples}h", audio_bytes[: num_samples * 2])
    audio_array = np.array(samples, dtype=np.float32) / 32768.0

    # WhisperFeatureExtractor always produces (1, 80, 3000) — pads short audio
    # and truncates long audio to the fixed 30-second context window.
    inputs = feature_extractor(
        audio_array,
        sampling_rate=sample_rate,
        return_tensors="np",
        padding="max_length",
        truncation=True,
    )
    input_features = inputs["input_features"].astype(np.float32)

    (logits,) = session.run(["logits"], {"input_features": input_features})
    predicted_id = int(np.argmax(logits[0]))

    return id2label.get(predicted_id, "neutral")
