"""Export and INT8-quantize MERaLiON/MERaLiON-SER-v1 to ONNX.

Run once before using the MERaLiON SER model:

    uv run scripts/export_meralion_ser_model.py

Steps
-----
1. Use local model files from models/meralion-ser-v1/ if present,
   otherwise download MERaLiON/MERaLiON-SER-v1 from HuggingFace (~1.5 GB)
2. Export PyTorch model to ONNX via torch.onnx.export
   (optimum cannot be used — the architecture is custom and not in its registry)
3. Apply dynamic INT8 quantization (~1.5 GB → ~375 MB)
4. Save final model + preprocessor files to:

       models/meralion-ser-onnx/

Unlike superb/wav2vec2-base-superb-er, this model uses a custom
SERWhisperECAPAForAudioClassification architecture (Whisper Medium encoder +
ECAPA-TDNN head) defined in local .py files. A thin wrapper is used to
return only the classification logits tensor during export, since
torch.onnx.export requires consistent tensor outputs rather than dicts.
"""

import shutil
import sys
from pathlib import Path

import torch
from loguru import logger

MODEL_ID = "MERaLiON/MERaLiON-SER-v1"

BASE_DIR = Path(__file__).resolve().parents[1]
LOCAL_MODEL_DIR = BASE_DIR / "models" / "meralion-ser-v1"
ONNX_PATH = BASE_DIR / "models" / "meralion-ser-onnx"
QUANTIZED_PATH = BASE_DIR / "models" / "meralion-ser-onnx-int8-tmp"
ONNX_MODEL_FILE = ONNX_PATH / "model.onnx"
QUANTIZED_MODEL_FILE = QUANTIZED_PATH / "model.onnx"


class _OnnxRMSNorm(torch.nn.Module):
    """RMSNorm re-implemented using ops supported by the legacy ONNX exporter.

    nn.RMSNorm maps to aten::rms_norm which is not supported in opset 18 via
    the TorchScript exporter. This implementation is mathematically equivalent:

        y = x * rsqrt(mean(x^2) + eps) * weight
    """

    def __init__(self, original: torch.nn.RMSNorm):
        super().__init__()
        self.normalized_shape = original.normalized_shape
        # nn.RMSNorm defaults eps to None and resolves it to ~1e-5 inside the
        # C++ kernel. We must materialise it here so the trace doesn't fail.
        self.eps = original.eps if original.eps is not None else 1e-5
        self.weight = original.weight  # may be None if elementwise_affine=False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Compute RMS over the last dimension(s) matching normalized_shape.
        variance = x.pow(2).mean(dim=-1, keepdim=True)
        x_norm = x * torch.rsqrt(variance + self.eps)
        if self.weight is not None:
            x_norm = x_norm * self.weight
        return x_norm


def _replace_rms_norm(model: torch.nn.Module) -> None:
    """Walk the module tree and swap every nn.RMSNorm with _OnnxRMSNorm.

    Mutates the model in-place so the export trace uses only ONNX-compatible ops.
    """
    for name, child in list(model.named_children()):
        if isinstance(child, torch.nn.RMSNorm):
            setattr(model, name, _OnnxRMSNorm(child))
        else:
            _replace_rms_norm(child)


class _LogitsWrapper(torch.nn.Module):
    """Return only classification logits from the model's dict output.

    torch.onnx.export requires a consistent tensor output, not a dict.
    The 'dims' output (valence/arousal/dominance) is dropped here since
    ser_processor only needs the categorical emotion label.
    """

    def __init__(self, model: torch.nn.Module):
        super().__init__()
        self.model = model

    def forward(self, input_features: torch.Tensor) -> torch.Tensor:
        outputs = self.model(input_features=input_features)
        return outputs["logits"]


def _load_source_model(model_path: str):
    """Load the PyTorch model and processor from a local path or HuggingFace."""
    from transformers import AutoModelForAudioClassification, AutoProcessor

    logger.info("Loading processor from {}...", model_path)
    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)

    logger.info("Loading model from {}...", model_path)
    logger.info("This may take a moment — Whisper Medium backbone is ~1.5 GB.")
    model = AutoModelForAudioClassification.from_pretrained(
        model_path,
        trust_remote_code=True,
        low_cpu_mem_usage=False,
        device_map=None,
        torch_dtype=torch.float32,
        _fast_init=False,
    ).cpu()
    model.eval()
    return processor, model


def main() -> None:
    if ONNX_PATH.exists():
        logger.info("Model already exists at {}. Delete the folder to re-export.", ONNX_PATH)
        sys.exit(0)

    # ── Step 1: Resolve model source ─────────────────────────────────────────
    if LOCAL_MODEL_DIR.exists():
        logger.info("Found local model at {}. Skipping HuggingFace download.", LOCAL_MODEL_DIR)
        model_path = str(LOCAL_MODEL_DIR)
    else:
        logger.info(
            "Local model not found. Downloading {} from HuggingFace (~1.5 GB)...", MODEL_ID
        )
        model_path = MODEL_ID

    processor, model = _load_source_model(model_path)
    logger.info("✅ Model loaded")

    # ── Step 2: Export PyTorch → ONNX ────────────────────────────────────────
    logger.info("Exporting to ONNX (opset 18)...")

    ONNX_PATH.mkdir(parents=True, exist_ok=True)

    # Build dummy input using the processor so the shape is guaranteed correct.
    # Whisper Medium: input_features shape = (batch, 80, 3000)
    import numpy as np

    dummy_waveform = np.zeros(16000, dtype=np.float32)  # 1 second of silence
    processed = processor(dummy_waveform, sampling_rate=16000, return_tensors="pt")
    dummy_input: torch.Tensor = processed["input_features"]  # (1, 80, 3000)

    # aten::rms_norm is not supported by the legacy TorchScript ONNX exporter.
    # Replace all nn.RMSNorm instances with a mathematically equivalent
    # implementation built from ops the exporter understands.
    _replace_rms_norm(model)
    logger.info("RMSNorm layers patched for ONNX export")

    wrapped = _LogitsWrapper(model)
    wrapped.eval()

    with torch.inference_mode():
        torch.onnx.export(
            wrapped,
            dummy_input,
            str(ONNX_MODEL_FILE),
            input_names=["input_features"],
            output_names=["logits"],
            # Only batch_size is dynamic. The n_frames (dim 2) is always 3000 —
            # Whisper's encoder uses fixed sinusoidal positional embeddings of
            # exactly 3000 frames; marking it dynamic causes a conflict with the
            # dynamo tracer. The preprocessor always pads/truncates to 3000.
            dynamic_axes={
                "input_features": {0: "batch_size"},
                "logits": {0: "batch_size"},
            },
            opset_version=18,
            # Force the legacy TorchScript-based exporter. The new dynamo exporter
            # (default in PyTorch 2.x) conflicts with dynamic_axes and requires
            # onnxscript-specific syntax.
            dynamo=False,
            do_constant_folding=True,
        )

    logger.info("✅ ONNX model saved to {}", ONNX_PATH)

    # Save preprocessor files alongside the ONNX model so ser_processor can
    # find feature extractor config at the same MODEL_DIR path.
    processor.save_pretrained(str(ONNX_PATH))
    logger.info("✅ Preprocessor config saved to {}", ONNX_PATH)

    # Save id2label mapping as a standalone config.json so the ONNX model dir
    # is self-contained (mirrors the pattern used by wav2vec2-ser-onnx/).
    import json

    id2label = model.config.id2label
    label2id = model.config.label2id
    onnx_config = {
        "id2label": {str(k): v for k, v in id2label.items()},
        "label2id": label2id,
        "model_type": "meralion-ser-onnx",
        "num_emotions": len(id2label),
        "sampling_rate": 16000,
    }
    (ONNX_PATH / "config.json").write_text(json.dumps(onnx_config, indent=2))

    # ── Step 3: Dynamic INT8 quantization ────────────────────────────────────
    logger.info(
        "Applying dynamic INT8 quantization (~1.5 GB → ~375 MB)..."
    )
    try:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        QUANTIZED_PATH.mkdir(parents=True, exist_ok=True)

        quantize_dynamic(
            str(ONNX_MODEL_FILE),
            str(QUANTIZED_MODEL_FILE),
            weight_type=QuantType.QInt8,
            # Restrict to linear ops only. ConvInteger (the quantized form of
            # Conv) is not implemented by the ONNX Runtime CPU provider, so
            # Conv nodes must be left in FP32. The vast majority of parameters
            # are in MatMul/Gemm (attention + FC layers), so size and latency
            # savings are still significant.
            op_types_to_quantize=["MatMul", "Gemm"],
        )

        # Replace the FP32 model with the INT8 version in ONNX_PATH.
        ONNX_MODEL_FILE.unlink()
        shutil.copy2(str(QUANTIZED_MODEL_FILE), str(ONNX_MODEL_FILE))
        shutil.rmtree(str(QUANTIZED_PATH), ignore_errors=True)

        logger.info("✅ INT8 quantization done. Final model at: {}", ONNX_PATH)

    except Exception as exc:
        logger.warning(
            "INT8 quantization failed ({}). "
            "Keeping FP32 ONNX model — it will still work but is larger (~1.5 GB).",
            exc,
        )
        shutil.rmtree(str(QUANTIZED_PATH), ignore_errors=True)

    # ── Summary ──────────────────────────────────────────────────────────────
    onnx_files = list(ONNX_PATH.glob("*.onnx"))
    total_mb = sum(f.stat().st_size for f in ONNX_PATH.iterdir()) / 1024 / 1024
    logger.info(
        "Done. ONNX files: {} | Total size: {:.1f} MB | Path: {}",
        [f.name for f in onnx_files],
        total_mb,
        ONNX_PATH,
    )


if __name__ == "__main__":
    main()
