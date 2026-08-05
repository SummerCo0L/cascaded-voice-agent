#!/bin/bash
# Run llama-server on the login node (CPU only, no GPU)
set -euo pipefail

REPO_ROOT="$HOME/repo/my-capstone"
BUILD_ROOT="$HOME/build-llama-cpp/llama.cpp/build"
MODEL_PATH="$REPO_ROOT/models/Qwen3.5-4B-Q4_K_M.gguf"
CONDA_ENV="myvenv"

module load CUDA/12.9.1
module load Anaconda3/2024.06-1

eval "$(conda shell.bash hook)"
conda activate "$CONDA_ENV"

export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:/opt/apps/software/CUDA/12.9.1/lib64:/opt/apps/software/CUDA/12.9.1/lib64/stubs:${LD_LIBRARY_PATH:-}"

echo "Starting llama-server (CPU only) on http://127.0.0.1:8080"
exec "$BUILD_ROOT/bin/llama-server" \
  -m "$MODEL_PATH" \
  --port 8080 \
  --ctx-size 4096 \
  --batch-size 256 \
  --ubatch-size 256 \
  --threads 8 \
  --reasoning off
