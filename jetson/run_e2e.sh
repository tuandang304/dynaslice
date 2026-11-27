#!/usr/bin/env bash
# Jetson end-to-end decode benchmark: build/reuse a private venv (cached), then run the driver.
set -euo pipefail
cd "$(dirname "$0")/.."
VENV="${DYNASLICE_VENV:-$HOME/.cache/dynaslice-venv}"
PIPQ=(-q --no-input --disable-pip-version-check --progress-bar off --timeout 120 --retries 10)
if ! "$VENV/bin/python" -c "import torch, transformers, datasets, accelerate, safetensors, ninja; assert torch.cuda.is_available()" 2>/dev/null; then
  echo "[setup] creating venv $VENV"
  python3 -m venv "$VENV"
  "$VENV/bin/pip" install "${PIPQ[@]}" --no-index --find-links "$HOME/wheels" "torch==2.12.0+cu132" numpy
  "$VENV/bin/pip" install "${PIPQ[@]}" "transformers==5.22.1" datasets accelerate safetensors sentencepiece ninja
fi
export CUDA_HOME=/usr/local/cuda PATH="/usr/local/cuda/bin:$VENV/bin:$PATH" TORCH_CUDA_ARCH_LIST=8.7
export HF_HUB_DISABLE_PROGRESS_BARS=1 TQDM_DISABLE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 TRANSFORMERS_VERBOSITY=error
export CUDA_CACHE_MAXSIZE=4294967296 PYTHONWARNINGS="ignore::UserWarning:torch.cuda"  # keep the PTX JIT cache (torch ships no sm_87 SASS)
export MALLOC_MMAP_THRESHOLD_=1048576  # large host buffers go straight back to the OS when freed (shared DRAM)
# Optional (config "stop_gdm": true, user-approved): stop the desktop session for this run to free shared DRAM;
# it is restarted when the run ends, also on failure or cancellation (TERM).
if "$VENV/bin/python" -c "import json,sys; sys.exit(0 if json.load(open('${MAPQ_CONFIG:-config.json}')).get('stop_gdm') else 1)"; then
  # own session + TERM ignored: a cancel signals the whole process group and must not kill the restart itself
  restore_gdm() { trap '' TERM INT; setsid sudo -n systemctl start gdm < /dev/null && echo "[gdm] restarted" || echo "[gdm] restart FAILED"; }
  trap restore_gdm EXIT
  trap 'exit 143' TERM INT
  sudo -n systemctl stop gdm && echo "[gdm] stopped for this run (desktop session off to free DRAM)"
  sleep 3
  "$VENV/bin/python" jetson/e2e.py run
else
  exec "$VENV/bin/python" jetson/e2e.py run
fi
