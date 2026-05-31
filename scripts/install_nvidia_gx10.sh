#!/usr/bin/env bash
# =============================================================================
# Marquee — NVIDIA stack installer for the GX10 (GB10 Grace Blackwell, aarch64)
# =============================================================================
# THIS IS A HUMAN-RUN SCRIPT. Claude does NOT execute it — the wheels are multi-
# GB and the install is environment-specific. Read it, then run it yourself on
# the GX10:
#
#     bash scripts/install_nvidia_gx10.sh
#
# The app runs end-to-end on CPU fallbacks WITHOUT any of this. Installing these
# wheels flips the cuSpatial / cuML / cuOpt / cuDF paths from fallback to GPU
# automatically (verified by scripts/verify_nvidia.py and the startup
# [Homecrowd][nvidia] self-check line).
#
# Box facts that drive the choices below:
#   • aarch64 (ARM) + driver CUDA 13.0 (nvidia-smi)
#   • externally-managed system Python → use a venv
#   • RAPLDS/cuOpt ship -cu12 wheels (CUDA 12.x runtime, forward-compatible with
#     a 13.x driver)
# =============================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

VENV_DIR="${VENV_DIR:-.venv-nvidia}"

echo "==> Marquee NVIDIA install (GX10 / aarch64 / CUDA 13)"
echo "    repo: $REPO_ROOT"
echo "    venv: $VENV_DIR"

# ---------------------------------------------------------------------------
# 1) Virtual environment (system-site-packages so the system CUDA libs are seen)
# ---------------------------------------------------------------------------
if [[ ! -d "$VENV_DIR" ]]; then
  python3 -m venv --system-site-packages "$VENV_DIR"
fi
# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"
python -m pip install --upgrade pip setuptools wheel

# ---------------------------------------------------------------------------
# 2) Base app deps (CPU-only; safe everywhere)
# ---------------------------------------------------------------------------
python -m pip install -r requirements.txt

# ---------------------------------------------------------------------------
# 3) NVIDIA wheels from the NVIDIA PyPI index.
#    requirements-nvidia.txt pins the 26.4 line (cudf-cu12, cuml-cu12,
#    cuopt-cu12, pulp).
#
#    ⚠ DOCUMENTED VERSION CONFLICT (already resolved in requirements-nvidia.txt):
#      cuspatial-cu12 (cp312/aarch64) tops out at the 25.04 line, but cuopt-cu12
#      starts at 25.5+ — they pin incompatible libcudf/librmm and CANNOT share
#      one env. We prioritise cuOpt + cuDF + cuML here; cuSpatial's only use is
#      the Pulse haversine batch, which runs identically on the pure-Python
#      fallback. To use cuSpatial INSTEAD of cuOpt, build a SEPARATE env pinned
#      to the 25.04 line (see the commented block at the bottom of
#      requirements-nvidia.txt).
# ---------------------------------------------------------------------------
echo "==> Installing NVIDIA wheels (this is the multi-GB step)…"
if ! python -m pip install -r requirements-nvidia.txt \
      --extra-index-url=https://pypi.nvidia.com ; then
  cat <<'EOF'
------------------------------------------------------------------------------
A wheel failed to install. This is expected to be a CUDA-version / aarch64
availability issue, NOT a Marquee bug. Do NOT guess versions. Instead:

  1) Comment the failing line in requirements-nvidia.txt and note the error.
  2) Pick the exact aarch64 / CUDA-13-compatible version from the official
     RAPIDS install matrix:  https://docs.rapids.ai/install
  3) Re-run this script. The app stays fully functional on the CPU fallback
     while you iterate.

CONTAINER / CONDA ALTERNATIVE (if pip wheels keep failing on CUDA 13):
  Use the RAPIDS conda meta-package or the NGC RAPIDS container, both of which
  resolve the CUDA/aarch64 matrix for you:
     conda create -n marquee -c rapidsai -c conda-forge -c nvidia \
        rapids=26.04 python=3.12 'cuda-version>=12.0,<=13.0'
  (then pip install -r requirements.txt inside it). See docs.rapids.ai/install.
------------------------------------------------------------------------------
EOF
  exit 1
fi

# ---------------------------------------------------------------------------
# 4) Larger Nemotron model for Cue's multi-day plan (Ollama / NIM).
#    Pull the bigger model the demo points NEMOTRON_MODEL at; the 4B fallback
#    keeps Cue working if this isn't pulled.
# ---------------------------------------------------------------------------
if command -v ollama >/dev/null 2>&1; then
  echo "==> Pulling Nemotron model for Cue (NEMOTRON_MODEL default: nemotron-3-nano:30b)"
  ollama pull "${NEMOTRON_MODEL:-nemotron-3-nano:30b}" || \
    echo "    (pull failed — Cue will use the 4B fallback / template; not fatal)"
else
  echo "==> ollama not found; skipping model pull (install Ollama to serve Nemotron)"
fi

echo
echo "==> Install done. Verify the GPU paths flipped green:"
echo "      source $VENV_DIR/bin/activate"
echo "      python scripts/verify_nvidia.py"
echo "      python -m marquee.nvidia_status      # 🟢 = GPU/active, ⚪ = fallback"
