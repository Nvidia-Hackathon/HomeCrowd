#!/usr/bin/env bash
# =============================================================================
# Marquee — THE supported way to launch the app.
# =============================================================================
# This launches uvicorn explicitly through the GPU virtualenv (.venv-nvidia)
# where cudf / cuml / cuopt are installed. Launching any other way (bare
# `uvicorn marquee.main:app`, or system `python3 -m uvicorn`) silently runs
# every GPU path on the CPU fallback — the demo looks fine but the GPU sits
# idle. Always start the app with this script.
#
#     bash scripts/run_app.sh                 # default host/port
#     bash scripts/run_app.sh --reload        # extra uvicorn args pass through
#
# On startup the app prints `[Homecrowd][nvidia] GPU paths live …`; if you see
# the `[Homecrowd][WARNING] GPU LIBRARIES NOT FOUND` banner, you launched the
# wrong way. You can also confirm at runtime: GET /api/health → interpreter.
# =============================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

VENV_DIR="${VENV_DIR:-.venv-nvidia}"
PY="$REPO_ROOT/$VENV_DIR/bin/python"

if [[ ! -x "$PY" ]]; then
  echo "ERROR: $PY not found. Build the GPU venv first: bash scripts/install_nvidia_gx10.sh" >&2
  exit 1
fi

# The model the Cue agent serves. Switch this to trade depth for speed (see
# CLAUDE.md "30B latency"): a mid-size Nemotron is dramatically faster.
#
# Set to the 4B for live interactivity: the 30B (nemotron-3-nano:30b) is a 31.6B
# MoE *reasoning* model whose full Cue generation exceeds the 300s NIM_TIMEOUT on
# this box and WEDGES Ollama (runner stuck "Stopping...", GPU pinned 91% util /
# ~9W), which then starves the 4B fallback too — see CUE_DIAGNOSIS.md. The 4B
# completes the full Cue in seconds and never wedges; quality is preserved because
# cuOpt supplies the real staffing/inventory numbers and the deterministic plan
# backfills (the LLM only phrases). Keep the 30B for offline depth, served from
# cache only — override with NEMOTRON_MODEL=nemotron-3-nano:30b if desired.
export NEMOTRON_MODEL="${NEMOTRON_MODEL:-nemotron-mini:4b}"

HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"

echo "==> Marquee launching via $PY"
echo "    NEMOTRON_MODEL=$NEMOTRON_MODEL  host=$HOST  port=$PORT"
exec "$PY" -m uvicorn marquee.main:app --host "$HOST" --port "$PORT" "$@"
