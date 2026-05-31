"""
NVIDIA stack status reporter (PART 4 — judge-legible badges).
=============================================================

Reports, for the current session, whether each NVIDIA-accelerated path is
running on the GPU or on its CPU/stdlib fallback.  Designed to back a small
"Running on NVIDIA GX10" status strip in the dashboard footer.

This module is deliberately self-contained: it does NOT edit ``dashboard.html``
or ``routes.py`` (a teammate owns the dashboard + Nemotron/Cue layer and is
actively working there).  The team can wire ``nvidia_badges()`` into the footer
or expose it from a route when ready.  No Nemotron badge is emitted here on
purpose — that layer belongs to the teammate.

CLI:
    python -m marquee.nvidia_status        # human-readable
    python -m marquee.nvidia_status --json # machine-readable badge list
"""

from __future__ import annotations

import json
import sys


def _embedding_status() -> tuple[bool, str]:
    """NeMo Retriever embedding (PART 2). Skipped: no RAG/vector store exists
    in this codebase to migrate, so this is intentionally inactive."""
    return False, "n/a — PART 2 skipped (no existing RAG/vector store)"


def nvidia_badges() -> list[dict]:
    """Return one badge per NVIDIA component: name, active(bool), detail.

    ``active`` True => green (GPU/served path live this session);
    ``active`` False => grey (CPU/stdlib fallback or not configured).
    """
    # Imported lazily so a partial install never breaks the reporter itself.
    try:
        from marquee.data import gpu_compute
        cudf_active = bool(gpu_compute.GPU_AVAILABLE)
        cuspatial_active = bool(gpu_compute.CUSPATIAL_AVAILABLE)
    except Exception:
        cudf_active = cuspatial_active = False

    try:
        from marquee.agents.signal_model import ml_backend
        cuml_active = ml_backend() == "cuml"
        cuml_detail = f"backend: {ml_backend() or 'none (statistical fallback)'}"
    except Exception:
        cuml_active = False
        cuml_detail = "backend: none (statistical fallback)"

    try:
        from marquee.optimize import ops_optimizer
        cuopt_active = bool(ops_optimizer.CUOPT_AVAILABLE)
        if cuopt_active:
            cuopt_detail = "GPU MIP solver"
        elif ops_optimizer.PULP_AVAILABLE:
            cuopt_detail = "fallback: PuLP/CBC"
        else:
            cuopt_detail = "fallback: greedy heuristic"
    except Exception:
        cuopt_active = False
        cuopt_detail = "fallback: greedy heuristic"

    nemo_active, nemo_detail = _embedding_status()

    return [
        {"name": "cuDF",          "active": cudf_active,      "detail": "GPU road-restriction aggregation" if cudf_active else "CPU road aggregation (no Pandas)"},
        {"name": "cuSpatial",     "active": cuspatial_active, "detail": "GPU haversine join" if cuspatial_active else "CPU haversine"},
        {"name": "cuML",          "active": cuml_active,      "detail": cuml_detail},
        {"name": "cuOpt",         "active": cuopt_active,     "detail": cuopt_detail},
        {"name": "NeMo Retriever","active": nemo_active,      "detail": nemo_detail},
    ]


def status() -> dict:
    badges = nvidia_badges()
    return {
        "platform": "NVIDIA GX10 (GB10 Grace Blackwell)",
        "any_gpu_active": any(b["active"] for b in badges),
        "badges": badges,
    }


def main() -> None:
    as_json = "--json" in sys.argv
    s = status()
    if as_json:
        print(json.dumps(s, indent=2))
        return
    print(f"Running on {s['platform']}")
    for b in s["badges"]:
        mark = "🟢" if b["active"] else "⚪"
        print(f"  {mark} {b['name']:<14} {b['detail']}")


if __name__ == "__main__":
    main()
