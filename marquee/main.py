import asyncio
import os

import httpx
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

import sys

from marquee.agents.llm import NIM_BASE_URL, NIM_MODEL
from marquee.api.routes import get_cue, get_pulse, get_signal
from marquee.api.routes import router
from marquee.data.pos_generator import BUSINESSES

app = FastAPI(
    title="Marquee",
    description="Event-driven intelligence for Toronto small businesses",
    version="0.1.0",
)
app.include_router(router)


def _warm_model_names() -> list[str]:
    """Every local model the agent stack will hit, so we warm them ALL at boot.
    Cue uses a larger Nemotron (NEMOTRON_MODEL, ~24GB) than the default insight
    model (NIM_MODEL) — warming only the small one left the first onboarding to
    pay a cold ~30B load, pushing it past the client's 120s budget."""
    names = [NIM_MODEL]
    try:
        from marquee.agents import cue
        names += [cue.NEMOTRON_MODEL, cue.NEMOTRON_FALLBACK_MODEL]
    except Exception:
        pass
    # de-dupe, preserve order
    seen: set[str] = set()
    return [n for n in names if n and not (n in seen or seen.add(n))]


async def _warm_model() -> None:
    """Load each local model the stack uses into memory and keep them resident,
    so the first real request (esp. onboarding) isn't paying a cold load."""
    async with httpx.AsyncClient(timeout=300.0) as client:
        for model in _warm_model_names():
            try:
                await client.post(
                    f"{NIM_BASE_URL}/chat/completions",
                    json={
                        "model":      model,
                        "messages":   [{"role": "user", "content": "ok"}],
                        "max_tokens": 1,
                        "keep_alive": "30m",
                    },
                )
                print(f"[prewarm] warmed {model}", file=sys.stderr)
            except Exception:
                pass  # model loads lazily on first real request instead


async def _prewarm_cache() -> None:
    """
    Load the local Nemotron model into memory and stop there.

    We deliberately do NOT pre-generate any per-business panels at boot. Pulse,
    Signal and Cue all hit the model now (Pulse: insight + disruption overview;
    Signal: insight brief; Cue: brief), so looping them at startup saturates the
    single GPU for 20-30s — and a user onboarding in that window contends for the
    model and sees a multiple-times-slower run (this was the "onboarding gets
    stuck / takes forever" symptom). All panels are generated lazily on first
    view and cached, keeping the model free for interactive onboarding right
    after startup.
    """
    await _warm_model()
    print("[prewarm] model warm; panels generate lazily on first view", file=sys.stderr)


def _gpu_interpreter_guard() -> dict:
    """Run the NVIDIA self-check and, if the GPU libraries are NOT importable
    (i.e. we're on the wrong/system interpreter), print an UNMISSABLE warning so
    a CPU-fallback demo can never go unnoticed. Never crashes — the CPU fallback
    still works; we just refuse to be silent about it. Returns the status dict.
    """
    try:
        from marquee.data.gpu_compute import log_nvidia_selfcheck

        status = log_nvidia_selfcheck()
    except Exception as exc:  # never block startup on the self-check
        print(f"[Homecrowd][nvidia] self-check skipped: {exc}", file=sys.stderr)
        status = {}

    # cuDF / cuML / cuOpt are the three GPU compute paths that only exist in
    # .venv-nvidia. If any is off, we're almost certainly on system python.
    gpu_core = ("cudf", "cuml", "cuopt")
    missing = [k for k in gpu_core if not status.get(k)]
    if missing:
        bar = "=" * 64
        for line in (
            bar,
            f"GPU LIBRARIES NOT FOUND ({', '.join(missing)}) — running on CPU fallback!",
            f"Interpreter in use: {sys.executable}",
            "You are NOT on .venv-nvidia. The demo's GPU work is running on CPU.",
            "Launch the app the supported way instead:",
            "    bash scripts/run_app.sh",
            "  (or: .venv-nvidia/bin/python -m uvicorn marquee.main:app ...)",
            bar,
        ):
            print(f"[Homecrowd][WARNING] {line}", file=sys.stderr)
    else:
        print(
            f"[Homecrowd][nvidia] GPU paths live (interpreter={sys.executable})",
            file=sys.stderr,
        )
    return status


@app.on_event("startup")
async def _schedule_warmup() -> None:
    """
    Kick off model warm-up + full cache pre-generation in the background so the
    dashboard is instant. Does not block startup.
    """
    # Honest one-line report of which NVIDIA paths are live this session, plus a
    # loud banner if we're on the wrong (non-GPU) interpreter.
    _gpu_interpreter_guard()
    asyncio.create_task(_prewarm_cache())

_static_dir = os.path.join(os.path.dirname(__file__), "..", "static")
if os.path.isdir(_static_dir):
    app.mount("/static", StaticFiles(directory=_static_dir), name="static")


@app.get("/")
async def root():
    # The dashboard is the primary, key-free demo (Pulse/Signal/Cue on local data).
    dashboard = os.path.join(_static_dir, "dashboard.html")
    if os.path.isfile(dashboard):
        return FileResponse(dashboard)
    return {
        "message": "Marquee API running. GET /api/pulse|signal|cue or POST /api/onboard."
    }


@app.get("/event")
async def event_page():
    # Standalone per-event deep-dive: 3D explanatory scene + cuOpt action plan.
    # Reads ?biz=<id>&id=<event_id> client-side and fetches /api/signal/event/…
    event_html = os.path.join(_static_dir, "event.html")
    if os.path.isfile(event_html):
        return FileResponse(event_html)
    return {"message": "Event page unavailable."}


@app.get("/onboard")
async def onboard_page():
    # Manual business onboarding via Google Places — requires a Google Maps API key.
    index = os.path.join(_static_dir, "index.html")
    if os.path.isfile(index):
        return FileResponse(index)
    return {"message": "Onboarding page unavailable."}
