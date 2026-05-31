import asyncio
import sys
import uuid

from fastapi import APIRouter, Body, HTTPException

from marquee.data.pos_generator import BUSINESSES
from marquee.models import (
    Employee,
    InventoryRecord,
    OnboardingRequest,
    OnboardingResult,
    ScoutOnboardRequest,
    Shift,
)
from marquee.onboarding.flow import run_onboarding

router = APIRouter(prefix="/api")

# Simple in-memory result cache. The agents are expensive (esp. Cue's local LLM
# generation, ~2 min), but their output is stable for a given business within a
# demo session, so we cache per (endpoint, business_id). Pass ?refresh=true to
# force regeneration. Cleared on server restart.
_CACHE: dict[str, dict] = {}


def _cached(key: str, refresh: bool):
    return None if refresh else _CACHE.get(key)


def _ensure_registered(business_id: str) -> bool:
    """
    Make sure *business_id* is live in the BUSINESSES registry.

    Demo businesses are always present. A Scout-onboarded business lives only in
    a saved JSON profile, and the in-memory registration is lost on restart — so
    if we don't recognise the id, try to rehydrate it from disk. Returns True if
    the business is (now) registered.
    """
    if business_id in BUSINESSES:
        return True
    from marquee.data.business_store import load_profile
    profile = load_profile(business_id)
    if profile is None:
        return False
    from marquee.agents.scout_bridge import register_scout_business
    register_scout_business(profile)
    return True


def _owner_context(business_id: str) -> dict:
    """Load the owner's private roster + inventory for cuOpt constraints and as
    Nemotron grounding context. Returns plain dicts (never model-invented)."""
    from marquee.data import owner_store
    return {
        "employees": [e.model_dump(mode="json") for e in owner_store.load_employees(business_id)],
        "shifts":    [s.model_dump(mode="json") for s in owner_store.load_shifts(business_id)],
        "inventory": [i.model_dump(mode="json") for i in owner_store.load_inventory(business_id)],
    }


async def _resolve_event(business_id: str, event_id: str, refresh: bool = False):
    """Build a Cue-shaped event dict for a specific event_id from the cached
    Signal/Pulse runs. Returns None when the id isn't found (caller falls back to
    the default headline event). Mirrors the /api/signal/event resolution."""
    from marquee.agents.signal import _TYPE_ACTIVE_HOURS
    signal_out = await get_signal(business_id, refresh)
    summary = next(
        (s for s in signal_out.get("event_summaries", [])
         if str(s.get("event_id")) == str(event_id)),
        None,
    )
    if summary is None:
        return None
    etype = summary.get("event_type") or "cultural_festival"
    return {
        "event_id":        str(event_id),
        "event_name":      summary.get("event_name") or "Selected event",
        "event_type":      etype,
        "date":            (summary.get("date") or "")[:10],
        "venue":           summary.get("venue") or "",
        "distance_m":      summary.get("distance_m") or 0,
        "attendance_tier": summary.get("attendance_tier") or "M",
        "active_hours":    summary.get("peak_hours")
                           or _TYPE_ACTIVE_HOURS.get(etype, list(range(11, 20))),
        "lift_pct":        summary.get("lift_pct", 0.0),
    }


@router.post("/onboard", response_model=OnboardingResult)
async def onboard_business(request: OnboardingRequest) -> OnboardingResult:
    """
    Onboard a business via its Google Places place_id.
    Runs all 5 Marquee agents and returns a structured brief.
    Expect 30-60 seconds for a full run.
    """
    try:
        return await run_onboarding(request.place_id)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.get("/health")
async def health() -> dict:
    """One-glance system status for judges: each agent, the active local model,
    which NVIDIA paths are live vs. on CPU fallback this session, AND the exact
    Python interpreter serving the app — so you can hit one URL and instantly
    confirm the running server is GPU-live (not silently on system Python)."""
    import sys

    from marquee.agents import cue, llm
    from marquee.nvidia_status import status as nvidia_status

    nv = nvidia_status()
    accel = {b["name"]: b["active"] for b in nv["badges"]}
    # cuDF/cuML/cuOpt are the GPU compute paths that only exist in .venv-nvidia.
    gpu_core_live = all(accel.get(k) for k in ("cuDF", "cuML", "cuOpt"))
    return {
        "status": "ok",
        "service": "Marquee",
        "agents": ["pulse", "signal", "cue", "scout"],
        # The interpreter actually serving this process — the single source of
        # truth for "are we on .venv-nvidia or system Python?".
        "interpreter": {
            "executable": sys.executable,
            "on_gpu_venv": ".venv-nvidia" in sys.executable,
            "gpu_core_live": gpu_core_live,
            "warning": (
                None if gpu_core_live else
                "cuDF/cuML/cuOpt NOT all active — likely running on system "
                "Python (CPU fallback). Launch with: bash scripts/run_app.sh"
            ),
        },
        "local_model": {
            "insight_model": getattr(llm, "NIM_MODEL", "unknown"),
            "cue_model": getattr(cue, "NEMOTRON_MODEL", "unknown"),
            "cue_fallback_model": getattr(cue, "NEMOTRON_FALLBACK_MODEL", "unknown"),
            "base_url": getattr(llm, "NIM_BASE_URL", "unknown"),
        },
        "platform": nv["platform"],
        "gpu_active": nv["any_gpu_active"],
        "accel": accel,
    }


@router.get("/verify")
async def get_verify(refresh: bool = False, cached_only: bool = False) -> dict:
    """Run the agent-evaluation suite (Prime Intellect Verifiers rubrics) and
    return per-business pass/fail + an overall pass-rate. Backs the judge-facing
    "Agent quality: N% grounded" badge. Cached because it runs every agent.

    ``cached_only=true`` returns the cached report if present, else ``{pending}``
    WITHOUT running the suite — used by the dashboard badge so it never fires the
    GPU-heavy eval on page load (which would contend with live onboarding)."""
    cached = _cached("verify:all", refresh)
    if cached is not None:
        return cached
    if cached_only:
        return {"pending": True}
    try:
        from marquee.verify import run_suite
        report = await asyncio.to_thread(run_suite)
        _CACHE["verify:all"] = report
        return report
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.get("/nvidia")
async def get_nvidia() -> dict:
    """Live NVIDIA acceleration badges (cuDF/cuSpatial/cuML/cuOpt + Nemotron).
    Backs the judge-facing "Running on GB10" status strip — every badge reflects
    the real *_AVAILABLE flag for this session, GPU vs. CPU fallback."""
    from marquee.agents import llm
    from marquee.nvidia_status import status as nvidia_status

    out = nvidia_status()
    # nvidia_status.py intentionally omits a Nemotron badge (teammate-owned
    # layer); add it here so the strip shows the full local-AI stack. Active
    # when a NIM/Ollama base URL is configured for this session.
    out["badges"].append({
        "name": "Nemotron",
        "active": bool(getattr(llm, "NIM_BASE_URL", "")),
        "detail": f"local LLM · {getattr(llm, 'NIM_MODEL', 'n/a')}",
    })
    return out


@router.get("/pulse")
async def get_pulse(business_id: str = "cafe_roncesvalles", refresh: bool = False) -> dict:
    if not _ensure_registered(business_id):
        raise HTTPException(status_code=400, detail=f"Unknown business_id: {business_id!r}")
    cached = _cached(f"pulse:{business_id}", refresh)
    if cached is not None:
        return cached
    cfg = BUSINESSES[business_id]
    try:
        from marquee.agents.pulse import (
            _to_json_dict as _pulse_json,
            run_pulse,
            synthesize_insights,
            synthesize_disruption_overview,
        )
        # 2.5km radius: stadium-scale events (BMO Field, ~1.9km from Roncesvalles)
        # draw foot traffic well beyond the default 1.5km neighbourhood radius.
        result = await run_pulse(cfg.lat, cfg.lng, cfg.name, radius_m=2500)
        out = _pulse_json(result)
        
        # Wire in Nemo insights
        try:
            insights, cue_model = await asyncio.to_thread(
                synthesize_insights, out["opportunities"], out["disruptions"], cfg.name, 15.0
            )
            out["insights"] = insights
            out["cue_model"] = cue_model
        except Exception as exc:
            import sys
            print(f"[routes] synthesize_insights failed: {exc}", file=sys.stderr)
            out["insights"] = ["Insights unavailable at this time."]
            out["cue_model"] = "error"

        # One LLM-synthesized overview of ALL disruptions (not a per-closure list).
        try:
            overview, _ = await asyncio.to_thread(
                synthesize_disruption_overview, out["disruptions"], cfg.name, 15.0
            )
            out["disruption_overview"] = overview
        except Exception as exc:
            import sys
            print(f"[routes] disruption_overview failed: {exc}", file=sys.stderr)
            out["disruption_overview"] = (
                f"{len(out.get('disruptions', []))} access disruptions nearby — "
                "expect tighter parking; lean on walk-in and delivery."
            )

        _CACHE[f"pulse:{business_id}"] = out
        return out
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.get("/signal")
async def get_signal(business_id: str = "cafe_roncesvalles", refresh: bool = False) -> dict:
    if not _ensure_registered(business_id):
        raise HTTPException(status_code=400, detail=f"Unknown business_id: {business_id!r}")
    cached = _cached(f"signal:{business_id}", refresh)
    if cached is not None:
        return cached
    try:
        import sys
        from marquee.agents.signal import (
            _to_json_dict as _signal_json,
            normalize_pulse_events,
            run_signal,
            synthesize_signal_insight,
        )

        # Signal must forecast against the SAME events Pulse surfaced for this
        # business (no map/forecast divergence). Reuse the cached Pulse result
        # when the dashboard already fetched it; otherwise run Pulse now.
        pulse_out = _cached(f"pulse:{business_id}", refresh)
        if pulse_out is None:
            from marquee.agents.pulse import _to_json_dict as _pulse_json, run_pulse
            cfg = BUSINESSES[business_id]
            pulse_res = await run_pulse(cfg.lat, cfg.lng, cfg.name, radius_m=2500)
            pulse_out = _pulse_json(pulse_res)
            _CACHE[f"pulse:{business_id}"] = pulse_out

        # ALL dated events Pulse surfaced — festivals/sport/culture + scored
        # opportunities + dual-signal + disruptions — deduped by id. Far / low-
        # opportunity ones are kept on purpose: Signal distance-attenuates their
        # lift so they still appear but read as "no material impact".
        seen_ids: set[str] = set()
        pulse_events: list[dict] = []
        for bucket in ("events", "opportunities", "dual_signal", "disruptions"):
            for e in pulse_out.get(bucket, []):
                eid = str(e.get("event_id"))
                if e.get("date") and eid not in seen_ids:
                    seen_ids.add(eid)
                    pulse_events.append(e)
        upcoming = normalize_pulse_events(pulse_events, business_id)
        if not upcoming:
            print(
                "[Homecrowd][signal] events source=demo_fallback "
                "(no dated Pulse events) — using DEMO_UPCOMING_EVENTS",
                file=sys.stderr,
            )

        # 14-day forecast to match Pulse's 14-day event window and fill the
        # 14-Day Revenue Impact Calendar.
        result = await asyncio.to_thread(
            run_signal, business_id, upcoming or None, 14,
        )
        out = _signal_json(result)

        # Detailed "what it means" brief — generated by Nemotron from the real
        # numbers (deterministic fallback if the model is unavailable).
        totals = {
            "forecast":  out.get("total_forecast_revenue", 0.0),
            "generic":   out.get("total_generic_revenue", 0.0),
            # narrative says "edge on the days that matter" → use the event-days
            # figure, not the diluted whole-window number.
            "delta_pct": out.get("opportunity_edge_pct",
                                  out.get("marquee_vs_generic_delta_pct", 0.0)),
        }
        try:
            brief, model = await asyncio.to_thread(
                synthesize_signal_insight, result.business_name,
                out.get("event_summaries", []), totals, 70.0,
            )
            out["insight_brief"] = brief
            out["insight_model"] = model
        except Exception as exc:
            print(f"[routes] signal insight failed: {exc}", file=sys.stderr)
            out["insight_brief"] = None
            out["insight_model"] = "error"

        _CACHE[f"signal:{business_id}"] = out
        return out
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


def _offset_point(lat: float, lng: float, dist_m: float, bearing_deg: float = 45.0):
    """Project a point dist_m metres from (lat,lng) on a bearing — used to place
    an event on the 3D scene when Pulse didn't carry its coordinates."""
    import math
    R = 6_371_000.0
    br, dr = math.radians(bearing_deg), dist_m / R
    lat1, lng1 = math.radians(lat), math.radians(lng)
    lat2 = math.asin(math.sin(lat1) * math.cos(dr)
                     + math.cos(lat1) * math.sin(dr) * math.cos(br))
    lng2 = lng1 + math.atan2(math.sin(br) * math.sin(dr) * math.cos(lat1),
                             math.cos(dr) - math.sin(lat1) * math.sin(lat2))
    return round(math.degrees(lat2), 6), round(math.degrees(lng2), 6)


@router.get("/signal/event/{business_id}/{event_id}")
async def get_signal_event(business_id: str, event_id: str, refresh: bool = False) -> dict:
    """Per-event deep-dive: real cuOpt staffing/inventory plan + a detailed
    multi-section Nemotron brief + 3D scene data. Lazily generated on click and
    cached, so we only pay for events the owner actually opens."""
    if not _ensure_registered(business_id):
        raise HTTPException(status_code=400, detail=f"Unknown business_id: {business_id!r}")
    cache_key = f"event:{business_id}:{event_id}"
    cached = _cached(cache_key, refresh)
    if cached is not None:
        return cached
    try:
        import sys
        from marquee.agents.signal import (
            _TYPE_ACTIVE_HOURS,
            _TYPE_REACH_M,
            synthesize_event_detail,
        )

        # Reuse the cached Signal + Pulse runs the dashboard already produced.
        signal_out = await get_signal(business_id, refresh)
        pulse_out  = _CACHE.get(f"pulse:{business_id}") or await get_pulse(business_id, refresh)

        # The computed event facts (lift, confidence, distance, peak hours, mix).
        summary = next(
            (s for s in signal_out.get("event_summaries", [])
             if str(s.get("event_id")) == str(event_id)),
            None,
        )
        if summary is None:
            raise HTTPException(status_code=404, detail=f"Unknown event_id: {event_id!r}")

        cfg = BUSINESSES[business_id]
        etype = summary.get("event_type") or "cultural_festival"

        # Event coordinates from Pulse (fall back to a projected point).
        ev_pt = None
        for bucket in ("events", "opportunities", "dual_signal", "disruptions"):
            for e in pulse_out.get(bucket, []):
                if str(e.get("event_id")) == str(event_id) and e.get("lat") is not None:
                    ev_pt = {"lat": e["lat"], "lng": e["lng"]}
                    break
            if ev_pt:
                break
        if ev_pt is None:
            lat, lng = _offset_point(cfg.lat, cfg.lng, summary.get("distance_m") or 600)
            ev_pt = {"lat": lat, "lng": lng}

        # Active hours for the cuOpt window: the event's peak hours, else the
        # event-type's modelled active window.
        active_hours = summary.get("peak_hours") or _TYPE_ACTIVE_HOURS.get(
            etype, list(range(11, 20))
        )
        event_date = summary.get("date")

        # Real staffing + inventory plan from the cuOpt → PuLP → greedy optimizer.
        ops_plan: dict = {}
        try:
            from marquee.optimize.ops_optimizer import optimize_for_business
            # Reuse the forecast the dashboard already computed (cached above) so
            # the optimizer doesn't re-run Signal and its numbers stay consistent
            # with the dashboard's for this event day.
            ops_plan = await asyncio.to_thread(
                optimize_for_business, business_id, event_date, list(active_hours),
                forecast_points=signal_out.get("hourly_forecast"),
            )
        except Exception as exc:
            print(f"[routes] ops optimizer failed for {event_id}: {exc}", file=sys.stderr)
            ops_plan = {}

        # Detailed multi-section brief (Nemotron, deterministic backbone).
        totals = {
            "forecast": signal_out.get("total_forecast_revenue", 0.0),
            "generic":  signal_out.get("total_baseline_revenue",
                                       signal_out.get("total_generic_revenue", 0.0)),
        }
        try:
            brief, model = await asyncio.to_thread(
                synthesize_event_detail, cfg.name, summary, ops_plan, totals, 70.0,
            )
        except Exception as exc:
            print(f"[routes] event detail failed for {event_id}: {exc}", file=sys.stderr)
            brief, model = {"sections": []}, "error"

        # 3D scene: business + event markers, the type's reach ring, and the
        # event-tagged crowd/congestion points (filtered from Pulse).
        congestion = [
            {"lat": p["lat"], "lng": p["lng"], "weight": p.get("weight", 1.0)}
            for p in pulse_out.get("street_congestion", [])
            if str(p.get("event_id")) == str(event_id)
        ]
        scene_data = {
            "business":   {"lat": cfg.lat, "lng": cfg.lng, "name": cfg.name},
            "event":      {"lat": ev_pt["lat"], "lng": ev_pt["lng"],
                           "name": summary.get("event_name"), "type": etype,
                           "attendance_tier": summary.get("attendance_tier", "")},
            "reach_m":    _TYPE_REACH_M.get(etype, 1300.0),
            "distance_m": summary.get("distance_m") or 0,
            "lift_pct":   summary.get("lift_pct", 0.0),
            "peak_hours": active_hours,
            "congestion": congestion,
        }

        out = {
            "business_id":   business_id,
            "business_name": cfg.name,
            "event":         summary,
            "ops_plan":      ops_plan,
            "detail_brief":  brief,
            "detail_model":  model,
            "scene_data":    scene_data,
        }
        _CACHE[cache_key] = out
        return out
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.get("/optimize/{business_id}/{event_id}")
async def reoptimize_event(
    business_id: str,
    event_id: str,
    labour_budget: int | None = None,
    inventory_budget: float | None = None,
) -> dict:
    """Live re-solve of the cuOpt staffing/inventory MIP for one event under
    caller-supplied budgets. Reuses the already-cached Signal forecast and runs
    ONLY the optimizer (no LLM, no Pulse) — fast enough to drive interactive
    budget sliders that re-solve on the GPU as the owner drags them. This is the
    economic-track money shot: change the labour-hour budget and watch the
    optimal plan + captured-revenue + binding constraint shift in real time."""
    if not _ensure_registered(business_id):
        raise HTTPException(status_code=400, detail=f"Unknown business_id: {business_id!r}")
    try:
        import sys
        from marquee.agents.signal import _TYPE_ACTIVE_HOURS
        from marquee.optimize.ops_optimizer import optimize_for_business

        # Reuse the cached forecast (the dashboard/event page already computed it).
        signal_out = _CACHE.get(f"signal:{business_id}") or await get_signal(business_id)
        summary = next(
            (s for s in signal_out.get("event_summaries", [])
             if str(s.get("event_id")) == str(event_id)),
            None,
        )
        if summary is None:
            raise HTTPException(status_code=404, detail=f"Unknown event_id: {event_id!r}")

        etype = summary.get("event_type") or "cultural_festival"
        active_hours = summary.get("peak_hours") or _TYPE_ACTIVE_HOURS.get(etype, list(range(11, 20)))
        event_date = summary.get("date")

        ops_plan = await asyncio.to_thread(
            optimize_for_business, business_id, event_date, list(active_hours),
            labour_budget_hours=labour_budget,
            inventory_budget=inventory_budget,
            forecast_points=signal_out.get("hourly_forecast"),
        )
        return {
            "business_id": business_id,
            "event_id": event_id,
            "labour_budget": ops_plan.get("labour_budget_hours"),
            "inventory_budget": ops_plan.get("inventory_budget"),
            "ops_plan": ops_plan,
        }
    except HTTPException:
        raise
    except Exception as exc:
        print(f"[routes] reoptimize failed for {business_id}/{event_id}: {exc}", file=sys.stderr)
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.get("/cue")
async def get_cue(business_id: str = "cafe_roncesvalles", event_id: str = "",
                  refresh: bool = False) -> dict:
    if not _ensure_registered(business_id):
        raise HTTPException(status_code=400, detail=f"Unknown business_id: {business_id!r}")
    # event_id (Feature #5) and the owner's roster/inventory (Features #2/#3) make
    # the brief request-specific, so they participate in the cache key. The base
    # (no event_id, no owner data) key is unchanged → existing callers unaffected.
    owner_ctx = _owner_context(business_id)
    owner_sig = "owner" if (owner_ctx.get("employees") or owner_ctx.get("inventory")) else "base"
    cache_key = f"cue:{business_id}:{event_id or 'default'}:{owner_sig}"
    cached = _cached(cache_key, refresh)
    if cached is not None:
        return cached
    try:
        from marquee.agents.cue import _to_json_dict as _cue_json, run_cue, run_cue_scout
        from marquee.agents.pulse import run_pulse
        from marquee.data.business_store import load_profile
        cfg = BUSINESSES[business_id]
        event_override = await _resolve_event(business_id, event_id, refresh) if event_id else None

        # Get disruptions (shared by both Cue paths)
        pulse_data = await run_pulse(cfg.lat, cfg.lng, cfg.name, radius_m=2500)
        disruptions = [{"event_name": e.event_name, "date": e.date, "disruption_reason": e.disruption_reason} for e in pulse_data.disruptions]

        # Scout-onboarded businesses (have a saved profile) get the profile-aware
        # Cue — on-brand marketing tied to the scraped business PLUS the detailed
        # day-by-day plan. Demo businesses use the fixture-driven run_cue.
        profile = load_profile(business_id)
        if profile is not None:
            from marquee.agents.signal import (
                _to_json_dict as _signal_json, normalize_pulse_events, run_signal,
            )
            from marquee.agents.pulse import _to_json_dict as _pulse_json
            # Forecast against the REAL events Pulse just surfaced for THIS
            # business (not the demo fallback) so the plan is synced to what's
            # actually happening nearby and anchors on a real dated event.
            pulse_dict = _pulse_json(pulse_data)
            seen, pulse_events = set(), []
            for bucket in ("events", "opportunities", "dual_signal", "disruptions"):
                for e in pulse_dict.get(bucket, []):
                    eid = str(e.get("event_id"))
                    if e.get("date") and eid not in seen:
                        seen.add(eid)
                        pulse_events.append(e)
            upcoming = normalize_pulse_events(pulse_events, business_id)
            sig = await asyncio.to_thread(run_signal, business_id, upcoming or None, 14)
            sig_dict = _signal_json(sig)
            signal_summary = {
                "peak_event": sig_dict.get("peak_event"),
                "delta_pct":  sig_dict.get("marquee_vs_generic_delta_pct"),
            }
            result = await run_cue_scout(profile, signal_summary=signal_summary,
                                         disruptions=disruptions,
                                         event_override=event_override,
                                         owner_context=owner_ctx)
        else:
            result = await run_cue(business_id, disruptions=disruptions,
                                   event_override=event_override,
                                   owner_context=owner_ctx)

        out = _cue_json(result)
        _CACHE[cache_key] = out
        return out
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.post("/onboard-scout")
async def onboard_scout(request: ScoutOnboardRequest) -> dict:
    """
    Scout onboarding pipeline: scrape a real business by name, then run the full
    Signal → Cue intelligence stack on it.

    Body:    {"business_name": "...", "city": "Toronto"}
    Returns: {business_id, business_profile, signal_result, cue_result, pulse_result}

    Results are cached so the dashboard's /api/pulse|signal|cue?business_id=<id>
    calls return instantly afterwards.
    """
    import sys

    name = (request.business_name or "").strip()
    if not name:
        raise HTTPException(status_code=400, detail="business_name is required")

    try:
        from marquee.agents.scout import run_scout
        from marquee.agents.scout_bridge import register_scout_business
        from marquee.agents.signal import (
            _to_json_dict as _signal_json,
            normalize_pulse_events,
            run_signal,
            synthesize_signal_insight,
        )
        from marquee.agents.cue import _to_json_dict as _cue_json, run_cue_scout
        from marquee.agents.pulse import _to_json_dict as _pulse_json, run_pulse

        # 1) Scrape (or load cached profile) and register for the agent stack.
        profile = await run_scout(name, request.city, address=request.address)
        business_id = register_scout_business(profile)
        cfg = BUSINESSES[business_id]

        # Returning business: if we already generated everything this session,
        # skip the whole pipeline and return the cached results instantly.
        sig_c = _CACHE.get(f"signal:{business_id}")
        cue_c = _CACHE.get(f"cue:{business_id}")
        pulse_c = _CACHE.get(f"pulse:{business_id}")
        if sig_c and cue_c and pulse_c:
            return {
                "business_id": business_id,
                "business_profile": profile.model_dump(mode="json"),
                "signal_result": sig_c,
                "cue_result": cue_c,
                "pulse_result": pulse_c,
                "cached": True,
            }

        # 2) Pulse first — Signal forecasts against the SAME events Pulse
        #    surfaced (no map/forecast divergence), so it consumes Pulse output.
        pulse_res = await run_pulse(cfg.lat, cfg.lng, cfg.name, radius_m=2500)
        pulse_dict = _pulse_json(pulse_res)
        disruptions = [
            {"event_name": e.event_name, "date": e.date, "disruption_reason": e.disruption_reason}
            for e in pulse_res.disruptions
        ]

        # 3) Signal — 14-day forecast driven by ALL of Pulse's dated events.
        seen_ids: set[str] = set()
        pulse_events = []
        for bucket in ("events", "opportunities", "dual_signal", "disruptions"):
            for e in pulse_dict.get(bucket, []):
                eid = str(e.get("event_id"))
                if e.get("date") and eid not in seen_ids:
                    seen_ids.add(eid)
                    pulse_events.append(e)
        upcoming = normalize_pulse_events(pulse_events, business_id)
        signal_res = await asyncio.to_thread(
            run_signal, business_id, upcoming or None, 14,
        )
        signal_dict = _signal_json(signal_res)

        # 4) Signal-insight narrative and Cue are INDEPENDENT (Cue needs only the
        #    forecast's peak_event/delta, not the insight prose), so run both LLM
        #    calls concurrently instead of back-to-back. On the single GPU this
        #    overlaps the ~48s insight (mini:4b) with the ~62s Cue (nano:30b),
        #    cutting the onboarding's model time ~110s → ~77s so it clears the
        #    client's 120s budget even under a cold start.
        _totals = {
            "forecast":  signal_dict.get("total_forecast_revenue", 0.0),
            "generic":   signal_dict.get("total_generic_revenue", 0.0),
            "delta_pct": signal_dict.get("marquee_vs_generic_delta_pct", 0.0),
        }
        signal_summary = {
            "peak_event": signal_dict.get("peak_event"),
            "delta_pct": signal_dict.get("marquee_vs_generic_delta_pct"),
        }

        async def _insight():
            try:
                return await asyncio.to_thread(
                    synthesize_signal_insight, signal_res.business_name,
                    signal_dict.get("event_summaries", []), _totals, 70.0,
                )
            except Exception as exc:
                print(f"[routes] scout signal insight failed: {exc}", file=sys.stderr)
                return None, None

        insight_res, cue_res = await asyncio.gather(
            _insight(),
            run_cue_scout(profile, signal_summary=signal_summary, disruptions=disruptions),
        )
        brief, model = insight_res
        if brief is not None:
            signal_dict["insight_brief"] = brief
            signal_dict["insight_model"] = model
        cue_dict = _cue_json(cue_res)

        # 5) Cache so the dashboard's per-panel fetches are instant.
        _CACHE[f"signal:{business_id}"] = signal_dict
        _CACHE[f"cue:{business_id}"] = cue_dict
        _CACHE[f"pulse:{business_id}"] = pulse_dict

        return {
            "business_id": business_id,
            "business_profile": profile.model_dump(mode="json"),
            "signal_result": signal_dict,
            "cue_result": cue_dict,
            "pulse_result": pulse_dict,
        }
    except HTTPException:
        raise
    except Exception as exc:
        print(f"[routes] onboard-scout failed: {exc.__class__.__name__}: {exc}", file=sys.stderr)
        raise HTTPException(status_code=500, detail=str(exc)) from exc


# ===========================================================================
# Business directory + onboarding helpers (Feature #1)
# ===========================================================================

@router.get("/businesses")
async def list_businesses() -> dict:
    """Every business the dashboard can show: demo fixtures + Scout-onboarded.
    Lets the frontend detect "no onboarded business yet" → show the onboarding
    modal, and populate the business switcher."""
    from marquee.data.business_store import list_profiles

    demo = [
        {"business_id": bid, "name": cfg.name,
         "category_label": getattr(cfg, "category", "").title() or "Business",
         "scraped": False}
        for bid, cfg in BUSINESSES.items()
        if bid in ("cafe_roncesvalles", "parkdale_restaurant", "entertainment_boutique")
    ]
    scraped = [
        {"business_id": p.business_id, "name": p.name,
         "category_label": p.category_label, "scraped": True}
        for p in list_profiles()
    ]
    return {"businesses": demo + scraped, "has_scraped": bool(scraped)}


@router.patch("/business/{business_id}")
async def patch_business(business_id: str, payload: dict = Body(...)) -> dict:
    """Owner override of the scraped category (used when the scrape wasn't
    confident). Re-registers so Signal/Cue pick up the corrected category."""
    from marquee.data.business_store import load_profile, save_profile
    profile = load_profile(business_id)
    if profile is None:
        raise HTTPException(status_code=404, detail=f"No scraped profile: {business_id!r}")
    category = str(payload.get("category", "")).strip().lower()
    valid = {"cafe", "restaurant", "retail"}
    # Map the onboarding dropdown's broader options onto Signal's 3 tiers.
    coarse = {"bar": "restaurant", "grocery": "retail", "pharmacy": "retail",
              "gym": "retail", "other": "retail", "café": "cafe", "coffee": "cafe"}
    norm = category if category in valid else coarse.get(category, "retail")
    profile.category = norm
    if payload.get("category_label"):
        profile.category_label = str(payload["category_label"])
    profile.category_confident = True
    save_profile(profile)
    from marquee.agents.scout_bridge import register_scout_business
    register_scout_business(profile)
    # Drop cached briefs so they regenerate for the corrected category.
    for k in list(_CACHE):
        if k.endswith(business_id) or f":{business_id}:" in k or k.endswith(f":{business_id}"):
            _CACHE.pop(k, None)
    return {"business_id": business_id, "category": norm,
            "category_label": profile.category_label}


# ===========================================================================
# Employees (owner-managed, Feature #2)
# ===========================================================================

@router.get("/employees")
async def get_employees(business_id: str) -> dict:
    from marquee.data import owner_store
    return {"business_id": business_id,
            "employees": [e.model_dump(mode="json") for e in owner_store.load_employees(business_id)]}


@router.post("/employees")
async def create_employee(business_id: str, payload: dict = Body(...)) -> dict:
    from marquee.data import owner_store
    payload = {**payload, "id": payload.get("id") or uuid.uuid4().hex}
    try:
        emp = Employee.model_validate(payload)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    employees = owner_store.upsert_employee(business_id, emp)
    _invalidate_cue(business_id)
    return {"business_id": business_id, "employees": [e.model_dump(mode="json") for e in employees]}


@router.put("/employees/{employee_id}")
async def update_employee(business_id: str, employee_id: str, payload: dict = Body(...)) -> dict:
    from marquee.data import owner_store
    payload = {**payload, "id": employee_id}
    try:
        emp = Employee.model_validate(payload)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    employees = owner_store.upsert_employee(business_id, emp)
    _invalidate_cue(business_id)
    return {"business_id": business_id, "employees": [e.model_dump(mode="json") for e in employees]}


@router.delete("/employees/{employee_id}")
async def remove_employee(business_id: str, employee_id: str) -> dict:
    from marquee.data import owner_store
    employees = owner_store.delete_employee(business_id, employee_id)
    _invalidate_cue(business_id)
    return {"business_id": business_id, "employees": [e.model_dump(mode="json") for e in employees]}


# ===========================================================================
# Shifts (owner-managed) + cuOpt-recommended skeleton (Feature #2)
# ===========================================================================

@router.get("/shifts")
async def get_shifts(business_id: str) -> dict:
    from marquee.data import owner_store
    return {"business_id": business_id,
            "shifts": [s.model_dump(mode="json") for s in owner_store.load_shifts(business_id)]}


@router.post("/shifts")
async def create_shift(business_id: str, payload: dict = Body(...)) -> dict:
    from marquee.data import owner_store
    payload = {**payload, "id": payload.get("id") or uuid.uuid4().hex}
    try:
        shift = Shift.model_validate(payload)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    shifts = owner_store.upsert_shift(business_id, shift)
    return {"business_id": business_id, "shifts": [s.model_dump(mode="json") for s in shifts]}


@router.put("/shifts/{shift_id}")
async def update_shift(business_id: str, shift_id: str, payload: dict = Body(...)) -> dict:
    from marquee.data import owner_store
    payload = {**payload, "id": shift_id}
    try:
        shift = Shift.model_validate(payload)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    shifts = owner_store.upsert_shift(business_id, shift)
    return {"business_id": business_id, "shifts": [s.model_dump(mode="json") for s in shifts]}


@router.delete("/shifts/{shift_id}")
async def remove_shift(business_id: str, shift_id: str) -> dict:
    from marquee.data import owner_store
    shifts = owner_store.delete_shift(business_id, shift_id)
    return {"business_id": business_id, "shifts": [s.model_dump(mode="json") for s in shifts]}


@router.get("/shifts/skeleton")
async def get_shift_skeleton(business_id: str, event_id: str = "", refresh: bool = False) -> dict:
    """cuOpt-recommended staffing skeleton (empty slots the owner then assigns
    real employees to). Honours the owner's roster as a constraint when present.
    Labelled `recommended=true` so the UI shows 'Recommended by cuOpt'."""
    if not _ensure_registered(business_id):
        raise HTTPException(status_code=400, detail=f"Unknown business_id: {business_id!r}")
    from marquee.agents.cue import _owner_optimizer_constraints, _shift_label
    from marquee.optimize.ops_optimizer import optimize_for_business

    event = await _resolve_event(business_id, event_id, refresh) if event_id else None
    event_date = (event or {}).get("date")
    active_hours = (event or {}).get("active_hours")
    overrides = _owner_optimizer_constraints(_owner_context(business_id))
    try:
        plan = await asyncio.to_thread(
            lambda: optimize_for_business(business_id, event_date, active_hours, **overrides)
        )
    except Exception as exc:
        print(f"[routes] shift skeleton optimizer failed: {exc}", file=sys.stderr)
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    staff_by_shift = plan.get("staff_by_shift") or {}
    skeleton = [
        Shift(id=uuid.uuid4().hex, employee_id=None, date=event_date or "",
              start_time=_shift_label(k).split("–")[0],
              end_time=(_shift_label(k).split("–")[-1]),
              recommended=True, role="floor",
              why=f"cuOpt recommends {int(v)} on this block for the forecast demand.")
        for k, v in staff_by_shift.items() for _ in range(int(v))
    ]
    return {
        "business_id": business_id,
        "event_id": event_id,
        "solver": plan.get("solver", ""),
        "binding_constraints": plan.get("binding_constraints", []),
        "skeleton": [s.model_dump(mode="json") for s in skeleton],
    }


# ===========================================================================
# Inventory (owner-managed) + Nemotron shopping list (Feature #3)
# ===========================================================================

@router.get("/inventory")
async def get_inventory(business_id: str) -> dict:
    from marquee.data import owner_store
    return {"business_id": business_id,
            "inventory": [i.model_dump(mode="json") for i in owner_store.load_inventory(business_id)]}


@router.post("/inventory")
async def upsert_inventory(business_id: str, payload: dict = Body(...)) -> dict:
    from marquee.data import owner_store
    try:
        item = InventoryRecord.model_validate(payload)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    inventory = owner_store.upsert_inventory_item(business_id, item)
    _invalidate_cue(business_id)
    return {"business_id": business_id, "inventory": [i.model_dump(mode="json") for i in inventory]}


@router.put("/inventory")
async def replace_inventory(business_id: str, payload: dict = Body(...)) -> dict:
    """Replace the whole inventory list (bulk edit)."""
    from marquee.data import owner_store
    raw = payload.get("inventory", [])
    try:
        items = [InventoryRecord.model_validate(r) for r in raw]
    except Exception as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    owner_store.save_inventory(business_id, items)
    _invalidate_cue(business_id)
    return {"business_id": business_id, "inventory": [i.model_dump(mode="json") for i in items]}


@router.delete("/inventory")
async def delete_inventory(business_id: str, name: str) -> dict:
    from marquee.data import owner_store
    inventory = owner_store.delete_inventory_item(business_id, name)
    _invalidate_cue(business_id)
    return {"business_id": business_id, "inventory": [i.model_dump(mode="json") for i in inventory]}


@router.get("/inventory/shopping-list")
async def get_shopping_list(business_id: str, event_id: str = "", refresh: bool = False) -> dict:
    """Nemotron-suggested order comparing current stock vs forecast demand.
    Deterministic fallback (forecast-scaled gap per item) with a logged warning
    when the model is unavailable. Owner approves/edits the result."""
    if not _ensure_registered(business_id):
        raise HTTPException(status_code=400, detail=f"Unknown business_id: {business_id!r}")
    from marquee.data import owner_store
    inventory = [i.model_dump(mode="json") for i in owner_store.load_inventory(business_id)]
    event = await _resolve_event(business_id, event_id, refresh) if event_id else None
    lift = float((event or {}).get("lift_pct", 0.0) or 0.0)
    event_name = (event or {}).get("event_name", "the upcoming busy period")

    suggestions, source = await asyncio.to_thread(
        _nemotron_shopping_list, BUSINESSES[business_id].name, inventory, lift, event_name
    )
    return {"business_id": business_id, "event_id": event_id, "source": source,
            "lift_pct": lift, "shopping_list": suggestions}


def _deterministic_shopping_list(inventory: list[dict], lift: float) -> list[dict]:
    """Forecast-scaled gap per item: needed = reorder_threshold * (1 + lift/100),
    order = max(0, needed − current_stock)."""
    out = []
    factor = 1.0 + max(0.0, lift) / 100.0
    for i in inventory:
        thresh = float(i.get("reorder_threshold", 0) or 0)
        stock = float(i.get("current_stock", 0) or 0)
        needed = thresh * factor
        order = max(0.0, round(needed - stock, 1))
        if order > 0 or stock < thresh:
            out.append({
                "name": i.get("name", "item"),
                "order_quantity": order,
                "unit": i.get("unit", ""),
                "why": f"Have {stock} {i.get('unit','')}; forecast needs ~{round(needed,1)} "
                       f"(+{lift:.0f}% event lift).",
            })
    return out


def _nemotron_shopping_list(biz_name: str, inventory: list[dict], lift: float,
                            event_name: str):
    """Ask Nemotron to turn stock-vs-forecast into a concrete order; fall back to
    the deterministic gap calc on any failure."""
    if not inventory:
        return [], "no_inventory"
    fallback = _deterministic_shopping_list(inventory, lift)
    try:
        from marquee.agents.llm import complete, NIM_MODEL
        import json as _json
        stock_lines = "\n".join(
            f"- {i.get('name')}: {i.get('current_stock',0)} {i.get('unit','')} on hand, "
            f"reorder at {i.get('reorder_threshold',0)}" for i in inventory
        )
        prompt = (
            f"{biz_name} is preparing for {event_name} (+{lift:.0f}% forecast revenue lift).\n"
            f"Current stock:\n{stock_lines}\n\n"
            "Return a suggested purchase order as JSON only — an array of "
            '{"name":"","order_quantity":0,"unit":"","why":""}. Order enough to cover '
            "the forecast lift above current stock; skip items already well-stocked."
        )
        raw = complete(prompt, max_tokens=700, temperature=0.3)
        import re as _re
        m = _re.search(r"\[[\s\S]*\]", raw)
        if not m:
            raise ValueError("no JSON array in model output")
        data = _json.loads(m.group())
        cleaned = [
            {"name": str(d.get("name", "")), "order_quantity": d.get("order_quantity", 0),
             "unit": str(d.get("unit", "")), "why": str(d.get("why", ""))}
            for d in data if isinstance(d, dict) and d.get("name")
        ]
        if cleaned:
            return cleaned, NIM_MODEL
        raise ValueError("model returned no items")
    except Exception as exc:
        print(f"[Homecrowd][shopping] Nemotron unavailable, deterministic fallback "
              f"({exc.__class__.__name__}: {exc})", file=sys.stderr)
        return fallback, "deterministic_fallback"


# ===========================================================================
# Permits: AI-reasoned + scraped nearby activity (Feature #6)
# ===========================================================================

@router.get("/permits")
async def get_permits(business_id: str, event_id: str = "", refresh: bool = False) -> dict:
    """Two clearly-separated sections:
      • permits_to_consider — Nemotron-reasoned from the business category + event
        (AI guidance, allowlisted URLs only; deterministic fallback).
      • nearby_permit_activity — scraped Toronto Open Data (context only).
    """
    if not _ensure_registered(business_id):
        raise HTTPException(status_code=400, detail=f"Unknown business_id: {business_id!r}")
    cache_key = f"permits:{business_id}:{event_id or 'default'}"
    cached = _cached(cache_key, refresh)
    if cached is not None:
        return cached

    category, category_label, address = _business_category(business_id)
    event = await _resolve_event(business_id, event_id, refresh) if event_id else None
    if event is None:
        # Fall back to the business's headline event from Signal.
        signal_out = await get_signal(business_id, refresh)
        pe = signal_out.get("peak_event") or {}
        event = {"event_name": pe.get("event_name", "an upcoming event"),
                 "event_type": pe.get("event_type", "cultural_festival"),
                 "attendance_tier": pe.get("attendance_tier", "M")}

    # Step B — Nemotron-reasoned permits (allowlist-validated; deterministic fallback).
    from marquee.agents.cue import reason_permits_for_event
    permits, source = await asyncio.to_thread(
        reason_permits_for_event, category, category_label, event, address
    )

    # Step C — scraped nearby permit activity (context only).
    nearby = await _nearby_permit_activity(business_id, refresh)

    out = {
        "business_id": business_id,
        "event_id": event_id,
        "business_category": category_label,
        "permits_to_consider": permits,
        "permits_source": source,
        "nearby_permit_activity": nearby,
    }
    _CACHE[cache_key] = out
    return out


def _business_category(business_id: str):
    """Resolve (normalized_category, human_label, address) for permit reasoning.
    Reads the scraped ScoutProfile when present, else the demo BusinessConfig."""
    from marquee.data.business_store import load_profile
    profile = load_profile(business_id)
    if profile is not None:
        return profile.category, profile.category_label, profile.address
    cfg = BUSINESSES.get(business_id)
    cat = getattr(cfg, "category", "retail") if cfg else "retail"
    return cat, cat.title(), getattr(cfg, "neighbourhood", "Toronto") if cfg else "Toronto"


async def _nearby_permit_activity(business_id: str, refresh: bool = False) -> list[dict]:
    """Scraped film + building + sidewalk-café permits within the business radius.
    Context only — labelled as such in the UI. Reuses Pulse's film permits +
    the new building/sidewalk-café fetchers, radius-filtered with haversine."""
    import httpx
    from marquee.data.toronto_open_data import (
        fetch_building_permits, fetch_sidewalk_cafe, filter_by_radius,
    )
    cfg = BUSINESSES[business_id]
    radius_m = 2500.0
    out: list[dict] = []
    try:
        async with httpx.AsyncClient(timeout=20.0) as client:
            building, cafe = await asyncio.gather(
                fetch_building_permits(client), fetch_sidewalk_cafe(client),
            )
        for records in (building, cafe):
            for rec, dist in filter_by_radius(records, cfg.lat, cfg.lng, radius_m):
                out.append({
                    "name": rec.get("name", ""),
                    "category": rec.get("permit_category", ""),
                    "address": rec.get("address", ""),
                    "date": rec.get("date", ""),
                    "distance_m": round(dist),
                    "provenance": rec.get("_provenance", ""),
                })
    except Exception as exc:
        print(f"[Homecrowd][data] nearby permit activity failed "
              f"({exc.__class__.__name__}: {exc})", file=sys.stderr)
    # Also surface film/road permits Pulse already pulled (disruptions).
    pulse_out = _CACHE.get(f"pulse:{business_id}")
    if pulse_out:
        for e in pulse_out.get("disruptions", []):
            if "film" in str(e.get("disruption_reason", "")).lower() or e.get("type") == "film_permit":
                out.append({
                    "name": e.get("event_name", "Film permit"),
                    "category": "film_permit",
                    "address": e.get("raw_address", ""),
                    "date": e.get("date", ""),
                    "distance_m": round(e.get("distance_m", 0) or 0),
                    "provenance": "live_pulse",
                })
    return sorted(out, key=lambda x: x["distance_m"])[:12]


def _invalidate_cue(business_id: str) -> None:
    """Drop cached Cue briefs for a business after its owner data changes, so the
    next /api/cue reflects the new roster/inventory."""
    for k in list(_CACHE):
        if k.startswith(f"cue:{business_id}:"):
            _CACHE.pop(k, None)
