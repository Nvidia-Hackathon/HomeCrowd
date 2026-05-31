"""
The Marquee agent-evaluation suite.
===================================

Runs the live agents over the demo businesses and scores their outputs with the
Verifiers-style rubrics. Two environments:

* **forecast** — Signal's 7-day forecast, scored on deterministic invariants
  (confidence-band ordering, lift direction vs. learned correlations, non-negative
  revenue). No model needed; these catch real regressions.
* **narrative** — the LLM-written insight, scored for *grounding*: no invented
  events, no fabricated figures, and (when a local Nemotron answers) an
  LLM-judge groundedness score.

``run_suite()`` returns a JSON-serialisable report with per-business rewards and
an overall pass-rate, suitable for both the CLI and the ``/api/verify`` route.
"""

from __future__ import annotations

from typing import Optional

from marquee.verify.environment import VERIFIERS_AVAILABLE, Rubric
from marquee.verify import rubrics as R


FORECAST_RUBRIC = Rubric(
    funcs=[R.reward_ci_ordering, R.reward_lift_direction, R.reward_nonneg_revenue],
    weights=[0.4, 0.4, 0.2],
    names=["ci_ordering", "lift_direction", "nonneg_revenue"],
)

NARRATIVE_RUBRIC = Rubric(
    funcs=[R.reward_no_fabricated_events, R.reward_grounded_figures, R.reward_groundedness_llm],
    weights=[0.35, 0.25, 0.40],
    names=["no_fabricated_events", "grounded_figures", "groundedness_llm"],
)

PASS_THRESHOLD = 0.8


def _signal_context(result) -> tuple[dict, dict]:
    """Build (forecast_completion, forecast_state) from a SignalResult."""
    from marquee.agents.signal import _to_json_dict

    j = _to_json_dict(result)
    # Per-event-type lift sign from the learned correlation model (list of
    # BusinessCorrelation). Used to check the forecast moves revenue the right way.
    corr_sign = {
        c.event_type: (1 if c.revenue_lift_pct >= 0 else -1)
        for c in (result.correlation_model or [])
    }
    return (
        {"hourly_forecast": j.get("hourly_forecast", [])},
        {"corr_sign": corr_sign},
    )


def _narrative_context(result) -> tuple[dict, dict]:
    """Build (narrative_completion, grounding_state) by running Signal's
    insight synthesizer (Nemotron → deterministic) and capturing the real facts
    it was grounded in."""
    from marquee.agents.signal import synthesize_signal_insight

    # Pass the agent its real summaries unmodified (it reads impact_level etc.).
    summaries = list(getattr(result, "event_summaries", []) or [])
    totals = {
        "forecast": getattr(result, "total_forecast_revenue", 0.0),
        "generic": getattr(result, "total_generic_revenue", 0.0),
        "delta_pct": getattr(result, "marquee_vs_generic_delta_pct", 0.0),
    }
    brief, _model = synthesize_signal_insight(result.business_name, summaries, totals)

    facts_blob = "\n".join(
        f"- {s['event_name']} ({s['event_type']}): lift {s['lift_pct']}% at "
        f"{round((s.get('confidence') or 0)*100)}% confidence, {round(s.get('distance_m') or 0)} m away"
        for s in summaries
    )
    # Proper nouns that legitimately appear but aren't events (so the
    # fabricated-event check doesn't flag the business's own name / area).
    from marquee.agents.signal import BUSINESSES
    cfg = BUSINESSES.get(result.business_id)
    allowed = [result.business_name, "Toronto"]
    if cfg is not None:
        allowed += [cfg.name] + [p.strip() for p in (cfg.neighbourhood or "").replace("/", ",").split(",")]
        allowed += result.business_name.split()  # individual name tokens (King, Studio…)

    state = {
        "known_event_names": [s["event_name"] for s in summaries if s.get("event_name")],
        "known_lifts_pct": [s["lift_pct"] for s in summaries if s.get("lift_pct") is not None],
        "allowed_terms": [t for t in allowed if t],
        "facts_blob": facts_blob,
    }
    return brief, state


def evaluate_business(business_id: str) -> dict:
    """Run both environments for one business and return its scored report."""
    from marquee.agents.signal import run_signal

    result = run_signal(business_id)

    fc_completion, fc_state = _signal_context(result)
    forecast = FORECAST_RUBRIC.score(fc_completion, fc_state)

    nar_completion, nar_state = _narrative_context(result)
    narrative = NARRATIVE_RUBRIC.score(nar_completion, nar_state)

    overall = round((forecast["score"] + narrative["score"]) / 2.0, 4)
    return {
        "business_id": business_id,
        "business_name": result.business_name,
        "forecast": forecast,
        "narrative": narrative,
        "score": overall,
        "passed": overall >= PASS_THRESHOLD,
    }


def run_suite(business_ids: Optional[list[str]] = None) -> dict:
    """Run the full suite and return an aggregate report."""
    from marquee.agents.signal import BUSINESSES

    ids = business_ids or list(BUSINESSES.keys())
    results = [evaluate_business(b) for b in ids]
    n = len(results) or 1
    return {
        "framework": "verifiers" if VERIFIERS_AVAILABLE else "local-scorer",
        "pass_threshold": PASS_THRESHOLD,
        "n_businesses": len(results),
        "overall_score": round(sum(r["score"] for r in results) / n, 4),
        "pass_rate": round(sum(1 for r in results if r["passed"]) / n, 4),
        "results": results,
    }
