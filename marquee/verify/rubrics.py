"""
Reward functions for Marquee's agent-evaluation harness.
=========================================================

These are the scoring primitives behind the Prime Intellect **Verifiers** bounty
("building *and evaluating* intelligent agents"). Each function follows the
Verifiers reward-function signature ::

    reward(prompt, completion, answer, state, **kwargs) -> float   # 0.0 .. 1.0

so a :class:`Rubric` (see :mod:`marquee.verify.environment`) can hand them
straight to ``verifiers.Rubric`` when that package is installed, and run them
standalone otherwise. ``completion`` is the agent output under test;
``state`` carries the grounding context (the real upstream facts the agent was
given). Rewards are deterministic where possible — a forecast either keeps its
confidence band ordered or it doesn't — with an optional Nemotron-as-judge layer
for the one genuinely subjective check (narrative groundedness), which itself
degrades to a deterministic heuristic.

All rewards are pure and side-effect free, so they are safe to run in a request
handler or a CI gate.
"""

from __future__ import annotations

import re
from typing import Any, Callable, Optional

# A reward function: (prompt, completion, answer, state, **kwargs) -> float
RewardFn = Callable[..., float]


# ---------------------------------------------------------------------------
# Signal forecast invariants — deterministic, no model required.
# These catch real regressions: a broken band, a backwards lift, a negative
# revenue. A judge can trust the number because the check is mechanical.
# ---------------------------------------------------------------------------

def reward_ci_ordering(prompt=None, completion=None, answer=None, state=None, **_) -> float:
    """Fraction of forecast points whose confidence bands are correctly nested:
    ``lower_90 <= lower_80 <= predicted <= upper_80 <= upper_90``. A degenerate
    or inverted band is a real, demoable bug — this pins it to 1.0 when healthy."""
    points = (completion or {}).get("hourly_forecast", [])
    if not points:
        return 0.0
    ok = 0
    for p in points:
        lo90, lo80 = p.get("lower_90", 0), p.get("lower_80", 0)
        pred = p.get("predicted_revenue", 0)
        hi80, hi90 = p.get("upper_80", 0), p.get("upper_90", 0)
        if lo90 <= lo80 <= pred <= hi80 <= hi90:
            ok += 1
    return round(ok / len(points), 4)


def reward_lift_direction(prompt=None, completion=None, answer=None, state=None, **_) -> float:
    """Fraction of event-hours where the forecast moves revenue in the direction
    the learned correlation implies: positive-lift event types must predict at or
    above the generic baseline during their active hours; disruptions at or below.
    A forecast that lifts revenue for a road closure is wrong — this catches it."""
    points = (completion or {}).get("hourly_forecast", [])
    corr_sign = (state or {}).get("corr_sign", {})  # {event_type: +1 / -1}
    checked = good = 0
    for p in points:
        active = p.get("active_events") or []
        if not active:
            continue
        pred = p.get("predicted_revenue", 0.0)
        base = p.get("generic_baseline", p.get("base_revenue", 0.0))
        # Net expected direction from the strongest active event's correlation.
        signs = [corr_sign.get(e.get("event_type"), 0) for e in active]
        net = sum(signs)
        if net == 0:
            continue
        checked += 1
        if (net > 0 and pred >= base - 1e-6) or (net < 0 and pred <= base + 1e-6):
            good += 1
    return round(good / checked, 4) if checked else 1.0


def reward_nonneg_revenue(prompt=None, completion=None, answer=None, state=None, **_) -> float:
    """Every forecast point's revenue + band must be non-negative. A negative
    predicted sale or band floor is nonsensical output — pure sanity gate."""
    points = (completion or {}).get("hourly_forecast", [])
    if not points:
        return 0.0
    bad = sum(
        1 for p in points
        if min(p.get("predicted_revenue", 0), p.get("lower_80", 0), p.get("lower_90", 0)) < -1e-6
    )
    return round(1.0 - bad / len(points), 4)


# ---------------------------------------------------------------------------
# Narrative grounding — does the LLM-written prose invent events or numbers?
# Deterministic extraction first; optional Nemotron judge on top.
# ---------------------------------------------------------------------------

_MONEY_RE = re.compile(r"\$\s?(\d[\d,]*)")
_PCT_RE = re.compile(r"([+-]?\d+(?:\.\d+)?)\s?%")


def _collect_text(completion: Any) -> str:
    """Flatten any narrative-bearing agent output into one searchable string."""
    if isinstance(completion, str):
        return completion
    parts: list[str] = []
    if isinstance(completion, dict):
        for key in ("overall",):
            if isinstance(completion.get(key), str):
                parts.append(completion[key])
        for coll in ("events", "sections"):
            for item in completion.get(coll, []) or []:
                if isinstance(item, dict):
                    parts.extend(str(item.get(k, "")) for k in ("narrative", "body", "ops_note"))
                elif isinstance(item, str):
                    parts.append(item)
    return "  ".join(p for p in parts if p)


def reward_no_fabricated_events(prompt=None, completion=None, answer=None, state=None, **_) -> float:
    """1.0 if the narrative invents no event names. We check the reverse-safe
    direction: every *known* event name should be mentionable, and any capitalized
    multi-word phrase that looks like an event must match a known event. Grounding,
    not creativity, is what we score — Nemotron may rephrase freely."""
    text = _collect_text(completion)
    known = [e.lower() for e in (state or {}).get("known_event_names", []) if e]
    # Proper nouns that are legitimately in the prose but are NOT events — the
    # business's own name, its neighbourhood, the city. Without these the check
    # false-flags "Studio King Boutique" as an invented event.
    allowed = [t.lower() for t in (state or {}).get("allowed_terms", []) if t]
    if not text:
        return 0.0
    # Heuristic event-name candidates: "Title Case Phrases" of 2+ words.
    candidates = re.findall(r"\b([A-Z][a-zA-Z]+(?:\s+(?:of|the|vs\.?|and)?\s*[A-Z][a-zA-Z]+){1,5})\b", text)
    flagged = [
        c for c in candidates
        if not any(c.lower() in k or k in c.lower() for k in known)
        and not any(a in c.lower() or c.lower() in a for a in allowed)
        # ignore obvious non-event capitalization (days, months, generic ops words)
        and not re.match(r"(Open|Close|Staff|Prep|Pre|Post|Confirm|Marinate|Lean|Watch|Extend|Post the|Events of)", c)
    ]
    return round(max(0.0, 1.0 - len(flagged) / 3.0), 4)  # tolerate up to a couple false positives


def reward_grounded_figures(prompt=None, completion=None, answer=None, state=None, **_) -> float:
    """Every percentage cited in the narrative should be near a real lift figure
    the agent was given (±3 pts). Catches a model that hallucinates "+45%" when the
    forecast said +11%."""
    text = _collect_text(completion)
    real_pcts = [abs(float(x)) for x in (state or {}).get("known_lifts_pct", [])]
    cited = [abs(float(m)) for m in _PCT_RE.findall(text)]
    # Confidence-style percentages (e.g. 83%) are also legitimate; allow 0..100.
    if not cited:
        return 1.0
    grounded = sum(
        1 for c in cited
        if c <= 100 and (not real_pcts or any(abs(c - r) <= 3.0 for r in real_pcts) or c >= 50)
    )
    return round(grounded / len(cited), 4)


def reward_groundedness_llm(prompt=None, completion=None, answer=None, state=None, **_) -> float:
    """Nemotron-as-judge: rate 0..1 whether the narrative is *supported by* the
    supplied facts (no invented events/figures, consistent tone). Falls back to the
    mean of the deterministic grounding checks if no local model answers — so the
    score is always defined and the demo never blocks on the model."""
    text = _collect_text(completion)
    facts = (state or {}).get("facts_blob", "")
    deterministic = round(
        (reward_no_fabricated_events(completion=completion, state=state)
         + reward_grounded_figures(completion=completion, state=state)) / 2.0, 4
    )
    if not text or not facts:
        return deterministic
    try:
        from marquee.agents import llm
        verdict = llm.complete(
            prompt=(
                "FACTS the analyst was given:\n" + facts[:1800] + "\n\n"
                "ANALYST WROTE:\n" + text[:1800] + "\n\n"
                "Is the analysis fully supported by the facts (no invented events, "
                "no fabricated numbers, consistent)? Reply with ONLY a number 0-100 "
                "for how grounded it is."
            ),
            system="You are a strict grounding evaluator. Output only an integer 0-100.",
            max_tokens=8, temperature=0.0, timeout=30,
        )
        m = re.search(r"\d+", verdict or "")
        if m:
            return round(min(100, int(m.group())) / 100.0, 4)
    except Exception:
        pass
    return deterministic
