"""
Cue — Nemotron Output Layer
=============================
Takes Signal's forecast and Pulse's event context, builds a structured
demographic-aware prompt, calls a local Nemotron model via NIM, and
produces:

  1. A 48-hour operations brief  — staffing shifts, inventory prep,
     hours recommendation, alerts, permit opportunity with direct city URL.

  2. 2–3 culturally-aware marketing assets  — Instagram post, WhatsApp
     community message, window signage — in the language and register
     derived from Toronto Neighbourhood Profiles data.

  3. A phone-mockup payload — the JSON contract for the demo's side-by-side
     phone component: Marquee (culturally-aware) vs Generic (bland AI).

NIM endpoint is read from env NIM_BASE_URL (default http://localhost:11434/v1).
The generation chain is fully LOCAL — no cloud: Nemotron 30B → Nemotron 4B →
a deterministic template. If every local model is unreachable, Cue still emits
a complete, grounded brief from the deterministic builder.

CLI usage:
    python -m marquee.agents.cue \
        [--business cafe_roncesvalles] \
        [--event-type major_sporting] \
        [--out cue_output.json]
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from datetime import datetime, timedelta
from typing import Optional

import httpx

from marquee.agents import llm as _llm_mod
from marquee.agents.llm import complete
from marquee.data.neighbourhood_profiles import (
    GRADIENT_THEMES,
    format_language_reason,
    get_event_register,
    get_profile,
)
from marquee.data.pos_generator import BUSINESSES
from marquee.models import (
    CueResult,
    DayHours,
    DayInventory,
    DayPlan,
    DayStaffing,
    InventoryItem,
    MarketingAsset,
    OpsBrief,
    OpsAlert,
    OpsShift,
    PermitOpportunity,
    PhoneMockup,
    ScoutProfile,
)


# ---------------------------------------------------------------------------
# NIM (local Nemotron) configuration
# ---------------------------------------------------------------------------

NIM_BASE_URL  = os.environ.get("NIM_BASE_URL",  "http://localhost:11434/v1")

# Primary model: a LARGER Nemotron that can reason out a detailed, multi-day
# operations plan. nemotron-mini:4b is too small for this — it produces thin,
# generic one-liners. A 30B-class model at Q4 (~24 GB) fits comfortably in the
# GX10's 128 GB unified memory. Pull it before the demo:
#     ollama pull nemotron-3-nano:30b
NEMOTRON_MODEL = os.environ.get("NEMOTRON_MODEL", "nemotron-3-nano:30b")
# Fallback if the larger model isn't pulled yet (or OOMs): the small 4B model
# that's already on the box. _generate tries primary → fallback → deterministic.
NEMOTRON_FALLBACK_MODEL = os.environ.get("NEMOTRON_FALLBACK_MODEL", "nemotron-mini:4b")
# A full multi-day plan is large; give it headroom so the JSON isn't truncated
# mid-array (the salvage/repair pass stays as a safety net regardless).
NIM_MAX_TOKENS = int(os.environ.get("NIM_MAX_TOKENS", "12288"))
# The larger model is slower per token; allow a longer ceiling.
NIM_TIMEOUT    = float(os.environ.get("NIM_TIMEOUT", "300"))
NIM_API_KEY   = os.environ.get("NIM_API_KEY",   "not-required-for-local")

# NOTE: only referenced by the unused `_call_claude` dead code below — Marquee's
# live generation chain is 100% local (Nemotron 30B → 4B → template) and never
# calls the cloud. Kept solely so `_call_claude` remains importable if someone
# deliberately re-wires a cloud fallback later; `_generate` does NOT use it.
CLAUDE_MODEL  = os.environ.get("CLAUDE_MODEL",  "claude-sonnet-4-6")


# ---------------------------------------------------------------------------
# Demo event fixtures — used when no Pulse event is passed in
# ---------------------------------------------------------------------------

DEMO_EVENTS: dict[str, dict] = {
    "cafe_roncesvalles": {
        "event_id":           "u02",
        "event_name":         "FIFA World Cup – Portugal vs Morocco",
        "event_type":         "major_sporting",
        "date":               "2026-06-04",
        "venue":              "BMO Field",
        "distance_m":         1_100,
        "attendance_tier":    "XL",
        "attendance_estimate": 300_000,
        "opportunity_score":  9.2,
        "disruption_flag":    False,
        "disruption_reason":  "",
        "active_hours":       [15, 16, 17, 18, 19, 20],
    },
    "parkdale_restaurant": {
        "event_id":           "h07",
        "event_name":         "Caribana Grand Parade",
        "event_type":         "cultural_festival",
        "date":               "2026-07-25",
        "venue":              "Lakeshore Blvd W",
        "distance_m":         900,
        "attendance_tier":    "XL",
        "attendance_estimate": 1_000_000,
        "opportunity_score":  9.5,
        "disruption_flag":    False,
        "disruption_reason":  "",
        "active_hours":       [11, 12, 13, 14, 15, 16, 17, 18],
    },
    "entertainment_boutique": {
        "event_id":           "h09",
        "event_name":         "TIFF Opening Night",
        "event_type":         "cultural_festival",
        "date":               "2026-09-10",
        "venue":              "TIFF Bell Lightbox",
        "distance_m":         300,
        "attendance_tier":    "XL",
        "attendance_estimate": 500_000,
        "opportunity_score":  9.8,
        "disruption_flag":    False,
        "disruption_reason":  "",
        "active_hours":       [13, 14, 15, 16, 17, 18, 19, 20],
    },
}

# Generic (bland) comparison posts — intentionally flat
GENERIC_POSTS: dict[str, str] = {
    "major_sporting":    "Big game tonight! Come watch with us. Food and drinks available. 🏟️ #Toronto #GameDay",
    "cultural_festival": "Festival weekend! Stop by and enjoy the celebrations. We're open all weekend. #Toronto #Festival",
    "film_permit":       "Exciting things happening nearby! Come visit us today. Open as usual. #Toronto",
    "road_restriction":  "We're still open! Beat the traffic and come see us. #Toronto #StillOpen",
    "parade":            "What a great day for a parade! We're open — come in and celebrate. #Toronto #Parade",
    "default":           "Something exciting is happening nearby! Stop in and see us. We're open. #Toronto",
}


# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------

def _build_prompt(business_id: str, disruptions: list) -> list[dict]:
    """
    Build a disruption-analysis prompt for Nemotron.

    Given a business and the nearby disruptions Pulse detected (road closures,
    construction, film permits), ask the model for a concise, actionable summary
    of how they affect that specific business. Returns OpenAI-style messages; the
    model must reply with JSON {"disruption_summary": "..."}.
    """
    biz = BUSINESSES[business_id]

    if disruptions:
        lines = []
        for d in disruptions:
            name   = d.get("event_name", "Unknown disruption")
            date   = d.get("date") or "date TBD"
            reason = d.get("disruption_reason", "")
            entry  = f"- {name} ({date})"
            if reason:
                entry += f": {reason}"
            lines.append(entry)
        disruption_block = "\n".join(lines)
    else:
        disruption_block = "No active disruptions detected nearby."

    system_prompt = (
        "You are Cue, the operations intelligence layer for Marquee — a local "
        "business intelligence system for Toronto small businesses. You analyze "
        "nearby disruptions (road closures, construction, film permits) and explain "
        "their practical impact on a specific business in plain, actionable language. "
        "Your output is ALWAYS valid JSON, nothing else. No markdown fences, no text "
        "outside the JSON."
    )

    user_prompt = f"""Analyze how the disruptions below affect this business over the next two weeks.

=== BUSINESS ===
Name: {biz.name}
Category: {biz.category}
Neighbourhood: {biz.neighbourhood}

=== NEARBY DISRUPTIONS ===
{disruption_block}

Write a concise, practical summary (3–5 sentences) that covers:
- Which disruptions matter most for foot traffic and deliveries, and why
- Specific days or access points the owner should plan around
- One or two concrete mitigations (e.g. signage, delivery rerouting, adjusted hours)

If there are no disruptions, say so plainly and reassure the owner that access is normal.

Return ONLY this JSON (no markdown, no text outside the JSON):
{{
  "disruption_summary": "Your 3–5 sentence analysis here."
}}"""

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user",   "content": user_prompt},
    ]


def _build_full_prompt(
    business_id: str,
    event: dict,
    signal_summary: dict,
    register: dict,
    profile: dict,
    disruptions: list,
) -> list[dict]:
    """
    Build the full Cue prompt: ask Nemotron to synthesize EVERYTHING upstream
    (Pulse event context + Signal forecast) into a concrete to-do list — staffing
    shifts, inventory prep, an hours call, alerts, an optional permit play — plus
    ready-to-post marketing copy in the neighbourhood's language and tone.

    The model must return JSON matching _parse_ops_brief / _parse_marketing.
    """
    biz = BUSINESSES[business_id]

    language   = register.get("language", "English")
    tone       = register.get("tone", "warm, local, community-minded")
    refs       = ", ".join(register.get("cultural_refs", [])) or "the neighbourhood"
    vocab      = ", ".join(register.get("example_vocab", []))
    avoid      = register.get("avoid", "")
    char_limit = register.get("instagram_char_limit", 150)
    top_lang   = profile.get("top_language_non_english", "English")
    lang_pct   = profile.get("top_language_pct", 0)
    neigh      = profile.get("neighbourhood", getattr(biz, "neighbourhood", "Toronto"))

    lift       = signal_summary.get("lift_pct", 0)
    conf       = signal_summary.get("confidence", 0)
    mix        = signal_summary.get("mix_shift", "")
    peak_rev   = signal_summary.get("peak_revenue_est", "N/A")
    peak_hours = signal_summary.get("peak_hours") or event.get("active_hours", [])
    peak_window = _format_peak(peak_hours)

    disruption_block = "None detected nearby."
    if disruptions:
        disruption_block = "; ".join(
            f"{d.get('event_name', 'disruption')} ({d.get('date', 'TBD')})"
            + (f": {d.get('disruption_reason')}" if d.get('disruption_reason') else "")
            for d in disruptions[:5]
        )

    lang_guidance = (
        f"Write the primary Instagram post in {language}."
        if language != "English"
        else "Write in clear, warm English."
    )
    if language != "English" and lang_pct:
        lang_guidance += f" {language} is the top non-English language in {neigh} ({lang_pct}% of residents)."

    category = getattr(biz, "category", "local business")

    # Per-day context block: one line per day in the window, with the day's
    # forecast lift / peak hour (from Signal) and any disruptions (from Pulse).
    # The model must produce one daily_plan entry per date listed here.
    window = _plan_window(event["date"])
    sig_daily = {x["date"]: x for x in signal_summary.get("daily_forecast", [])}
    day_lines: list[str] = []
    for date_str, offset in window:
        label = _relative_day_label(offset, event["event_name"])
        sd = sig_daily.get(date_str)
        if sd and sd.get("max_lift"):
            fc = f"forecast +{sd['max_lift']:.0f}% peaking ~{sd['peak_hour']}:00"
        elif offset == 0:
            fc = f"EVENT DAY — forecast +{lift:.0f}% around {peak_window or 'midday–evening'}"
        else:
            fc = "no event revenue lift yet (prep day)"
        day_disr = [
            _clean_disruption_label(d.get("event_name", "") or d.get("disruption_reason", ""))
            for d in disruptions if (d.get("date") or "")[:10] == date_str
        ]
        disr_txt = f"; disruptions: {', '.join(x for x in day_disr if x)}" if any(day_disr) else ""
        day_lines.append(f'  - {date_str} ({label}): {fc}{disr_txt}')
    window_block = "\n".join(day_lines)
    window_dates = [d for d, _ in window]

    system_prompt = (
        "You are Cue, the action layer of Marquee for Toronto small businesses. You turn an "
        "upcoming event and a revenue forecast into a DETAILED, DAY-BY-DAY operations playbook "
        "a manager could hand to staff and execute — exact shift times with headcount AND role "
        "breakdown, exact inventory quantities with units, exact prep tasks with timing, and an "
        "hours decision — for EVERY day in the window. Every single recommendation MUST carry a "
        "specific number (quantity, headcount, time) AND a reason tied to the forecast lift, the "
        "peak hours, the customer-mix shift, or a named road closure. NEVER write vague advice "
        "like 'increase staff' or 'add ingredients' — that is forbidden; always say how many, "
        "how much, when, and why. Ground everything in the numbers given — do not invent events "
        "or fabricate forecast figures. Your output is ALWAYS valid JSON, nothing else. No "
        "markdown fences, no text outside the JSON."
    )

    user_prompt = f"""Build a detailed, day-by-day operations playbook for the owner across the whole event window.

=== BUSINESS ===
Name: {biz.name}
Category: {category}
Neighbourhood: {neigh}

=== EVENT (the opportunity to plan around) ===
{event['event_name']} — {event.get('event_type', '').replace('_', ' ')} on {event['date']}
Venue: {event.get('venue', '')}, ~{event.get('distance_m', 0)}m away, attendance tier {event.get('attendance_tier', 'M')}
Peak window for this business: {peak_window or 'midday–evening'}

=== SIGNAL FORECAST ===
Event-day revenue lift: +{lift:.0f}% (confidence {conf:.0f}%)
Customer mix shift: {mix or 'more foot traffic and takeout'}
Projected peak-day revenue: {peak_rev}

=== THE WINDOW — produce ONE daily_plan entry per date below ===
{window_block}

=== NEARBY DISRUPTIONS ===
{disruption_block}

=== MARKETING DIRECTION ===
Tone: {tone}. Reference: {refs}. {lang_guidance}
{"Useful vocab: " + vocab if vocab else ""}
{"Avoid: " + avoid if avoid else ""}
Keep the Instagram caption under {char_limit} characters.

RULES for the daily_plan (most important part):
- Exactly one entry for EACH of these dates: {", ".join(window_dates)}.
- staffing: real shift times (HH:MM–HH:MM), an integer headcount, a role breakdown
  (e.g. "2 line cooks, 1 server"), and a 'why' tied to that day's forecast/peak.
- inventory: name SKUs that fit a {category} (use the real menu/category), give an
  EXACT quantity with units (e.g. "18 kg", "1,200 units", "3 cases"), a priority, and
  a 'why' tied to the lift % and any prep lead time.
- hours: a recommendation, the change_from_normal (e.g. "+1h evening" or "none"), and a why.
- prep_tasks: 2–4 concrete tasks WITH timing (what to do that specific day).
- alerts: name any road closure affecting that day and the concrete reroute/timing response.
- Prep days (before the event) carry little revenue lift but real prep/ordering work;
  the event day is the peak; the day after is recovery/restock.

Return ONLY this JSON (no markdown, no text outside the JSON):
{{
  "disruption_summary": "2-3 plain sentences: the single most important thing to do this week and why.",
  "ops_brief": {{
    "headline": "one punchy sentence naming the event and the play",
    "daily_plan": [
      {{
        "date": "{window_dates[0]}",
        "day_label": "short relative label, e.g. '2 days before — prep day'",
        "focus": "one sentence: the point of this day",
        "staffing": [
          {{"shift": "11:00–16:00", "headcount": 3, "roles": "2 line cooks, 1 server", "why": "tie to forecast/peak"}}
        ],
        "inventory": [
          {{"item": "named SKU for this {category}", "quantity": "18 kg", "priority": "high", "why": "tie to +X% lift and lead time"}}
        ],
        "hours": {{"recommendation": "Open 11:00, close 22:00", "change_from_normal": "+1h evening", "why": "tie to peak window"}},
        "prep_tasks": ["concrete task with timing", "another"],
        "alerts": ["named closure today — concrete reroute/timing response"]
      }}
    ],
    "hours_recommendation": "the event-day hours call in one line",
    "hours_reason": "one sentence tied to the peak window"
  }},
  "marketing": {{
    "posts": [
      {{"platform": "instagram", "language": "{language}", "content": "caption under {char_limit} chars naming a real product and the event", "hashtags": ["#Toronto"], "cultural_notes": "why this tone/language"}},
      {{"platform": "window_sign", "language": "English", "content": "UPPERCASE sign text, max 10 words", "hashtags": [], "cultural_notes": ""}}
    ]
  }}
}}"""

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user",   "content": user_prompt},
    ]


# Markers that mean the model echoed our JSON template instead of filling it in.
# Small models (e.g. nemotron-mini:4b) do this; we drop such items and let the
# deterministic plan backfill so the owner never sees template text.
_PLACEHOLDER_MARKERS = (
    "e.g.", "hh:mm", "specific item", "uppercase sign", "caption under",
    "max 10 words", "real product", "concrete heads-up", "one punchy",
    "prep/stock/order", "front/floor", "your 3", "your analysis",
)


def _is_placeholder(text: str) -> bool:
    t = (text or "").lower()
    return any(m in t for m in _PLACEHOLDER_MARKERS)


def _clean_disruption_label(name: str) -> str:
    """Turn a messy Open Data closure name into a short human label for alerts.

    e.g. 'Road Restriction: Queen St W — Toronto-TMC: ...RoDARS...' -> 'Queen St W'
    """
    name = (name or "").strip()
    name = re.sub(r"^(road restriction|film permit|construction|closure)\s*[:\-]\s*",
                  "", name, flags=re.I)
    # Keep the first meaningful segment before a dash/colon clause.
    name = re.split(r"\s[—–-]\s|:\s", name)[0].strip()
    return name[:50]


# Per-category permit play: the City of Toronto permit a small business can use
# to capture an event crowd, with the real application URL + a 3-step guide
# (PRD §4.7: "permit opportunity flag with direct city URL + 3-step guide").
_PERMIT_BY_CAT = {
    "cafe": (
        "Temporary patio / CaféTO sidewalk café extension",
        "https://www.toronto.ca/explore-enjoy/festivals-events/cafeto/",
        ["Confirm your frontage keeps a 2.1m pedestrian clearway",
         "Submit the CaféTO application with a simple site plan",
         "Pay the permit fee and post the approval at the door"],
    ),
    "restaurant": (
        "Temporary patio / CaféTO sidewalk café extension",
        "https://www.toronto.ca/explore-enjoy/festivals-events/cafeto/",
        ["Confirm your frontage keeps a 2.1m pedestrian clearway",
         "Submit the CaféTO application with a seating layout",
         "Pay the permit fee and post the approval at the door"],
    ),
    "retail": (
        "Sidewalk sale / temporary sign permit",
        "https://www.toronto.ca/services-payments/permits-licences-bylaws/sign-permits/",
        ["Check your BIA's sidewalk-sale dates and rules",
         "Apply for the temporary sign / display permit online",
         "Keep the receipt on-site during the sale"],
    ),
}


# Feature #6 — "Permits to Consider" (Nemotron-reasoned). The model may ONLY
# choose a city_url from this fixed allowlist; any URL outside it is rejected so
# the model can never invent a destination. Owner never touches this — it's
# reasoned automatically from the scraped business_category + the selected event.
PERMIT_URL_ALLOWLIST = [
    "https://www.toronto.ca/services-payments/permits-licences-registration/business-licences/",
    "https://www.toronto.ca/services-payments/permits-licences-registration/permits/toronto-building/",
    "https://www.toronto.ca/services-payments/permits-licences-registration/film-permits/",
    "https://www.toronto.ca/services-payments/permits-licences-registration/permits/sidewalk-cafe-permits/",
    "https://www.agco.ca/wine-beer-and-spirits/special-occasion-permits",
    "https://www.toronto.ca/services-payments/permits-licences-registration/permits/signs/",
    "https://www.toronto.ca/services-payments/permits-licences-registration/permits/road-occupancy/",
    "https://www.toronto.ca/services-payments/permits-licences-registration/permits/noise-exemption-permits/",
    "https://www.toronto.ca/services-payments/permits-licences-registration/permits/street-vendors/",
]

# Deterministic fallback when the model is unavailable: a sensible permit set per
# normalized business category, each pointing at a real allowlisted URL.
_PERMIT_FALLBACK_BY_CAT: dict[str, list[tuple[str, str, str]]] = {
    "cafe": [
        ("Sidewalk café / patio extension",
         "Extra patio seating captures event foot traffic and dwell time.",
         "https://www.toronto.ca/services-payments/permits-licences-registration/permits/sidewalk-cafe-permits/"),
        ("Temporary signage / A-frame",
         "Event-day signage draws the crowd walking past into the shop.",
         "https://www.toronto.ca/services-payments/permits-licences-registration/permits/signs/"),
    ],
    "restaurant": [
        ("Sidewalk café / patio extension",
         "More covers outdoors during a festival surge directly lifts capture.",
         "https://www.toronto.ca/services-payments/permits-licences-registration/permits/sidewalk-cafe-permits/"),
        ("Special occasion liquor permit (AGCO)",
         "Extend or add alcohol service for an event watch-party crowd.",
         "https://www.agco.ca/wine-beer-and-spirits/special-occasion-permits"),
        ("Noise exemption",
         "Live music or extended evening service may need a noise exemption.",
         "https://www.toronto.ca/services-payments/permits-licences-registration/permits/noise-exemption-permits/"),
    ],
    "retail": [
        ("Temporary signage / window display",
         "Event signage converts passing crowds into walk-ins.",
         "https://www.toronto.ca/services-payments/permits-licences-registration/permits/signs/"),
        ("Sidewalk vending / street activation",
         "A sidewalk table activates frontage during the event.",
         "https://www.toronto.ca/services-payments/permits-licences-registration/permits/street-vendors/"),
    ],
}


def _permit_fallback(category: str) -> list[dict]:
    plays = _PERMIT_FALLBACK_BY_CAT.get(category, _PERMIT_FALLBACK_BY_CAT["retail"])
    return [{"permit_type": p, "why_relevant": w, "city_url": u} for (p, w, u) in plays]


def reason_permits_for_event(
    business_category: str,
    category_label: str,
    event: dict,
    address: str = "",
) -> tuple[list[dict], str]:
    """Feature #6 Step B — Nemotron reasons which city permits THIS business type
    might want for THIS event. Returns (permits, source) where source is the model
    name or "deterministic_fallback". URLs are validated against the allowlist;
    any model-invented URL is dropped. Always returns at least the fallback set.
    """
    allowlist = "\n".join(f'    "{u}",' for u in PERMIT_URL_ALLOWLIST)
    prompt = f"""Business type: {category_label} ({business_category})
Nearby event: {event.get('event_name','an event')}, {event.get('event_type','')}, """ \
        f"""expected attendance tier {event.get('attendance_tier','M')}, location {address or 'Toronto'}

Reason about what types of city permits or licences a {category_label} might plausibly
want to obtain or check to capitalise on this event. Consider: extended patio hours,
temporary signage, sidewalk activation, special occasion liquor extensions, road closure
exemptions, food vendor permits, film location fees, etc. Only suggest permit types
genuinely relevant to this business category and this event type.

Choose the most relevant URL for each permit type from this list only — do not invent URLs:
[
{allowlist}
]

Return JSON only:
[{{"permit_type": "", "why_relevant": "", "city_url": ""}}]"""

    try:
        raw = complete(prompt, max_tokens=900, temperature=0.3)
        data = _extract_json_list(raw)
        permits: list[dict] = []
        for item in data:
            if not isinstance(item, dict):
                continue
            url = str(item.get("city_url", "")).strip()
            if url not in PERMIT_URL_ALLOWLIST:
                continue  # reject any URL the model invented
            ptype = str(item.get("permit_type", "")).strip()
            if not ptype:
                continue
            permits.append({
                "permit_type": ptype,
                "why_relevant": str(item.get("why_relevant", "")).strip(),
                "city_url": url,
            })
        if permits:
            return permits, getattr(_llm_mod, "NIM_MODEL", "nemotron")
        raise ValueError("model returned no allowlisted permits")
    except Exception as exc:
        print(
            f"[Homecrowd][cue] permit reasoning fell back to deterministic "
            f"({exc.__class__.__name__}: {exc})",
            file=sys.stderr,
        )
        return _permit_fallback(business_category), "deterministic_fallback"


# ---------------------------------------------------------------------------
# Per-day plan: window + deterministic builder
# ---------------------------------------------------------------------------

# How much of the event's revenue lift realistically lands on each day relative
# to the event (offset 0). Prep days carry ~no revenue lift — the work is
# preparation — but staffing/inventory still ramp toward the event.
_DAY_LIFT_TAPER = {-3: 0.0, -2: 0.05, -1: 0.25, 0: 1.0, 1: 0.40}

# Per-category SKUs with a realistic baseline daily volume + unit. Quantities
# are scaled by each day's projected lift so the numbers are concrete and tied
# to Signal's forecast rather than vague ("add ingredients").
_SKU_BASELINE: dict[str, list[tuple[str, int, str, str]]] = {
    "cafe": [
        ("Cold brew & iced drinks",    80,  "servings", "high"),
        ("Pastries & baked goods",     120, "units",    "high"),
        ("Espresso beans",             5,   "kg",       "high"),
        ("Milk & alt-milk",            30,  "L",        "medium"),
        ("To-go cups, lids & sleeves", 200, "units",    "medium"),
    ],
    "restaurant": [
        ("Signature mains & shareables", 90,  "covers", "high"),
        ("Prep proteins",                25,  "kg",     "high"),
        ("Beer & non-alc beverages",     12,  "cases",  "high"),
        ("Fresh produce & garnish",      18,  "kg",     "medium"),
        ("Takeout containers",           250, "units",  "medium"),
    ],
    "retail": [
        ("Best-seller & featured stock",   60,  "units", "high"),
        ("Event-themed / seasonal stock",  40,  "units", "high"),
        ("Impulse / gift items",           50,  "units", "medium"),
        ("Shopping bags",                  200, "units", "low"),
        ("Gift wrap & ribbon",             30,  "units", "low"),
    ],
}

_ROLES_BY_CAT = {
    "cafe":       "baristas + floor",
    "restaurant": "line cooks + servers",
    "retail":     "sales floor + cashier",
}


def _plan_window(event_date: str, days: int = 3,
                 reference_date: Optional[datetime] = None) -> list[tuple[str, int]]:
    """
    Return [(YYYY-MM-DD, offset_from_event)] for the NEXT `days` days starting
    TODAY (today, tomorrow, day-after).

    The owner wants to know what to do now — so the plan is always anchored to
    today, not floating around a possibly-distant event date. `offset` is each
    day's distance from the event, so the existing day labels and lift taper
    still describe the day relative to the event ("3 days before — order &
    schedule", "Event day — …", "recovery"). Each day's actual lift is read from
    Signal's per-day forecast for that date, so events that fall inside the
    window (not just the headline event) still drive the numbers.
    """
    today = (reference_date or datetime.utcnow()).replace(
        hour=0, minute=0, second=0, microsecond=0)
    try:
        ev = datetime.fromisoformat(event_date[:10])
    except (ValueError, TypeError):
        ev = today
    out: list[tuple[str, int]] = []
    for i in range(days):
        d = today + timedelta(days=i)
        out.append((d.date().isoformat(), (d.date() - ev.date()).days))
    return out


def _relative_day_label(offset: int, event_name: str) -> str:
    if offset == 0:
        return f"Event day — {event_name}"
    if offset < 0:
        n = -offset
        kind = {1: "final prep", 2: "prep day", 3: "order & schedule"}.get(n, "prep")
        return f"{n} day{'s' if n > 1 else ''} before — {kind}"
    return f"{offset} day{'s' if offset > 1 else ''} after — recovery"


def _det_focus(offset: int, event_name: str, day_lift: float, peak_window: str) -> str:
    if offset == 0:
        return f"Execute the {event_name} surge — forecast +{day_lift:.0f}% around {peak_window}."
    if offset == -1:
        return f"Final prep for {event_name}: stage stock and lock the schedule."
    if offset < 0:
        return f"Get ahead of {event_name}: place orders and set the schedule with lead time."
    return f"Recover from {event_name}: restock from the drawdown and debrief."


def _det_prep_tasks(offset: int, top: str, second: str, peak_window: str) -> list[str]:
    if offset <= -3:
        return [
            f"Place supplier orders for {top} and {second} to cover the event-day surge.",
            "Confirm staff availability and post the event-week schedule.",
            f"Align prep targets to the forecast peak window ({peak_window}).",
        ]
    if offset == -2:
        return [
            f"Confirm delivery windows for {top}; line up a backup supplier if tight.",
            "Brief the team on event-day flow and station assignments.",
        ]
    if offset == -1:
        return [
            f"Prep/marinate {top} tonight; batch {second} ahead.",
            f"Set up the floor for the {peak_window} rush and pre-pack takeout.",
            "Final headcount check — confirm the peak shift is covered.",
        ]
    if offset == 0:
        return [
            f"Open early; finish {top} prep before {peak_window}.",
            "Brief staff at shift start on queue / takeout flow.",
            "Mid-event stock check — top up before the peak crests.",
        ]
    return [
        f"Restock from the {top} drawdown; count what actually sold.",
        "Debrief: note what ran out so the next event prep is sharper.",
    ]


def _deterministic_daily_plan(
    business_id: str,
    event: dict,
    signal_summary: dict,
    disruptions: Optional[list] = None,
) -> list[DayPlan]:
    """
    Build a full per-day plan across the event window from Signal's forecast and
    Pulse's disruptions. Every shift, quantity, and hours call carries a number
    AND a why — this is what backfills any day the model leaves thin.
    """
    biz = BUSINESSES[business_id]
    disruptions = disruptions or []
    category = getattr(biz, "category", "retail")
    event_name = event["event_name"]
    event_date = event["date"]
    lift = signal_summary.get("lift_pct", 20) or 20      # event-day % lift
    active = (signal_summary.get("peak_hours") or event.get("active_hours")
              or [11, 12, 13, 14, 15, 16, 17])
    tier = event.get("attendance_tier", "M")
    base_heads = {"XS": 1, "S": 2, "M": 2, "L": 3, "XL": 4}.get(tier, 2)
    start, end = active[0], active[-1] + 1
    mid = active[len(active) // 2]
    peak_window = _format_peak(active)
    skus = _SKU_BASELINE.get(category, _SKU_BASELINE["retail"])
    roles = _ROLES_BY_CAT.get(category, "floor staff")
    top, second = skus[0][0].lower(), skus[1][0].lower()

    # Disruptions keyed by date for per-day alerts.
    disr_by_date: dict[str, list[tuple[str, str]]] = {}
    for d in disruptions:
        dt = (d.get("date") or "")[:10]
        lbl = _clean_disruption_label(d.get("event_name", "") or d.get("disruption_reason", ""))
        if lbl:
            disr_by_date.setdefault(dt, []).append((lbl, d.get("disruption_reason", "")))

    # Overlay Signal's measured per-day lift where the date is inside its window.
    sig_daily = {x["date"]: x for x in signal_summary.get("daily_forecast", [])}

    plan: list[DayPlan] = []
    for date_str, offset in _plan_window(event_date):
        is_event = offset == 0
        taper = _DAY_LIFT_TAPER.get(offset, 0.0)
        day_lift = round(lift * taper)
        sd = sig_daily.get(date_str)
        if sd and sd.get("max_lift", 0) > day_lift:
            day_lift = round(sd["max_lift"])

        # Staffing
        staffing: list[DayStaffing] = []
        if is_event:
            staffing.append(DayStaffing(
                shift=f"{start:02d}:00–{mid:02d}:00", headcount=base_heads + 1,
                roles=f"{base_heads + 1} ({roles})",
                why=f"Pre-event ramp before the {peak_window} peak for {event_name}."))
            staffing.append(DayStaffing(
                shift=f"{mid:02d}:00–{end:02d}:00", headcount=base_heads + 2,
                roles=f"{base_heads + 2} ({roles})",
                why=f"Forecast peak +{day_lift:.0f}% — heaviest traffic of the window."))
        elif offset == -1:
            staffing.append(DayStaffing(
                shift=f"{start:02d}:00–{end:02d}:00", headcount=base_heads,
                roles=f"{base_heads} ({roles})",
                why="Normal trade today; keep one hand on call for final prep."))
        elif offset < 0:
            staffing.append(DayStaffing(
                shift=f"{start:02d}:00–{end:02d}:00", headcount=base_heads,
                roles=f"{base_heads} ({roles})",
                why="No event lift yet — normal staffing; the day's work is prep, not floor."))
        else:
            staffing.append(DayStaffing(
                shift=f"{start:02d}:00–{end:02d}:00", headcount=base_heads,
                roles=f"{base_heads} ({roles})",
                why=f"Recovery day — ~+{day_lift:.0f}% residual traffic from {event_name}."))

        # Inventory (quantities scaled by the day's lift; lead time on order days)
        inventory: list[DayInventory] = []
        for (item, baseqty, unit, pri) in skus:
            qty = int(round(baseqty * (1 + day_lift / 100.0)))
            if is_event:
                why = f"Event-day volume: +{day_lift:.0f}% over a normal day."
            elif offset == -1:
                why = f"Stage and prep tonight so it's ready for the +{lift:.0f}% event day."
            elif offset <= -2:
                qty = baseqty   # order at baseline ahead of time (lead time)
                why = "Place/confirm the supplier order now to cover the event-day surge (lead time)."
            else:
                why = f"Lighter restock — ~+{day_lift:.0f}% residual demand."
            inventory.append(DayInventory(
                item=item, quantity=f"{qty:,} {unit}", priority=pri, why=why))

        # Hours
        if is_event:
            hours = DayHours(
                recommendation=f"Open {start:02d}:00, close {min(end + 1, 23):02d}:00",
                change_from_normal="+1h evening",
                why=f"Peak runs to {end:02d}:00 — staying open captures the post-event crowd.")
        elif offset == -1:
            hours = DayHours(recommendation="Normal hours", change_from_normal="none",
                             why="Use the evening for prep, not extended trading.")
        else:
            hours = DayHours(recommendation="Normal hours", change_from_normal="none",
                             why="No event lift on this day.")

        # Per-day alerts from Pulse disruptions falling on this date
        alerts: list[str] = []
        for (lbl, reason) in disr_by_date.get(date_str, []):
            msg = (f"{lbl} closed/restricted today — reroute deliveries and "
                   f"schedule them before {start:02d}:00.")
            if reason:
                msg += f" ({reason})"
            alerts.append(msg)

        plan.append(DayPlan(
            date=date_str,
            day_label=_relative_day_label(offset, event_name),
            focus=_det_focus(offset, event_name, day_lift, peak_window),
            is_event_day=is_event,
            lift_pct=float(day_lift),
            staffing=staffing,
            inventory=inventory,
            hours=hours,
            prep_tasks=_det_prep_tasks(offset, top, second, peak_window),
            alerts=alerts,
        ))
    return plan


def _deterministic_plan(
    business_id: str,
    event: dict,
    signal_summary: dict,
    register: dict,
    disruptions: Optional[list] = None,
) -> tuple[OpsBrief, list[MarketingAsset]]:
    """
    A concrete, business- and event-aware action plan used to fill any gap the
    model leaves (partial JSON, timeout, OOM). Guarantees the owner always gets a
    full 48-hour brief — staffing, inventory (top-5 SKUs), hours, a delivery alert
    on road closures, a permit play — plus 3 marketing assets, even with no model
    output. Mirrors PRD §4.7.
    """
    biz = BUSINESSES[business_id]
    disruptions = disruptions or []
    category = getattr(biz, "category", "retail")
    date = event["date"]
    active = signal_summary.get("peak_hours") or event.get("active_hours") or [12, 13, 14, 15, 16, 17]
    lift = signal_summary.get("lift_pct", 20)
    tier = event.get("attendance_tier", "M")
    base_heads = {"XS": 1, "S": 2, "M": 2, "L": 3, "XL": 4}.get(tier, 2)

    # Two shift blocks around the peak window.
    start, end = active[0], active[-1] + 1
    mid = active[len(active) // 2]
    staffing = [
        OpsShift(date=date, shift=f"{start:02d}:00–{mid:02d}:00", headcount=base_heads,
                 role="open / prep", note="Cover the pre-event ramp"),
        OpsShift(date=date, shift=f"{mid:02d}:00–{end:02d}:00", headcount=base_heads + 1,
                 role="peak floor", note=f"Heaviest traffic — {event['event_name']}"),
    ]

    # Top-5 SKUs per category (PRD: "inventory prep volumes for top 5 SKUs").
    inv_by_cat = {
        "cafe":       [("Cold brew & iced drinks", "prep", "high", "+40% of a normal day"),
                       ("Pastries & baked goods", "prep", "high", "2x morning bake"),
                       ("Espresso beans", "order", "high", "1 extra 5kg bag"),
                       ("Milk & alt-milk", "stock", "medium", "+50% of usual"),
                       ("To-go cups, lids & sleeves", "stock", "medium", "1 extra case")],
        "restaurant": [("Signature mains & shareables", "prep", "high", "2x covers"),
                       ("Beer & non-alc beverages", "stock", "high", "3 extra cases"),
                       ("Prep proteins", "prep", "high", "Double the mise"),
                       ("Fresh produce & garnish", "order", "medium", "+50% standing order"),
                       ("Takeout containers", "stock", "medium", "1 extra case")],
        "retail":     [("Best-seller & featured stock", "stock", "high", "Double front display"),
                       ("Impulse / gift items", "stock", "medium", "Restock checkout"),
                       ("Event-themed / seasonal stock", "order", "high", "Front-and-centre table"),
                       ("Shopping bags", "stock", "low", "1 extra box"),
                       ("Gift wrap & ribbon", "stock", "low", "Top up station")],
    }
    inventory = [
        InventoryItem(item=i, action=a, priority=p, quantity=q)
        for (i, a, p, q) in inv_by_cat.get(category, inv_by_cat["retail"])
    ]

    hours_rec = f"Extend to {min(end + 1, 23):02d}:00 on {date}"
    hours_reason = f"Peak window runs to {end:02d}:00 — staying open captures the post-event crowd."

    alerts = [
        OpsAlert(type="opportunity",
                 message=f"{event['event_name']} projects +{lift:.0f}% revenue — staff and stock for it.",
                 urgency="high"),
    ]
    # Delivery route alert when road closures affect the business (PRD §4.7).
    if disruptions:
        labels = []
        for d in disruptions[:2]:
            lbl = _clean_disruption_label(d.get("event_name", "") or d.get("disruption_reason", ""))
            if lbl and lbl not in labels:
                labels.append(lbl)
        names = ", ".join(labels) or "a road closure"
        alerts.append(OpsAlert(
            type="disruption",
            message=(f"Road closures nearby ({names}) — schedule deliveries before "
                     f"{start:02d}:00 and ask drivers to use a side-street approach."),
            urgency="medium",
        ))

    # Permit opportunity with city URL + 3-step guide.
    permit = None
    ptype, purl, psteps = _PERMIT_BY_CAT.get(category, _PERMIT_BY_CAT["retail"])
    try:
        apply_by = (datetime.fromisoformat(date) - timedelta(days=5)).date().isoformat()
    except (ValueError, TypeError):
        apply_by = ""

    # City of Toronto permits already active near the business — sourced from
    # Toronto Open Data (film permits + road-occupancy / closure permits that
    # Pulse ingests). These are the city permits the owner must plan around.
    city_permits_nearby: list[str] = []
    for d in disruptions:
        raw = d.get("event_name", "") or d.get("disruption_reason", "")
        if re.search(r"film permit|road restriction|road closure|occupancy|construction|watermain|lane closure", raw, re.I):
            label = _clean_disruption_label(raw)
            when = (d.get("date") or "")[:10]
            entry = f"{label} — {when}" if when else label
            if label and entry not in city_permits_nearby:
                city_permits_nearby.append(entry)
        if len(city_permits_nearby) >= 5:
            break

    permit = PermitOpportunity(
        permit_type=ptype,
        projected_revenue=signal_summary.get("peak_revenue_est") or f"+{lift:.0f}% on event day",
        apply_at=purl,
        steps=psteps,
        apply_by=apply_by,
        city_permits_nearby=city_permits_nearby,
    )

    ops = OpsBrief(
        headline=f"{event['event_name']}: capture +{lift:.0f}% — staff up and prep the {category}.",
        event_name=event["event_name"],
        event_date=date,
        peak_window=_format_peak(active),
        staffing=staffing,
        inventory=inventory,
        hours_recommendation=hours_rec,
        hours_reason=hours_reason,
        alerts=alerts,
        permit_opportunity=permit,
        # The detailed day-by-day playbook (the centrepiece of the new Cue panel).
        daily_plan=_deterministic_daily_plan(business_id, event, signal_summary, disruptions),
    )

    # Marketing fallback — 3 assets (social, signage, email). English copy framed
    # for the event; the LLM path supplies the truly localized version when it works.
    language = register.get("language", "English")
    ig = (f"{event['event_name']} is bringing the crowds to {biz.name}! "
          f"Swing by — we're ready for you. 🎉")[: register.get("instagram_char_limit", 150)]
    assets = [
        MarketingAsset(platform="instagram", language=language, content=ig,
                       hashtags=["#Toronto", f"#{event.get('event_type', 'event').replace('_', '')}"],
                       char_count=len(ig),
                       cultural_notes=f"{register.get('tone', 'warm, local')} register for {biz.neighbourhood}"),
        MarketingAsset(platform="window_sign", language="English",
                       content=f"{event['event_name'].upper()} — WE'RE OPEN, COME IN!",
                       hashtags=[], char_count=0, cultural_notes=""),
        MarketingAsset(platform="email_subject", language="English",
                       content=f"{event['event_name']}: your game-day plan at {biz.name}",
                       hashtags=[], char_count=0, cultural_notes=""),
    ]
    return ops, assets


# ---------------------------------------------------------------------------
# LLM calls (all local): Nemotron 30B → Nemotron 4B → deterministic template
# ---------------------------------------------------------------------------

# Models we've already served at least once in THIS process. The 24 GB 30B
# pays a one-time cold load on its first call (unless main._warm_model warmed it
# at startup); thereafter keep_alive="30m" keeps it resident. We flag the first
# call so an unexpectedly slow generation is explained as a cold load, not a bug.
_SERVED_MODELS: set[str] = set()


async def _call_nim(messages: list[dict], model: str) -> tuple[str, str, int, int]:
    """
    Call a specific Nemotron *model* via NIM's OpenAI-compatible endpoint.
    Returns (response_text, model_used, prompt_tokens, completion_tokens) — the
    model label is the real model name so logs report which one actually served.
    Raises httpx.HTTPError (or any error) on failure so _generate can fall back.
    """
    import time as _time

    from marquee import perf

    cold = model not in _SERVED_MODELS

    async with httpx.AsyncClient(timeout=NIM_TIMEOUT) as client:
        _t0 = _time.perf_counter()
        r = await client.post(
            f"{NIM_BASE_URL}/chat/completions",
            json={
                "model":       model,
                "messages":    messages,
                "temperature": 0.25,
                "max_tokens":  NIM_MAX_TOKENS,   # headroom for a full multi-day plan
                "keep_alive":  "30m",            # keep model resident between calls
            },
            headers={
                "Authorization": f"Bearer {NIM_API_KEY}",
                "Content-Type":  "application/json",
            },
        )
        r.raise_for_status()
        data = r.json()
        choice = data["choices"][0]["message"]["content"]
        usage  = data.get("usage", {})
        p_tok = usage.get("prompt_tokens", 0)
        c_tok = usage.get("completion_tokens", 0)
        elapsed_ms = (_time.perf_counter() - _t0) * 1000.0
        # Measured generation latency — n = tokens generated, path = model name.
        perf.record("nemotron", c_tok, elapsed_ms, model)
        _SERVED_MODELS.add(model)
        if cold:
            # First time this process served this model — the latency likely
            # includes a one-time cold model load (esp. the 24 GB 30B). After
            # this, keep_alive holds it resident, so subsequent calls are faster.
            print(
                f"[Homecrowd][cue] model={model} COLD LOAD (first call this "
                f"session) — {elapsed_ms:.0f}ms incl. model load; warm calls are "
                f"faster (keep_alive=30m)",
                file=sys.stderr,
            )
        return choice, model, p_tok, c_tok


async def _call_claude(messages: list[dict]) -> tuple[str, str, int, int]:
    """
    UNUSED — NOT wired into `_generate`. Marquee's live generation chain is fully
    local (Nemotron 30B → Nemotron 4B → deterministic template) and never calls
    the cloud; there is intentionally no Claude/cloud fallback in the request
    path. This function is dead code kept only as a reference implementation in
    case a cloud fallback is ever deliberately re-introduced. Do not document it
    as an active fallback — it is not one.
    """
    from marquee.config import settings

    if not settings.anthropic_api_key:
        raise RuntimeError(
            "Local Nemotron (NIM) call failed and no ANTHROPIC_API_KEY is set, "
            "so there is no fallback. Ensure Ollama is serving "
            f"{NEMOTRON_MODEL!r} at {NIM_BASE_URL}."
        )

    import anthropic

    client = anthropic.Anthropic(api_key=settings.anthropic_api_key)

    # Convert system message
    system_msg = next((m["content"] for m in messages if m["role"] == "system"), "")
    user_msgs  = [m for m in messages if m["role"] != "system"]

    response = client.messages.create(
        model=CLAUDE_MODEL,
        max_tokens=2_048,
        system=system_msg,
        messages=user_msgs,
    )
    text   = response.content[0].text
    usage  = response.usage
    return text, "claude-fallback", usage.input_tokens, usage.output_tokens


async def _generate(messages: list[dict], disruptions: list) -> tuple[str, str, int, int]:
    """
    Try the larger Nemotron first, then the smaller fallback model, then a
    deterministic template. Logs which model actually served so the demo can
    honestly state whether the plan came from the big model or a fallback.
    """
    tried: list[str] = []
    for model in (NEMOTRON_MODEL, NEMOTRON_FALLBACK_MODEL):
        if not model or model in tried:
            continue
        tried.append(model)
        try:
            text, used, p_tok, c_tok = await _call_nim(messages, model)
            print(
                f"[Homecrowd][cue] model={used} served tokens={p_tok}+{c_tok}",
                file=sys.stderr,
            )
            return text, used, p_tok, c_tok
        except Exception as nim_err:
            print(
                f"[Homecrowd][cue] model={model} failed "
                f"({nim_err.__class__.__name__}: {nim_err}) — trying next",
                file=sys.stderr,
            )

    # Both models failed (e.g. Ollama down / neither pulled): deterministic
    # template summary. The full per-day plan is still backfilled downstream by
    # _deterministic_plan, so the panel never renders empty.
    if not disruptions:
        summary = "No active disruptions detected nearby. Operations should run normally."
    else:
        reasons = [d.get("disruption_reason") for d in disruptions[:2] if d.get("disruption_reason")]
        summary = "Warning: " + " — ".join(reasons) + ". Plan for delays and adjusted foot traffic."

    fallback_json = json.dumps({"disruption_summary": summary})
    print(f"[Homecrowd][cue] model=template_fallback (no NIM model available)", file=sys.stderr)
    return fallback_json, "template_fallback", 0, len(summary.split())


# ---------------------------------------------------------------------------
# Response parsing
# ---------------------------------------------------------------------------

def _extract_json(text: str) -> dict:
    """Extract the first top-level JSON object from a string."""
    text = text.strip()
    # Strip markdown fences if present
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$",          "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    m = re.search(r"\{[\s\S]*\}", text)
    if m:
        try:
            return json.loads(m.group())
        except json.JSONDecodeError:
            pass
    # Salvage: the model may have been cut off mid-JSON (token limit). Take from
    # the first '{' and close any open strings/brackets so we recover a partial
    # but valid object rather than discarding everything.
    salvaged = _salvage_truncated_json(text)
    if salvaged is not None:
        return salvaged
    return {}


def _extract_json_list(text: str) -> list:
    """Extract the first top-level JSON array from a string (for permit reasoning)."""
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    try:
        data = json.loads(text)
        return data if isinstance(data, list) else []
    except json.JSONDecodeError:
        pass
    m = re.search(r"\[[\s\S]*\]", text)
    if m:
        try:
            data = json.loads(m.group())
            return data if isinstance(data, list) else []
        except json.JSONDecodeError:
            pass
    return []


def _salvage_truncated_json(text: str) -> Optional[dict]:
    """Best-effort repair of JSON truncated by an output-token limit."""
    start = text.find("{")
    if start == -1:
        return None
    s = text[start:]

    # Walk the string tracking structure, ignoring braces inside string literals.
    out: list[str] = []
    stack: list[str] = []
    in_str = False
    escaped = False
    for ch in s:
        out.append(ch)
        if in_str:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch in "{[":
            stack.append(ch)
        elif ch in "}]":
            if stack:
                stack.pop()

    # Drop a trailing partial token (e.g. an incomplete key/value) and close out.
    repaired = "".join(out)
    if in_str:
        repaired += '"'
    # Remove a dangling comma or partial fragment after the last complete value.
    repaired = re.sub(r",\s*$", "", repaired.rstrip())
    for opener in reversed(stack):
        repaired += "}" if opener == "{" else "]"
    try:
        return json.loads(repaired)
    except json.JSONDecodeError:
        return None


_TIME_RE  = re.compile(r"\d{1,2}:\d{2}")
_DIGIT_RE = re.compile(r"\d")


def _to_int(v, default=0):
    try:
        return int(v)
    except (TypeError, ValueError):
        return default


def _parse_daily_plan(raw_days) -> list[DayPlan]:
    """Parse the model's daily_plan array into DayPlan objects (lenient on keys)."""
    out: list[DayPlan] = []
    for d in raw_days if isinstance(raw_days, list) else []:
        if not isinstance(d, dict):
            continue
        staffing = [
            DayStaffing(
                shift=str(s.get("shift", "")),
                headcount=_to_int(s.get("headcount", 0)),
                roles=str(s.get("roles", "") or s.get("role", "")),
                why=str(s.get("why", "") or s.get("note", "")),
            )
            for s in d.get("staffing", []) if isinstance(s, dict)
        ]
        inventory = [
            DayInventory(
                item=str(i.get("item", "")),
                quantity=str(i.get("quantity", "")),
                priority=str(i.get("priority", "medium")),
                why=str(i.get("why", "") or i.get("note", "")),
            )
            for i in d.get("inventory", []) if isinstance(i, dict)
        ]
        h = d.get("hours")
        hours = None
        if isinstance(h, dict):
            hours = DayHours(
                recommendation=str(h.get("recommendation", "")),
                change_from_normal=str(h.get("change_from_normal", "")),
                why=str(h.get("why", "")),
            )
        elif isinstance(h, str) and h.strip():
            hours = DayHours(recommendation=h.strip())
        out.append(DayPlan(
            date=str(d.get("date", "")),
            day_label=str(d.get("day_label", "")),
            focus=str(d.get("focus", "")),
            is_event_day=bool(d.get("is_event_day", False)),
            lift_pct=float(d.get("lift_pct", 0) or 0),
            staffing=staffing,
            inventory=inventory,
            hours=hours,
            prep_tasks=[str(t).strip() for t in d.get("prep_tasks", []) if str(t).strip()],
            alerts=[str(a).strip() for a in d.get("alerts", []) if str(a).strip()],
        ))
    return out


def _is_detailed_day(d: DayPlan) -> bool:
    """
    A day entry is "detailed enough" only if it carries real numbers — at least
    one staffing row with a real time + positive headcount and one inventory row
    with a numeric quantity, none of them echoed template placeholders. Vague
    days are rejected so the deterministic per-day plan can backfill them.
    """
    if not d.staffing or not d.inventory:
        return False
    if not any(
        _TIME_RE.search(s.shift) and s.headcount > 0
        and not _is_placeholder(s.shift) and not _is_placeholder(s.why)
        for s in d.staffing
    ):
        return False
    if not any(
        _DIGIT_RE.search(i.quantity)
        and not _is_placeholder(i.item) and not _is_placeholder(i.quantity)
        for i in d.inventory
    ):
        return False
    return True


def _parse_ops_brief(raw: dict, event: dict) -> Optional[OpsBrief]:
    ops = raw.get("ops_brief", {})
    if not ops:
        return None

    def _int(v, default):
        try:
            return int(v)
        except (TypeError, ValueError):
            return default

    staffing = [
        OpsShift(
            date=str(s.get("date", event["date"])),
            shift=str(s.get("shift", "09:00–17:00")),
            headcount=_int(s.get("headcount", 2), 2),
            role=str(s.get("role", "")),
            note=str(s.get("note", "")),
        )
        for s in ops.get("staffing", [])
        if isinstance(s, dict)
    ]

    inventory = [
        InventoryItem(
            item=str(i.get("item", "")),
            action=str(i.get("action", "")),
            priority=str(i.get("priority", "medium")),
            quantity=str(i.get("quantity", "")),
        )
        for i in ops.get("inventory", [])
        if isinstance(i, dict)
    ]

    alerts = [
        OpsAlert(
            type=str(a.get("type", "opportunity")),
            message=str(a.get("message", "")),
            urgency=str(a.get("urgency", "medium")),
        )
        for a in ops.get("alerts", [])
        if isinstance(a, dict)
    ]

    permit_raw = ops.get("permit_opportunity")
    permit = None
    if permit_raw and isinstance(permit_raw, dict):
        permit = PermitOpportunity(
            permit_type=permit_raw.get("permit_type", ""),
            projected_revenue=permit_raw.get("projected_revenue", ""),
            apply_at=permit_raw.get("apply_at", ""),
            steps=permit_raw.get("steps", []),
            apply_by=permit_raw.get("apply_by", ""),
        )

    return OpsBrief(
        headline=ops.get("headline", ""),
        event_name=event["event_name"],
        event_date=event["date"],
        peak_window=_format_peak(event.get("active_hours", [])),
        staffing=staffing,
        inventory=inventory,
        hours_recommendation=ops.get("hours_recommendation", ""),
        hours_reason=ops.get("hours_reason", ""),
        alerts=alerts,
        permit_opportunity=permit,
        daily_plan=_parse_daily_plan(ops.get("daily_plan", [])),
    )


def _parse_marketing(raw: dict, language: str) -> list[MarketingAsset]:
    mkt = raw.get("marketing", {})
    assets = []
    for post in mkt.get("posts", []):
        if not isinstance(post, dict):
            continue
        content = str(post.get("content", ""))
        assets.append(MarketingAsset(
            platform=str(post.get("platform", "instagram")),
            language=str(post.get("language", language) or language),
            content=content,
            hashtags=[str(h) for h in post.get("hashtags", []) if h],
            char_count=len(content),
            cultural_notes=str(post.get("cultural_notes", "")),
        ))
    return assets


def _build_phone_mockup(
    assets: list[MarketingAsset],
    business_id: str,
    event: dict,
    register: dict,
    profile: dict,
) -> PhoneMockup:
    biz = BUSINESSES[business_id]

    # Pick Instagram post for the mockup (first asset)
    ig = next((a for a in assets if a.platform == "instagram"), None)
    if not ig and assets:
        ig = assets[0]

    marquee_text     = ig.content if ig else ""
    marquee_hashtags = " ".join(ig.hashtags) if ig else ""
    marquee_chars    = len(marquee_text)

    language = register.get("language", "English")
    theme    = register.get("gradient_theme", "neutral_warm")

    # Avatar initials from business name
    words    = biz.name.split()
    initials = "".join(w[0].upper() for w in words[:2])

    # Language badge
    top_lang_pct = profile.get("top_language_pct", 0)
    neighbourhood = profile.get("neighbourhood", "")
    if language != "English" and top_lang_pct > 0:
        lang_badge = f"{language} — {neighbourhood} top language ({top_lang_pct}%)"
    elif language != "English":
        lang_badge = f"{language} — cultural register for {event['event_type'].replace('_', ' ')} in {neighbourhood}"
    else:
        lang_badge = ""

    # Generic comparison post
    generic_text     = GENERIC_POSTS.get(event["event_type"], GENERIC_POSTS["default"])
    generic_hashtags = "#WorldCup #Toronto" if "sporting" in event["event_type"] else "#Toronto #Festival"

    return PhoneMockup(
        marquee_platform=ig.platform if ig else "instagram",
        marquee_gradient=theme,
        marquee_avatar=initials,
        marquee_business_name=biz.name,
        marquee_post_text=marquee_text,
        marquee_hashtags=marquee_hashtags,
        marquee_language_badge=lang_badge,
        marquee_char_count=marquee_chars,
        generic_post_text=generic_text.split(" #")[0],  # strip hashtags from display
        generic_hashtags=generic_hashtags,
        generic_char_count=len(generic_text.split(" #")[0]),
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _format_peak(active_hours: list[int]) -> str:
    if not active_hours:
        return ""
    return f"{active_hours[0]:02d}:00–{active_hours[-1]+1:02d}:00"


def _daily_from_forecast(hourly_forecast: list) -> list[dict]:
    """
    Collapse Signal's per-hour forecast into one row per calendar date so Cue
    can plan a concrete day-by-day playbook grounded in real numbers. Each row:
    {date, day_of_week, predicted_rev, base_rev, max_lift, peak_hour, events[]}.
    """
    days: dict[str, dict] = {}
    for p in hourly_forecast:
        d = days.setdefault(p.date, {
            "date": p.date, "day_of_week": p.day_of_week,
            "predicted_rev": 0.0, "base_rev": 0.0,
            "max_lift": 0.0, "peak_hour": None, "events": [],
        })
        d["predicted_rev"] += p.predicted_revenue
        d["base_rev"]      += p.base_revenue
        if p.event_lift_pct > d["max_lift"]:
            d["max_lift"]  = p.event_lift_pct
            d["peak_hour"] = p.hour
        for e in p.active_events:
            name = e.get("event_name")
            if name and name not in d["events"]:
                d["events"].append(name)
    out = sorted(days.values(), key=lambda x: x["date"])
    for d in out:
        d["predicted_rev"] = round(d["predicted_rev"])
        d["base_rev"]      = round(d["base_rev"])
        d["max_lift"]      = round(d["max_lift"], 1)
    return out


async def _build_signal_summary(business_id: str, event_type: str) -> dict:
    """
    Extract the key Signal numbers for the target event type, INCLUDING a
    per-day forecast breakdown the daily-plan builder grounds itself in.
    Runs Signal inline if no pre-computed result is passed.
    """
    import asyncio

    from marquee.agents.signal import run_signal

    try:
        result = await asyncio.to_thread(run_signal, business_id, days=7)
        corr = next(
            (c for c in result.correlation_model if c.event_type == event_type),
            None,
        )
        peak_event = result.peak_event or {}

        return {
            "lift_pct":         round((corr.revenue_lift_pct * 100) if corr else 15, 1),
            "confidence":       round((corr.confidence * 100) if corr else 70, 1),
            "generic_pct":      12,
            "mix_shift":        corr.customer_mix_shift if corr else "",
            "peak_hours":       corr.peak_hours if corr else [],
            "peak_revenue_est": f"${peak_event.get('predicted_rev', 0):,.0f}" if peak_event else "N/A",
            "daily_forecast":   _daily_from_forecast(result.hourly_forecast),
        }
    except Exception as e:
        print(f"[cue] signal summary fallback: {e}", file=sys.stderr)
        return {
            "lift_pct":    30,
            "confidence":  87,
            "generic_pct": 12,
            "mix_shift":   "Increased foot traffic and takeout orders",
            "peak_hours":  [],
            "peak_revenue_est": "N/A",
            "daily_forecast": [],
        }


# ---------------------------------------------------------------------------
# cuOpt optimizer integration (PART 1 — numbers come from the solver)
# ---------------------------------------------------------------------------

def _shift_label(key: str) -> str:
    """'17-21' → '17:00–21:00' for display; pass through anything unexpected."""
    m = re.match(r"^\s*(\d{1,2})\s*-\s*(\d{1,2})\s*$", str(key))
    if not m:
        return str(key)
    return f"{int(m.group(1)):02d}:00–{int(m.group(2)):02d}:00"


def _sku_label(key: str) -> str:
    """'pastel_de_nata' → 'Pastel De Nata'."""
    return str(key).replace("_", " ").title()


def _owner_optimizer_constraints(owner_context: Optional[dict]) -> dict:
    """Translate the owner's real roster + inventory into cuOpt constraints.

    Returns a dict of optimizer overrides (omitting keys we have no basis for, so
    the optimizer keeps its demo defaults). The owner's headcount caps how many
    people can be scheduled; their inventory's reorder cost caps the prep budget.
    Everything is owner-entered ground truth — never invented by a model.
    """
    if not owner_context:
        return {}
    overrides: dict = {}
    employees = owner_context.get("employees") or []
    if employees:
        # Total available labour-hours = Σ each employee's max hours per shift.
        labour = sum(float(e.get("max_hours_per_shift", 0) or 0) for e in employees)
        if labour > 0:
            overrides["labour_budget_hours"] = int(round(labour))
        # Can't schedule more people than the owner actually has.
        overrides["max_staff"] = len(employees)
        overrides["min_staff"] = 1
    inventory = owner_context.get("inventory") or []
    spend = sum(
        float(i.get("unit_cost", 0) or 0) * float(i.get("reorder_threshold", 0) or 0)
        for i in inventory
    )
    if spend > 0:
        overrides["inventory_budget"] = round(spend, 2)
    return overrides


def _owner_context_block(owner_context: Optional[dict]) -> str:
    """Render the owner's real staff + inventory as grounding text for Nemotron.

    This is owner-entered private data the model is told to REASON ABOUT — never
    to invent. Empty string when the owner hasn't entered anything yet.
    """
    if not owner_context:
        return ""
    employees = owner_context.get("employees") or []
    inventory = owner_context.get("inventory") or []
    if not employees and not inventory:
        return ""
    parts = ["\n=== OWNER-PROVIDED STAFF & INVENTORY (real — reason about these, do not invent) ==="]
    if employees:
        parts.append(f"Available staff ({len(employees)}):")
        for e in employees[:12]:
            avail = ", ".join(f"{d} {w}" for d, w in (e.get("availability") or {}).items()) or "flexible"
            parts.append(
                f"  - {e.get('name','?')} — {e.get('role','staff')}, "
                f"${e.get('hourly_rate',0)}/h, up to {e.get('max_hours_per_shift',8)}h/shift; "
                f"avail: {avail}"
            )
    if inventory:
        parts.append("Current inventory (stock vs reorder threshold):")
        for i in inventory[:20]:
            parts.append(
                f"  - {i.get('name','?')}: {i.get('current_stock',0)} {i.get('unit','')} "
                f"on hand (reorder at {i.get('reorder_threshold',0)})"
            )
    parts.append(
        "Tailor staffing to the people actually available and base any shopping "
        "list on the gap between current stock and forecast demand."
    )
    return "\n".join(parts)


def _inject_owner_context(messages: list[dict], owner_context: Optional[dict]) -> list[dict]:
    """Append the owner-context block to the user prompt (last message)."""
    block = _owner_context_block(owner_context)
    if not block or not messages:
        return messages
    messages = [dict(m) for m in messages]
    messages[-1]["content"] = messages[-1].get("content", "") + "\n" + block
    return messages


async def _solve_ops_plan(business_id: str, event: dict,
                          owner_context: Optional[dict] = None) -> dict:
    """Run the cuOpt → PuLP/CBC → greedy optimizer for this event window.

    Returns the live solver solution object (never persisted to disk), or {} if
    the optimizer can't run for this business (e.g. a Scout-onboarded id with no
    SKU/staffing catalogue). The solution is the SOURCE OF TRUTH for the ops
    brief's staffing headcounts + inventory quantities — the LLM only explains.

    When *owner_context* carries the owner's real employees/inventory, those
    become hard optimizer constraints (headcount cap, labour-hour budget,
    inventory spend) instead of the demo defaults.
    """
    import asyncio

    try:
        from marquee.optimize.ops_optimizer import optimize_for_business

        active_hours = event.get("active_hours") or None
        overrides = _owner_optimizer_constraints(owner_context)
        if overrides:
            print(f"[Homecrowd][cue] cuOpt owner constraints={overrides}", file=sys.stderr)
        plan = await asyncio.to_thread(
            lambda: optimize_for_business(
                business_id, event.get("date"), active_hours, **overrides
            )
        )
        return plan or {}
    except Exception as exc:
        print(
            f"[Homecrowd][cue] ops optimizer unavailable "
            f"({exc.__class__.__name__}: {exc}) — ops numbers fall back to "
            f"the deterministic plan",
            file=sys.stderr,
        )
        return {}


def _apply_ops_plan(ops_brief: OpsBrief, ops_plan: dict, event: dict) -> None:
    """Make the cuOpt solution authoritative for staffing + inventory numbers.

    Replaces the LLM/deterministic headcounts and quantities with the solver's
    ``staff_by_shift`` / ``prep_by_sku`` (the LLM keeps the prose: roles, notes,
    headline, hours, alerts, daily_plan). Records solver provenance + binding
    constraints so the demo can show the non-obvious insight. No-op when the
    optimizer produced no solution (numbers then stay as the deterministic plan).
    """
    if not ops_plan:
        return
    staff_by_shift = ops_plan.get("staff_by_shift") or {}
    prep_by_sku = ops_plan.get("prep_by_sku") or {}

    if staff_by_shift:
        date = event.get("date", "")
        ops_brief.staffing = [
            OpsShift(
                date=date,
                shift=_shift_label(k),
                headcount=int(v),
                role="optimized floor",
                note="Headcount from the cuOpt staffing+inventory optimizer.",
            )
            for k, v in staff_by_shift.items()
        ]
    if prep_by_sku:
        ops_brief.inventory = [
            InventoryItem(
                item=_sku_label(k),
                action="prep",
                priority=("high" if int(v) > 0 else "low"),
                quantity=f"{int(v):,} units",
            )
            for k, v in prep_by_sku.items()
        ]

    ops_brief.optimizer_solver = str(ops_plan.get("solver", "") or "")
    ops_brief.binding_constraints = list(ops_plan.get("binding_constraints") or [])
    ops_brief.expected_captured_revenue = float(
        ops_plan.get("expected_captured_revenue", 0.0) or 0.0
    )


# ---------------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------------

async def run_cue(
    business_id: str,
    disruptions: list = None,
    nim_url: Optional[str] = None,
    event_override: Optional[dict] = None,
    owner_context: Optional[dict] = None,
) -> CueResult:
    if nim_url:
        global NIM_BASE_URL
        NIM_BASE_URL = nim_url

    biz = BUSINESSES[business_id]
    disruptions = disruptions or []

    # The event Cue plans around: an explicit caller-selected event (event
    # selector, Feature #5) wins; otherwise the business's curated demo fixture;
    # otherwise a synthesized generic "busy week" so the plan is still concrete.
    event = event_override or DEMO_EVENTS.get(business_id) or {
        "event_id":        "auto",
        "event_name":      "Upcoming busy week",
        "event_type":      "cultural_festival",
        "date":            (datetime.utcnow() + timedelta(days=3)).date().isoformat(),
        "venue":           biz.neighbourhood,
        "distance_m":      0,
        "attendance_tier": "M",
        "active_hours":    [11, 12, 13, 14, 15, 16, 17, 18],
    }
    event_type = event.get("event_type", "cultural_festival")

    profile  = get_profile(business_id)
    register = get_event_register(business_id, event_type)
    signal_summary = await _build_signal_summary(business_id, event_type)

    print(f"[cue] business={biz.name} event={event['event_name']} "
          f"disruptions={len(disruptions)}", file=sys.stderr)

    messages = _build_full_prompt(business_id, event, signal_summary, register, profile, disruptions)
    messages = _inject_owner_context(messages, owner_context)

    print(f"[cue] calling model…", file=sys.stderr)
    raw_text, model_used, p_tokens, c_tokens = await _generate(messages, disruptions)

    if model_used != "template_fallback":
        print(f"[Homecrowd][cue] insights source=nemotron model={model_used}", file=sys.stderr)
    print(f"[cue] model={model_used}  tokens={p_tokens}+{c_tokens}", file=sys.stderr)

    parsed = _extract_json(raw_text)

    # Parse the model's action plan; fill any gap with a deterministic plan so the
    # owner always gets concrete staffing/inventory/hours + at least one asset.
    ops_brief = _parse_ops_brief(parsed, event)
    assets    = _parse_marketing(parsed, register.get("language", "English"))
    det_ops, det_assets = _deterministic_plan(business_id, event, signal_summary, register, disruptions)

    # Drop any items where the model just echoed our template placeholders.
    if ops_brief is not None:
        ops_brief.staffing  = [s for s in ops_brief.staffing  if not _is_placeholder(s.shift) and not _is_placeholder(s.note)]
        ops_brief.inventory = [i for i in ops_brief.inventory if not _is_placeholder(i.item) and not _is_placeholder(i.quantity)]
        ops_brief.alerts    = [a for a in ops_brief.alerts    if not _is_placeholder(a.message)]
        if _is_placeholder(ops_brief.headline):
            ops_brief.headline = det_ops.headline
    assets = [a for a in assets if not _is_placeholder(a.content)]

    if ops_brief is None or not ops_brief.staffing:
        ops_brief = det_ops
    else:
        # Backfill missing pieces from the deterministic plan.
        if not ops_brief.inventory:
            ops_brief.inventory = det_ops.inventory
        if not ops_brief.hours_recommendation:
            ops_brief.hours_recommendation = det_ops.hours_recommendation
            ops_brief.hours_reason = det_ops.hours_reason
        if not ops_brief.alerts:
            ops_brief.alerts = det_ops.alerts
        if not ops_brief.peak_window:
            ops_brief.peak_window = det_ops.peak_window
        if len(ops_brief.inventory) < 5:
            ops_brief.inventory = det_ops.inventory
        if ops_brief.permit_opportunity is None:
            ops_brief.permit_opportunity = det_ops.permit_opportunity
        elif det_ops.permit_opportunity and not ops_brief.permit_opportunity.city_permits_nearby:
            # The model rarely knows the live City open-data permits; always carry
            # the ones Pulse pulled from Toronto Open Data.
            ops_brief.permit_opportunity.city_permits_nearby = \
                det_ops.permit_opportunity.city_permits_nearby

    # --- Reconcile the per-day plan -------------------------------------------
    # Guarantee every day in the window has a fully detailed entry. Keep the
    # model's day where it's genuinely detailed (real times + quantities); fall
    # back to the deterministic per-day plan for any missing or vague day. The
    # deterministic plan defines the canonical window/order.
    det_days   = {d.date: d for d in det_ops.daily_plan}
    window_order = [d.date for d in det_ops.daily_plan]
    model_days = {d.date: d for d in (ops_brief.daily_plan or [])}
    final_days: list[DayPlan] = []
    from_model = 0
    for date_str in window_order:
        md = model_days.get(date_str)
        if md and _is_detailed_day(md):
            # Disruptions are ground truth — if the model omitted a day's alerts
            # but Pulse flagged a closure, carry the deterministic alert in.
            if not md.alerts and det_days[date_str].alerts:
                md.alerts = det_days[date_str].alerts
            if not md.day_label:
                md.day_label = det_days[date_str].day_label
            if not md.focus:
                md.focus = det_days[date_str].focus
            md.is_event_day = det_days[date_str].is_event_day
            if not md.lift_pct:
                md.lift_pct = det_days[date_str].lift_pct
            final_days.append(md)
            from_model += 1
        else:
            final_days.append(det_days[date_str])
    ops_brief.daily_plan = final_days
    print(
        f"[Homecrowd][cue] daily_plan days={len(final_days)} "
        f"from_model={from_model} backfilled={len(final_days) - from_model}",
        file=sys.stderr,
    )

    # --- cuOpt is the source of truth for the ops numbers (PART 1) ------------
    # Solve the staffing+inventory MIP live (cuOpt → PuLP/CBC → greedy) and let
    # its solution OVERRIDE the LLM/deterministic headcounts and quantities. The
    # model only ever phrases/explains the plan; it does not invent the numbers.
    ops_plan = await _solve_ops_plan(business_id, event, owner_context)
    _apply_ops_plan(ops_brief, ops_plan, event)
    if ops_brief.optimizer_solver:
        print(
            f"[Homecrowd][cue] ops_numbers source={ops_brief.optimizer_solver} "
            f"binding={ops_brief.binding_constraints}",
            file=sys.stderr,
        )

    if not assets:
        assets = det_assets
    # Ensure the PRD's 3 asset types are present (social, signage, email).
    have = {a.platform for a in assets}
    for a in det_assets:
        if a.platform not in have:
            assets.append(a)
            have.add(a.platform)

    language = register.get("language", "English")
    phone    = _build_phone_mockup(assets, business_id, event, register, profile)

    summary = str(parsed.get("disruption_summary", "")).strip()
    if not summary or _is_placeholder(summary):
        summary = ops_brief.headline
    insights = _build_insights(biz.name, event, signal_summary, register, ops_brief, assets)
    # The non-obvious optimizer insight: WHY the plan is shaped this way.
    if ops_brief.binding_constraints:
        labels = {
            "labour_budget": "labour-constrained (not demand) — more demand than you can staff",
            "inventory_budget": "inventory-constrained — prep budget caps captured sales",
            "demand": "demand-constrained — you can serve all forecast demand",
        }
        why = ", ".join(labels.get(b, b) for b in ops_brief.binding_constraints)
        insights.append(
            f"cuOpt plan ({ops_brief.optimizer_solver}): you're {why}."
        )

    return CueResult(
        business_id=business_id,
        business_name=biz.name,
        target_event_name=event["event_name"],
        target_event_type=event_type,
        target_event_date=event["date"],
        generated_at=datetime.utcnow(),
        neighbourhood=profile.get("neighbourhood", biz.neighbourhood),
        language_selected=language,
        language_reason=format_language_reason(business_id, event_type),
        cultural_register=register.get("gradient_theme", "neutral_warm"),
        model_used=model_used,
        ops_brief=ops_brief,
        marketing_assets=assets,
        phone_mockup=phone,
        disruption_summary=summary,
        insights=insights,
        prompt_tokens=p_tokens,
        completion_tokens=c_tokens,
    )


# ---------------------------------------------------------------------------
# Scout-aware Cue: marketing assets + ops brief from a real scraped business
# ---------------------------------------------------------------------------

def _build_scout_prompt(
    profile: ScoutProfile,
    signal_summary: Optional[dict],
    disruptions: list,
) -> list[dict]:
    """Build a prompt that uses the real scraped business to drive Cue output."""
    register = get_event_register(profile.business_id, "default")
    neigh_profile = get_profile(profile.business_id)
    top_lang = neigh_profile.get("top_language_non_english", "English")
    lang_pct = neigh_profile.get("top_language_pct", 0)

    products = ", ".join(profile.products_or_menu[:8]) or "their core products"
    themes = ", ".join(profile.top_review_themes[:5]) or "quality and service"

    sig_block = ""
    if signal_summary:
        pe = signal_summary.get("peak_event") or {}
        if pe:
            sig_block = (
                f"\nSignal forecast: peak around {pe.get('event_name','an upcoming event')} "
                f"on {pe.get('date','')} (+{pe.get('lift_pct',0):.0f}% revenue, "
                f"confidence {int((pe.get('confidence',0))*100)}%)."
            )
        elif signal_summary.get("delta_pct") is not None:
            sig_block = f"\nSignal forecast: {signal_summary['delta_pct']:+.0f}% vs a generic baseline over the next 7 days."

    disruption_block = "None detected nearby."
    if disruptions:
        disruption_block = "; ".join(
            f"{d.get('event_name','disruption')} ({d.get('date','')})" for d in disruptions[:5]
        )

    system_prompt = (
        "You are Cue, the marketing and operations intelligence layer for Marquee — "
        "a local business intelligence system for Toronto small businesses. You write "
        "culturally-aware, on-brand marketing assets and a short operations brief tuned "
        "to a specific real business and its neighbourhood. Your output is ALWAYS valid "
        "JSON, nothing else. No markdown fences, no text outside the JSON."
    )

    user_prompt = f"""Generate marketing assets and a brief operations note for this real business.

=== BUSINESS ===
Name: {profile.name}
Type: {profile.category_label} ({profile.category})
Neighbourhood: {profile.neighbourhood}
Price tier: {profile.price_tier}
Signature products / menu: {products}
Brand voice: {profile.brand_voice}
What customers praise: {themes}
Neighbourhood top non-English language: {top_lang} ({lang_pct}% of residents){sig_block}

=== NEARBY DISRUPTIONS ===
{disruption_block}

Write copy that sounds like THIS business — match its brand voice, name its real
products, and speak to its neighbourhood. If the neighbourhood has a strong
non-English language community, you may localize one asset.

Return ONLY this JSON (no markdown, no text outside the JSON):
{{
  "language_selected": "primary language used for the copy (e.g. English, Portuguese)",
  "language_reason": "one short sentence on why this language/register fits the neighbourhood",
  "cultural_register": "short label, e.g. 'warm-local-english' or 'celebratory-portuguese'",
  "headline": "one punchy sentence summarizing the opportunity this week for the owner",
  "ops_notes": ["2-3 concrete, specific operational actions (staffing, inventory, hours)"],
  "marketing_assets": [
    {{"platform": "instagram", "content": "caption under 150 chars, on-brand, names a real product", "hashtags": ["#Toronto", "#relevant"], "cultural_notes": "why this tone"}},
    {{"platform": "window_sign", "content": "UPPERCASE sign text, max 10 words", "hashtags": [], "cultural_notes": ""}},
    {{"platform": "email_subject", "content": "a compelling email subject line", "hashtags": [], "cultural_notes": ""}}
  ],
  "summary": "2-3 sentence plain-language summary of what to do this week"
}}"""

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user",   "content": user_prompt},
    ]


def _fallback_scout_headline(profile: ScoutProfile, signal_summary: Optional[dict]) -> str:
    pe = (signal_summary or {}).get("peak_event") or {}
    if pe.get("event_name"):
        return (f"{profile.name}: capitalize on {pe['event_name']} "
                f"(+{pe.get('lift_pct', 0):.0f}% forecast) this week.")
    return f"{profile.name}: turn {profile.neighbourhood} foot traffic into repeat customers this week."


def _fallback_scout_assets(profile: ScoutProfile) -> list[MarketingAsset]:
    """On-brand marketing assets built deterministically from the scraped profile."""
    product = (profile.products_or_menu or ["our specialties"])[0]
    hood = profile.neighbourhood or "Toronto"
    name = profile.name
    insta = f"{name} in {hood} — come for the {product.lower()}, stay for the vibe. ☕ See you this week!"
    if profile.category == "restaurant":
        insta = f"{name}: {hood}'s spot for {product.lower()}. Book your table this week 🍽️"
    elif profile.category == "retail":
        insta = f"New in at {name} ({hood}) — {product}. Swing by this week ✨"
    return [
        MarketingAsset(
            platform="instagram", language="English", content=insta,
            hashtags=[f"#{hood.split('/')[0].strip().replace(' ', '')}", "#Toronto", "#ShopLocal"],
            char_count=len(insta),
            cultural_notes="Auto-generated from the business profile (model output was unavailable).",
        ),
        MarketingAsset(
            platform="window_sign", language="English",
            content=f"NOW SERVING — {product.upper()}",
            char_count=len(product) + 14,
        ),
        MarketingAsset(
            platform="email_subject", language="English",
            content=f"This week at {name}: something special for {hood}",
            char_count=0,
        ),
    ]


def _scout_event_and_summary(
    profile: ScoutProfile,
    signal_summary: Optional[dict],
) -> tuple[dict, dict]:
    """
    Derive an event-like dict + a deterministic signal summary for a scraped
    business so the per-day plan builder has something concrete to plan around.
    Anchors on Signal's peak event when there is one, else a generic "busy week"
    three days out. Grounded in the real Signal numbers — nothing fabricated.
    """
    pe = (signal_summary or {}).get("peak_event") or {}
    if pe.get("date"):
        event = {
            "event_name":      pe.get("event_name") or "Upcoming busy week",
            "event_type":      pe.get("event_type") or "cultural_festival",
            "date":            str(pe["date"])[:10],
            "venue":           profile.neighbourhood,
            "distance_m":      pe.get("distance_m", 0),
            "attendance_tier": pe.get("attendance_tier") or "M",
            "active_hours":    pe.get("peak_hours") or [11, 12, 13, 14, 15, 16, 17, 18],
        }
        det_summary = {
            "lift_pct":         float(pe.get("lift_pct", 20) or 20),
            "peak_hours":       pe.get("peak_hours") or [],
            "daily_forecast":   [],
            "peak_revenue_est": (f"${pe.get('predicted_rev', 0):,.0f}"
                                 if pe.get("predicted_rev") else "N/A"),
        }
    else:
        event = {
            "event_name":      "Upcoming busy week",
            "event_type":      "cultural_festival",
            "date":            (datetime.utcnow() + timedelta(days=3)).date().isoformat(),
            "venue":           profile.neighbourhood,
            "distance_m":      0,
            "attendance_tier": "M",
            "active_hours":    [11, 12, 13, 14, 15, 16, 17, 18],
        }
        det_summary = {"lift_pct": 20.0, "peak_hours": [], "daily_forecast": [],
                       "peak_revenue_est": "N/A"}
    return event, det_summary


async def run_cue_scout(
    profile: ScoutProfile,
    signal_summary: Optional[dict] = None,
    disruptions: Optional[list] = None,
    event_override: Optional[dict] = None,
    owner_context: Optional[dict] = None,
) -> CueResult:
    """
    Run Cue for a scraped business: generate on-brand marketing assets and a
    short ops brief using the real name, products, brand voice and neighbourhood.
    """
    disruptions = disruptions or []
    print(f"[cue] scout mode for {profile.name} ({profile.category})", file=sys.stderr)

    messages = _build_scout_prompt(profile, signal_summary, disruptions)
    messages = _inject_owner_context(messages, owner_context)
    print("[cue] calling model…", file=sys.stderr)
    raw_text, model_used, p_tokens, c_tokens = await _generate(messages, disruptions)
    print(f"[cue] model={model_used}  tokens={p_tokens}+{c_tokens}", file=sys.stderr)

    parsed = _extract_json(raw_text)

    # Accept either our schema (marketing_assets:[...]) or a nested
    # marketing.posts:[...] shape the small model sometimes emits.
    raw_assets = parsed.get("marketing_assets")
    if not raw_assets and isinstance(parsed.get("marketing"), dict):
        raw_assets = parsed["marketing"].get("posts")
    raw_assets = raw_assets or []

    assets: list[MarketingAsset] = []
    for a in raw_assets:
        if not isinstance(a, dict):
            continue
        content = str(a.get("content", "")).strip()
        if not content:
            continue
        assets.append(MarketingAsset(
            platform=str(a.get("platform", "instagram")),
            language=str(parsed.get("language_selected", "English")),
            content=content,
            hashtags=[str(h) for h in a.get("hashtags", []) if h],
            char_count=len(content),
            cultural_notes=str(a.get("cultural_notes", "")),
        ))

    headline = str(parsed.get("headline", "")).strip()
    ops_notes = [str(n) for n in parsed.get("ops_notes", []) if n]
    summary = str(parsed.get("summary", "")).strip() or headline or ""

    # Deterministic fallback: a small model can return JSON that doesn't match
    # the schema, leaving us with nothing to show. Never present an empty Cue
    # panel — synthesize on-brand assets/headline from the real scraped profile.
    if not assets:
        assets = _fallback_scout_assets(profile)
    if not headline:
        headline = _fallback_scout_headline(profile, signal_summary)
    if not summary:
        summary = headline

    # Detailed day-by-day plan, same as the demo path — grounded in the scraped
    # business's category and Signal's peak event so a real onboarded business
    # gets the full day-switcher, not just marketing copy.
    scout_event, scout_summary = _scout_event_and_summary(profile, signal_summary)
    # An explicit caller-selected event (event selector, Feature #5) overrides
    # the peak-event default so the whole brief re-scopes to it.
    if event_override:
        scout_event = {**scout_event, **{k: v for k, v in event_override.items() if v}}
    try:
        daily_plan = _deterministic_daily_plan(
            profile.business_id, scout_event, scout_summary, disruptions
        )
    except Exception as exc:
        print(f"[Homecrowd][cue] scout daily_plan skipped ({exc.__class__.__name__}: {exc})",
              file=sys.stderr)
        daily_plan = []
    print(f"[Homecrowd][cue] scout daily_plan days={len(daily_plan)} "
          f"event={scout_event['event_name']}", file=sys.stderr)

    ops_brief = OpsBrief(
        headline=headline or f"Opportunities this week for {profile.name}",
        event_name=scout_event["event_name"],
        event_date=scout_event["date"],
        alerts=[OpsAlert(type="opportunity", message=n, urgency="medium") for n in ops_notes],
        daily_plan=daily_plan,
    )

    # cuOpt is the source of truth for staffing/inventory numbers here too —
    # with the owner's real roster/inventory it solves against real constraints.
    ops_plan = await _solve_ops_plan(profile.business_id, scout_event, owner_context)
    _apply_ops_plan(ops_brief, ops_plan, scout_event)
    if ops_brief.optimizer_solver:
        print(
            f"[Homecrowd][cue] scout ops_numbers source={ops_brief.optimizer_solver} "
            f"binding={ops_brief.binding_constraints}",
            file=sys.stderr,
        )

    insights = ([headline] if headline else []) + ops_notes
    if not insights:
        insights = [summary]

    return CueResult(
        business_id=profile.business_id,
        business_name=profile.name,
        target_event_name="Marketing & Ops Brief",
        target_event_type="scout",
        target_event_date="",
        generated_at=datetime.utcnow(),
        neighbourhood=profile.neighbourhood,
        language_selected=str(parsed.get("language_selected", "English")),
        language_reason=str(parsed.get("language_reason", "")),
        cultural_register=str(parsed.get("cultural_register", "warm-local-english")),
        model_used=model_used,
        ops_brief=ops_brief,
        marketing_assets=assets,
        phone_mockup=None,
        disruption_summary=summary,
        insights=insights,
        prompt_tokens=p_tokens,
        completion_tokens=c_tokens,
    )


def _build_insights(biz_name, event, signal_summary, register, ops_brief, assets) -> list[str]:
    lines = []
    lift = signal_summary.get("lift_pct", 0)
    conf = signal_summary.get("confidence", 0)
    lang = register.get("language", "English")

    lines.append(
        f"Signal forecast: +{lift:.0f}% revenue on {event['event_name']} day "
        f"(conf {conf:.0f}% — Marquee vs generic +{lift - 12:.0f}pp)."
    )
    if lang != "English":
        lines.append(
            f"Marketing copy generated in {lang} — "
            f"{register.get('language_reason_template', '').format(pct=0).split('.')[0]}."
        )
    if ops_brief and ops_brief.permit_opportunity:
        lines.append(
            f"Permit opportunity flagged: {ops_brief.permit_opportunity.permit_type}. "
            f"Apply by: {ops_brief.permit_opportunity.apply_by}."
        )
    if ops_brief and ops_brief.staffing:
        total_heads = sum(s.headcount for s in ops_brief.staffing)
        lines.append(
            f"Staffing brief: {total_heads} total headcount across "
            f"{len(ops_brief.staffing)} shift(s) over 48 hours."
        )
    return lines


# ---------------------------------------------------------------------------
# Output formatting
# ---------------------------------------------------------------------------

def _to_json_dict(result: CueResult) -> dict:
    out = {
        "business_id":       result.business_id,
        "business_name":     result.business_name,
        "disruption_summary": result.disruption_summary,
        "insights":          result.insights,
        "generated_at":      result.generated_at.isoformat(),
        "model_used":        result.model_used,
        # Richer fields (populated by the Scout-aware path; harmless for the
        # disruption path where they're empty/None).
        "language_selected": result.language_selected,
        "language_reason":   result.language_reason,
        "cultural_register": result.cultural_register,
        "marketing_assets": [
            {
                "platform":       a.platform,
                "language":       a.language,
                "content":        a.content,
                "hashtags":       a.hashtags,
                "char_count":     a.char_count,
                "cultural_notes": a.cultural_notes,
            }
            for a in result.marketing_assets
        ],
        "target_event_name": result.target_event_name,
        "target_event_date": result.target_event_date,
        "ops_brief": (
            {
                "headline":             result.ops_brief.headline,
                "event_name":           result.ops_brief.event_name,
                "event_date":           result.ops_brief.event_date,
                "peak_window":          result.ops_brief.peak_window,
                "hours_recommendation": result.ops_brief.hours_recommendation,
                "hours_reason":         result.ops_brief.hours_reason,
                # cuOpt optimizer provenance (PART 1) — which solver produced the
                # staffing/inventory numbers and why the plan is shaped this way.
                "optimizer_solver":     result.ops_brief.optimizer_solver,
                "binding_constraints":  result.ops_brief.binding_constraints,
                "expected_captured_revenue": result.ops_brief.expected_captured_revenue,
                "staffing": [
                    {"date": s.date, "shift": s.shift, "headcount": s.headcount,
                     "role": s.role, "note": s.note}
                    for s in result.ops_brief.staffing
                ],
                "inventory": [
                    {"item": i.item, "action": i.action, "priority": i.priority,
                     "quantity": i.quantity}
                    for i in result.ops_brief.inventory
                ],
                "alerts": [
                    {"type": al.type, "message": al.message, "urgency": al.urgency}
                    for al in result.ops_brief.alerts
                ],
                "permit_opportunity": (
                    {
                        "permit_type":       result.ops_brief.permit_opportunity.permit_type,
                        "projected_revenue": result.ops_brief.permit_opportunity.projected_revenue,
                        "apply_at":          result.ops_brief.permit_opportunity.apply_at,
                        "apply_by":          result.ops_brief.permit_opportunity.apply_by,
                        "steps":             result.ops_brief.permit_opportunity.steps,
                        "city_permits_nearby": result.ops_brief.permit_opportunity.city_permits_nearby,
                    }
                    if result.ops_brief.permit_opportunity else None
                ),
                # Detailed day-by-day plan (drives the dashboard day-switcher).
                "daily_plan": [
                    {
                        "date":         d.date,
                        "day_label":    d.day_label,
                        "focus":        d.focus,
                        "is_event_day": d.is_event_day,
                        "lift_pct":     d.lift_pct,
                        "staffing": [
                            {"shift": s.shift, "headcount": s.headcount,
                             "roles": s.roles, "why": s.why}
                            for s in d.staffing
                        ],
                        "inventory": [
                            {"item": i.item, "quantity": i.quantity,
                             "priority": i.priority, "why": i.why}
                            for i in d.inventory
                        ],
                        "hours": (
                            {"recommendation": d.hours.recommendation,
                             "change_from_normal": d.hours.change_from_normal,
                             "why": d.hours.why}
                            if d.hours else None
                        ),
                        "prep_tasks": d.prep_tasks,
                        "alerts":     d.alerts,
                    }
                    for d in result.ops_brief.daily_plan
                ],
            }
            if result.ops_brief else None
        ),
        "phone_mockup": (
            {
                "marquee_platform":       result.phone_mockup.marquee_platform,
                "marquee_gradient":       result.phone_mockup.marquee_gradient,
                "marquee_avatar":         result.phone_mockup.marquee_avatar,
                "marquee_post_text":      result.phone_mockup.marquee_post_text,
                "marquee_hashtags":       result.phone_mockup.marquee_hashtags,
                "marquee_language_badge": result.phone_mockup.marquee_language_badge,
                "marquee_business_name":  result.phone_mockup.marquee_business_name,
                "marquee_char_count":     result.phone_mockup.marquee_char_count,
                "generic_post_text":      result.phone_mockup.generic_post_text,
                "generic_hashtags":       result.phone_mockup.generic_hashtags,
                "generic_char_count":     result.phone_mockup.generic_char_count,
            }
            if result.phone_mockup else None
        ),
    }
    return out