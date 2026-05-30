"""
Cue — Nemotron Output Layer
=============================
Takes Signal's forecast and Pulse's event context, builds a structured
demographic-aware prompt, calls Nemotron via NIM (or falls back to Claude),
and produces:

  1. A 48-hour operations brief  — staffing shifts, inventory prep,
     hours recommendation, alerts, permit opportunity with direct city URL.

  2. 2–3 culturally-aware marketing assets  — Instagram post, WhatsApp
     community message, window signage — in the language and register
     derived from Toronto Neighbourhood Profiles data.

  3. A phone-mockup payload — the JSON contract for the demo's side-by-side
     phone component: Marquee (culturally-aware) vs Generic (bland AI).

NIM endpoint is read from env NIM_BASE_URL (default http://localhost:8000/v1).
If NIM is unreachable, Cue falls back to Claude automatically.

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

from marquee.data.neighbourhood_profiles import (
    GRADIENT_THEMES,
    format_language_reason,
    get_event_register,
    get_profile,
)
from marquee.data.pos_generator import BUSINESSES
from marquee.models import (
    CueResult,
    InventoryItem,
    MarketingAsset,
    OpsBrief,
    OpsAlert,
    OpsShift,
    PermitOpportunity,
    PhoneMockup,
)


# ---------------------------------------------------------------------------
# NIM / Claude configuration
# ---------------------------------------------------------------------------

NIM_BASE_URL  = os.environ.get("NIM_BASE_URL",  "http://localhost:8000/v1")
NIM_MODEL     = os.environ.get("NIM_MODEL",     "nvidia/llama-3.1-nemotron-70b-instruct")
NIM_API_KEY   = os.environ.get("NIM_API_KEY",   "not-required-for-local")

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

def _build_prompt(
    business_id: str,
    event: dict,
    signal_summary: dict,
    register: dict,
    profile: dict,
) -> list[dict]:
    """
    Build the structured multi-block prompt for Nemotron / Claude.
    Returns OpenAI-style messages list.
    """
    biz = BUSINESSES[business_id]
    ev  = event

    # Format event date and day
    try:
        ev_dt      = datetime.strptime(ev["date"], "%Y-%m-%d")
        ev_date_hr = ev_dt.strftime("%A, %B %d, %Y")
        day2_dt    = ev_dt + timedelta(days=1)
        day2_str   = day2_dt.strftime("%A, %B %d")
    except Exception:
        ev_date_hr = ev["date"]
        day2_str   = "next day"

    # Format peak window
    peak_hrs = ev.get("active_hours", [])
    if peak_hrs:
        peak_window = f"{peak_hrs[0]:02d}:00–{peak_hrs[-1]+1:02d}:00"
    else:
        peak_window = "TBD"

    # Disruption block
    disruption_block = ""
    if ev.get("disruption_flag"):
        disruption_block = f"⚠️  DISRUPTION: {ev.get('disruption_reason', 'Road access restricted')}"

    # Signal forecast block
    lift_pct     = signal_summary.get("lift_pct", 0)
    confidence   = signal_summary.get("confidence", 0)
    generic_pct  = signal_summary.get("generic_pct", 12)
    delta_pp     = lift_pct - generic_pct
    mix_shift    = signal_summary.get("mix_shift", "")
    revenue_est  = signal_summary.get("peak_revenue_est", "N/A")

    # Cultural register
    language     = register.get("language", "English")
    tone         = register.get("tone", "warm, local")
    refs_list    = ", ".join(register.get("cultural_refs", []))
    vocab_list   = ", ".join(register.get("example_vocab", []))
    avoid_note   = f"AVOID: {register['avoid']}" if register.get("avoid") else ""
    lang_reason  = format_language_reason(business_id, ev["event_type"])

    # Permit eligibility
    permit_eligible = ev["event_type"] in ("major_sporting", "cultural_festival") and lift_pct > 15

    system_prompt = (
        "You are Cue, the operations and marketing intelligence layer for Marquee — "
        "a local business intelligence system for Toronto small businesses. "
        "You generate precise, actionable, culturally-aware output based on event forecasts "
        "and neighbourhood demographics. Your output is ALWAYS valid JSON, nothing else. "
        "No markdown fences. No explanation outside the JSON."
    )

    user_prompt = f"""Generate a 48-hour operations brief and 2–3 marketing assets for this business and event.

=== BUSINESS ===
Name: {biz.name}
Category: {biz.category}
Neighbourhood: {profile.get('neighbourhood', '')}
Price level: {'$$' if biz.category == 'cafe' else '$$$' if biz.category == 'restaurant' else '$$$$'}

=== TARGET EVENT (next 48 hours) ===
Event: {ev['event_name']}
Type: {ev['event_type']}
Date: {ev_date_hr}
Venue: {ev.get('venue', '')} ({ev.get('distance_m', '?')}m from business)
Expected attendance: {ev.get('attendance_tier', '')} tier ({ev.get('attendance_estimate', '?'):,}+ attendees)
Opportunity score: {ev.get('opportunity_score', 0)}/10
Peak window: {peak_window}
{disruption_block}

=== REVENUE FORECAST (Signal) ===
Expected lift during event window: +{lift_pct:.0f}% above baseline
Confidence: {confidence:.0f}%
Peak revenue window: {peak_window}
Customer mix shift: {mix_shift}
vs. Generic industry estimate: +{generic_pct}%  |  Marquee delta: +{delta_pp:.0f}pp above generic

=== NEIGHBOURHOOD DEMOGRAPHICS (Toronto Open Data) ===
Neighbourhood: {profile.get('neighbourhood', '')}
Top language at home (non-English): {profile.get('top_language_non_english', 'N/A')} — {profile.get('top_language_pct', 0)}% of households
Cultural identity: {profile.get('cultural_identity', '')}
Median household income: ${profile.get('median_household_income', 0):,}
Age profile: {profile.get('age_profile', '')}

=== CULTURAL REGISTER DIRECTIVE ===
PRIMARY LANGUAGE FOR MARKETING COPY: {language}
REASON: {lang_reason}
TONE: {tone}
CULTURAL REFERENCES TO USE: {refs_list}
EXAMPLE VOCABULARY: {vocab_list}
{avoid_note}

=== OUTPUT SCHEMA ===
Return ONLY this JSON (no markdown, no explanation outside JSON):

{{
  "ops_brief": {{
    "headline": "One punchy sentence (<15 words) capturing what this 48-hour window means for this business",
    "staffing": [
      {{"date": "YYYY-MM-DD", "shift": "HH:MM–HH:MM", "headcount": 3, "role": "front-of-house", "note": "reason for this staffing decision"}},
      {{"date": "{(ev_dt + timedelta(days=1)).strftime('%Y-%m-%d')}", "shift": "HH:MM–HH:MM", "headcount": 2, "role": "normal", "note": "post-event morning"}}
    ],
    "inventory": [
      {{"item": "specific product name", "action": "specific prep instruction", "priority": "high", "quantity": "specific amount"}},
      {{"item": "specific product name", "action": "specific prep instruction", "priority": "high", "quantity": "specific amount"}},
      {{"item": "specific product name", "action": "specific prep instruction", "priority": "medium", "quantity": "specific amount"}}
    ],
    "hours_recommendation": "Specific hours change or 'No change needed'",
    "hours_reason": "Why (reference the event)",
    "alerts": [
      {{"type": "opportunity", "message": "Specific actionable opportunity message", "urgency": "high"}}{
      ',' + chr(10) + '      {"type": "disruption", "message": "' + ev.get("disruption_reason","").replace('"',"'") + '", "urgency": "high"}' if ev.get("disruption_flag") else ""
    }{"," + chr(10) + '      {"type": "permit", "message": "Temporary patio/sidewalk permit available — adds ~$1,500+ revenue", "urgency": "medium"}' if permit_eligible else ""}
    ],
    "permit_opportunity": {'{' if permit_eligible else 'null'}{"" if not permit_eligible else '''
      "permit_type": "Temporary patio or sidewalk cafè extension",
      "projected_revenue": "estimated $1,200–$2,000 additional revenue on event day",
      "apply_at": "https://www.toronto.ca/services-payments/permits-licences-registration/business-permits-licences/eating-and-drinking-places/",
      "steps": [
        "Step 1: Complete the sidewalk cafè or patio extension application form online",
        "Step 2: Pay the fee ($150–$300 depending on footprint)",
        "Step 3: Post the approved permit at least 48 hours before event day"
      ],
      "apply_by": "Apply at least 3 weeks before {ev_date_hr}"
    '''}{"}" if permit_eligible else ""}
  }},
  "marketing": {{
    "language": "{language}",
    "language_reason": "{lang_reason}",
    "posts": [
      {{
        "platform": "instagram",
        "content": "Caption in {language} with emojis, under 150 characters, culturally resonant",
        "hashtags": ["#relevant", "#Toronto", "#LocalHashtag"],
        "char_count": 0,
        "cultural_notes": "Why this specific tone and vocabulary"
      }},
      {{
        "platform": "whatsapp_community",
        "content": "Longer message for WhatsApp community group, up to 250 chars, personal and direct, in {language}",
        "hashtags": [],
        "char_count": 0,
        "cultural_notes": ""
      }},
      {{
        "platform": "window_sign",
        "content": "UPPERCASE SIGN TEXT — MAX 8 WORDS in {language}",
        "hashtags": [],
        "char_count": 0,
        "cultural_notes": ""
      }}
    ]
  }}
}}"""

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user",   "content": user_prompt},
    ]


# ---------------------------------------------------------------------------
# LLM calls: NIM → Claude fallback
# ---------------------------------------------------------------------------

async def _call_nim(messages: list[dict]) -> tuple[str, str, int, int]:
    """
    Call Nemotron via NIM's OpenAI-compatible endpoint.
    Returns (response_text, model_used, prompt_tokens, completion_tokens).
    Raises httpx.HTTPError on failure.
    """
    async with httpx.AsyncClient(timeout=90.0) as client:
        r = await client.post(
            f"{NIM_BASE_URL}/chat/completions",
            json={
                "model":       NIM_MODEL,
                "messages":    messages,
                "temperature": 0.25,
                "max_tokens":  2_048,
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
        return choice, "nemotron-nim", usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0)


async def _call_claude(messages: list[dict]) -> tuple[str, str, int, int]:
    """Fall back to Claude when NIM is not available."""
    import anthropic
    from marquee.config import settings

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


async def _generate(messages: list[dict]) -> tuple[str, str, int, int]:
    """Try NIM; if unreachable, fall back to Claude."""
    try:
        return await _call_nim(messages)
    except Exception as nim_err:
        print(f"[cue] NIM unavailable ({nim_err.__class__.__name__}: {nim_err}); falling back to Claude",
              file=sys.stderr)
        return await _call_claude(messages)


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
    return {}


def _parse_ops_brief(raw: dict, event: dict) -> Optional[OpsBrief]:
    ops = raw.get("ops_brief", {})
    if not ops:
        return None

    staffing = [
        OpsShift(
            date=s.get("date", event["date"]),
            shift=s.get("shift", "09:00–17:00"),
            headcount=int(s.get("headcount", 2)),
            role=s.get("role", ""),
            note=s.get("note", ""),
        )
        for s in ops.get("staffing", [])
    ]

    inventory = [
        InventoryItem(
            item=i.get("item", ""),
            action=i.get("action", ""),
            priority=i.get("priority", "medium"),
            quantity=i.get("quantity", ""),
        )
        for i in ops.get("inventory", [])
    ]

    alerts = [
        OpsAlert(
            type=a.get("type", "opportunity"),
            message=a.get("message", ""),
            urgency=a.get("urgency", "medium"),
        )
        for a in ops.get("alerts", [])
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
    )


def _parse_marketing(raw: dict, language: str) -> list[MarketingAsset]:
    mkt = raw.get("marketing", {})
    assets = []
    for post in mkt.get("posts", []):
        content = post.get("content", "")
        assets.append(MarketingAsset(
            platform=post.get("platform", "instagram"),
            language=post.get("language", language) or language,
            content=content,
            hashtags=post.get("hashtags", []),
            char_count=len(content),
            cultural_notes=post.get("cultural_notes", ""),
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


async def _build_signal_summary(business_id: str, event_type: str) -> dict:
    """
    Extract the key Signal numbers for the target event type.
    Runs Signal inline if no pre-computed result is passed.
    """
    from marquee.agents.signal import run_signal

    try:
        result = await run_signal(business_id, days=7)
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
        }


# ---------------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------------

async def run_cue(
    business_id: str,
    pulse_event: Optional[dict] = None,
    signal_summary: Optional[dict] = None,
    nim_url: Optional[str] = None,
) -> CueResult:
    """
    Full Cue pipeline for one business + event.

    Parameters
    ----------
    business_id   : str    — one of the BUSINESSES keys
    pulse_event   : dict   — PulseEvent as dict; defaults to DEMO_EVENTS
    signal_summary: dict   — pre-computed Signal summary; auto-computed if None
    nim_url       : str    — override NIM_BASE_URL for this run
    """
    if nim_url:
        global NIM_BASE_URL
        NIM_BASE_URL = nim_url

    biz   = BUSINESSES[business_id]
    event = pulse_event or DEMO_EVENTS.get(business_id, DEMO_EVENTS["cafe_roncesvalles"])

    print(f"[cue] business={biz.name}  event={event['event_name']}", file=sys.stderr)

    # 1. Neighbourhood profile + cultural register
    profile  = get_profile(business_id)
    register = get_event_register(business_id, event["event_type"])

    # 2. Signal summary (lift %, confidence, mix shift)
    if signal_summary is None:
        print(f"[cue] running Signal to get forecast context…", file=sys.stderr)
        signal_summary = await _build_signal_summary(business_id, event["event_type"])

    print(f"[cue] lift={signal_summary['lift_pct']}%  conf={signal_summary['confidence']}%  "
          f"lang={register.get('language','English')}", file=sys.stderr)

    # 3. Build prompt
    messages = _build_prompt(business_id, event, signal_summary, register, profile)

    # 4. Call Nemotron → Claude fallback
    print(f"[cue] calling model…", file=sys.stderr)
    raw_text, model_used, p_tokens, c_tokens = await _generate(messages)
    print(f"[cue] model={model_used}  tokens={p_tokens}+{c_tokens}", file=sys.stderr)

    # 5. Parse response
    parsed = _extract_json(raw_text)
    if not parsed:
        print(f"[cue] warning: could not parse JSON from model response", file=sys.stderr)

    ops_brief = _parse_ops_brief(parsed, event)
    assets    = _parse_marketing(parsed, register.get("language", "English"))

    # Fallback char counts
    for asset in assets:
        if asset.char_count == 0:
            asset.char_count = len(asset.content)

    # 6. Phone mockup
    mockup = _build_phone_mockup(assets, business_id, event, register, profile)

    # 7. Insights
    insights = _build_insights(biz.name, event, signal_summary, register, ops_brief, assets)

    return CueResult(
        business_id=business_id,
        business_name=biz.name,
        target_event_name=event["event_name"],
        target_event_type=event["event_type"],
        target_event_date=event["date"],
        generated_at=datetime.utcnow(),
        neighbourhood=profile.get("neighbourhood", ""),
        language_selected=register.get("language", "English"),
        language_reason=format_language_reason(business_id, event["event_type"]),
        cultural_register=f"{register.get('tone', '')}",
        model_used=model_used,
        ops_brief=ops_brief,
        marketing_assets=assets,
        phone_mockup=mockup,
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
    def _asset(a: MarketingAsset) -> dict:
        return {
            "platform":       a.platform,
            "language":       a.language,
            "content":        a.content,
            "hashtags":       a.hashtags,
            "char_count":     a.char_count,
            "cultural_notes": a.cultural_notes,
        }

    def _shift(s: OpsShift) -> dict:
        return {"date": s.date, "shift": s.shift, "headcount": s.headcount,
                "role": s.role, "note": s.note}

    def _inv(i: InventoryItem) -> dict:
        return {"item": i.item, "action": i.action,
                "priority": i.priority, "quantity": i.quantity}

    def _alert(a: OpsAlert) -> dict:
        return {"type": a.type, "message": a.message, "urgency": a.urgency}

    ops = None
    if result.ops_brief:
        o = result.ops_brief
        permit = None
        if o.permit_opportunity:
            p = o.permit_opportunity
            permit = {
                "permit_type":       p.permit_type,
                "projected_revenue": p.projected_revenue,
                "apply_at":          p.apply_at,
                "steps":             p.steps,
                "apply_by":          p.apply_by,
            }
        ops = {
            "headline":            o.headline,
            "event_name":          o.event_name,
            "event_date":          o.event_date,
            "peak_window":         o.peak_window,
            "staffing":            [_shift(s) for s in o.staffing],
            "inventory":           [_inv(i) for i in o.inventory],
            "hours_recommendation": o.hours_recommendation,
            "hours_reason":         o.hours_reason,
            "alerts":              [_alert(a) for a in o.alerts],
            "permit_opportunity":  permit,
        }

    mockup = None
    if result.phone_mockup:
        m = result.phone_mockup
        mockup = {
            "marquee_phone": {
                "platform":       m.marquee_platform,
                "gradient_theme": m.marquee_gradient,
                "gradient_css":   GRADIENT_THEMES.get(m.marquee_gradient, {}).get("css", ""),
                "emoji_overlay":  GRADIENT_THEMES.get(m.marquee_gradient, {}).get("emoji_overlay", ""),
                "avatar_initials": m.marquee_avatar,
                "business_name":  m.marquee_business_name,
                "post_text":      m.marquee_post_text,
                "hashtags":       m.marquee_hashtags,
                "language_badge": m.marquee_language_badge,
                "char_count":     m.marquee_char_count,
                "label":          f"Marquee — Nemotron (local)"
                    if "nem" in result.model_used else f"Marquee — {result.model_used}",
            },
            "generic_phone": {
                "platform":       m.marquee_platform,
                "gradient_theme": "grey",
                "gradient_css":   "linear-gradient(135deg, #555 0%, #888 100%)",
                "emoji_overlay":  "",
                "avatar_initials": m.marquee_avatar,
                "business_name":  m.marquee_business_name,
                "post_text":      m.generic_post_text,
                "hashtags":       m.generic_hashtags,
                "language_badge": "",
                "char_count":     m.generic_char_count,
                "label":          "Generic AI",
            },
        }

    return {
        "business_id":       result.business_id,
        "business_name":     result.business_name,
        "target_event":      result.target_event_name,
        "target_event_type": result.target_event_type,
        "target_event_date": result.target_event_date,
        "generated_at":      result.generated_at.isoformat()
            if isinstance(result.generated_at, datetime) else result.generated_at,
        "neighbourhood":     result.neighbourhood,
        "language_selected": result.language_selected,
        "language_reason":   result.language_reason,
        "cultural_register": result.cultural_register,
        "model_used":        result.model_used,
        "prompt_tokens":     result.prompt_tokens,
        "completion_tokens": result.completion_tokens,
        "insights":          result.insights,
        "ops_brief":         ops,
        "marketing_assets":  [_asset(a) for a in result.marketing_assets],
        "phone_mockup":      mockup,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m marquee.agents.cue",
        description="Cue — Nemotron ops brief + culturally-aware marketing assets",
    )
    p.add_argument(
        "--business",
        choices=list(BUSINESSES.keys()),
        default="cafe_roncesvalles",
        help="Business to generate output for",
    )
    p.add_argument(
        "--event-type",
        default=None,
        help="Override event type (uses demo event for the business by default)",
    )
    p.add_argument("--nim-url", default=None, help="Override NIM base URL")
    p.add_argument("--out",    default=None, help="Write JSON output to this file")
    p.add_argument("--pretty", action="store_true", default=True)
    p.add_argument(
        "--all", dest="run_all", action="store_true",
        help="Run Cue for all three businesses (demo comparison mode)",
    )
    return p


def main() -> None:
    import asyncio

    args   = _build_parser().parse_args()
    indent = 2 if args.pretty else None

    if args.run_all:
        results = {}
        for biz_id in BUSINESSES:
            result = asyncio.run(run_cue(biz_id, nim_url=args.nim_url))
            results[biz_id] = _to_json_dict(result)

        _print_comparison(results)
        output = json.dumps(results, indent=indent, ensure_ascii=False, default=str)
    else:
        event = None
        if args.event_type:
            base  = DEMO_EVENTS.get(args.business, DEMO_EVENTS["cafe_roncesvalles"]).copy()
            base["event_type"] = args.event_type
            event = base

        result = asyncio.run(run_cue(args.business, pulse_event=event, nim_url=args.nim_url))
        output = json.dumps(_to_json_dict(result), indent=indent, ensure_ascii=False, default=str)

        _print_summary(result)

    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(output)
        print(f"[cue] wrote → {args.out}", file=sys.stderr)
    else:
        print(output)


def _print_summary(result: CueResult) -> None:
    print(f"\n=== CUE OUTPUT: {result.business_name} ===", file=sys.stderr)
    print(f"  Event:    {result.target_event_name} ({result.target_event_date})", file=sys.stderr)
    print(f"  Language: {result.language_selected}  |  Model: {result.model_used}", file=sys.stderr)
    print(f"  Register: {result.cultural_register[:60]}", file=sys.stderr)
    if result.ops_brief:
        print(f"\n  OPS BRIEF: {result.ops_brief.headline}", file=sys.stderr)
        for s in result.ops_brief.staffing[:3]:
            print(f"    Staff  {s.date} {s.shift}  headcount={s.headcount}  {s.note}", file=sys.stderr)
        for i in result.ops_brief.inventory[:3]:
            print(f"    Inv    [{i.priority.upper()}] {i.item} — {i.action} ({i.quantity})", file=sys.stderr)
        if result.ops_brief.permit_opportunity:
            print(f"    Permit {result.ops_brief.permit_opportunity.permit_type}", file=sys.stderr)
    print(f"\n  MARKETING ASSETS ({result.language_selected}):", file=sys.stderr)
    for asset in result.marketing_assets:
        print(f"    [{asset.platform:20s}] {asset.content[:90]}{'…' if len(asset.content)>90 else ''}",
              file=sys.stderr)
    if result.phone_mockup:
        print(f"\n  PHONE MOCKUP:", file=sys.stderr)
        print(f"    Marquee: {result.phone_mockup.marquee_post_text[:80]}…", file=sys.stderr)
        print(f"    Generic: {result.phone_mockup.generic_post_text[:80]}",   file=sys.stderr)
        if result.phone_mockup.marquee_language_badge:
            print(f"    Badge:   {result.phone_mockup.marquee_language_badge}", file=sys.stderr)
    print(f"\n  INSIGHTS:", file=sys.stderr)
    for ins in result.insights:
        print(f"    • {ins}", file=sys.stderr)


def _print_comparison(results: dict) -> None:
    print("\n=== CUE COMPARISON: ALL BUSINESSES ===", file=sys.stderr)
    for biz_id, d in results.items():
        print(f"\n  {d['business_name']} ({d['neighbourhood']})", file=sys.stderr)
        print(f"    Event:    {d['target_event']}", file=sys.stderr)
        print(f"    Language: {d['language_selected']}  |  Model: {d['model_used']}", file=sys.stderr)
        if d.get("phone_mockup"):
            pm = d["phone_mockup"]
            print(f"    Marquee:  {pm['marquee_phone']['post_text'][:80]}…", file=sys.stderr)
            print(f"    Generic:  {pm['generic_phone']['post_text'][:80]}",   file=sys.stderr)
            if pm["marquee_phone"]["language_badge"]:
                print(f"    Badge:    {pm['marquee_phone']['language_badge']}", file=sys.stderr)


if __name__ == "__main__":
    main()
