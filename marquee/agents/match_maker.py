"""
Match Maker — correlates event types with expected demand impact for THIS business.
At onboarding time uses category-level priors from Claude (confidence ~0.5).
When POS data is connected, overnight fine-tuning replaces priors with observed lift.
"""

from __future__ import annotations

import json
import re

import anthropic

from marquee.config import settings
from marquee.models import (
    BusinessProfile,
    CorrelationProfile,
    EventScannerResult,
    MatchMakerResult,
)


def run_match_maker(
    profile: BusinessProfile,
    event_scan: EventScannerResult,
) -> MatchMakerResult:
    client = anthropic.Anthropic(api_key=settings.anthropic_api_key)

    event_lines = [
        f"- {e.name} ({e.event_type}, {int(e.distance_meters or 0)}m away)"
        for e in event_scan.events[:15]
    ]
    disruption_lines = [
        f"- {d.name} ({int(d.distance_meters or 0)}m away)"
        for d in event_scan.disruptions[:5]
    ]

    prompt = f"""You are analyzing how upcoming Toronto events will affect a small business's revenue.

Business: {profile.name}
Category: {profile.category}
Address: {profile.address}
Description: {profile.description or "Not available"}
Typical customers: {profile.target_demographic or "Not available"}
Revenue drivers: {", ".join(profile.revenue_drivers) if profile.revenue_drivers else "Not available"}

Events within {profile.search_radius_meters}m in the next 14 days:
{chr(10).join(event_lines) if event_lines else "No upcoming events found"}

Disruptions (closures, construction, film shoots):
{chr(10).join(disruption_lines) if disruption_lines else "None"}

For each distinct event type present, estimate the likely revenue impact on THIS business.
Be specific to the business category — a film permit next door hurts foot traffic for a cafe
but may be a windfall for a food truck nearby.

NOTE: This is based on category priors. Confidence rises to 0.8-0.9 once POS history is connected.

Return ONLY valid JSON:
{{
  "correlations": [
    {{
      "event_type": "festival",
      "revenue_lift_pct": 0.35,
      "customer_mix_shift": "higher tourist ratio, larger group orders, faster table turns",
      "confidence": 0.55,
      "note": "Based on category priors for {profile.category} near major festivals"
    }}
  ],
  "top_opportunities": [
    "Specific actionable opportunity 1",
    "Specific actionable opportunity 2",
    "Specific actionable opportunity 3"
  ],
  "summary": "One paragraph demand outlook for the next 14 days for this specific business"
}}"""

    response = client.messages.create(
        model=settings.model,
        max_tokens=2048,
        messages=[{"role": "user", "content": prompt}],
    )

    text = response.content[0].text if response.content else ""
    data = _parse_json(text)

    correlations = []
    for c in data.get("correlations", []):
        try:
            correlations.append(CorrelationProfile(**c))
        except Exception:
            pass

    return MatchMakerResult(
        business_name=profile.name,
        correlations=correlations,
        top_opportunities=data.get("top_opportunities", []),
        pos_data_connected=False,
        summary=data.get("summary", "Analysis complete."),
    )


def _parse_json(text: str) -> dict:
    try:
        return json.loads(text.strip())
    except json.JSONDecodeError:
        pass
    m = re.search(r"\{[\s\S]*\}", text)
    if m:
        try:
            return json.loads(m.group())
        except json.JSONDecodeError:
            pass
    return {}
