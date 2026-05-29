"""
Operations Planner — converts the demand forecast into a concrete action brief:
staffing schedule, inventory orders, hours adjustments, and permit recommendations.
"""

from __future__ import annotations

import json
import re
from datetime import datetime

import anthropic

from marquee.config import settings
from marquee.models import (
    BusinessProfile,
    DemandForecastResult,
    EventScannerResult,
    OpsAction,
    OpsPlannerResult,
)


def run_ops_planner(
    profile: BusinessProfile,
    event_scan: EventScannerResult,
    forecast: DemandForecastResult,
) -> OpsPlannerResult:
    client = anthropic.Anthropic(api_key=settings.anthropic_api_key)

    upcoming_events = [
        f"- {e.name}: {e.start_date.strftime('%a %b %d') if e.start_date else 'TBD'} "
        f"({int(e.distance_meters or 0)}m away)"
        for e in event_scan.events[:10]
    ]
    disruptions = [
        f"- {d.name} ({int(d.distance_meters or 0)}m away)"
        for d in event_scan.disruptions[:5]
    ]

    prompt = f"""You are an operations advisor for a Toronto small business owner.
Give practical, specific advice they can act on today.

Business: {profile.name} ({profile.category})
Address: {profile.address}
Hours: {profile.hours.model_dump() if profile.hours else "Unknown"}

Forecast summary: {forecast.summary}
Peak windows: {", ".join(forecast.peak_windows[:4])}
Key dates:
{json.dumps(forecast.key_dates[:5], indent=2)}

Upcoming events:
{chr(10).join(upcoming_events) if upcoming_events else "None"}

Disruptions to plan around:
{chr(10).join(disruptions) if disruptions else "None"}

Generate a practical operations brief. Be specific — name the days, the numbers, the products.
Flag permit opportunities ONLY if the revenue lift is substantial enough to justify the application effort.

Return ONLY valid JSON:
{{
  "headline": "One punchy sentence summarizing what this week looks like",
  "actions": [
    {{
      "category": "staffing",
      "action": "Schedule 2 extra staff for Saturday June 14 noon-9pm for World Cup Final crowd",
      "priority": "high",
      "deadline": "Thursday June 12"
    }},
    {{
      "category": "inventory",
      "action": "Order 50% extra espresso beans and oat milk — expect double shots volume on Saturday",
      "priority": "high",
      "deadline": "Wednesday June 11"
    }},
    {{
      "category": "hours",
      "action": "Extend Sunday June 15 closing by 1 hour to 9pm to catch post-match crowd",
      "priority": "medium",
      "deadline": "Friday June 13"
    }},
    {{
      "category": "permit",
      "action": "Apply for a temporary patio extension for June 14-15 — projected +$1,500 revenue",
      "priority": "medium",
      "deadline": "3 weeks before event"
    }}
  ],
  "permit_opportunities": [
    "Patio extension permit (City of Toronto): apply 3 weeks in advance, $150 fee, could add ~$1,500 in revenue on World Cup weekend"
  ],
  "staffing_note": "Your busiest shift will likely be Saturday afternoon. Brief staff on likely crowd type and pace.",
  "inventory_note": "Pre-order by Wednesday to ensure delivery before the weekend rush."
}}"""

    response = client.messages.create(
        model=settings.model,
        max_tokens=2048,
        messages=[{"role": "user", "content": prompt}],
    )

    text = response.content[0].text if response.content else ""
    data = _parse_json(text)

    actions = []
    for a in data.get("actions", []):
        try:
            actions.append(OpsAction(**a))
        except Exception:
            pass

    return OpsPlannerResult(
        business_name=profile.name,
        brief_date=datetime.utcnow(),
        headline=data.get("headline", "Review your upcoming 14-day forecast."),
        actions=actions,
        permit_opportunities=data.get("permit_opportunities", []),
        staffing_note=data.get("staffing_note", ""),
        inventory_note=data.get("inventory_note", ""),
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
