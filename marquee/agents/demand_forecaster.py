"""
Demand Forecaster — produces a 14-day forward outlook (peak windows, key dates,
low periods) from Match Maker correlations + live event scanner output.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timedelta

import anthropic

from marquee.config import settings
from marquee.models import (
    BusinessProfile,
    DemandForecastResult,
    EventScannerResult,
    MatchMakerResult,
)


def run_demand_forecaster(
    profile: BusinessProfile,
    event_scan: EventScannerResult,
    match_maker: MatchMakerResult,
) -> DemandForecastResult:
    client = anthropic.Anthropic(api_key=settings.anthropic_api_key)

    now = datetime.utcnow()
    forecast_end = now + timedelta(days=14)

    event_timeline = []
    for e in sorted(event_scan.events, key=lambda x: x.start_date or datetime.max):
        if e.start_date:
            event_timeline.append(
                f"- {e.start_date.strftime('%a %b %d')}: {e.name} "
                f"({int(e.distance_meters or 0)}m, est. {e.predicted_attendance:,} attendees)"
                if e.predicted_attendance
                else f"- {e.start_date.strftime('%a %b %d')}: {e.name} ({int(e.distance_meters or 0)}m)"
            )

    prompt = f"""You are a demand forecaster for a Toronto small business.

Business: {profile.name} ({profile.category})
Typical busy periods: {", ".join(profile.typical_busy_periods) if profile.typical_busy_periods else "Unknown"}
Today: {now.strftime("%A %B %d, %Y")}
Forecast window: next 14 days (through {forecast_end.strftime("%B %d")})

Upcoming events nearby:
{chr(10).join(event_timeline[:20]) if event_timeline else "No major events in the next 14 days"}

Demand correlation model says:
{match_maker.summary}

Top opportunities identified: {", ".join(match_maker.top_opportunities[:3])}

Produce a realistic 14-day forecast. Identify:
1. Peak windows — specific date + time ranges of highest expected demand
2. Low windows — slowest periods (useful for restocking, deep cleaning, training)
3. Key dates — specific days that need operational prep with expected lift %

Return ONLY valid JSON:
{{
  "peak_windows": [
    "Sat Jun 14 2pm-8pm — World Cup Final watch crowd (+40%)",
    "Sun Jun 15 11am-3pm — post-match brunch rush (+25%)"
  ],
  "low_windows": [
    "Mon Jun 9 2pm-5pm — post-weekend lull",
    "Tue Jun 10 all day — typically quietest day"
  ],
  "key_dates": [
    {{
      "date": "2026-06-14",
      "event": "World Cup Final",
      "expected_lift": "+40%",
      "action": "Double coffee supplies, schedule extra staff 12pm-9pm"
    }}
  ],
  "summary": "A paragraph summarizing the demand outlook over the next 14 days for this business"
}}"""

    response = client.messages.create(
        model=settings.model,
        max_tokens=2048,
        messages=[{"role": "user", "content": prompt}],
    )

    text = response.content[0].text if response.content else ""
    data = _parse_json(text)

    return DemandForecastResult(
        business_name=profile.name,
        forecast_start=now,
        forecast_end=forecast_end,
        peak_windows=data.get("peak_windows", []),
        low_windows=data.get("low_windows", []),
        key_dates=data.get("key_dates", []),
        summary=data.get("summary", "Forecast complete."),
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
