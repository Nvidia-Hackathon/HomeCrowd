"""
Marketing Mate — drafts social posts, in-store signage, and offers
tuned to the audience the nearest upcoming event is bringing.
Tone, language, and price points adapt to the event's crowd profile.
"""

from __future__ import annotations

import json
import re

import anthropic

from marquee.config import settings
from marquee.models import (
    BusinessProfile,
    EventScannerResult,
    MarketingMateResult,
    MarketingPost,
)


def run_marketing_mate(
    profile: BusinessProfile,
    event_scan: EventScannerResult,
) -> MarketingMateResult:
    client = anthropic.Anthropic(api_key=settings.anthropic_api_key)

    # Target the nearest highest-attendance event
    target = max(
        event_scan.events,
        key=lambda e: (e.predicted_attendance or 0),
        default=None,
    )
    if not target:
        target = event_scan.events[0] if event_scan.events else None

    if target:
        event_name = target.name
        event_date = target.start_date.strftime("%B %d") if target.start_date else "soon"
        event_attendance = f"{target.predicted_attendance:,}" if target.predicted_attendance else "large"
    else:
        event_name = "the upcoming local events"
        event_date = "the next two weeks"
        event_attendance = "increased"

    price_symbols = "$" * (profile.price_level or 2)

    prompt = f"""You are a marketing copywriter for a Toronto small business.
Write copy that sounds human, local, and authentic — not corporate.

Business: {profile.name}
Type: {profile.category}
Description: {profile.description or "Local Toronto business"}
Typical customers: {profile.target_demographic or "Local community"}
Price level: {price_symbols}
Social media: {json.dumps(profile.social_media) if profile.social_media else "Not set up yet"}

Target event: {event_name}
Event date: {event_date}
Expected attendance: {event_attendance} people within {profile.search_radius_meters}m

Write marketing content to bring event-goers through the door.
Match tone to the event crowd — a Pride Festival crowd gets different copy than a road race.
Keep Instagram captions under 150 characters. Signage under 12 words.

Return ONLY valid JSON:
{{
  "posts": [
    {{
      "platform": "instagram",
      "content": "Short punchy caption (under 150 chars)",
      "language": "English",
      "hashtags": ["#Toronto", "#relevant", "#hashtags"]
    }},
    {{
      "platform": "facebook",
      "content": "Slightly longer post for Facebook, can include an offer or story",
      "language": "English",
      "hashtags": []
    }},
    {{
      "platform": "signage",
      "content": "SHORT SIGN TEXT — MAX 12 WORDS",
      "language": "English",
      "hashtags": []
    }}
  ],
  "in_store_offers": [
    "10% off for anyone wearing a jersey today",
    "Free cookie with any drink during the match"
  ],
  "tone_rationale": "Why you chose this tone/angle for this event's audience"
}}"""

    response = client.messages.create(
        model=settings.model,
        max_tokens=2048,
        messages=[{"role": "user", "content": prompt}],
    )

    text = response.content[0].text if response.content else ""
    data = _parse_json(text)

    posts = []
    for p in data.get("posts", []):
        try:
            posts.append(MarketingPost(**p))
        except Exception:
            pass

    return MarketingMateResult(
        business_name=profile.name,
        target_event=event_name,
        posts=posts,
        in_store_offers=data.get("in_store_offers", []),
        tone_rationale=data.get("tone_rationale", ""),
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
