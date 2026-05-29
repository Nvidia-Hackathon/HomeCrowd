"""
Research Agent — uses Claude with web_search to enrich a bare BusinessProfile.
Runs once during onboarding. Output stored on the profile permanently.
"""

from __future__ import annotations

import json
import re

import anthropic

from marquee.config import settings
from marquee.models import BusinessProfile


def enrich_business_profile(profile: BusinessProfile) -> BusinessProfile:
    client = anthropic.Anthropic(api_key=settings.anthropic_api_key)

    prompt = f"""Research the business "{profile.name}" at "{profile.address}" in Toronto, Canada.

Use web search to discover:
- What this business does and its specialty
- Who their typical customers are (age, income, interests, regulars vs. tourists)
- When they are typically busiest (morning rush, lunch, evenings, weekends)
- Their main revenue drivers
- Social media handles if findable
- How this business fits into its neighbourhood

Return ONLY a JSON object — no explanation, no markdown fences:
{{
  "description": "2-3 sentence description of what this business does and who it serves",
  "target_demographic": "description of typical customer",
  "typical_busy_periods": ["list", "of", "busy", "times"],
  "revenue_drivers": ["main", "revenue", "drivers"],
  "social_media": {{"instagram": "@handle", "facebook": "page_name"}},
  "neighbourhood_fit": "how this business fits into its neighbourhood"
}}"""

    response = client.messages.create(
        model=settings.model,
        max_tokens=2048,
        tools=[{"type": "web_search_20250305", "name": "web_search"}],
        messages=[{"role": "user", "content": prompt}],
    )

    text = ""
    for block in response.content:
        if hasattr(block, "text"):
            text += block.text

    research: dict = {}
    try:
        research = json.loads(text.strip())
    except json.JSONDecodeError:
        m = re.search(r"\{[\s\S]*\}", text)
        if m:
            try:
                research = json.loads(m.group())
            except json.JSONDecodeError:
                pass

    return profile.model_copy(
        update={
            "description": research.get("description") or profile.description,
            "target_demographic": research.get("target_demographic"),
            "typical_busy_periods": research.get("typical_busy_periods", []),
            "revenue_drivers": research.get("revenue_drivers", []),
            "social_media": research.get("social_media", {}),
        }
    )
