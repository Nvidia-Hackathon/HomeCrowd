"""
Onboarding orchestrator.
Order: Google Places → Research Agent → Event Scanner → Match Maker → Demand Forecaster
       → Ops Planner + Marketing Mate (parallel)
"""

from __future__ import annotations

import asyncio

from marquee.agents.demand_forecaster import run_demand_forecaster
from marquee.agents.event_scanner import scan_events
from marquee.agents.marketing_mate import run_marketing_mate
from marquee.agents.match_maker import run_match_maker
from marquee.agents.ops_planner import run_ops_planner
from marquee.agents.research_agent import enrich_business_profile
from marquee.data.google_places import get_place_details
from marquee.models import OnboardingResult


async def run_onboarding(place_id: str) -> OnboardingResult:
    # 1. Fetch business details from Google Places (sync, wrapped for async context)
    profile = await asyncio.to_thread(get_place_details, place_id)

    # 2. Enrich with web research via Claude + web_search
    profile = await asyncio.to_thread(enrich_business_profile, profile)

    # 3. Scan Toronto Open Data for nearby events (async, hits multiple datasets in parallel)
    event_scan = await scan_events(profile)

    # 4. Match Maker — correlate event types to expected demand (sync Claude call)
    match_maker_result = await asyncio.to_thread(run_match_maker, profile, event_scan)

    # 5. Demand Forecaster — 14-day forward outlook
    forecast = await asyncio.to_thread(run_demand_forecaster, profile, event_scan, match_maker_result)

    # 6. Ops Planner + Marketing Mate — independent, run in parallel
    ops_result, marketing_result = await asyncio.gather(
        asyncio.to_thread(run_ops_planner, profile, event_scan, forecast),
        asyncio.to_thread(run_marketing_mate, profile, event_scan),
    )

    return OnboardingResult(
        business=profile,
        event_scan=event_scan,
        match_maker=match_maker_result,
        demand_forecast=forecast,
        ops_plan=ops_result,
        marketing=marketing_result,
    )
