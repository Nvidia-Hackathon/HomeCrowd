"""
Scout → Signal bridge.

Signal is built around `BUSINESSES[business_id]` (a synthetic BusinessConfig)
plus a hand-authored event calendar. To run Signal on a *scraped* business we
synthesize a plausible BusinessConfig from the ScoutProfile, register it in the
live `BUSINESSES` dict, and add the new business_id to the historical and
upcoming event calendars so the correlation model has signal to learn from and
the forecast shows upcoming lifts.

All mutations are idempotent (guarded by membership checks), so onboarding the
same business twice is a no-op.
"""

from __future__ import annotations

import re

from marquee.agents import signal as signal_mod
from marquee.data.pos_generator import (
    BUSINESSES,
    HISTORICAL_EVENTS,
    BusinessConfig,
)
from marquee.models import ScoutProfile

# price_tier → revenue multiplier on the category base.
_PRICE_MULT = {"budget": 0.7, "mid": 1.0, "upscale": 1.5}

# Category base weekday daily revenue (mirrors the demo businesses' scale).
_BASE_DAILY = {"cafe": 2_200, "restaurant": 3_600, "retail": 1_900}

# Hourly demand shape per category (reused from the demo configs).
_HOURLY_PEAKS = {
    "cafe":       [(8.5, 1.0, 0.9), (12.5, 0.5, 0.8), (14.8, 0.6, 0.9), (17.5, 0.28, 1.0)],
    "restaurant": [(12.5, 0.7, 0.9), (18.5, 1.0, 1.2), (20.5, 0.5, 0.8)],
    "retail":     [(13.5, 0.6, 1.0), (17.2, 1.0, 1.1), (15.0, 0.5, 0.8)],
}

_SEASONAL = {
    "cafe":       (0.14, 8),
    "restaurant": (0.16, 8),
    "retail":     (0.12, 9),
}

# Default per-category event responses so the correlation model produces a
# meaningful DNA radar for any scraped business.
_EVENT_LIFTS = {
    "cafe": {
        "major_sporting":    (0.31, 0.045, [15, 16, 17, 18, 19],
                              "Takeout +40%, pre-game snacks and drinks surge"),
        "cultural_festival": (0.22, 0.055, [11, 12, 13, 14, 15],
                              "Tourist ratio +35%, larger group orders, longer dwell"),
        "parade":            (0.12, 0.060, [11, 12, 13],
                              "Foot-traffic uplift during parade route hours"),
        "film_permit":       (-0.18, 0.070, [],
                              "Street access blocked, reduced walk-in traffic"),
        "road_restriction":  (-0.22, 0.060, [],
                              "Road closure suppresses commuter traffic"),
    },
    "restaurant": {
        "cultural_festival": (0.35, 0.080, [12, 13, 18, 19, 20],
                              "Festival crowd: takeout 2x, large tables, longer service"),
        "major_sporting":    (0.18, 0.060, [17, 18, 19, 20],
                              "Watch-party crowd, beer + food combos, group bookings"),
        "parade":            (0.10, 0.065, [12, 13, 14],
                              "Parade route redirects foot traffic past the patio"),
        "road_restriction":  (-0.28, 0.070, [],
                              "Delivery access blocked, parking gone, regulars stay home"),
        "film_permit":       (-0.12, 0.050, [],
                              "Street-level access restricted during shoot windows"),
    },
    "retail": {
        "cultural_festival": (0.40, 0.090, [13, 14, 15, 16, 17, 18],
                              "Festival audience browsing, higher spend per visit"),
        "major_sporting":    (0.12, 0.050, [14, 15, 16, 17],
                              "Pre-game shopping, merch and impulse buys"),
        "film_permit":       (0.05, 0.080, [],
                              "Crew spending nearby; inconsistent access"),
        "road_restriction":  (-0.30, 0.080, [],
                              "Access blocked entirely; severe for retail"),
        "parade":            (0.08, 0.055, [12, 13, 14],
                              "Parade crowds pass nearby — modest walk-in increase"),
    },
}


def _parse_hours_string(s: str) -> tuple[int, int] | None:
    """Parse a free-form hours string like '9:00 AM – 5:00 PM' → (9, 17)."""
    if not s or re.search(r"closed", s, re.I):
        return None
    times = re.findall(r"(\d{1,2})(?::(\d{2}))?\s*([AaPp])\.?[Mm]", s)
    if len(times) >= 2:
        def to24(h, mer):
            h = int(h)
            if mer.lower() == "p" and h != 12:
                h += 12
            if mer.lower() == "a" and h == 12:
                h = 0
            return h
        open_h = to24(times[0][0], times[0][2])
        close_h = to24(times[-1][0], times[-1][2])
        if close_h <= open_h:
            close_h = min(23, open_h + 8)
        return open_h, close_h
    # 24-hour "09:00-17:00"
    nums = re.findall(r"(\d{1,2}):\d{2}", s)
    if len(nums) >= 2:
        o, c = int(nums[0]), int(nums[-1])
        if c > o:
            return o, c
    return None


def _hours_for(profile: ScoutProfile, category: str) -> dict[str, tuple[int, int]]:
    """Resolve (open, close) tuples for weekday/friday/saturday/sunday."""
    from marquee.agents.scout import _DEFAULT_HOURS
    wd, fr, sa, su = _DEFAULT_HOURS[category]

    oh = profile.opening_hours or {}
    parsed = {d: _parse_hours_string(v) for d, v in oh.items()}
    wd = parsed.get("wednesday") or parsed.get("tuesday") or parsed.get("monday") or wd
    fr = parsed.get("friday") or fr
    sa = parsed.get("saturday") or sa
    su = parsed.get("sunday") or su
    return {"weekday": wd, "friday": fr, "saturday": sa, "sunday": su}


def build_business_config(profile: ScoutProfile) -> BusinessConfig:
    """Synthesize a Signal-compatible BusinessConfig from a ScoutProfile."""
    category = profile.category if profile.category in _BASE_DAILY else "retail"
    mult = _PRICE_MULT.get(profile.price_tier, 1.0)
    base_wd = _BASE_DAILY[category] * mult
    hours = _hours_for(profile, category)
    seasonal_amp, seasonal_peak = _SEASONAL[category]

    return BusinessConfig(
        business_id=profile.business_id,
        name=profile.name,
        category=category,
        neighbourhood=profile.neighbourhood or "Toronto",
        lat=profile.lat,
        lng=profile.lng,
        weekday_hours=hours["weekday"],
        friday_hours=hours["friday"],
        saturday_hours=hours["saturday"],
        sunday_hours=hours["sunday"],
        base_weekday_daily=round(base_wd, 0),
        base_friday_daily=round(base_wd * 1.22, 0),
        base_saturday_daily=round(base_wd * 1.50, 0),
        base_sunday_daily=round(base_wd * 1.25, 0),
        hourly_peaks=_HOURLY_PEAKS[category],
        seasonal_amplitude=seasonal_amp,
        seasonal_peak_month=seasonal_peak,
        event_lifts=dict(_EVENT_LIFTS[category]),
    )


def _wire_event_calendars(business_id: str, event_types: set[str]) -> None:
    """Add this business to historical + upcoming events of matching types."""
    for ev in HISTORICAL_EVENTS:
        if ev.event_type in event_types and business_id not in ev.affects_businesses:
            ev.affects_businesses.append(business_id)
    for ev in signal_mod.DEMO_UPCOMING_EVENTS:
        if ev["event_type"] in event_types and business_id not in ev.get("affects_businesses", []):
            ev.setdefault("affects_businesses", []).append(business_id)


def register_scout_business(profile: ScoutProfile) -> str:
    """
    Register a scraped business so Signal/Pulse/Cue can run on it.

    Returns the business_id. Idempotent.
    """
    cfg = build_business_config(profile)
    BUSINESSES[profile.business_id] = cfg
    _wire_event_calendars(profile.business_id, set(cfg.event_lifts.keys()))
    return profile.business_id
