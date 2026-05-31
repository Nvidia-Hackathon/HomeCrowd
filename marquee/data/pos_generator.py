"""
Synthetic POS data generator
==============================
Produces 12 months of realistic hourly revenue records for three fixed
Toronto demo businesses.  The data is deterministic (seeded) and embeds
historically-accurate event spikes so the Signal correlation model can
"discover" meaningful per-business lifts.

The three businesses:
  cafe_roncesvalles     — cafe,    Little Portugal,       lat 43.6503 lng -79.4171
  parkdale_restaurant   — restaurant, Parkdale,           lat 43.6427 lng -79.4420
  entertainment_boutique— retail,  Entertainment District, lat 43.6473 lng -79.3912
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Optional


# ---------------------------------------------------------------------------
# Business configuration
# ---------------------------------------------------------------------------

@dataclass
class BusinessConfig:
    business_id: str
    name: str
    category: str
    neighbourhood: str
    lat: float
    lng: float
    # Open hours: (open_hour, close_hour) — close_hour is exclusive
    weekday_hours: tuple[int, int]
    friday_hours:  tuple[int, int]
    saturday_hours: tuple[int, int]
    sunday_hours:  tuple[int, int]
    # Revenue parameters
    base_weekday_daily: float   # typical Mon-Thu daily revenue
    base_friday_daily:  float
    base_saturday_daily: float
    base_sunday_daily:   float
    # Hourly distribution: list of (center_hour, amplitude, sigma)
    # Will be normalized so they sum to 1 over operating hours
    hourly_peaks: list[tuple[float, float, float]]
    # Seasonal model: amplitude of cosine (0.15 = ±15%), peak month (1-12)
    seasonal_amplitude: float
    seasonal_peak_month: int
    # Event lifts: event_type_key → (mean_lift, std_lift, peak_hours, mix_shift_note)
    event_lifts: dict[str, tuple[float, float, list[int], str]]


BUSINESSES: dict[str, BusinessConfig] = {
    "cafe_roncesvalles": BusinessConfig(
        business_id="cafe_roncesvalles",
        name="Café Roncesvalles",
        category="cafe",
        neighbourhood="Roncesvalles / Little Portugal",
        lat=43.6503,
        lng=-79.4171,
        weekday_hours=(7, 20),
        friday_hours=(7, 21),
        saturday_hours=(8, 21),
        sunday_hours=(8, 20),
        base_weekday_daily=2_200,
        base_friday_daily=2_700,
        base_saturday_daily=3_300,
        base_sunday_daily=2_850,
        hourly_peaks=[
            (8.5,  1.0, 0.9),   # morning espresso rush
            (12.5, 0.5, 0.8),   # lunch sandwich crowd
            (14.8, 0.6, 0.9),   # afternoon coffee
            (17.5, 0.28, 1.0),  # early-evening pre-game crowd (beer + pastries)
        ],
        seasonal_amplitude=0.14,
        seasonal_peak_month=8,
        event_lifts={
            "major_sporting":    (0.31, 0.045, [15, 16, 17, 18, 19],
                                  "Takeout orders +40%, beer 3:1 over coffee, pre-game snacks surge"),
            "cultural_festival": (0.22, 0.055, [11, 12, 13, 14, 15],
                                  "Tourist ratio +35%, larger group orders, longer dwell time"),
            "parade":            (0.12, 0.06,  [11, 12, 13],
                                  "Foot-traffic uplift during parade route hours"),
            "film_permit":       (-0.18, 0.07, [],
                                  "Street access blocked, reduced walk-in foot traffic"),
            "road_restriction":  (-0.22, 0.06, [],
                                  "Road closure suppresses morning commuter traffic"),
        },
    ),

    "parkdale_restaurant": BusinessConfig(
        business_id="parkdale_restaurant",
        name="Parkdale Social",
        category="restaurant",
        neighbourhood="Parkdale",
        lat=43.6427,
        lng=-79.4420,
        weekday_hours=(11, 22),
        friday_hours=(11, 23),
        saturday_hours=(11, 23),
        sunday_hours=(11, 21),
        base_weekday_daily=3_600,
        base_friday_daily=4_800,
        base_saturday_daily=5_400,
        base_sunday_daily=4_100,
        hourly_peaks=[
            (12.5, 0.7, 0.9),   # lunch peak
            (18.5, 1.0, 1.2),   # dinner rush
            (20.5, 0.5, 0.8),   # late dinner / drinks
        ],
        seasonal_amplitude=0.16,
        seasonal_peak_month=8,
        event_lifts={
            "cultural_festival": (0.35, 0.080, [12, 13, 18, 19, 20],
                                  "Caribbean community surge: takeout 2x, large tables, jerk chicken sells out"),
            "major_sporting":    (0.18, 0.060, [17, 18, 19, 20],
                                  "Watch-party crowd, beer + wings combo, group bookings increase"),
            "parade":            (0.10, 0.065, [12, 13, 14],
                                  "Parade route redirects foot traffic past the patio"),
            "road_restriction":  (-0.28, 0.070, [],
                                  "Delivery access blocked, parking gone, regulars stay home"),
            "film_permit":       (-0.12, 0.050, [],
                                  "Street-level access restricted during shoot windows"),
        },
    ),

    "entertainment_boutique": BusinessConfig(
        business_id="entertainment_boutique",
        name="Studio King Boutique",
        category="retail",
        neighbourhood="Entertainment District",
        lat=43.6473,
        lng=-79.3912,
        weekday_hours=(11, 19),
        friday_hours=(11, 20),
        saturday_hours=(10, 20),
        sunday_hours=(12, 18),
        base_weekday_daily=1_900,
        base_friday_daily=2_400,
        base_saturday_daily=3_400,
        base_sunday_daily=2_200,
        hourly_peaks=[
            (13.5, 0.6, 1.0),   # midday browse
            (17.2, 1.0, 1.1),   # after-work + pre-dinner shopping
            (15.0, 0.5, 0.8),   # afternoon window shoppers
        ],
        seasonal_amplitude=0.12,
        seasonal_peak_month=9,   # TIFF month is peak
        event_lifts={
            "cultural_festival": (0.40, 0.090, [13, 14, 15, 16, 17, 18],
                                  "TIFF audience browsing between screenings, higher spend per visit"),
            "major_sporting":    (0.12, 0.050, [14, 15, 16, 17],
                                  "Pre-game shopping, jerseys & merch, bar-adjacent foot traffic"),
            "film_permit":       (0.05, 0.080, [],
                                  "Crew spending nearby; inconsistent — sometimes blocks access"),
            "road_restriction":  (-0.30, 0.080, [],
                                  "Access blocked entirely; King St closures are severe for retail"),
            "parade":            (0.08, 0.055, [12, 13, 14],
                                  "Parade crowds pass nearby — modest walk-in increase"),
        },
    ),
}


# ---------------------------------------------------------------------------
# Historical event calendar  (May 2025 → May 2026)
# These are embedded into the POS data as known lift periods.
# The correlation model will "discover" these from the data.
# ---------------------------------------------------------------------------

@dataclass
class HistoricalEvent:
    event_id: str
    event_type: str            # must match event_lifts keys in BusinessConfig
    date: str                  # YYYY-MM-DD  start date
    duration_days: int
    active_hours: list[int]    # hours-of-day when lift applies
    # Which businesses are within range
    affects_businesses: list[str]
    name: str = ""


_CAFE_HOURS    = list(range(8, 21))    # cafe_roncesvalles Saturday
_REST_HOURS    = list(range(11, 23))   # parkdale_restaurant Friday/Saturday
_BOUTIQUE_HOURS = list(range(10, 20))  # entertainment_boutique Saturday

HISTORICAL_EVENTS: list[HistoricalEvent] = [
    # --- Sporting events near BMO Field ---
    # active_hours spans each business's full operating window so the
    # correlation model can compare a complete game-day vs control-day.
    HistoricalEvent("h01", "major_sporting", "2025-06-07",  1, _CAFE_HOURS,
                    ["cafe_roncesvalles", "parkdale_restaurant"], "Toronto FC vs CF Montreal"),
    HistoricalEvent("h02", "major_sporting", "2025-07-19",  1, _CAFE_HOURS,
                    ["cafe_roncesvalles", "parkdale_restaurant"], "Toronto FC vs New York City FC"),
    HistoricalEvent("h03", "major_sporting", "2025-08-09",  1, _CAFE_HOURS,
                    ["cafe_roncesvalles", "parkdale_restaurant"], "Toronto FC vs LA Galaxy"),
    HistoricalEvent("h04", "major_sporting", "2025-09-13",  1, _CAFE_HOURS,
                    ["cafe_roncesvalles", "parkdale_restaurant"], "Toronto FC vs New England"),
    HistoricalEvent("h05", "major_sporting", "2025-10-04",  1, _BOUTIQUE_HOURS,
                    ["cafe_roncesvalles", "parkdale_restaurant", "entertainment_boutique"],
                    "Toronto Raptors Season Opener Watch Party"),

    # --- Cultural festivals ---
    HistoricalEvent("h06", "cultural_festival", "2025-06-13", 3, [11,12,13,14,15,16],
                    ["cafe_roncesvalles", "entertainment_boutique", "parkdale_restaurant"],
                    "Toronto Pride 2025"),
    HistoricalEvent("h07", "cultural_festival", "2025-07-26", 3, [11,12,13,14,15,16,17],
                    ["cafe_roncesvalles", "parkdale_restaurant"], "Caribana 2025"),
    HistoricalEvent("h08", "cultural_festival", "2025-08-16", 1, [11,12,13,14],
                    ["cafe_roncesvalles", "parkdale_restaurant"], "Roncesvalles Polish Festival Preview"),
    HistoricalEvent("h09", "cultural_festival", "2025-09-04", 11, [12,13,14,15,16,17,18],
                    ["entertainment_boutique", "cafe_roncesvalles"], "TIFF 2025"),
    HistoricalEvent("h10", "cultural_festival", "2025-10-18", 1, [20,21,22,23,0,1,2],
                    ["entertainment_boutique", "cafe_roncesvalles", "parkdale_restaurant"],
                    "Nuit Blanche 2025"),
    HistoricalEvent("h11", "cultural_festival", "2025-12-06", 2, [11,12,13,14,15,16],
                    ["cafe_roncesvalles", "parkdale_restaurant"], "Cavalcade of Lights"),
    HistoricalEvent("h12", "cultural_festival", "2026-02-14", 1, [12,13,14,15,16,17,18],
                    ["cafe_roncesvalles", "parkdale_restaurant", "entertainment_boutique"],
                    "Winterlicious 2026"),
    HistoricalEvent("h13", "cultural_festival", "2026-04-25", 2, [11,12,13,14,15,16],
                    ["cafe_roncesvalles", "parkdale_restaurant"], "Roncesvalles Polish Spring Market"),

    # --- Parades ---
    HistoricalEvent("h14", "parade", "2025-11-16", 1, [11,12,13],
                    ["cafe_roncesvalles", "entertainment_boutique"], "Santa Claus Parade"),
    HistoricalEvent("h15", "parade", "2026-03-21", 1, [11,12,13,14],
                    ["entertainment_boutique", "cafe_roncesvalles"], "St. Patrick's Day Parade"),

    # --- Road restrictions (negative signal training) ---
    HistoricalEvent("h16", "road_restriction", "2025-07-12", 3, list(range(0, 24)),
                    ["cafe_roncesvalles", "parkdale_restaurant"], "Lakeshore Blvd TTC Track Work"),
    HistoricalEvent("h17", "road_restriction", "2025-09-21", 2, list(range(6, 22)),
                    ["entertainment_boutique"], "King St Pilot — Film Festival Traffic Management"),
    HistoricalEvent("h18", "road_restriction", "2025-11-08", 4, list(range(6, 22)),
                    ["cafe_roncesvalles"], "Roncesvalles Watermain Replacement"),
    HistoricalEvent("h19", "road_restriction", "2026-02-01", 5, list(range(6, 22)),
                    ["parkdale_restaurant"], "Queen St W Underground Utilities"),
    HistoricalEvent("h20", "road_restriction", "2026-04-14", 3, list(range(6, 22)),
                    ["entertainment_boutique"], "King St W Repaving"),

    # --- Film permits ---
    HistoricalEvent("h21", "film_permit", "2025-08-21", 1, [8,9,10,11,12,13,14,15,16,17],
                    ["cafe_roncesvalles"], "Film Shoot: Untitled Drama — Roncesvalles"),
    HistoricalEvent("h22", "film_permit", "2025-10-29", 1, [8,9,10,11,12,13,14,15,16],
                    ["parkdale_restaurant"], "Film Shoot: Parkdale Scene — Queen W"),
    HistoricalEvent("h23", "film_permit", "2025-11-12", 1, [8,9,10,11,12,13,14,15,16,17],
                    ["entertainment_boutique"], "Film Shoot: King St Action — Entertainment District"),
    HistoricalEvent("h24", "film_permit", "2026-03-10", 1, [7,8,9,10,11,12,13,14,15,16,17],
                    ["cafe_roncesvalles"], "Film Shoot: Morning Market Scene"),
    HistoricalEvent("h25", "film_permit", "2026-04-05", 1, [9,10,11,12,13,14,15,16,17],
                    ["entertainment_boutique"], "Film Shoot: Fashion Week B-Roll"),
]


# ---------------------------------------------------------------------------
# Core generators
# ---------------------------------------------------------------------------

_DOW_FACTOR = {0: 0.86, 1: 0.90, 2: 0.93, 3: 0.98, 4: 1.18, 5: 1.40, 6: 1.10}


def _seasonal_factor(month: int, amplitude: float, peak_month: int) -> float:
    return 1.0 + amplitude * math.cos(2 * math.pi / 12 * (month - peak_month))


def _open_hours(cfg: BusinessConfig, dow: int) -> tuple[int, int]:
    if dow == 4:   return cfg.friday_hours
    if dow == 5:   return cfg.saturday_hours
    if dow == 6:   return cfg.sunday_hours
    return cfg.weekday_hours


def _daily_base(cfg: BusinessConfig, dow: int) -> float:
    if dow == 4:   return cfg.base_friday_daily
    if dow == 5:   return cfg.base_saturday_daily
    if dow == 6:   return cfg.base_sunday_daily
    return cfg.base_weekday_daily


def _hourly_weights(cfg: BusinessConfig, open_h: int, close_h: int) -> dict[int, float]:
    """Gaussian mixture weights, normalized over operating hours."""
    raw: dict[int, float] = {}
    for h in range(open_h, close_h):
        w = sum(
            amp * math.exp(-((h - ctr) ** 2) / (2 * sig ** 2))
            for ctr, amp, sig in cfg.hourly_peaks
        )
        raw[h] = max(w, 1e-6)
    total = sum(raw.values())
    return {h: v / total for h, v in raw.items()}


def _is_event_hour(dt: datetime, event: HistoricalEvent) -> bool:
    event_start = datetime.strptime(event.date, "%Y-%m-%d")
    event_end   = event_start + timedelta(days=event.duration_days)
    return event_start <= dt < event_end and dt.hour in event.active_hours


def generate_pos_data(
    business_id: str,
    months: int = 12,
    reference_date: Optional[datetime] = None,
) -> list[dict]:
    """
    Generate synthetic hourly POS records for *business_id* covering the
    last *months* months ending at *reference_date* (default: now).

    Each record:
        timestamp       ISO-8601 string (UTC, hourly)
        revenue         float  — door revenue that hour
        transactions    int    — transaction count
        avg_order_value float
        is_event_hour   bool   — was a historical event active?
        event_type      str    — event_type if is_event_hour else ""
    """
    cfg = BUSINESSES[business_id]
    rng = random.Random(42 + sum(ord(c) for c in business_id))

    ref = (reference_date or datetime.utcnow()).replace(
        minute=0, second=0, microsecond=0
    )
    start = ref - timedelta(days=30 * months)

    # Slow per-business weekly revenue drift (random walk), ±20% max. Seeded
    # per business so each gets a distinct trajectory; it steps once per WEEK
    # (not hourly) so it reads like a real revenue trend rather than noise. A
    # dedicated RNG keeps the existing event/noise sampling sequence unchanged.
    drift_rng = random.Random(9_973 + sum(ord(c) for c in business_id))
    n_weeks = (ref - start).days // 7 + 2
    weekly_drift: list[float] = []
    drift_f = 1.0
    for _ in range(n_weeks):
        drift_f *= 1.0 + drift_rng.uniform(-0.045, 0.045)   # small weekly step
        drift_f = max(0.80, min(1.20, drift_f))             # clamp to ±20%
        weekly_drift.append(drift_f)

    records: list[dict] = []
    current = start

    while current < ref:
        dow   = current.weekday()
        month = current.month
        hour  = current.hour

        open_h, close_h = _open_hours(cfg, dow)
        if not (open_h <= hour < close_h):
            current += timedelta(hours=1)
            continue

        # Base hourly revenue
        weights  = _hourly_weights(cfg, open_h, close_h)
        daily_b  = _daily_base(cfg, dow)
        seasonal = _seasonal_factor(month, cfg.seasonal_amplitude, cfg.seasonal_peak_month)
        dow_f    = _DOW_FACTOR[dow]
        base_rev = daily_b * seasonal * weights.get(hour, 0)

        # Apply the slow weekly drift (random walk) so each business trends on
        # its own trajectory instead of a flat baseline. Indexed by week offset
        # from the start of the window.
        week_idx = (current - start).days // 7
        base_rev *= weekly_drift[week_idx] if week_idx < len(weekly_drift) else weekly_drift[-1]

        # Check historical events
        active_event_type = ""
        lift_mult = 1.0
        for ev in HISTORICAL_EVENTS:
            if business_id in ev.affects_businesses and _is_event_hour(current, ev):
                active_event_type = ev.event_type
                if ev.event_type in cfg.event_lifts:
                    mean_l, std_l, _, _ = cfg.event_lifts[ev.event_type]
                    # Flat lift per event hour; forecast applies peak-hour scaling separately
                    sampled_lift = mean_l + rng.gauss(0, std_l)
                    lift_mult = 1.0 + sampled_lift
                break

        # Gaussian noise (±8% of base)
        noise = 1.0 + rng.gauss(0, 0.08)
        rev = max(0.0, base_rev * lift_mult * noise)

        # Transaction count: Poisson-like, avg_order varies by business
        avg_order = {"cafe": 12.5, "restaurant": 28.0, "retail": 55.0}[cfg.category]
        transactions = max(1, int(rev / avg_order + rng.gauss(0, 1)))

        records.append({
            "timestamp":       current.isoformat(),
            "revenue":         round(rev, 2),
            "transactions":    transactions,
            "avg_order_value": round(rev / transactions, 2) if transactions else 0.0,
            "is_event_hour":   bool(active_event_type),
            "event_type":      active_event_type,
        })

        current += timedelta(hours=1)

    return records


def get_business_ids() -> list[str]:
    return list(BUSINESSES.keys())


def get_business_config(business_id: str) -> BusinessConfig:
    return BUSINESSES[business_id]


# ---------------------------------------------------------------------------
# Revenue roll-ups (derived from the synthetic POS history)
# ---------------------------------------------------------------------------

def calculate_total_revenue(months: int = 12) -> dict[str, float]:
    """
    Total summed door revenue over the last *months* for every business.
    Returns {business_id: total_revenue}.
    """
    totals: dict[str, float] = {}
    for business_id in BUSINESSES:
        records = generate_pos_data(business_id, months=months)
        totals[business_id] = round(sum(r["revenue"] for r in records), 2)
    return totals


def revenue_by_month(business_id: str, months: int = 12) -> dict[str, float]:
    """
    Total revenue per calendar month for one business, chronologically sorted.
    Returns {"YYYY-MM": total_revenue}.
    """
    records = generate_pos_data(business_id, months=months)
    by_month: dict[str, float] = {}
    for r in records:
        ym = r["timestamp"][:7]                      # "YYYY-MM"
        by_month[ym] = by_month.get(ym, 0.0) + r["revenue"]
    return {ym: round(by_month[ym], 2) for ym in sorted(by_month)}


def revenue_by_event_vs_baseline(business_id: str, months: int = 12) -> dict:
    """
    Compare revenue during event hours against ordinary (no-event) hours.

    `event_hours_revenue` / `baseline_revenue` are the summed totals of each
    bucket. `event_lift_pct` is the PER-HOUR lift — average revenue in an event
    hour vs an ordinary hour — because event hours are far fewer than baseline
    hours, so comparing the raw totals would understate (not measure) the lift.
    """
    records = generate_pos_data(business_id, months=months)
    event_revs    = [r["revenue"] for r in records if r["is_event_hour"]]
    baseline_revs = [r["revenue"] for r in records if not r["is_event_hour"]]

    event_total    = sum(event_revs)
    baseline_total = sum(baseline_revs)
    event_avg    = event_total / len(event_revs) if event_revs else 0.0
    baseline_avg = baseline_total / len(baseline_revs) if baseline_revs else 0.0
    lift_pct = ((event_avg - baseline_avg) / baseline_avg * 100.0) if baseline_avg else 0.0

    return {
        "event_hours_revenue": round(event_total, 2),
        "baseline_revenue":    round(baseline_total, 2),
        "event_lift_pct":      round(lift_pct, 2),
    }
