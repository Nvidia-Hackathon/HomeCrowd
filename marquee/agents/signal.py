"""
Signal — Correlation & Forecast Engine
========================================
Takes the synthetic POS history for a business and the Pulse event calendar,
builds a per-business correlation model (event_type → revenue lift), and
produces an hour-by-hour 7-day forecast with confidence intervals.

Architecture
------------
1. POS data is loaded from the deterministic synthetic generator.
2. Correlation model is built by comparing revenue during embedded
   historical events against matched control windows (same hour, same
   day-of-week, same season — no active events).
3. Forecast projects the baseline (seasonal × dow × hourly) curve forward,
   applies the correlation lifts for any active upcoming events, and wraps
   the point estimate in 80%/90% confidence bands.

CLI usage:
    python -m marquee.agents.signal \
        --business cafe_roncesvalles \
        [--days 7] \
        [--out signal_output.json]
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import statistics
import sys
from datetime import datetime, timedelta
from typing import Optional

from marquee.data.pos_generator import (
    BUSINESSES,
    HISTORICAL_EVENTS,
    BusinessConfig,
    HistoricalEvent,
    _DOW_FACTOR,
    _daily_base,
    _hourly_weights,
    _open_hours,
    _seasonal_factor,
    generate_pos_data,
    get_business_ids,
)
from marquee.models import BusinessCorrelation, HourlyPoint, SignalResult


# ---------------------------------------------------------------------------
# Upcoming demo events (the 7-day forward window for the demo scenario)
# In production these come from the Pulse agent.
# ---------------------------------------------------------------------------

DEMO_UPCOMING_EVENTS = [
    # FIFA World Cup group-stage matches at / near BMO Field
    {
        "event_id":    "u01",
        "event_name":  "Toronto FC vs Charlotte FC",
        "event_type":  "major_sporting",
        "date":        "2026-05-30",
        "duration_days": 1,
        "active_hours": [17, 18, 19, 20, 21],
        "affects_businesses": ["cafe_roncesvalles", "parkdale_restaurant"],
        "distance_m":  1_200,
        "attendance_tier": "L",
    },
    {
        "event_id":    "u02",
        "event_name":  "FIFA World Cup – Portugal vs Morocco",
        "event_type":  "major_sporting",
        "date":        "2026-06-04",
        "duration_days": 1,
        "active_hours": [15, 16, 17, 18, 19, 20],
        "affects_businesses": ["cafe_roncesvalles", "parkdale_restaurant",
                               "entertainment_boutique"],
        "distance_m":  1_100,
        "attendance_tier": "XL",
    },
    {
        "event_id":    "u03",
        "event_name":  "Film Permit: King St W Production",
        "event_type":  "film_permit",
        "date":        "2026-06-02",
        "duration_days": 1,
        "active_hours": list(range(8, 19)),
        "affects_businesses": ["entertainment_boutique"],
        "distance_m":  150,
        "attendance_tier": "XS",
    },
    {
        "event_id":    "u04",
        "event_name":  "Queen St W Road Restriction",
        "event_type":  "road_restriction",
        "date":        "2026-06-01",
        "duration_days": 3,
        "active_hours": list(range(6, 22)),
        "affects_businesses": ["parkdale_restaurant"],
        "distance_m":  300,
        "attendance_tier": "XS",
    },
    {
        "event_id":    "u05",
        "event_name":  "Doors Open Toronto",
        "event_type":  "cultural_festival",
        "date":        "2026-05-31",
        "duration_days": 2,
        "active_hours": [10, 11, 12, 13, 14, 15, 16, 17],
        "affects_businesses": ["entertainment_boutique", "cafe_roncesvalles",
                               "parkdale_restaurant"],
        "distance_m":  800,
        "attendance_tier": "M",
    },
]


# ---------------------------------------------------------------------------
# Pulse → Signal event adapter
# ---------------------------------------------------------------------------
# Pulse emits PulseEvent dicts (key `type`, with `end_date`, `distance_m`,
# `attendance_tier`, `mobility_score`, but NO `event_type`/`active_hours`/
# `duration_days`/`affects_businesses`).  Signal's forecast loop expects the
# DEMO_UPCOMING_EVENTS shape.  This adapter bridges the two so Signal forecasts
# against the SAME events Pulse surfaced for the business — no divergence.

# Pulse event `type` → Signal event_lifts key.  Generic festivals collapse to
# cultural_festival; construction is an access disruption like a road closure.
_PULSE_TYPE_MAP = {
    "major_sporting":    "major_sporting",
    "cultural_festival": "cultural_festival",
    "festival":          "cultural_festival",
    "parade":            "parade",
    "film_permit":       "film_permit",
    "road_restriction":  "road_restriction",
    "construction":      "road_restriction",
}

# Window of hours during which each event type meaningfully affects a business.
# (cfg peak_hours — the sub-window that gets the extra peak-hour boost — is
# unioned in below so the boost still lands.)
_TYPE_ACTIVE_HOURS = {
    "major_sporting":    list(range(14, 23)),
    "cultural_festival": list(range(10, 19)),
    "parade":            list(range(10, 16)),
    "film_permit":       list(range(8, 19)),
    "road_restriction":  list(range(7, 22)),
}

# How far each event type's foot-traffic effect realistically reaches (metres).
# A stadium pulls crowds from much farther than a film shoot. Used to attenuate
# the learned lift by distance so events Pulse surfaced FAR from the business
# show ~0 impact (they still appear — they just don't move the forecast).
_TYPE_REACH_M = {
    "major_sporting":    2_600.0,
    "cultural_festival": 1_900.0,
    "parade":            1_300.0,
    "film_permit":       500.0,
    "road_restriction":  650.0,
}


def _distance_lift_scale(event_type: str, distance_m: float) -> float:
    """Linear distance decay 1.0 (at the door) → 0.0 (at the type's reach)."""
    reach = _TYPE_REACH_M.get(event_type, 1_300.0)
    if distance_m <= 0:
        return 1.0
    return max(0.0, min(1.0, 1.0 - distance_m / reach))


def normalize_pulse_events(
    pulse_events: list[dict],
    business_id: str,
) -> list[dict]:
    """
    Convert Pulse event dicts into the shape Signal's forecast loop consumes.

    Only forward-looking events with a concrete date survive (a forecast point
    needs a date to attach to — Pulse road restrictions carry no date and are
    surfaced as disruptions elsewhere).  Deduplicates by event_id.
    """
    cfg = BUSINESSES.get(business_id)
    seen: set[str] = set()
    out: list[dict] = []

    for e in pulse_events or []:
        date = e.get("date")
        if not date:
            continue  # no date → can't place on the hourly timeline
        eid = str(e.get("event_id") or f"pulse-{len(out)}")
        if eid in seen:
            continue
        seen.add(eid)

        raw_type = e.get("type") or e.get("event_type") or "festival"
        etype = _PULSE_TYPE_MAP.get(raw_type, "cultural_festival")
        # Keep only event types this business actually models.
        if cfg and etype not in cfg.event_lifts:
            continue

        # Duration from the date span when Pulse provides an end date.
        duration = 1
        end_date = e.get("end_date")
        if end_date:
            try:
                d0 = datetime.strptime(date[:10], "%Y-%m-%d")
                d1 = datetime.strptime(end_date[:10], "%Y-%m-%d")
                duration = max(1, (d1 - d0).days + 1)
            except (ValueError, TypeError):
                duration = 1

        active_hours = sorted(set(_TYPE_ACTIVE_HOURS.get(etype, list(range(10, 19)))))
        if cfg:
            _, _, cfg_peaks, _ = cfg.event_lifts.get(etype, (0, 0, [], ""))
            if cfg_peaks:
                active_hours = sorted(set(active_hours) | set(cfg_peaks))

        dist = float(e.get("distance_m", 0.0) or 0.0)
        out.append({
            "event_id":           eid,
            "event_name":         e.get("event_name") or "Nearby Event",
            "event_type":         etype,
            "date":               date[:10],
            "duration_days":      duration,
            "active_hours":       active_hours,
            "affects_businesses": [business_id],  # Pulse already radius-filtered
            "distance_m":         dist,
            # Attenuate the learned lift by how far the event is from the door —
            # so far/no-impact events still surface but barely move the forecast.
            "lift_scale":         round(_distance_lift_scale(etype, dist), 3),
            "mobility_score":     e.get("mobility_score", 0.0) or 0.0,
            "attendance_tier":    e.get("attendance_tier", "") or "",
        })

    return out


# ---------------------------------------------------------------------------
# Correlation model building
# ---------------------------------------------------------------------------

def _get_control_hours(
    pos_data: list[dict],
    target_hour: int,
    target_dow: int,
    target_month: int,
    excluded_periods: list[tuple[str, str]],
) -> list[dict]:
    """
    Return POS rows for the same hour/dow/season bucket with no active events.
    Season bucket: ±2 months from target_month.
    """
    rows = []
    for row in pos_data:
        if row["is_event_hour"] or row["event_type"]:
            continue
        ts = datetime.fromisoformat(row["timestamp"])
        if ts.hour != target_hour or ts.weekday() != target_dow:
            continue
        if abs((ts.month - target_month + 6) % 12 - 6) > 2:
            continue
        skip = False
        for excl_start, excl_end in excluded_periods:
            if excl_start <= row["timestamp"] <= excl_end:
                skip = True
                break
        if not skip:
            rows.append(row)
    return rows


def build_correlation_model(
    business_id: str,
    pos_data: list[dict],
) -> list[BusinessCorrelation]:
    """
    Build per-event-type correlations by comparing revenue during
    embedded historical events against matched control windows.

    Revenues are normalized by their expected base (seasonal × dow ×
    hourly_weight) before comparison.  This eliminates seasonal and
    day-of-week confounds and recovers the true event-driven lift.
    Each historical event produces ONE lift measurement (average
    normalized index over the event window), keeping the per-event-type
    sample set at the level of distinct events rather than individual hours.
    """
    cfg = BUSINESSES[business_id]

    ts_to_row: dict[str, dict] = {r["timestamp"]: r for r in pos_data}

    lift_by_type: dict[str, list[float]] = {}
    event_hours_by_type: dict[str, list[int]] = {}

    for ev in HISTORICAL_EVENTS:
        if business_id not in ev.affects_businesses:
            continue
        if ev.event_type not in cfg.event_lifts:
            continue

        ev_start = datetime.strptime(ev.date, "%Y-%m-%d")
        excl = [
            (ev_start.isoformat(),
             (ev_start + timedelta(days=ev.duration_days)).isoformat())
        ]

        event_indices: list[float] = []   # normalized revenue during event
        control_indices: list[float] = [] # normalized revenue during matched controls

        for d in range(ev.duration_days):
            day = ev_start + timedelta(days=d)
            for h in ev.active_hours:
                ts = day.replace(hour=h).isoformat()
                if ts not in ts_to_row or not ts_to_row[ts]["is_event_hour"]:
                    continue

                ts_dt   = datetime.fromisoformat(ts)
                base_ev = _base_hourly_revenue(cfg, ts_dt)
                if base_ev <= 0:
                    continue
                # Normalize out seasonal + dow + hourly shape
                event_indices.append(ts_to_row[ts]["revenue"] / base_ev)

                # Matched control: same hour, same dow, no events, ±2 months
                ctrl_rows = _get_control_hours(
                    pos_data, h, ts_dt.weekday(), ts_dt.month, excl
                )
                for ctrl_row in ctrl_rows:
                    ctrl_dt   = datetime.fromisoformat(ctrl_row["timestamp"])
                    base_ctrl = _base_hourly_revenue(cfg, ctrl_dt)
                    if base_ctrl > 0:
                        control_indices.append(ctrl_row["revenue"] / base_ctrl)

        if not event_indices or not control_indices:
            continue

        event_norm = statistics.mean(event_indices)
        ctrl_norm  = statistics.mean(control_indices)
        # ctrl_norm ≈ 1.0 after normalization; include it for robustness
        lift = event_norm / ctrl_norm - 1.0 if ctrl_norm > 0 else event_norm - 1.0

        if ev.event_type not in lift_by_type:
            lift_by_type[ev.event_type] = []
            event_hours_by_type[ev.event_type] = []

        lift_by_type[ev.event_type].append(lift)
        event_hours_by_type[ev.event_type].extend(ev.active_hours)

    correlations: list[BusinessCorrelation] = []

    for etype, lifts in lift_by_type.items():
        mean_l = statistics.mean(lifts)
        std_l  = statistics.stdev(lifts) if len(lifts) > 1 else abs(mean_l) * 0.18
        cv     = std_l / abs(mean_l) if mean_l != 0 else 1.0
        conf   = round(min(0.95, 1.0 / (1.0 + cv)), 3)

        # Deduplicate peak hours
        all_hrs = sorted(set(event_hours_by_type[etype]))
        # Keep only hours that appear in cfg peak_hours definition
        _, _, cfg_peaks, mix_note = cfg.event_lifts[etype]
        peak_hrs = [h for h in all_hrs if h in cfg_peaks] or all_hrs[:4]

        # Radar score: map lift to 0-100
        # Positive events: higher lift = higher score
        # Negative events (disruption): lower (more negative) lift = higher disruption score
        if mean_l >= 0:
            radar = round(min(100, mean_l * 200), 1)
        else:
            radar = round(max(-100, mean_l * 200), 1)   # negative for disruptions

        correlations.append(BusinessCorrelation(
            event_type=etype,
            revenue_lift_pct=round(mean_l, 4),
            revenue_lift_std_pct=round(std_l, 4),
            confidence=conf,
            sample_count=len(lifts),
            peak_hours=peak_hrs,
            customer_mix_shift=mix_note,
            notes=(
                f"Based on {len(lifts)} historical instance(s); "
                f"CV={round(cv * 100, 1)}%"
            ),
            radar_score=radar,
        ))

    # Sort: biggest absolute lift first
    correlations.sort(key=lambda c: abs(c.revenue_lift_pct), reverse=True)
    return correlations


# ---------------------------------------------------------------------------
# DNA Radar — 6-dimension profile
# ---------------------------------------------------------------------------

def _seasonal_variance_score(pos_data: list[dict]) -> float:
    """
    Real seasonal-variance axis: how much this business's *non-event* revenue
    swings across the calendar year.  Computed as the coefficient of variation
    of mean monthly revenue (event hours excluded so the score reflects the
    underlying seasonal curve, not event spikes), scaled to 0–100.

    Two businesses with different seasonal_amplitude / peak_month land on
    visibly different scores — no hardcoded constant.
    """
    monthly: dict[int, list[float]] = {}
    for r in pos_data:
        if r.get("is_event_hour") or r.get("event_type"):
            continue
        rev = r.get("revenue", 0.0)
        if rev <= 0:
            continue
        month = datetime.fromisoformat(r["timestamp"]).month
        monthly.setdefault(month, []).append(rev)

    month_means = [statistics.mean(v) for v in monthly.values() if v]
    if len(month_means) < 2:
        return 0.0
    grand = statistics.mean(month_means)
    if grand <= 0:
        return 0.0
    cv = statistics.pstdev(month_means) / grand
    # CV for these businesses runs ~0.05–0.12; ×650 spreads them across a
    # legible 30–80 band while staying clamped to 0–100.
    return round(min(100.0, max(0.0, cv * 650)), 1)


def compute_dna_radar(
    correlations: list[BusinessCorrelation],
    pos_data: list[dict],
) -> dict[str, float]:
    """
    Map correlation model output to the 6 DNA radar axes (0–100).
    Positive = uplift response, negative = disruption sensitivity.
    All six axes are computed from this business's real POS-derived data —
    none are hardcoded.
    """
    corr_map: dict[str, BusinessCorrelation] = {c.event_type: c for c in correlations}

    def _score(etype: str) -> float:
        c = corr_map.get(etype)
        if c is None:
            return 0.0
        return round(min(100, max(-100, c.revenue_lift_pct * 200)), 1)

    return {
        "Sporting Events":      max(0.0, _score("major_sporting")),
        "Cultural Festivals":   max(0.0, _score("cultural_festival")),
        "Film Shoots":          _score("film_permit"),      # may be negative
        "Road Closures":        _score("road_restriction"), # typically negative
        "Parades":              max(0.0, _score("parade")),
        "Seasonal Variance":    _seasonal_variance_score(pos_data),
    }


# ---------------------------------------------------------------------------
# Forecast generation
# ---------------------------------------------------------------------------

def _base_hourly_revenue(cfg: BusinessConfig, dt: datetime) -> float:
    """Compute the baseline revenue for a single hour with no event active."""
    dow  = dt.weekday()
    open_h, close_h = _open_hours(cfg, dow)
    if not (open_h <= dt.hour < close_h):
        return 0.0
    weights  = _hourly_weights(cfg, open_h, close_h)
    daily_b  = _daily_base(cfg, dow)
    seasonal = _seasonal_factor(dt.month, cfg.seasonal_amplitude, cfg.seasonal_peak_month)
    return daily_b * seasonal * weights.get(dt.hour, 0.0)


def _base_hourly_std(pos_data: list[dict], hour: int, dow: int) -> float:
    """
    Historical std of non-event revenue at this (hour, dow) combination.
    Used for the baseline confidence band width.
    """
    samples = [
        r["revenue"]
        for r in pos_data
        if not r["is_event_hour"]
        and datetime.fromisoformat(r["timestamp"]).hour == hour
        and datetime.fromisoformat(r["timestamp"]).weekday() == dow
    ]
    if len(samples) < 3:
        return 0.0
    return statistics.stdev(samples)


def _active_upcoming(dt: datetime, upcoming: list[dict], business_id: str) -> list[dict]:
    """Return upcoming events active at this datetime for this business."""
    active = []
    for ev in upcoming:
        if business_id not in ev.get("affects_businesses", []):
            continue
        ev_start = datetime.strptime(ev["date"], "%Y-%m-%d")
        ev_end   = ev_start + timedelta(days=ev.get("duration_days", 1))
        if ev_start <= dt < ev_end and dt.hour in ev.get("active_hours", []):
            active.append(ev)
    return active


def _net_event_lift(
    dt: datetime,
    active_events: list[dict],
    corr_map: dict[str, BusinessCorrelation],
    cfg_lifts: dict[str, tuple],
) -> tuple[float, float, list[dict]]:
    """
    Returns (net_lift, lift_std, event_detail_list).
    When multiple events are active the most impactful lift wins
    (negative lifts are additive with the positive).
    """
    pos_lift  = 0.0
    neg_lift  = 0.0
    lift_std  = 0.0
    details   = []

    for ev in active_events:
        etype = ev["event_type"]
        corr  = corr_map.get(etype)
        if corr is None:
            continue

        # Distance attenuation: an event Pulse surfaced far from the door barely
        # moves this business's revenue, even if its type is normally high-lift.
        scale = ev.get("lift_scale", 1.0)
        lift = corr.revenue_lift_pct * scale

        # Peak-hour boost
        _, _, peak_hrs, _ = cfg_lifts.get(etype, (0, 0, [], ""))
        if peak_hrs and dt.hour in peak_hrs:
            lift *= 1.25

        if lift >= 0:
            pos_lift = max(pos_lift, lift)
        else:
            neg_lift += lift   # additive for disruptions

        lift_std = max(lift_std, corr.revenue_lift_std_pct * scale)
        details.append({
            "event_id":       ev["event_id"],
            "event_name":     ev["event_name"],
            "event_type":     etype,
            "lift_pct":       round(lift * 100, 1),
            "confidence":     corr.confidence,
            "attendance_tier": ev.get("attendance_tier", ""),
            "customer_mix_shift": corr.customer_mix_shift,
            "peak_hours":     corr.peak_hours,
            "distance_m":     ev.get("distance_m", 0.0),
        })

    net = pos_lift + neg_lift
    return net, lift_std, details


def generate_forecast(
    business_id: str,
    pos_data: list[dict],
    correlations: list[BusinessCorrelation],
    upcoming_events: Optional[list[dict]] = None,
    days: int = 7,
    reference_date: Optional[datetime] = None,
) -> list[HourlyPoint]:
    """
    Generate an hour-by-hour forecast for the next *days* days.
    Returns only operating hours.
    """
    if upcoming_events is None:
        upcoming_events = DEMO_UPCOMING_EVENTS

    cfg      = BUSINESSES[business_id]
    corr_map = {c.event_type: c for c in correlations}

    # Anchor the window to the START of the reference day (00:00), not the
    # current hour. Otherwise an event happening TODAY can fall off the front of
    # the window (its operating hours are already in the past) and the calendar
    # shows days N+1..N+14 instead of N..N+13. Flooring to midnight guarantees
    # the forecast spans exactly `days` full calendar days beginning today, so
    # every in-window event — including today's — lands in the 14-day bar.
    ref   = (reference_date or datetime.utcnow()).replace(
        hour=0, minute=0, second=0, microsecond=0
    )
    end   = ref + timedelta(days=days)

    # Pre-compute per-(hour, dow) std from historical data for CI calculation
    std_cache: dict[tuple[int, int], float] = {}

    points: list[HourlyPoint] = []
    current = ref

    while current < end:
        dow      = current.weekday()
        open_h, close_h = _open_hours(cfg, dow)

        if not (open_h <= current.hour < close_h):
            current += timedelta(hours=1)
            continue

        base_rev = _base_hourly_revenue(cfg, current)
        if base_rev <= 0:
            current += timedelta(hours=1)
            continue

        # Historical std for this (hour, dow) pair
        key = (current.hour, dow)
        if key not in std_cache:
            std_cache[key] = _base_hourly_std(pos_data, current.hour, dow)
        base_std = std_cache[key] if std_cache[key] > 0 else base_rev * 0.10

        # Active events
        active = _active_upcoming(current, upcoming_events, business_id)
        net_lift, lift_std, event_details = _net_event_lift(
            current, active, corr_map, cfg.event_lifts
        )

        predicted = base_rev * (1.0 + net_lift)

        # Confidence intervals
        # Total variance = baseline variance + lift uncertainty
        total_var = base_std**2 + (base_rev * lift_std)**2
        total_std = math.sqrt(total_var)

        lower_80 = max(0.0, predicted - 1.282 * total_std)
        upper_80 =          predicted + 1.282 * total_std
        lower_90 = max(0.0, predicted - 1.645 * total_std)
        upper_90 =          predicted + 1.645 * total_std

        # Industry "generic tool" line: a flat city-average +12% bump, applied
        # only to genuine OPPORTUNITY hours (net positive lift). A generic tool
        # would not predict a boost during a disruption — earlier it added +12%
        # even on road-closure hours, which inflated the comparison nonsensically.
        industry_lift = 0.12 if (active and net_lift > 0) else 0.0
        generic = base_rev * (1.0 + industry_lift)

        # Revenue index: normalized to the average revenue for this business
        # Use a simple normalization: divide by the median hourly base
        avg_hourly = (cfg.base_weekday_daily + cfg.base_saturday_daily) / 2 / 13
        rev_index  = round(predicted / max(avg_hourly, 1), 3)

        points.append(HourlyPoint(
            datetime_utc=current.isoformat(),
            date=current.date().isoformat(),
            hour=current.hour,
            day_of_week=current.strftime("%A"),
            base_revenue=round(base_rev, 2),
            predicted_revenue=round(predicted, 2),
            lower_80=round(lower_80, 2),
            upper_80=round(upper_80, 2),
            lower_90=round(lower_90, 2),
            upper_90=round(upper_90, 2),
            revenue_index=rev_index,
            generic_baseline_revenue=round(generic, 2),
            active_events=event_details,
            event_lift_pct=round(net_lift * 100, 1),
        ))

        current += timedelta(hours=1)

    return points


# ---------------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------------

def run_signal(
    business_id: str,
    upcoming_events: Optional[list[dict]] = None,
    days: int = 7,
    reference_date: Optional[datetime] = None,
) -> SignalResult:
    """
    Full Signal pipeline for *business_id*.

    1. Generate / load 12-month POS history.
    2. Build correlation model.
    3. Compute DNA radar scores.
    4. Generate 7-day hour-by-hour forecast with CIs.
    5. Assemble summary statistics.
    """
    cfg = BUSINESSES[business_id]
    ref = reference_date or datetime.utcnow()

    print(f"[signal] generating POS data for {business_id}…", file=sys.stderr)
    pos_data = generate_pos_data(business_id, months=12, reference_date=ref)
    print(f"[signal] {len(pos_data):,} hourly records generated", file=sys.stderr)

    print(f"[signal] building correlation model…", file=sys.stderr)
    # PART 1 (NVIDIA): the cuML/scikit-learn RandomForestRegressor backend is the
    # genuine PRIMARY path when its deps are present; on any failure (no
    # cuml/sklearn, or a runtime error) we fall back to the hand-rolled
    # statistical model so the pipeline never breaks and the output shape is
    # identical.  The active path is logged honestly — never silently.
    from marquee import perf

    correlation_backend = "statistical"
    with perf.timed("signal_correlation", n=len(pos_data), path="statistical") as _pt:
        try:
            from marquee.agents import signal_model

            correlations = signal_model.build_correlation_model_ml(business_id, pos_data)
            correlation_backend = signal_model.ml_backend() or "ml"
        except Exception as ml_err:
            print(
                f"[signal] correlation model: statistical fallback "
                f"({ml_err.__class__.__name__}: {ml_err})",
                file=sys.stderr,
            )
            correlations = build_correlation_model(business_id, pos_data)
            correlation_backend = "statistical"
        # path = the backend that actually produced the correlations
        # (cuml | sklearn | statistical).
        _pt["path"] = correlation_backend

    print(
        f"[Homecrowd][signal] correlation_backend={correlation_backend}",
        file=sys.stderr,
    )

    # Honest events-source log: Pulse-driven (the normal demo path) vs the
    # hardcoded DEMO_UPCOMING_EVENTS fallback when Pulse surfaced nothing.
    if upcoming_events:
        print(
            f"[Homecrowd][signal] events source=pulse n={len(upcoming_events)}",
            file=sys.stderr,
        )
    else:
        print(
            f"[Homecrowd][signal] events source=demo_fallback "
            f"n={len(DEMO_UPCOMING_EVENTS)}",
            file=sys.stderr,
        )

    dna_radar = compute_dna_radar(correlations, pos_data)

    print(f"[signal] generating {days}-day forecast…", file=sys.stderr)
    forecast = generate_forecast(
        business_id, pos_data, correlations,
        upcoming_events=upcoming_events,
        days=days,
        reference_date=ref,
    )

    # All Signal headline figures share ONE basis: the business's own forecast
    # baseline with no nearby events (`base_revenue` per hour). This is the
    # honest "what would you make on an ordinary week" line, and comparing the
    # event-aware forecast against it gives a self-consistent set of numbers
    # (the % always equals the ratio of the two dollar totals).
    if not forecast:
        total_pred = total_base = 0.0
    else:
        total_pred = sum(p.predicted_revenue for p in forecast)
        total_base = sum(p.base_revenue for p in forecast)

    # Net event impact over the whole window — consistent with the two dollar
    # totals shown beside it. Positive when opportunities outweigh disruptions,
    # negative when a window is disruption-heavy. Over a long window this trends
    # small (most hours are event-free); that is mathematically correct, so the
    # eye-catching number belongs to the peak event / event-day figures below.
    delta_pct = (total_pred - total_base) / total_base if total_base > 0 else 0.0

    # The "on the days that matter" figure: lift measured ONLY over opportunity
    # hours (net lift > 5%), against those same hours' baseline. Same basis as
    # everything else, just scoped to event days — so it's a higher number
    # without contradicting the whole-window totals.
    upside = [p for p in forecast if p.event_lift_pct > 5.0]
    if upside:
        up_pred = sum(p.predicted_revenue for p in upside)
        up_base = sum(p.base_revenue for p in upside)
        opportunity_edge_pct = (up_pred - up_base) / up_base if up_base > 0 else 0.0
    else:
        opportunity_edge_pct = delta_pct

    # Find the single peak event point
    peak_point = max(forecast, key=lambda p: p.event_lift_pct, default=None)
    peak_event_summary = None
    if peak_point and peak_point.active_events:
        ev = peak_point.active_events[0]
        peak_event_summary = {
            "event_name":     ev["event_name"],
            "event_type":     ev.get("event_type", ""),
            "date":           peak_point.date,
            "peak_hour":      peak_point.hour,
            "peak_hours":     ev.get("peak_hours", []),
            "lift_pct":       peak_point.event_lift_pct,
            "confidence":     ev["confidence"],
            "attendance_tier": ev.get("attendance_tier", ""),
            "customer_mix_shift": ev.get("customer_mix_shift", ""),
            "predicted_rev":  peak_point.predicted_revenue,
            "generic_rev":    peak_point.generic_baseline_revenue,
        }

    # One summary row per upcoming event (deduped), INCLUDING far/low-impact
    # ones so the panel reflects everything Pulse surfaced — they just read as
    # "minimal impact". Built from the real forecast numbers, not hardcoded.
    event_summaries = _build_event_summaries(forecast)

    # Narrative insights
    insights = _build_insights(business_id, correlations, forecast, peak_event_summary)

    return SignalResult(
        business_id=business_id,
        business_name=cfg.name,
        forecast_generated=ref,
        forecast_start=forecast[0].datetime_utc if forecast else ref.isoformat(),
        forecast_end=forecast[-1].datetime_utc if forecast else ref.isoformat(),
        pos_months_of_data=12,
        correlation_model=correlations,
        dna_radar=dna_radar,
        hourly_forecast=forecast,
        total_forecast_revenue=round(total_pred, 2),
        # `total_generic_revenue` now carries the no-event baseline total (the
        # field name is kept for back-compat with the dashboard/JSON contract).
        total_generic_revenue=round(total_base, 2),
        marquee_vs_generic_delta_pct=round(delta_pct * 100, 2),
        opportunity_edge_pct=round(opportunity_edge_pct * 100, 2),
        peak_event=peak_event_summary,
        insights=insights,
        event_summaries=event_summaries,
    )


def _impact_level(lift_pct: float) -> str:
    """Bucket a forecast lift into a plain-language impact level."""
    a = abs(lift_pct)
    if a < 2:   return "none"
    if a < 8:   return "low"
    if a < 20:  return "moderate"
    return "high"


def _build_event_summaries(forecast: list[HourlyPoint]) -> list[dict]:
    """
    Collapse the forecast's per-hour active_events into one row per event, using
    the hour where each event's |lift| peaks. Distance-attenuated lift means far
    events land at ~0% (impact_level="none") yet still appear.
    """
    best: dict[str, dict] = {}
    for p in forecast:
        for e in p.active_events:
            eid = e["event_id"]
            cur = best.get(eid)
            if cur is None or abs(e["lift_pct"]) > abs(cur["lift_pct"]):
                best[eid] = {
                    "event_id":           eid,
                    "event_name":         e["event_name"],
                    "event_type":         e.get("event_type", ""),
                    "date":               p.date,
                    "peak_hour":          p.hour,
                    "peak_hours":         e.get("peak_hours", []),
                    "lift_pct":           e["lift_pct"],
                    "confidence":         e.get("confidence", 0.0),
                    "attendance_tier":    e.get("attendance_tier", ""),
                    "customer_mix_shift": e.get("customer_mix_shift", ""),
                    "distance_m":         e.get("distance_m", 0.0),
                }
    summaries = list(best.values())
    for s in summaries:
        s["impact_level"] = _impact_level(s["lift_pct"])
        s["direction"]    = "uplift" if s["lift_pct"] >= 0 else "disruption"
    # Most impactful first; same-impact ties broken by date.
    summaries.sort(key=lambda s: (-abs(s["lift_pct"]), s["date"]))
    return summaries


def _build_insights(
    business_id: str,
    correlations: list[BusinessCorrelation],
    forecast: list[HourlyPoint],
    peak_event: Optional[dict],
) -> list[str]:
    cfg   = BUSINESSES[business_id]
    lines = []

    if peak_event and abs(peak_event["lift_pct"]) >= 5:
        direction = "up" if peak_event["lift_pct"] > 0 else "down"
        lines.append(
            f"Revenue {direction} {abs(peak_event['lift_pct']):.0f}% on "
            f"{peak_event['event_name']} day ({peak_event['date']}), "
            f"specifically around {peak_event['peak_hour']}:00. "
            f"Confidence: {int(peak_event['confidence']*100)}%."
        )

    for corr in correlations[:3]:
        if corr.revenue_lift_pct > 0.05:
            lines.append(
                f"{corr.event_type.replace('_', ' ').title()} events → "
                f"+{corr.revenue_lift_pct*100:.0f}% avg lift "
                f"(confidence {int(corr.confidence*100)}%). "
                f"{corr.customer_mix_shift}"
            )
        elif corr.revenue_lift_pct < -0.05:
            lines.append(
                f"{corr.event_type.replace('_', ' ').title()} events → "
                f"{corr.revenue_lift_pct*100:.0f}% avg impact. "
                f"{corr.customer_mix_shift}"
            )

    # Flag any disruption events in the forecast window
    disruptions = [
        p for p in forecast
        if p.event_lift_pct < -5
    ]
    if disruptions:
        unique_days = sorted({p.date for p in disruptions})
        lines.append(
            f"Disruption risk on {', '.join(unique_days[:3])} — "
            f"reduced foot traffic expected due to nearby road/filming restrictions."
        )

    return lines


# ---------------------------------------------------------------------------
# Detailed insight — Nemotron-generated narrative (deterministic fallback)
# ---------------------------------------------------------------------------

def _fallback_event_narrative(s: dict) -> dict:
    """Deterministic per-event explanation when the model is unavailable.

    Still derived entirely from the computed numbers — not a canned string."""
    lift = s["lift_pct"]
    lvl  = s["impact_level"]
    etype = (s.get("event_type") or "").replace("_", " ")
    dist = s.get("distance_m") or 0
    near = "right by you" if dist < 400 else (f"~{int(round(dist/100)*100)} m away" if dist < 1500 else f"{dist/1000:.1f} km away")
    if lvl == "none":
        narrative = (f"{s['event_name']} is a {etype} {near} — too far to move your "
                     f"foot traffic, so we forecast no material change.")
        ops = "No action needed for this one."
    elif lift >= 0:
        narrative = (f"{s['event_name']} is a {etype} {near}. We forecast a "
                     f"+{lift:.0f}% revenue lift at {int(s['confidence']*100)}% confidence, "
                     f"strongest around {s.get('peak_hour')}:00.")
        ops = ("Staff up and pre-prep your top sellers." if lift >= 20
               else "Add a little prep and a hand on the floor.")
    else:
        narrative = (f"{s['event_name']} is a {etype} {near}. Expect a {lift:.0f}% "
                     f"dip at {int(s['confidence']*100)}% confidence as access tightens.")
        ops = "Lean on delivery and walk-in; trim perishable prep."
    if s.get("customer_mix_shift"):
        narrative += f" Customer mix: {s['customer_mix_shift']}."
    return {"event_id": s["event_id"], "narrative": narrative, "ops_note": ops}


def _fallback_overall(business_name: str, totals: dict, summaries: list[dict]) -> str:
    n = len(summaries)
    up = sum(1 for s in summaries if s["lift_pct"] >= 8)
    dn = sum(1 for s in summaries if s["lift_pct"] <= -8)
    delta = totals.get("delta_pct", 0.0)
    bits = [f"Over the next 14 days {business_name} should see "
            f"${totals.get('forecast', 0):,.0f} versus ${totals.get('generic', 0):,.0f} "
            f"from a generic city-average model"]
    if delta >= 0:
        bits.append(f", a +{delta:.1f}% edge on the days that matter")
    bits.append(f". Of {n} nearby event{'' if n == 1 else 's'}, {up} drive real upside and "
                f"{dn} pose access risk; the rest are too far to matter.")
    return "".join(bits)


def synthesize_signal_insight(
    business_name: str,
    event_summaries: list[dict],
    totals: dict,
    timeout: float = 70.0,
) -> tuple[dict, str]:
    """
    Generate the detailed "what it means" brief with the local Nemotron model,
    grounded in the REAL computed numbers (per-event lift, confidence, distance,
    customer-mix). Returns ({overall, events:[{event_id,narrative,ops_note}]},
    model_label). Falls back to a deterministic, number-derived template on any
    failure so the demo never breaks — logged honestly, never silently.
    """
    # Only ask the model to write prose for events that actually matter — the
    # far / no-impact ones get a deterministic, number-derived line (it's
    # obvious and keeps the model's job small enough to finish quickly).
    # Ask the model only for events that matter — far/no-impact ones get an
    # obvious number-derived line. Reference each by a short token (E1, E2…) the
    # small model can echo reliably (it mangles long ids / nested JSON).
    top = [s for s in event_summaries if s["impact_level"] != "none"][:6]
    if not top:
        top = event_summaries[:3]
    token_to_id = {}
    lines = []
    for i, s in enumerate(top, 1):
        tok = f"E{i}"
        token_to_id[tok] = s["event_id"]
        d = s.get("distance_m") or 0
        lines.append(
            f"{tok}: {s['event_name']} — {s.get('event_type')}, {d:.0f}m away, "
            f"forecast {s['lift_pct']:+.0f}% at {int(s['confidence']*100)}% confidence, "
            f"peaks {s.get('peak_hour')}:00, customer mix: {s.get('customer_mix_shift') or 'n/a'}"
        )
    facts = "\n".join(lines)
    # Line-based contract with index tokens (small models emit broken nested
    # JSON and can't echo long ids): "OVERALL: ..." then "E1: narrative -- ops".
    prompt = (
        f"You advise a Toronto small business: {business_name}.\n"
        f"Its 14-day forecast is ${totals.get('forecast',0):,.0f} vs "
        f"${totals.get('generic',0):,.0f} for a generic model "
        f"({totals.get('delta_pct',0):+.1f}% edge).\n"
        f"Nearby events (already distance-adjusted):\n{facts}\n\n"
        "Write owner-facing analysis as PLAIN TEXT lines, no markdown, no JSON.\n"
        "First line: 'OVERALL: <2-3 sentence summary>'.\n"
        "Then ONE line per event: '<TOKEN>: <2-3 sentences in your OWN words "
        "explaining what it means for this business and why> -- <one concrete action>'.\n"
        "Do NOT just repeat the stats — interpret them for the owner in your own "
        "words, specific to THIS event and business.\n"
        f"Use these exact tokens: {', '.join(token_to_id)}. "
        "Format only (write your own wording, do not copy this): "
        "'E1: <why this event moves revenue here> -- <specific action>'."
    )
    try:
        from marquee.agents import llm
        raw = llm.complete(
            prompt,
            system="You are a precise retail-ops analyst. Follow the line format exactly.",
            max_tokens=1500,
            temperature=0.3,
            timeout=timeout,
        )
        overall = ""
        by_id: dict[str, dict] = {}
        seen_narratives: set[str] = set()   # drop byte-identical parroted dupes
        for ln in raw.splitlines():
            ln = ln.strip()
            if not ln:
                continue
            if ln.upper().startswith("OVERALL:"):
                # Scrub any leaked parse-handle token (E1/E2…) the model echoed
                # into the summary — same rule as the per-event lines below, so
                # no internal handle ever reaches the UI.
                overall = re.sub(r"\s*\(?\bE\d+\b\)?\s*", " ",
                                 ln.split(":", 1)[1]).strip()
                continue
            m = re.match(r"^[-•*\s]*(E\d+)\s*[:.\)-]\s*(.+)$", ln)
            if not m:
                continue
            tok, rest = m.group(1), m.group(2).strip()
            eid = token_to_id.get(tok)
            if not eid:
                continue
            # Split narrative from action on the first '--' or '||' (NOT em-dash,
            # which the model uses inside normal prose).
            parts = re.split(r"\s*(?:--|\|\|)\s*", rest, maxsplit=1)
            narrative = parts[0].strip()
            ops = parts[1].strip() if len(parts) > 1 else ""
            # Strip any leaked index token the model echoed inside the prose
            # ("…cultural festival event E2 being held nearby…") — E1/E2/… are
            # parse-only handles and must never reach the UI.
            narrative = re.sub(r"\s*\bE\d+\b\s*", " ", narrative).strip()
            ops       = re.sub(r"\s*\bE\d+\b\s*", " ", ops).strip()
            # Reject lines where the model parroted stats instead of interpreting:
            # the window dollar totals ($70,288), the generic-model line, the
            # distance echo, or the raw "+X% at Y% confidence". Those fall back to
            # the per-event template so every card reads distinctly.
            junk = re.search(
                r"\bE\d+\b"                 # a token still leaking through
                r"|\$\s?\d[\d,]{3,}"        # quoted window total, e.g. $70,288
                r"|14[-\s]day forecast"
                r"|generic model"
                r"|\d+\s*m away"
                r"|forecast\s*[+-]?\d"
                r"|%\s*at\s*\d",
                narrative, re.I,
            )
            norm = re.sub(r"\s+", " ", narrative).lower()
            if (narrative and not junk and len(narrative) > 25
                    and norm not in seen_narratives):
                seen_narratives.add(norm)
                by_id[eid] = {"narrative": narrative, "ops_note": ops}
        if not by_id and not overall:
            raise ValueError("model output did not match the expected format")
        # Merge: model prose where present, deterministic fallback per missing event.
        events = []
        for s in event_summaries:
            m = by_id.get(s["event_id"])
            if m:
                fb = _fallback_event_narrative(s)
                events.append({
                    "event_id": s["event_id"],
                    "narrative": m["narrative"],
                    "ops_note":  m["ops_note"] or fb["ops_note"],
                })
            else:
                events.append(_fallback_event_narrative(s))
        overall = overall or _fallback_overall(business_name, totals, event_summaries)
        print(
            f"[Homecrowd][signal] insight source=nemotron model={llm.NIM_MODEL} "
            f"events={len(events)} model_lines={len(by_id)}",
            file=sys.stderr,
        )
        return {"overall": overall, "events": events}, llm.NIM_MODEL
    except Exception as exc:
        print(
            f"[Homecrowd][signal] insight source=template "
            f"({exc.__class__.__name__}: {exc})",
            file=sys.stderr,
        )
        return (
            {
                "overall": _fallback_overall(business_name, totals, event_summaries),
                "events": [_fallback_event_narrative(s) for s in event_summaries],
            },
            "template-fallback",
        )


# ---------------------------------------------------------------------------
# Per-event deep-dive — detailed multi-section brief (Nemotron + template)
# ---------------------------------------------------------------------------
# Powers the standalone event detail page. Unlike the list insight (one terse
# line per event in a single batched call), this runs ONE focused call per event
# with a bigger budget, grounded in BOTH the computed forecast numbers and the
# REAL cuOpt staffing/inventory plan, and returns a structured, sectioned brief.

# Section key → human title. The detail page renders them in this order.
EVENT_DETAIL_SECTIONS = [
    ("revenue_impact",    "Revenue impact"),
    ("why",               "Why this moves your revenue"),
    ("customer_behavior", "How your customers shift"),
    ("staffing",          "Staffing plan"),
    ("inventory",         "Inventory & prep"),
    ("marketing",         "Marketing angle"),
    ("risks",             "Risks & watch-outs"),
]

_BINDING_LABEL = {
    "labour_budget":    "your labour-hour budget",
    "inventory_budget": "your prep / inventory budget",
    "demand":           "forecast demand (you can capture all of it)",
    "staff_max":        "the staffing cap for your floor space",
    "staff_min":        "your minimum-staffing floor",
    "supplier_max":     "supplier prep limits",
    "hours_cap":        "how far you can extend hours",
}


def _dist_phrase(distance_m: float) -> str:
    d = distance_m or 0
    if d < 400:
        return "right by your door"
    if d < 1500:
        return f"about {int(round(d / 100) * 100)} m away"
    return f"{d / 1000:.1f} km away"


def _staff_phrase(ops_plan: dict) -> str:
    sbs = (ops_plan or {}).get("staff_by_shift") or {}
    if not sbs:
        return ""
    return "; ".join(f"{n} on the {shift} block" for shift, n in sbs.items())


def _prep_phrase(ops_plan: dict) -> str:
    pbs = (ops_plan or {}).get("prep_by_sku") or {}
    if not pbs:
        return ""
    return ", ".join(f"{n}× {sku.replace('_', ' ')}" for sku, n in pbs.items())


def _binding_phrase(ops_plan: dict) -> str:
    binding = (ops_plan or {}).get("binding_constraints") or []
    if not binding:
        return "forecast demand"
    return ", ".join(_BINDING_LABEL.get(b, b.replace("_", " ")) for b in binding)


def _fallback_event_detail(
    business_name: str, s: dict, ops_plan: dict, totals: dict,
) -> dict[str, str]:
    """Deterministic, number-derived brief — the backbone the model enriches.

    Every line is computed from the forecast summary + the real cuOpt plan, so
    even with no model the detail page is specific and useful (never canned)."""
    lift   = s.get("lift_pct", 0.0)
    conf   = int((s.get("confidence") or 0) * 100)
    etype  = (s.get("event_type") or "").replace("_", " ")
    near   = _dist_phrase(s.get("distance_m") or 0)
    tier   = s.get("attendance_tier") or ""
    peaks  = s.get("peak_hours") or (
        [s["peak_hour"]] if s.get("peak_hour") is not None else []
    )
    peak_str = ", ".join(f"{h}:00" for h in peaks[:4]) or "your usual peak"
    mix      = s.get("customer_mix_shift") or ""
    captured = (ops_plan or {}).get("expected_captured_revenue")
    binding  = _binding_phrase(ops_plan)
    ext      = (ops_plan or {}).get("hours_extension") or 0

    if s.get("impact_level") == "none":
        return {
            "revenue_impact": (f"{s['event_name']} is {near} — too far to meaningfully move "
                               f"your foot traffic, so we forecast no material revenue change."),
            "why": (f"This {etype} sits outside the radius your customers realistically "
                    f"travel from. A big crowd doesn't help if it never passes your door."),
            "customer_behavior": mix or "No measurable change in who walks in.",
            "staffing": "Run a normal shift — no extra hands needed for this one.",
            "inventory": "Order to your usual baseline; no event prep required.",
            "marketing": "Not worth a dedicated push — save spend for closer, higher-impact events.",
            "risks": "The only real risk here is over-preparing for an event that won't reach you.",
        }

    if lift >= 0:
        rev = (f"On {s.get('date')}, {s['event_name']} is forecast to lift your revenue "
               f"{lift:+.0f}% above a normal day at {conf}% confidence, concentrated around "
               f"{peak_str}.")
        if captured:
            rev += f" The optimizer puts roughly ${captured:,.0f} of extra capturable sales on the table that day."
        why = (f"{s['event_name']} is a {etype} {near}, drawing a {tier or 'sizeable'} crowd. "
               f"Events of this type historically route that crowd past your door and convert "
               f"into a measurable sales bump.")
        cust = mix or "Expect your usual customer mix — just more of it, and in tighter bursts."
        staff_sp = _staff_phrase(ops_plan)
        staff = (f"Staff {staff_sp}. " if staff_sp else "Add a hand on the floor through the peak. ")
        staff += f"The plan is limited by {binding} — that's what caps how much of the surge you can serve."
        prep_sp = _prep_phrase(ops_plan)
        inv = (f"Pre-prep {prep_sp} ahead of the {peak_str} rush so you don't sell out at the worst moment."
               if prep_sp else
               "Pre-prep your top sellers ahead of the peak window so you don't sell out mid-rush.")
        if ext:
            inv += f" Extending hours by {ext}h pays for itself on this day."
        mkt = (f"Lean into the {etype} moment: a timed offer around {peak_str} catches the crowd while "
               f"they're in your radius. Post the day before, not the day of.")
        risk = (f"Confidence is {conf}%. If the crowd skews browse-not-buy you'll see footfall without the "
                f"full revenue — watch your first peak hour and dial prep up or down from there.")
    else:
        rev = (f"On {s.get('date')}, {s['event_name']} is forecast to REDUCE your revenue {lift:.0f}% "
               f"at {conf}% confidence as access tightens around {peak_str}.")
        why = (f"{s['event_name']} is a {etype} {near} that disrupts how customers normally reach you "
               f"— road, transit or parking access — which suppresses walk-in traffic.")
        cust = mix or "Fewer walk-ins; the people who do come are intentional, not passing trade."
        staff = ("Trim the floor to your minimum viable shift for the affected hours — don't pay for "
                 "idle labour while traffic is down.")
        inv = ("Cut perishable prep for the window and lean on delivery / pre-orders to recover the lost "
               "walk-ins.")
        mkt = ("Push delivery and pickup and a clear 'we're still open' message so regulars route around "
               "the disruption.")
        risk = (f"Confidence is {conf}%. The dip is real but bounded — the bigger risk is over-staffing and "
                f"over-prepping for traffic that won't arrive.")

    return {
        "revenue_impact": rev, "why": why, "customer_behavior": cust,
        "staffing": staff, "inventory": inv, "marketing": mkt, "risks": risk,
    }


def synthesize_event_detail(
    business_name: str,
    summary: dict,
    ops_plan: dict,
    totals: dict,
    timeout: float = 70.0,
) -> tuple[dict, str]:
    """Detailed, multi-section deep-dive for ONE event.

    Returns ({sections:[{key,title,body}]}, model_label). The deterministic
    brief is always the backbone; the model enriches whichever sections it
    returns cleanly, and anything it mangles keeps the computed line — so the
    page is never empty and never shows parroted stats."""
    fb = _fallback_event_detail(business_name, summary, ops_plan, totals)

    lift  = summary.get("lift_pct", 0.0)
    conf  = int((summary.get("confidence") or 0) * 100)
    peaks = summary.get("peak_hours") or (
        [summary["peak_hour"]] if summary.get("peak_hour") is not None else []
    )
    facts = (
        f"Business: {business_name}\n"
        f"Event: {summary.get('event_name')} ({(summary.get('event_type') or '').replace('_',' ')})\n"
        f"Date: {summary.get('date')}; distance {summary.get('distance_m') or 0:.0f} m; "
        f"crowd tier {summary.get('attendance_tier') or 'n/a'}\n"
        f"Forecast lift: {lift:+.0f}% at {conf}% confidence; peak hours "
        f"{', '.join(str(h) for h in peaks[:4]) or 'n/a'}\n"
        f"Customer mix shift: {summary.get('customer_mix_shift') or 'n/a'}\n"
        f"cuOpt plan — staff_by_shift={ops_plan.get('staff_by_shift')}, "
        f"prep_by_sku={ops_plan.get('prep_by_sku')}, "
        f"hours_extension={ops_plan.get('hours_extension')}, "
        f"captured≈${(ops_plan.get('expected_captured_revenue') or 0):,.0f}, "
        f"binding={ops_plan.get('binding_constraints')}\n"
    )
    keys_help = "\n".join(f"{k}: <2-4 sentences> — {t}" for k, t in EVENT_DETAIL_SECTIONS)
    prompt = (
        f"You are advising the owner of {business_name} about ONE nearby event.\n"
        f"Here are the REAL computed numbers (already distance-adjusted) and the optimizer's plan:\n"
        f"{facts}\n"
        "Write a detailed owner-facing deep-dive. Output PLAIN TEXT, one line per "
        "section, each starting with the exact section key then a colon:\n"
        f"{keys_help}\n\n"
        "Rules: interpret the numbers for THIS specific event and business in your "
        "OWN words — explain WHY revenue moves and WHAT to do. Be concrete and "
        "practical. Do NOT just restate the figures, do NOT mention the dollar "
        "totals or the word 'generic', and do NOT invent numbers that aren't above."
    )
    try:
        from marquee.agents import llm
        raw = llm.complete(
            prompt,
            system="You are a precise, practical retail-ops analyst. One line per section, exact keys.",
            max_tokens=1200,
            temperature=0.4,
            timeout=timeout,
        )
        # Accept the model whether it labels a line with the section KEY
        # ("revenue_impact:") or the human TITLE ("Revenue impact:"), with or
        # without bold/numbering — the 4B model is loose about format.
        label_to_key: dict[str, str] = {}
        for k, t in EVENT_DETAIL_SECTIONS:
            label_to_key[k] = k
            label_to_key[re.sub(r"[^a-z]+", " ", t.lower()).strip()] = k
        merged = dict(fb)
        got = 0
        for ln in raw.splitlines():
            ln = ln.strip().strip("*_#").strip()
            ln = re.sub(r"^\s*\d+[.\)]\s*", "", ln)     # strip "1." / "2)" numbering
            ln = ln.lstrip("-•* ").strip()
            if ":" not in ln:
                continue
            label, text = ln.split(":", 1)
            norm = re.sub(r"[^a-z]+", " ", label.lower()).strip()
            key  = (label_to_key.get(norm)
                    or label_to_key.get(label.strip().lower().replace(" ", "_")))
            text = text.strip().strip("*_").strip()
            if not key or len(text) < 25:
                continue
            # Reject parroted stats / leaked tokens.
            if re.search(r"\bE\d+\b|\$\s?\d[\d,]{3,}|generic", text, re.I):
                continue
            merged[key] = text
            got += 1
        model = (llm.NIM_MODEL if got else "template-fallback")
        print(
            f"[Homecrowd][signal] event_detail event={summary.get('event_id')} "
            f"source={'nemotron' if got else 'template'} sections={got}/{len(EVENT_DETAIL_SECTIONS)}",
            file=sys.stderr,
        )
        return (
            {"sections": [{"key": k, "title": t, "body": merged[k]}
                          for k, t in EVENT_DETAIL_SECTIONS]},
            model,
        )
    except Exception as exc:
        print(
            f"[Homecrowd][signal] event_detail source=template "
            f"({exc.__class__.__name__}: {exc})",
            file=sys.stderr,
        )
        return (
            {"sections": [{"key": k, "title": t, "body": fb[k]}
                          for k, t in EVENT_DETAIL_SECTIONS]},
            "template-fallback",
        )


# ---------------------------------------------------------------------------
# Output formatting
# ---------------------------------------------------------------------------

def _to_json_dict(result: SignalResult) -> dict:
    corr_list = [
        {
            "event_type":          c.event_type,
            "revenue_lift_pct":    round(c.revenue_lift_pct * 100, 1),
            "revenue_lift_std_pct": round(c.revenue_lift_std_pct * 100, 1),
            "confidence":          c.confidence,
            "sample_count":        c.sample_count,
            "peak_hours":          c.peak_hours,
            "customer_mix_shift":  c.customer_mix_shift,
            "notes":               c.notes,
            "radar_score":         c.radar_score,
        }
        for c in result.correlation_model
    ]

    forecast_list = [
        {
            "datetime_utc":          p.datetime_utc,
            "date":                  p.date,
            "hour":                  p.hour,
            "day_of_week":           p.day_of_week,
            "base_revenue":          p.base_revenue,
            "predicted_revenue":     p.predicted_revenue,
            "lower_80":              p.lower_80,
            "upper_80":              p.upper_80,
            "lower_90":              p.lower_90,
            "upper_90":              p.upper_90,
            "revenue_index":         p.revenue_index,
            "generic_baseline":      p.generic_baseline_revenue,
            "active_events":         p.active_events,
            "event_lift_pct":        p.event_lift_pct,
        }
        for p in result.hourly_forecast
    ]

    return {
        "business_id":      result.business_id,
        "business_name":    result.business_name,
        "forecast_generated": (
            result.forecast_generated.isoformat()
            if isinstance(result.forecast_generated, datetime)
            else result.forecast_generated
        ),
        "pos_months_of_data":   result.pos_months_of_data,
        "correlation_model":    corr_list,
        "dna_radar":            result.dna_radar,
        "total_forecast_revenue": result.total_forecast_revenue,
        "total_generic_revenue":  result.total_generic_revenue,   # no-event baseline total
        "total_baseline_revenue": result.total_generic_revenue,   # clearer alias
        "marquee_vs_generic_delta_pct": result.marquee_vs_generic_delta_pct,
        "net_event_impact_pct":   result.marquee_vs_generic_delta_pct,  # clearer alias
        "opportunity_edge_pct":   result.opportunity_edge_pct,
        "peak_event":           result.peak_event,
        "insights":             result.insights,
        "event_summaries":      result.event_summaries,
        "hourly_forecast":      forecast_list,
        "forecast_point_count": len(forecast_list),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m marquee.agents.signal",
        description="Signal — per-business event correlation & 7-day forecast",
    )
    p.add_argument(
        "--business", choices=list(BUSINESSES.keys()),
        default="cafe_roncesvalles",
        help="Which business to run Signal for",
    )
    p.add_argument("--days",  type=int, default=7, help="Forecast window in days")
    p.add_argument("--out",   type=str, default=None, help="Write JSON to this file")
    p.add_argument("--pretty", action="store_true", default=True)
    p.add_argument(
        "--all", dest="run_all", action="store_true",
        help="Run Signal for all three businesses and compare DNA radars",
    )
    return p


def main() -> None:
    args = _build_parser().parse_args()

    if args.run_all:
        all_results = {}
        for biz_id in get_business_ids():
            result = run_signal(biz_id, days=args.days)
            all_results[biz_id] = _to_json_dict(result)

        # Print side-by-side DNA comparison
        print("\n=== DNA RADAR COMPARISON ===", file=sys.stderr)
        radars = {b: r["dna_radar"] for b, r in all_results.items()}
        dims = list(next(iter(radars.values())).keys())
        header = f"{'Dimension':<26}" + "".join(f"{k[:22]:<24}" for k in all_results)
        print(header, file=sys.stderr)
        print("-" * len(header), file=sys.stderr)
        for dim in dims:
            row = f"{dim:<26}" + "".join(
                f"{all_results[b]['dna_radar'].get(dim, 0):>10.1f}{'':>14}"
                for b in all_results
            )
            print(row, file=sys.stderr)

        payload = all_results
    else:
        result  = run_signal(args.business, days=args.days)
        payload = _to_json_dict(result)

        # Print human-readable summary to stderr
        print(f"\n=== SIGNAL SUMMARY: {result.business_name} ===", file=sys.stderr)
        for ins in result.insights:
            print(f"  • {ins}", file=sys.stderr)
        if result.peak_event:
            pe = result.peak_event
            print(
                f"\n  Peak event: {pe['event_name']} on {pe['date']} "
                f"@ {pe['peak_hour']}:00 → "
                f"+{pe['lift_pct']:.0f}% (conf {int(pe['confidence']*100)}%)",
                file=sys.stderr,
            )
        print(
            f"\n  Marquee total: ${result.total_forecast_revenue:,.0f}  "
            f"Generic total: ${result.total_generic_revenue:,.0f}  "
            f"Delta: {result.marquee_vs_generic_delta_pct:+.1f}%",
            file=sys.stderr,
        )
        print(
            f"  Forecast points: {len(result.hourly_forecast)} operating hours "
            f"over {args.days} days",
            file=sys.stderr,
        )

    indent = 2 if args.pretty else None
    output = json.dumps(payload, indent=indent, ensure_ascii=False, default=str)

    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(output)
        print(f"[signal] wrote → {args.out}", file=sys.stderr)
    else:
        print(output)


if __name__ == "__main__":
    main()
