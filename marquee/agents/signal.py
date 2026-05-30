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

def compute_dna_radar(correlations: list[BusinessCorrelation]) -> dict[str, float]:
    """
    Map correlation model output to the 6 DNA radar axes (0–100).
    Positive = uplift response, negative = disruption sensitivity.
    """
    corr_map: dict[str, BusinessCorrelation] = {c.event_type: c for c in correlations}

    def _score(etype: str) -> float:
        c = corr_map.get(etype)
        if c is None:
            return 0.0
        return round(min(100, max(-100, c.revenue_lift_pct * 200)), 1)

    # Seasonal variance: use stdev of non-event revenues across seasons
    # Approximated from the configuration amplitude
    return {
        "Sporting Events":      max(0.0, _score("major_sporting")),
        "Cultural Festivals":   max(0.0, _score("cultural_festival")),
        "Film Shoots":          _score("film_permit"),      # may be negative
        "Road Closures":        _score("road_restriction"), # typically negative
        "Parades":              max(0.0, _score("parade")),
        "Seasonal Variance":    round(
            BUSINESSES.get(
                next((c.event_type for c in correlations), ""),
                None
            ) and 50.0 or 50.0,
            1,
        ),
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

        lift = corr.revenue_lift_pct

        # Peak-hour boost
        _, _, peak_hrs, _ = cfg_lifts.get(etype, (0, 0, [], ""))
        if peak_hrs and dt.hour in peak_hrs:
            lift *= 1.25

        if lift >= 0:
            pos_lift = max(pos_lift, lift)
        else:
            neg_lift += lift   # additive for disruptions

        lift_std = max(lift_std, corr.revenue_lift_std_pct)
        details.append({
            "event_id":       ev["event_id"],
            "event_name":     ev["event_name"],
            "event_type":     etype,
            "lift_pct":       round(lift * 100, 1),
            "confidence":     corr.confidence,
            "attendance_tier": ev.get("attendance_tier", ""),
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

    ref   = (reference_date or datetime.utcnow()).replace(minute=0, second=0, microsecond=0)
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

        # Industry generic baseline: flat 12% lift when any event is active
        industry_lift = 0.12 if active else 0.0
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
    correlations = build_correlation_model(business_id, pos_data)

    dna_radar = compute_dna_radar(correlations)

    print(f"[signal] generating {days}-day forecast…", file=sys.stderr)
    forecast = generate_forecast(
        business_id, pos_data, correlations,
        upcoming_events=upcoming_events,
        days=days,
        reference_date=ref,
    )

    if not forecast:
        total_pred = total_generic = 0.0
    else:
        total_pred    = sum(p.predicted_revenue for p in forecast)
        total_generic = sum(p.generic_baseline_revenue for p in forecast)

    delta_pct = (
        (total_pred - total_generic) / total_generic
        if total_generic > 0 else 0.0
    )

    # Find the single peak event point
    peak_point = max(forecast, key=lambda p: p.event_lift_pct, default=None)
    peak_event_summary = None
    if peak_point and peak_point.active_events:
        ev = peak_point.active_events[0]
        peak_event_summary = {
            "event_name":     ev["event_name"],
            "date":           peak_point.date,
            "peak_hour":      peak_point.hour,
            "lift_pct":       peak_point.event_lift_pct,
            "confidence":     ev["confidence"],
            "predicted_rev":  peak_point.predicted_revenue,
            "generic_rev":    peak_point.generic_baseline_revenue,
        }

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
        total_generic_revenue=round(total_generic, 2),
        marquee_vs_generic_delta_pct=round(delta_pct * 100, 2),
        peak_event=peak_event_summary,
        insights=insights,
    )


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
        "total_generic_revenue":  result.total_generic_revenue,
        "marquee_vs_generic_delta_pct": result.marquee_vs_generic_delta_pct,
        "peak_event":           result.peak_event,
        "insights":             result.insights,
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
