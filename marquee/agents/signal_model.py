"""
Signal correlation model — cuML regressor backend (RAPIDS).
===========================================================

Marquee's Signal agent originally learns per-event-type revenue lifts with a
hand-rolled statistics method (event-window vs matched-control comparison; see
``signal.build_correlation_model``).  PART 1 of the NVIDIA migration adds a
real machine-learning backend that learns the same lifts with a
``cuml.ensemble.RandomForestRegressor`` (GPU), falling back to the scikit-learn
estimator of the same name, and — if neither is installed — signalling the
caller to use the original statistical model.

This module is ADDITIVE: ``signal.run_signal`` tries
``build_correlation_model_ml`` first and, on any failure (missing libraries or
runtime error), falls back to the existing statistical model so the pipeline
never breaks and the emitted JSON shape is identical (a list of
``BusinessCorrelation``).

Feature set (per synthetic-POS hour), per the migration prompt:
    [event_type_encoded, attendance_tier, distance_m, mobility_score,
     neighbourhood_income, neighbourhood_age_median, hour_of_day, day_of_week]
Target:
    revenue_index  (revenue normalised by the seasonal x dow x hourly baseline,
                    so the model learns event-driven lift, not seasonality).

Per-event-type lift is then read out of the trained model by contrasting its
prediction for a typical *event-on* hour against a matched *event-off* hour.
Confidence bands come from residual 10th/90th quantiles (the prompt's
"residual quantiles" option), surfaced as ``revenue_lift_std_pct`` so the
existing forecast CI machinery is reused unchanged.
"""

from __future__ import annotations

import re
import statistics
import sys
from datetime import datetime
from typing import Optional

from marquee.data.pos_generator import BUSINESSES
from marquee.models import BusinessCorrelation

# ---------------------------------------------------------------------------
# Backend detection — cuML (GPU) preferred, scikit-learn fallback.
# ---------------------------------------------------------------------------

BACKEND: Optional[str] = None  # "cuml" | "sklearn" | None

try:  # pragma: no cover - depends on GPU runtime
    from cuml.ensemble import RandomForestRegressor as _RF  # type: ignore

    BACKEND = "cuml"
except Exception:
    try:
        from sklearn.ensemble import RandomForestRegressor as _RF  # type: ignore

        BACKEND = "sklearn"
    except Exception:
        _RF = None  # type: ignore
        BACKEND = None


def ml_backend() -> Optional[str]:
    """Return the active ML backend name, or None if neither lib is present."""
    return BACKEND


# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------

# Stable encoding for event types (0 reserved for "no event").
_EVENT_TYPE_CODES = {
    "": 0,
    "major_sporting": 1,
    "cultural_festival": 2,
    "parade": 3,
    "film_permit": 4,
    "road_restriction": 5,
}

# Coarse attendance-tier ordinal (matches Pulse's XS..XL tiers).
_TIER_CODES = {"": 0, "XS": 1, "S": 2, "M": 3, "L": 4, "XL": 5}

# Nominal per-event-type attendance tier + venue distance for the synthetic
# historical events (pos_generator's HistoricalEvent carries neither).  These
# are demo-representative values; only their relative ordering matters to the
# tree.
_TYPE_TIER = {
    "major_sporting": "L",
    "cultural_festival": "M",
    "parade": "S",
    "film_permit": "XS",
    "road_restriction": "XS",
}
_TYPE_DISTANCE_M = {
    "major_sporting": 1_200.0,
    "cultural_festival": 800.0,
    "parade": 600.0,
    "film_permit": 150.0,
    "road_restriction": 300.0,
}
_TYPE_MOBILITY = {
    "major_sporting": 8.0,
    "cultural_festival": 6.0,
    "parade": 5.0,
    "film_permit": 2.0,
    "road_restriction": 1.0,
}

FEATURE_NAMES = [
    "event_type_encoded",
    "attendance_tier",
    "distance_m",
    "mobility_score",
    "neighbourhood_income",
    "neighbourhood_age_median",
    "hour_of_day",
    "day_of_week",
]


def _neighbourhood_features(business_id: str) -> tuple[float, float]:
    """(median_household_income, median_age) for the business neighbourhood.

    Constant per business (Signal trains one model per business), but included
    because the migration prompt specifies them and they make the model
    portable to a multi-business training set later.
    """
    income = 70_000.0
    age_median = 38.0
    try:
        from marquee.data.neighbourhood_profiles import get_profile

        prof = get_profile(business_id) or {}
        income = float(prof.get("median_household_income", income))
        m = re.search(r"\d{2}", str(prof.get("age_profile", "")))
        if m:
            age_median = float(m.group())
    except Exception:
        pass
    return income, age_median


def _feature_row(
    business_id: str,
    event_type: str,
    hour: int,
    dow: int,
    income: float,
    age_median: float,
) -> list[float]:
    return [
        float(_EVENT_TYPE_CODES.get(event_type, 0)),
        float(_TIER_CODES.get(_TYPE_TIER.get(event_type, ""), 0)),
        float(_TYPE_DISTANCE_M.get(event_type, 0.0)),
        float(_TYPE_MOBILITY.get(event_type, 0.0)),
        income,
        age_median,
        float(hour),
        float(dow),
    ]


def build_feature_matrix(business_id: str, pos_data: list[dict]):
    """Build (X, y) numpy arrays from synthetic POS rows.

    y is revenue_index = revenue / baseline(hour,dow,season); rows with a
    zero/closed baseline are dropped so the index is well-defined.
    """
    import numpy as np

    # Imported lazily to avoid a hard dependency when this module is unused.
    from marquee.agents.signal import _base_hourly_revenue

    cfg = BUSINESSES[business_id]
    income, age_median = _neighbourhood_features(business_id)

    X: list[list[float]] = []
    y: list[float] = []
    for row in pos_data:
        ts = datetime.fromisoformat(row["timestamp"])
        base = _base_hourly_revenue(cfg, ts)
        if base <= 0:
            continue
        etype = row.get("event_type") or ""
        X.append(_feature_row(business_id, etype, ts.hour, ts.weekday(), income, age_median))
        y.append(row["revenue"] / base)

    return np.asarray(X, dtype="float64"), np.asarray(y, dtype="float64")


# ---------------------------------------------------------------------------
# Training + lift read-out
# ---------------------------------------------------------------------------

def _to_host(arr):
    """Convert a cuML/cuDF/cupy prediction (or numpy) to a numpy array."""
    import numpy as np

    for attr in ("to_numpy", "get"):
        fn = getattr(arr, attr, None)
        if callable(fn):
            try:
                return np.asarray(fn())
            except Exception:
                pass
    return np.asarray(arr)


def build_correlation_model_ml(
    business_id: str,
    pos_data: list[dict],
) -> list[BusinessCorrelation]:
    """ML analogue of ``signal.build_correlation_model``.

    Trains a RandomForestRegressor (cuML on GPU, else scikit-learn) on the POS
    history and reads per-event-type lift out of the model. Returns a list of
    ``BusinessCorrelation`` identical in shape to the statistical path.

    Raises if no ML backend is available (caller falls back to statistics).
    """
    if BACKEND is None or _RF is None:
        raise RuntimeError("no ML backend (cuml/sklearn) available")

    import numpy as np

    cfg = BUSINESSES[business_id]
    income, age_median = _neighbourhood_features(business_id)

    X, y = build_feature_matrix(business_id, pos_data)
    if len(y) < 50:
        raise RuntimeError("insufficient POS rows to train ML correlation model")

    # RandomForestRegressor — same estimator name across cuML and scikit-learn.
    model = _RF(n_estimators=200, max_depth=12, random_state=42)
    model.fit(X, y.astype("float32") if BACKEND == "cuml" else y)

    # Residual-quantile band width (the prompt's "residual quantiles" option).
    train_pred = _to_host(model.predict(X))
    residuals = y - train_pred
    q10, q90 = np.percentile(residuals, [10, 90])
    resid_std = float((q90 - q10) / 2.563) if q90 > q10 else float(np.std(residuals))

    correlations: list[BusinessCorrelation] = []

    for etype, (_, _, peak_hrs, mix_note) in cfg.event_lifts.items():
        hours = peak_hrs or list(range(10, 19))
        # Contrast event-on vs matched event-off predictions over peak hours
        # (average across the business operating week for a stable read-out).
        on_rows, off_rows = [], []
        for h in hours:
            for dow in range(7):
                on_rows.append(_feature_row(business_id, etype, h, dow, income, age_median))
                off_rows.append(_feature_row(business_id, "", h, dow, income, age_median))

        pred_on = _to_host(model.predict(np.asarray(on_rows, dtype="float64")))
        pred_off = _to_host(model.predict(np.asarray(off_rows, dtype="float64")))

        # Per-(hour,dow) lift, then aggregate.
        ratios = []
        for a, b in zip(pred_on, pred_off):
            if b > 1e-6:
                ratios.append(a / b - 1.0)
        if not ratios:
            continue

        mean_l = statistics.mean(ratios)
        # Std combines model-predicted spread across hours with residual noise.
        spread = statistics.stdev(ratios) if len(ratios) > 1 else abs(mean_l) * 0.15
        std_l = max(spread, resid_std * 0.5)
        cv = std_l / abs(mean_l) if mean_l != 0 else 1.0
        conf = round(min(0.95, 1.0 / (1.0 + cv)), 3)

        radar = round(
            (min(100, mean_l * 200) if mean_l >= 0 else max(-100, mean_l * 200)), 1
        )

        correlations.append(
            BusinessCorrelation(
                event_type=etype,
                revenue_lift_pct=round(mean_l, 4),
                revenue_lift_std_pct=round(std_l, 4),
                confidence=conf,
                sample_count=len(ratios),
                peak_hours=list(peak_hrs) or sorted(set(hours))[:4],
                customer_mix_shift=mix_note,
                notes=(
                    f"cuML/{BACKEND} RandomForestRegressor over "
                    f"{len(y):,} POS hours; CV={round(cv * 100, 1)}%"
                ),
                radar_score=radar,
            )
        )

    if not correlations:
        raise RuntimeError("ML model produced no correlations")

    correlations.sort(key=lambda c: abs(c.revenue_lift_pct), reverse=True)
    print(
        f"[signal] correlation model: ML backend ({BACKEND}) — "
        f"{len(correlations)} event types",
        file=sys.stderr,
    )
    return correlations
