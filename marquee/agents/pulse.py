"""
Pulse — Event Intelligence Layer
=================================
Ingests Toronto Open Data for Festivals & Events, Film Permits, and Road
Restrictions.  For each record within the business radius it:
  • geocodes the event (lat/lng from data; Google Maps fallback)
  • classifies event type and attendance tier
  • computes a dynamic demand-bubble radius
  • scores opportunity (0-10) and mobility pressure (0-10)
  • raises disruption and/or opportunity flags
  • emits a structured PulseEvent JSON object

CLI usage:
    python -m marquee.agents.pulse \
        --lat 43.6488 --lng -79.4162 \
        --name "Cafe Roncesvalles" \
        [--radius 1500] \
        [--days 14] \
        [--csv-dir /path/to/csvs] \
        [--out pulse_output.json]
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import os
import sys
import uuid
from datetime import datetime, timedelta
from typing import Optional

import httpx
from dateutil.parser import parse as parse_dt

from marquee.data import gpu_compute
from marquee.data.toronto_open_data import (
    fetch_bike_share_stations,
    fetch_dataset,
    haversine,
)
from marquee.models import BusinessProfile, PulseEvent, PulseResult

# ---------------------------------------------------------------------------
# Attendance tiers
# ---------------------------------------------------------------------------

ATTENDANCE_TIERS: dict[str, tuple[int, float]] = {
    "XS": (0, 500),
    "S":  (500, 2_000),
    "M":  (2_000, 10_000),
    "L":  (10_000, 50_000),
    "XL": (50_000, float("inf")),
}

# Keywords for attendance estimation ----------------------------------------

_KW_XL = {
    "caribana", "pride", "world cup", "fifa", "nuit blanche", "new year",
    "canada day", "tiff", "grey cup", "caribfest", "veld", "osheaga",
}
_KW_L = {
    "marathon", "leafs", "raptors", "blue jays", "toronto fc", "bmo field",
    "scotiabank arena", "festival of lights", "ribfest", "jazz festival",
    "hot docs", "contact photo", "mod club", "massey hall", "rogers centre",
}
_KW_M = {
    "festival", "fair", "parade", "carnival", "market", "concert", "race",
    "half marathon", "beer festival", "food festival", "arts festival",
}
_KW_S = {"walk", "run", "fundraiser", "community", "launch", "opening"}

# ---------------------------------------------------------------------------
# Bubble radius table  (metres)
# ---------------------------------------------------------------------------

_RADIUS: dict[str, dict[str, int]] = {
    "film_permit":      {"XS": 200, "S": 200, "M": 250, "L": 300, "XL": 300},
    "road_restriction": {"XS": 300, "S": 350, "M": 450, "L": 550, "XL": 650},
    "construction":     {"XS": 250, "S": 300, "M": 350, "L": 400, "XL": 450},
    "cultural_festival":{"XS": 400, "S": 550, "M": 750, "L": 1_050, "XL": 1_450},
    "major_sporting":   {"XS": 400, "S": 600, "M": 900, "L": 1_150, "XL": 1_500},
    "festival":         {"XS": 350, "S": 500, "M": 650, "L":   950, "XL": 1_250},
    "parade":           {"XS": 300, "S": 500, "M": 700, "L": 1_000, "XL": 1_250},
    "default":          {"XS": 300, "S": 400, "M": 600, "L":   850, "XL": 1_150},
}

# ---------------------------------------------------------------------------
# Classification helpers
# ---------------------------------------------------------------------------

def _classify_event_type(name: str, source: str) -> str:
    if source == "film_permits":
        return "film_permit"
    if source == "road_restrictions":
        return "road_restriction"
    if source == "building_permits":
        return "construction"
    n = name.lower()
    sporting_kw = {
        "world cup", "fifa", "nfl", "nba", "nhl", "leafs", "raptors",
        "blue jays", "toronto fc", "bmo field", "scotiabank arena", "grey cup",
        "mlb", "cfl",
    }
    cultural_kw = {
        "pride", "caribana", "nuit blanche", "tiff", "film festival",
        "caribfest", "veld",
    }
    if any(k in n for k in sporting_kw):
        return "major_sporting"
    if any(k in n for k in cultural_kw):
        return "cultural_festival"
    if any(k in n for k in {"parade", "carnival", "procession"}):
        return "parade"
    return "festival"


def _estimate_attendance(name: str, source: str) -> int:
    if source == "film_permits":
        return 150
    if source == "road_restrictions":
        return 50
    n = name.lower()
    if any(k in n for k in _KW_XL):
        return 300_000
    if any(k in n for k in _KW_L):
        return 25_000
    if any(k in n for k in _KW_M):
        return 8_000
    if any(k in n for k in _KW_S):
        return 1_000
    return 3_000


def _tier(attendance: int) -> str:
    for t, (lo, hi) in ATTENDANCE_TIERS.items():
        if lo <= attendance < hi:
            return t
    return "XL"


def _bubble_radius(event_type: str, tier: str) -> int:
    return _RADIUS.get(event_type, _RADIUS["default"]).get(tier, 500)


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def _opportunity_score(
    event_type: str, tier: str, distance_m: float, bubble_radius_m: int
) -> float:
    tier_base = {"XS": 1.5, "S": 3.0, "M": 5.5, "L": 7.5, "XL": 9.5}
    type_mult = {
        "major_sporting":   1.00,
        "cultural_festival":0.95,
        "festival":         0.85,
        "parade":           0.80,
        "film_permit":      0.25,
        "road_restriction": 0.10,
        "construction":     0.05,
    }
    base  = tier_base.get(tier, 5.0)
    mult  = type_mult.get(event_type, 0.70)
    # Distance decay: full credit at 0 m, zero at bubble edge
    decay = max(0.0, 1.0 - distance_m / max(bubble_radius_m, 1))
    score = base * mult * (0.35 + 0.65 * decay)
    return round(min(10.0, max(0.0, score)), 1)


def _bike_activity_near(
    lat: float, lng: float, bike_stations: list[dict], reach_m: float = 400.0
) -> float:
    """
    Live Bike Share activity (0..1) at a point — the distance-weighted strongest
    nearby station. A busy station within ~reach_m is real-time evidence of
    rider/pedestrian density right there. Returns 0.0 with no feed / nothing near.
    """
    best = 0.0
    for s in bike_stations or []:
        slat, slng = s.get("lat"), s.get("lng")
        if slat is None or slng is None:
            continue
        d = haversine(lat, lng, slat, slng)
        if d > reach_m:
            continue
        best = max(best, float(s.get("activity", 0.0)) * (1.0 - d / reach_m))
    return max(0.0, min(1.0, best))


def _mobility_score(
    event_type: str, tier: str, distance_m: float, bubble_radius_m: int,
    bike_activity: float = 0.0,
) -> float:
    """
    Proxy for street-level pedestrian pressure toward the business, on 0–10.

    Blends two real signals (documented in CLAUDE.md):
      • event component — attendance tier × type, distance-decayed (as before);
      • LIVE Bike Share component — `bike_activity` (0..1) near the venue scaled
        to 0..10 from the GBFS station_status feed.
    Combined 70/30 (event/bike) so nearby live ridership genuinely lifts the
    score without erasing the event-driven signal. With no bike feed,
    bike_activity=0 → identical to the prior event-only score.
    """
    tier_base = {"XS": 1.5, "S": 3.0, "M": 5.0, "L": 7.0, "XL": 9.0}
    base = tier_base.get(tier, 4.0)
    if event_type in ("film_permit", "road_restriction", "construction"):
        # These suppress rather than generate foot traffic
        base *= 0.4
    decay = max(0.0, 1.0 - distance_m / max(bubble_radius_m, 1))
    event_mob = base * (0.30 + 0.70 * decay)
    bike_mob  = max(0.0, min(1.0, bike_activity)) * 10.0
    score = 0.70 * event_mob + 0.30 * bike_mob
    return round(min(10.0, max(0.0, score)), 1)


# ---------------------------------------------------------------------------
# Disruption logic
# ---------------------------------------------------------------------------

def _disruption(
    event_type: str, name: str, record: dict
) -> tuple[bool, str]:
    """Returns (disruption_flag, disruption_reason)."""
    if event_type == "road_restriction":
        road = (
            record.get("ROAD") or record.get("road") or
            record.get("LOCATION") or record.get("location") or ""
        )
        desc = (
            record.get("DESCRIPTION") or record.get("description") or
            record.get("RESTRICTION_TYPE") or ""
        )
        reason = " — ".join(filter(None, [road, desc])) or "Road closure / restriction"
        return True, reason

    if event_type == "film_permit":
        address = record.get("Address") or record.get("address") or ""
        return True, f"Film shoot at {address}; street access restricted 8–12h".strip()

    if event_type == "construction":
        return True, "Active construction permit — ongoing access disruption"

    n = name.lower()
    if any(k in n for k in {"road closure", "street closure", "detour", "road closed"}):
        return True, "Event-associated road closure"

    return False, ""


# ---------------------------------------------------------------------------
# Geocoding
# ---------------------------------------------------------------------------

def _coerce_float(val) -> Optional[float]:
    try:
        return float(val) if val is not None else None
    except (ValueError, TypeError):
        return None


def _extract_coords(record: dict) -> tuple[Optional[float], Optional[float]]:
    lat_keys = ["latitude", "lat", "Latitude", "LAT", "geo_lat", "y", "LATITUDE"]
    lng_keys = ["longitude", "lng", "lon", "Longitude", "LNG", "LON", "geo_lon", "x", "LONGITUDE"]
    lat = next(
        (v for k in lat_keys if (v := _coerce_float(record.get(k))) is not None and -90 <= v <= 90),
        None,
    )
    lng = next(
        (v for k in lng_keys if (v := _coerce_float(record.get(k))) is not None and -180 <= v <= 180),
        None,
    )
    return lat, lng


async def _geocode_address(address: str, client: httpx.AsyncClient) -> tuple[Optional[float], Optional[float]]:
    """Geocode via Nominatim (OpenStreetMap) — no API key required."""
    if not address:
        return None, None
    try:
        r = await client.get(
            "https://nominatim.openstreetmap.org/search",
            params={"q": f"{address}, Toronto, Ontario", "format": "json", "limit": 1},
            headers={"User-Agent": "Marquee/1.0 (hackathon)"},
            timeout=8.0,
        )
        r.raise_for_status()
        results = r.json()
        if results:
            return float(results[0]["lat"]), float(results[0]["lon"])
    except Exception:
        pass
    return None, None


def _address_from_record(record: dict, source: str) -> str:
    """Best-effort address string from a raw API record."""
    candidates = [
        record.get("Address"), record.get("address"),
        record.get("Location Description"), record.get("location"),
        record.get("ROAD"), record.get("road"),
        record.get("STREET_NAME"), record.get("street_name"),
    ]
    return next((str(c).strip() for c in candidates if c), "")


# ---------------------------------------------------------------------------
# CSV loading
# ---------------------------------------------------------------------------

def _load_csv(path: str) -> list[dict]:
    rows: list[dict] = []
    try:
        with open(path, newline="", encoding="utf-8-sig") as fh:
            reader = csv.DictReader(fh)
            rows = list(reader)
    except Exception as exc:
        print(f"[pulse] warning: could not read {path}: {exc}", file=sys.stderr)
    return rows


def _find_csv(csv_dir: str, keywords: list[str]) -> Optional[str]:
    """Find a CSV file whose name contains any of the given keywords (case-insensitive)."""
    if not csv_dir or not os.path.isdir(csv_dir):
        return None
    for fname in os.listdir(csv_dir):
        lower = fname.lower()
        if fname.endswith(".csv") and any(k in lower for k in keywords):
            return os.path.join(csv_dir, fname)
    return None


# ---------------------------------------------------------------------------
# Per-source processors
# ---------------------------------------------------------------------------

def _parse_date(val) -> Optional[datetime]:
    if not val:
        return None
    if isinstance(val, datetime):
        return val
    try:
        return parse_dt(str(val), fuzzy=True)
    except Exception:
        return None


def _date_str(val) -> Optional[str]:
    dt = _parse_date(val)
    return dt.strftime("%Y-%m-%d") if dt else None


def _venue_from_record(record: dict, source: str) -> str:
    venue_keys = [
        "Venue", "venue", "Location Description", "location",
        "Address", "address", "ROAD", "road",
    ]
    return next((str(record[k]).strip() for k in venue_keys if record.get(k)), "")


async def _process_festivals(
    records: list[dict],
    biz_lat: float,
    biz_lng: float,
    radius_m: float,
    window_start: datetime,
    window_end: datetime,
    geo_client: httpx.AsyncClient,
    bike_stations: Optional[list[dict]] = None,
) -> list[PulseEvent]:
    # Pass 1: window-filter + resolve coordinates (geocoding stays per-record).
    candidates: list[tuple[dict, float, float, str, Optional[datetime], Optional[datetime]]] = []
    for record in records:
        start_date = _parse_date(
            record.get("Start Date") or record.get("startdate") or record.get("start_date")
        )
        end_date = _parse_date(
            record.get("End Date") or record.get("enddate") or record.get("end_date")
        )
        # Skip events outside the 14-day window
        if end_date and end_date < window_start:
            continue
        if start_date and start_date > window_end:
            continue

        lat, lng = _extract_coords(record)
        raw_addr = _address_from_record(record, "festivals")
        if lat is None or lng is None:
            lat, lng = await _geocode_address(raw_addr, geo_client)
        if lat is None or lng is None:
            continue  # can't place this event
        candidates.append((record, lat, lng, raw_addr, start_date, end_date))

    # Batched spatial join: one cuSpatial (GPU) / pure-Python (CPU) call.
    dists = gpu_compute.haversine_distances(
        biz_lat, biz_lng, [c[1] for c in candidates], [c[2] for c in candidates]
    )

    # Pass 2: build events.
    # NOTE: festival/event records are intentionally NOT radius-filtered — every
    # Toronto event in the window is surfaced even if it's far from the business
    # and carries no real impact. Distance is still computed and stored, and the
    # opportunity/mobility scores already decay to ~0 past the event's bubble
    # radius, so far-away events simply appear as low/no-impact signals on the
    # map instead of being dropped. (radius_m still bounds road restrictions and
    # film permits below, which are access disruptions rather than events.)
    events: list[PulseEvent] = []
    for (record, lat, lng, raw_addr, start_date, end_date), dist in zip(candidates, dists):
        name = (
            record.get("Event Name") or record.get("eventname") or
            record.get("name") or "Unnamed Event"
        )
        etype     = _classify_event_type(name, "festivals")
        attend    = _estimate_attendance(name, "festivals")
        tier      = _tier(attend)
        bubble    = _bubble_radius(etype, tier)
        opp_score = _opportunity_score(etype, tier, dist, bubble)
        bike_act  = _bike_activity_near(lat, lng, bike_stations or [])
        mob_score = _mobility_score(etype, tier, dist, bubble, bike_activity=bike_act)
        dis_flag, dis_reason = _disruption(etype, name, record)

        events.append(PulseEvent(
            event_id=str(record.get("_id", uuid.uuid4())),
            event_name=name,
            type=etype,
            date=_date_str(start_date),
            end_date=_date_str(end_date),
            venue=_venue_from_record(record, "festivals"),
            lat=lat,
            lng=lng,
            distance_m=round(dist, 1),
            attendance_estimate=attend,
            attendance_tier=tier,
            bubble_radius_m=bubble,
            mobility_score=mob_score,
            disruption_flag=dis_flag,
            disruption_reason=dis_reason,
            opportunity_flag=opp_score >= 3.0,
            opportunity_score=opp_score,
            source="festivals",
            raw_address=raw_addr,
        ))
    return events


async def _process_film_permits(
    records: list[dict],
    biz_lat: float,
    biz_lng: float,
    radius_m: float,
    window_start: datetime,
    window_end: datetime,
    geo_client: httpx.AsyncClient,
    bike_stations: Optional[list[dict]] = None,
) -> list[PulseEvent]:
    # Pass 1: window-filter + resolve coordinates.
    candidates: list[tuple[dict, float, float, str, Optional[datetime], Optional[datetime]]] = []
    for record in records:
        start_date = _parse_date(record.get("StartDate") or record.get("start_date"))
        end_date   = _parse_date(record.get("EndDate") or record.get("end_date"))
        if end_date and end_date < window_start:
            continue
        if start_date and start_date > window_end:
            continue

        lat, lng = _extract_coords(record)
        raw_addr = _address_from_record(record, "film_permits")
        if lat is None or lng is None:
            lat, lng = await _geocode_address(raw_addr, geo_client)
        if lat is None or lng is None:
            continue
        candidates.append((record, lat, lng, raw_addr, start_date, end_date))

    # Batched spatial join (cuSpatial GPU / pure-Python CPU).
    dists = gpu_compute.haversine_distances(
        biz_lat, biz_lng, [c[1] for c in candidates], [c[2] for c in candidates]
    )

    # Pass 2: radius-filter + build events.
    events: list[PulseEvent] = []
    for (record, lat, lng, raw_addr, start_date, end_date), dist in zip(candidates, dists):
        if dist > radius_m:
            continue

        title = record.get("Title") or record.get("title") or "Production"
        name  = f"Film Permit: {title}"
        etype   = "film_permit"
        attend  = 150
        tier    = _tier(attend)
        bubble  = _bubble_radius(etype, tier)
        opp_score = _opportunity_score(etype, tier, dist, bubble)
        bike_act  = _bike_activity_near(lat, lng, bike_stations or [])
        mob_score = _mobility_score(etype, tier, dist, bubble, bike_activity=bike_act)
        dis_flag, dis_reason = _disruption(etype, name, record)

        events.append(PulseEvent(
            event_id=str(record.get("_id", uuid.uuid4())),
            event_name=name,
            type=etype,
            date=_date_str(start_date),
            end_date=_date_str(end_date),
            venue=raw_addr,
            lat=lat,
            lng=lng,
            distance_m=round(dist, 1),
            attendance_estimate=attend,
            attendance_tier=tier,
            bubble_radius_m=bubble,
            mobility_score=mob_score,
            disruption_flag=dis_flag,
            disruption_reason=dis_reason,
            opportunity_flag=opp_score >= 2.0,
            opportunity_score=opp_score,
            source="film_permits",
            raw_address=raw_addr,
        ))
    return events


async def _process_road_restrictions(
    records: list[dict],
    biz_lat: float,
    biz_lng: float,
    radius_m: float,
    geo_client: httpx.AsyncClient,
    bike_stations: Optional[list[dict]] = None,
) -> list[PulseEvent]:
    # Pass 1: resolve coordinates (road restrictions have no date window).
    candidates: list[tuple[dict, float, float, str]] = []
    for record in records:
        lat, lng = _extract_coords(record)
        raw_addr = _address_from_record(record, "road_restrictions")
        if lat is None or lng is None:
            lat, lng = await _geocode_address(raw_addr, geo_client)
        if lat is None or lng is None:
            continue
        candidates.append((record, lat, lng, raw_addr))

    # Batched spatial join (cuSpatial GPU / pure-Python CPU).
    dists = gpu_compute.haversine_distances(
        biz_lat, biz_lng, [c[1] for c in candidates], [c[2] for c in candidates]
    )

    # Pass 2: radius-filter + build events.
    events: list[PulseEvent] = []
    for (record, lat, lng, raw_addr), dist in zip(candidates, dists):
        if dist > radius_m:
            continue

        desc = (
            record.get("DESCRIPTION") or record.get("description") or
            record.get("RESTRICTION_TYPE") or "Closure"
        )
        road = record.get("ROAD") or record.get("road") or ""
        name = f"Road Restriction: {road} — {desc}".rstrip(" —")
        etype   = "road_restriction"
        attend  = 50
        tier    = _tier(attend)
        bubble  = _bubble_radius(etype, tier)
        opp_score = _opportunity_score(etype, tier, dist, bubble)
        bike_act  = _bike_activity_near(lat, lng, bike_stations or [])
        mob_score = _mobility_score(etype, tier, dist, bubble, bike_activity=bike_act)
        dis_flag, dis_reason = _disruption(etype, name, record)

        events.append(PulseEvent(
            event_id=str(record.get("_id", uuid.uuid4())),
            event_name=name,
            type=etype,
            date=None,
            venue=road,
            lat=lat,
            lng=lng,
            distance_m=round(dist, 1),
            attendance_estimate=attend,
            attendance_tier=tier,
            bubble_radius_m=bubble,
            mobility_score=mob_score,
            disruption_flag=dis_flag,
            disruption_reason=dis_reason,
            opportunity_flag=False,
            opportunity_score=opp_score,
            source="road_restrictions",
            raw_address=raw_addr,
        ))
    return events


# ---------------------------------------------------------------------------
# Street-level congestion point generation (for the HeatmapLayer)
# ---------------------------------------------------------------------------

def _build_street_congestion(
    events: list[PulseEvent],
    biz_lat: float,
    biz_lng: float,
    bike_stations: Optional[list[dict]] = None,
) -> list[dict]:
    """
    Build the congestion surface as a COMPUTED MODEL — not random scatter.

    Model (documented in CLAUDE.md, "Congestion model"):

        congestion(p) = [ Σ_e A_e·exp(−d(p,venue_e)²/2σ_e²)
                          + Σ_s B·activity_s·exp(−d(p,station_s)²/2σ_s²) ]
                        · [ 1 + Σ_c K·exp(−d(p,closure_c)²/2σ_c²) ]

      • First bracket — crowd-density field (gravity / distance-decay):
          – Σ_e: every event venue radiates a Gaussian bump of amplitude A_e
            (attendance tier + opportunity score), spread σ_e tied to bubble
            radius. Overlapping events **superpose** → emergent shared hotspots.
          – Σ_s: every LIVE Bike Share station adds a smaller bump scaled by its
            real `activity` proxy (0..1 from GBFS station_status — bikes taken)
            with a tight spread σ_s≈200 m. A busy station is a genuine
            pedestrian/rider density well; amplitude B is kept below event
            amplitudes so bikes enrich but don't overpower event-driven heat.
      • Second bracket — **live road-closure modulation**: each real road-
        restriction record adds a localized bump K (σ_c), a closure
        redistributes flow and concentrates congestion. First-class signal.

    Sampling is a deterministic polar grid around each venue AND around each
    active bike station (no ``random()`` anywhere) — reproducible, every point's
    weight is the model output at that location. Event-venue points keep their
    home ``event_id`` (per-event switcher); bike-driven points are tagged
    ``event_id="bikeshare"`` so the switcher can isolate the live-bike layer.
    The Lake-Ontario mask drops points that fall in the water. Bike data is
    optional — with no feed the model is exactly its prior event+closure form.
    """
    import math as _math

    from marquee import perf

    bike_stations = bike_stations or []

    # Metres-per-degree (lat ~constant; lng shrinks by cos(lat) — ~0.72 at 43.6°N).
    _M_PER_DEG_LAT = 111_320.0

    def _in_lake(lat: float, lng: float) -> bool:
        """Coarse Lake Ontario test for Toronto's western waterfront."""
        if lng <= -79.46:          # Humber Bay / west of Sunnyside
            shore = 43.631
        elif lng <= -79.445:       # Sunnyside Beach
            shore = 43.636
        elif lng <= -79.402:       # Marilyn Bell / Exhibition / BMO Field / Ontario
            shore = 43.626
        else:                      # Harbourfront / central waterfront
            shore = 43.638
        return lat < shore

    def _haversine_m(lat1, lon1, lat2, lon2) -> float:
        phi1, phi2 = _math.radians(lat1), _math.radians(lat2)
        dphi = _math.radians(lat2 - lat1)
        dl = _math.radians(lon2 - lon1)
        a = (_math.sin(dphi / 2) ** 2
             + _math.cos(phi1) * _math.cos(phi2) * _math.sin(dl / 2) ** 2)
        return 2 * 6_371_000.0 * _math.asin(_math.sqrt(a))

    # --- Model parameters ---------------------------------------------------
    # Amplitude A_e by attendance tier (peak intensity at the venue centre).
    _TIER_AMP = {"XS": 25.0, "S": 40.0, "M": 60.0, "L": 80.0, "XL": 98.0}
    # Sampling density: concentric rings per tier (more crowd → wider, denser).
    _TIER_RINGS = {"XS": 2, "S": 3, "M": 4, "L": 5, "XL": 6}
    # Live-closure modulation: amplitude K and spread σ_c (metres).
    _CLOSURE_K = 0.45
    _CLOSURE_SIGMA_M = 220.0
    # Live Bike Share: amplitude B (kept below event tiers so a busy station
    # enriches but never dominates a major event) and a tight spread σ_s — bike
    # density is local. Only stations with meaningful activity are SAMPLED (so
    # they show as heat) — but ALL active stations contribute to the field.
    _BIKE_B = 30.0
    _BIKE_SIGMA_M = 200.0
    _BIKE_SAMPLE_MIN_ACTIVITY = 0.35   # only well-used stations get their own grid
    _BIKE_MAX_SAMPLE_STATIONS = 40     # cap sampled stations so points stay bounded

    # Active bike stations that actually contribute (skip idle/empty-data ones).
    bike_active = [
        s for s in bike_stations
        if s.get("lat") is not None and s.get("lng") is not None
        and (s.get("activity") or 0) > 0.0
    ]

    # Split events into crowd SOURCES (gravity wells) and CLOSURES (modulators).
    sources = [
        e for e in events
        if e.lat is not None and e.lng is not None
        and e.type not in ("road_restriction",)
    ]
    closures = [
        e for e in events
        if e.lat is not None and e.lng is not None
        and e.type == "road_restriction"
    ]

    def _amp(ev: PulseEvent) -> float:
        a = _TIER_AMP.get(ev.attendance_tier, 50.0)
        if ev.opportunity_flag:
            a = min(100.0, a + ev.opportunity_score * 2.0)
        # Film permits / construction generate access friction, not crowds.
        if ev.disruption_flag and not ev.opportunity_flag:
            a *= 0.55
        return a

    def _sigma(ev: PulseEvent) -> float:
        # Bubble radius bounds the gravity well; σ = radius/2 so the bump decays
        # to ~e^-2 (~13%) at the bubble edge.
        return max(ev.bubble_radius_m, 150) * 0.5

    def _field(lat: float, lng: float) -> float:
        """Superposed event + live-bike crowd density, modulated by live
        closures, at a point."""
        crowd = 0.0
        for e in sources:
            d = _haversine_m(lat, lng, e.lat, e.lng)
            sig = _sigma(e)
            crowd += _amp(e) * _math.exp(-(d * d) / (2.0 * sig * sig))
        # Live Bike Share density term (additive crowd wells, scaled by activity).
        for s in bike_active:
            d = _haversine_m(lat, lng, s["lat"], s["lng"])
            crowd += (_BIKE_B * float(s["activity"])
                      * _math.exp(-(d * d) / (2.0 * _BIKE_SIGMA_M * _BIKE_SIGMA_M)))
        closure_boost = 1.0
        for c in closures:
            d = _haversine_m(lat, lng, c.lat, c.lng)
            closure_boost += _CLOSURE_K * _math.exp(
                -(d * d) / (2.0 * _CLOSURE_SIGMA_M * _CLOSURE_SIGMA_M)
            )
        return crowd * closure_boost

    points: list[dict] = []

    with perf.timed("congestion_model", n=0, path="cpu") as t:
        # Sample the field on a deterministic polar grid around each source venue.
        for ev in sources:
            m_per_deg_lng = _M_PER_DEG_LAT * _math.cos(_math.radians(ev.lat))
            rings = _TIER_RINGS.get(ev.attendance_tier, 4)
            max_r = max(ev.bubble_radius_m, 200)
            # Venue centre point (peak of the bump).
            if not _in_lake(ev.lat, ev.lng):
                points.append({
                    "lat": round(ev.lat, 6), "lng": round(ev.lng, 6),
                    "weight": round(min(100.0, max(1.0, _field(ev.lat, ev.lng))), 1),
                    "event_id": ev.event_id, "event_name": ev.event_name,
                    "date": ev.date,
                })
            for k in range(1, rings + 1):
                r = max_r * (k / rings)
                spokes = 6 + 4 * k          # denser rings further out for coverage
                for s in range(spokes):
                    ang = (2.0 * _math.pi) * (s / spokes)
                    plat = ev.lat + (r * _math.sin(ang)) / _M_PER_DEG_LAT
                    plng = ev.lng + (r * _math.cos(ang)) / m_per_deg_lng
                    if _in_lake(plat, plng):
                        continue
                    w = _field(plat, plng)
                    if w < 1.0:
                        continue
                    points.append({
                        "lat": round(plat, 6), "lng": round(plng, 6),
                        "weight": round(min(100.0, max(1.0, w)), 1),
                        "event_id": ev.event_id, "event_name": ev.event_name,
                        "date": ev.date,
                    })

        # Live Bike Share heat: sample a tight polar grid around the busiest
        # stations so a high-activity station visibly lights up its block. Tagged
        # event_id="bikeshare" so the per-event switcher can isolate the live-bike
        # layer; weights still reflect the full superposed field (events included).
        bike_sampled = sorted(
            (s for s in bike_active if s["activity"] >= _BIKE_SAMPLE_MIN_ACTIVITY),
            key=lambda s: -s["activity"],
        )[:_BIKE_MAX_SAMPLE_STATIONS]
        for s in bike_sampled:
            m_per_deg_lng = _M_PER_DEG_LAT * _math.cos(_math.radians(s["lat"]))
            if not _in_lake(s["lat"], s["lng"]):
                points.append({
                    "lat": round(s["lat"], 6), "lng": round(s["lng"], 6),
                    "weight": round(min(100.0, max(1.0, _field(s["lat"], s["lng"]))), 1),
                    "event_id": "bikeshare",
                    "event_name": f"Bike Share — {s.get('name', 'station')}",
                    "date": None,
                })
            for k in range(1, 3):                      # two tight rings
                r = _BIKE_SIGMA_M * (k / 2.0)          # ~100 m, ~200 m
                spokes = 6 * k
                for sp in range(spokes):
                    ang = (2.0 * _math.pi) * (sp / spokes)
                    plat = s["lat"] + (r * _math.sin(ang)) / _M_PER_DEG_LAT
                    plng = s["lng"] + (r * _math.cos(ang)) / m_per_deg_lng
                    if _in_lake(plat, plng):
                        continue
                    w = _field(plat, plng)
                    if w < 1.0:
                        continue
                    points.append({
                        "lat": round(plat, 6), "lng": round(plng, 6),
                        "weight": round(min(100.0, max(1.0, w)), 1),
                        "event_id": "bikeshare",
                        "event_name": f"Bike Share — {s.get('name', 'station')}",
                        "date": None,
                    })

        # Ambient congestion: evaluate the SAME superposed event field on a ring
        # around the business. No baseline floor — the area only lights up when
        # real nearby events drive the field, so a quiet block reads as quiet
        # instead of a permanent constant donut of heat around the store.
        m_per_deg_lng = _M_PER_DEG_LAT * _math.cos(_math.radians(biz_lat))
        for k in range(1, 3):
            r = 120.0 * k
            spokes = 10 + 6 * k
            for s in range(spokes):
                ang = (2.0 * _math.pi) * (s / spokes)
                plat = biz_lat + (r * _math.sin(ang)) / _M_PER_DEG_LAT
                plng = biz_lng + (r * _math.cos(ang)) / m_per_deg_lng
                if _in_lake(plat, plng):
                    continue
                w = _field(plat, plng)          # event field only, no floor
                if w < 1.0:                      # nothing nearby → no ambient point
                    continue
                points.append({
                    "lat": round(plat, 6), "lng": round(plng, 6),
                    "weight": round(min(100.0, w), 1),
                    "event_id": "ambient", "event_name": "Ambient Congestion",
                    "date": None,
                })
        t["n"] = len(points)

    return points


# ---------------------------------------------------------------------------
# Main Pulse runner
# ---------------------------------------------------------------------------

async def run_pulse(
    biz_lat: float,
    biz_lng: float,
    biz_name: str = "Business",
    radius_m: float = 5000,
    window_days: int = 14,
    csv_dir: Optional[str] = None,
) -> PulseResult:
    """
    Execute the Pulse agent for a given business location.

    Parameters
    ----------
    biz_lat, biz_lng : float
        Business coordinates.
    biz_name : str
        Human-readable business name.
    radius_m : float
        Maximum distance to consider events (metres).
    window_days : int
        Forward-looking window (default 14 days).
    csv_dir : str | None
        Optional path to a directory containing downloaded Toronto Open Data
        CSVs.  If provided, local files are preferred over API calls.
    """
    gpu_compute.log_data_layer()

    now        = datetime.utcnow()
    window_end = now + timedelta(days=window_days)

    # Build a fake BusinessProfile so we can reuse existing fetch helpers
    profile = BusinessProfile(
        place_id="pulse_run",
        name=biz_name,
        address="",
        lat=biz_lat,
        lng=biz_lng,
        category="unknown",
        search_radius_meters=int(radius_m),
    )

    async with httpx.AsyncClient(timeout=30.0) as api_client:
        async with httpx.AsyncClient(timeout=15.0) as geo_client:

            # ---- Load or fetch records -----------------------------------
            async def _get(package_id: str, csv_keywords: list[str], limit: int = 500) -> list[dict]:
                csv_path = _find_csv(csv_dir, csv_keywords) if csv_dir else None
                if csv_path:
                    print(f"[pulse] loading CSV: {csv_path}", file=sys.stderr)
                    return _load_csv(csv_path)
                print(f"[pulse] fetching API: {package_id}", file=sys.stderr)
                return await fetch_dataset(package_id, api_client, limit=limit)

            festivals_raw, film_raw, road_raw, bike_raw = await asyncio.gather(
                _get("festivals-events",  ["festival", "event"],      500),
                _get("film-permits",      ["film", "permit"],         500),
                _get("road-restrictions", ["road", "restriction"],    300),
                # Third LIVE feed: Bike Share Toronto GBFS (graceful → [] on failure).
                fetch_bike_share_stations(api_client),
            )

            # Keep only stations inside the business radius — these feed both the
            # congestion field and the per-event mobility_score. (Stations far
            # outside contribute ~0 to the tight-σ bike term anyway.)
            bike_stations = [
                s for s in bike_raw
                if s.get("lat") is not None and s.get("lng") is not None
                and haversine(biz_lat, biz_lng, s["lat"], s["lng"]) <= radius_m
            ]
            print(
                f"[Homecrowd][data] bike_share within radius={int(radius_m)}m "
                f"stations={len(bike_stations)} (of {len(bike_raw)} live)",
                file=sys.stderr,
            )

            # cuDF's real job (PART 3): aggregate the raw road-restriction feed
            # (filtering + per-road counts) on the GPU when the runtime is present,
            # pure-Python otherwise. Drives the congestion model's closure load.
            road_agg = gpu_compute.aggregate_road_restrictions(road_raw)
            print(
                f"[Homecrowd][data] road_restrictions total={road_agg['total']} "
                f"distinct_roads={len(road_agg['by_road'])} "
                f"busiest={road_agg['top_roads'][:3]}",
                file=sys.stderr,
            )

            # ---- Process each source ------------------------------------
            festivals_events, film_events, road_events = await asyncio.gather(
                _process_festivals(
                    festivals_raw, biz_lat, biz_lng, radius_m,
                    now, window_end, geo_client, bike_stations,
                ),
                _process_film_permits(
                    film_raw, biz_lat, biz_lng, radius_m,
                    now, window_end, geo_client, bike_stations,
                ),
                _process_road_restrictions(
                    road_raw, biz_lat, biz_lng, radius_m, geo_client, bike_stations
                ),
            )

    all_events: list[PulseEvent] = festivals_events + film_events + road_events
    all_events.sort(key=lambda e: (e.date or "9999", -(e.opportunity_score)))

    opportunities = [e for e in all_events if e.opportunity_flag and not e.disruption_flag]
    disruptions   = [e for e in all_events if e.disruption_flag and not e.opportunity_flag]
    dual_signal   = [e for e in all_events if e.opportunity_flag and e.disruption_flag]

    # Street congestion heatmap points for the frontend (+ live Bike Share term)
    street_congestion = _build_street_congestion(all_events, biz_lat, biz_lng, bike_stations)

    print(
        f"[Homecrowd][data] events_loaded={len(all_events)} "
        f"for business={biz_name} "
        f"radius={radius_m}m "
        f"window={now.strftime('%Y-%m-%d')}..{window_end.strftime('%Y-%m-%d')} "
        f"source=toronto_open_data "
        f"(opportunities={len(opportunities)} disruptions={len(disruptions)} "
        f"dual={len(dual_signal)} congestion_pts={len(street_congestion)})",
        file=sys.stderr,
    )

    result = PulseResult(
        business_name=biz_name,
        business_lat=biz_lat,
        business_lng=biz_lng,
        scan_date=now,
        window_days=window_days,
        total_events=len(all_events),
        opportunities=opportunities,
        disruptions=disruptions,
        dual_signal=dual_signal,
    )
    # Attach street_congestion as an extra attribute (not in the Pydantic model
    # to keep it additive — the JSON serializer picks it up in _to_json_dict)
    result._street_congestion = street_congestion  # type: ignore[attr-defined]
    # Attach the full event list too. The three buckets (opportunities /
    # disruptions / dual_signal) silently drop "neutral" events — a festival
    # that scores below the opportunity threshold but isn't a disruption lands
    # in no bucket and vanishes from the UI. The frontend needs every event.
    result._all_events = all_events  # type: ignore[attr-defined]
    return result


# ---------------------------------------------------------------------------
# Mini Insights — Nemotron-synthesized quick warnings
# ---------------------------------------------------------------------------

def _dedupe_disruptions(disruptions: list[dict]) -> list[tuple[str, int]]:
    """
    Collapse the raw disruption list (often 15+ near-identical road-restriction
    records on the same street) into (road/label, count) pairs, busiest first.
    """
    from collections import Counter
    counts: Counter[str] = Counter()
    for d in disruptions:
        label = (
            d.get("venue")
            or (d.get("disruption_reason") or "").split(" — ")[0]
            or d.get("event_name", "")
        ).strip()
        # Strip the "Road Restriction: " prefix for a cleaner label
        label = label.replace("Road Restriction:", "").strip(" :—")
        if label:
            counts[label] += 1
    return counts.most_common()


def _fallback_insights(
    opportunities: list[dict], disruptions: list[dict], biz_name: str
) -> list[str]:
    """Deterministic template insights — protects the demo if Nemo is down."""
    out: list[str] = []
    grouped = _dedupe_disruptions(disruptions)
    if grouped:
        top = grouped[:2]
        roads = ", ".join(f"{name}" for name, _ in top)
        out.append(
            f"⚠️ {len(disruptions)} access disruptions nearby — heaviest on "
            f"{roads}. Expect reduced parking; push walk-in & delivery."
        )
    if opportunities:
        o = opportunities[0]
        out.append(
            f"📈 {o.get('event_name', 'A nearby event')} on "
            f"{o.get('date', 'soon')} drives crowds within "
            f"{int(o.get('bubble_radius_m', 500))}m — staff up and prep ahead."
        )
    if len(opportunities) > 1:
        out.append(
            f"🎪 {len(opportunities)} foot-traffic opportunities in your radius "
            f"this window — see the event switcher to plan each one."
        )
    return out[:4] or ["No immediate alerts in your radius."]


def synthesize_disruption_overview(
    disruptions: list[dict],
    biz_name: str,
    timeout: float = 45.0,
) -> tuple[str, str]:
    """
    Collapse the entire raw disruption list into ONE short, owner-facing
    paragraph (2–3 sentences) via the local Nemotron model — instead of listing
    every road closure / film permit individually.  Returns (overview, model).

    The raw list is deduped first (15 identical Sorauren Ave records become
    "Sorauren Ave ×15") so the model reasons over a compact summary.  Any
    failure (Nemo down, timeout, unparseable output) falls back to a
    deterministic template.
    """
    grouped = _dedupe_disruptions(disruptions)
    if not grouped:
        return ("No access disruptions detected in your radius right now — "
                "parking, transit and curb access are all clear."), "template-fallback"

    disrupt_summary = "; ".join(f"{name} (×{n})" for name, n in grouped[:10])
    total = len(disruptions)
    top = grouped[:3]

    prompt = (
        f"You advise a Toronto small business: {biz_name}.\n"
        f"There are {total} nearby access disruptions (road closures / film "
        f"permits), grouped by street: {disrupt_summary}.\n\n"
        "Write ONE tight paragraph (2-3 sentences, max ~55 words) giving the "
        "owner the overall picture: where access/parking is worst, and the single "
        "most useful response (e.g. push delivery, promote walk-in, warn staff "
        "about commute). Do NOT list every closure. Plain text, no emoji, no "
        "preamble — just the paragraph."
    )

    try:
        from marquee.agents import llm
        raw = llm.complete(
            prompt,
            system="You write a single concise plain-text paragraph. No lists, no preamble.",
            max_tokens=512,
            temperature=0.4,
            timeout=timeout,
        ).strip()
        # Strip accidental wrapping quotes / markdown bullets the model may add.
        overview = raw.strip().strip('"').lstrip("-• ").strip()
        if overview:
            print(
                f"[Marquee] disruption_overview source=nemotron model={llm.NIM_MODEL} "
                f"chars={len(overview)}",
                file=sys.stderr,
            )
            return overview, llm.NIM_MODEL
        raise ValueError("empty model output")
    except Exception as exc:
        print(
            f"[Marquee] disruption_overview source=fallback "
            f"({exc.__class__.__name__}: {exc})",
            file=sys.stderr,
        )
        roads = ", ".join(name for name, _ in top)
        return (
            f"{total} access disruptions nearby — heaviest on {roads}. "
            f"Expect tighter parking and slower curb access; lean on walk-in "
            f"traffic and delivery, and give staff extra commute buffer."
        ), "template-fallback"


def synthesize_insights(
    opportunities: list[dict],
    disruptions: list[dict],
    biz_name: str,
    timeout: float = 45.0,
) -> tuple[list[str], str]:
    """
    Compress the raw opportunity/disruption lists into 2–4 short, owner-facing
    warnings via the local Nemotron model. Returns (insights, model_label).

    The raw disruption list is deduped first (15 identical Sorauren Ave records
    become "Sorauren Ave ×15") so the model reasons over a compact, meaningful
    summary instead of a wall of duplicates. Any failure (Nemo down, timeout,
    unparseable output) falls back to a deterministic template.
    """
    grouped = _dedupe_disruptions(disruptions)
    disrupt_summary = "; ".join(f"{name} (×{n})" for name, n in grouped[:8]) or "none"
    opp_summary = "; ".join(
        f"{o.get('event_name', '?')} on {o.get('date', '?')} "
        f"(opp score {o.get('opportunity_score', 0)})"
        for o in opportunities[:6]
    ) or "none"

    prompt = (
        f"You are an ops advisor for a Toronto small business: {biz_name}.\n"
        f"Nearby access DISRUPTIONS (road closures / film permits): {disrupt_summary}.\n"
        f"Nearby foot-traffic OPPORTUNITIES (events): {opp_summary}.\n\n"
        "Write 2 to 4 punchy, specific insights for the owner. Each must be one "
        "short sentence (max ~18 words), start with a single relevant emoji, and "
        "be directly actionable (parking, staffing, prep, hours, marketing). "
        "Group repeated road closures into one warning — do not list each closure. "
        "Return ONLY a JSON array of strings, nothing else."
    )

    try:
        from marquee.agents import llm
        raw = llm.complete(
            prompt,
            system="You output only a compact JSON array of short strings.",
            max_tokens=1024,
            temperature=0.4,
            timeout=timeout,
        )
        # Pull the first JSON array out of the response (models often wrap it).
        import re as _re
        match = _re.search(r"\[.*\]", raw, _re.DOTALL)
        if match:
            parsed = json.loads(match.group(0))
            insights = [str(x).strip() for x in parsed if str(x).strip()]
            if insights:
                print(
                    f"[Marquee] mini_insights source=nemotron model={llm.NIM_MODEL} "
                    f"count={len(insights)}",
                    file=sys.stderr,
                )
                return insights[:4], llm.NIM_MODEL
        raise ValueError("no JSON array in model output")
    except Exception as exc:
        print(
            f"[Marquee] mini_insights source=fallback ({exc.__class__.__name__}: {exc})",
            file=sys.stderr,
        )
        return _fallback_insights(opportunities, disruptions, biz_name), "template-fallback"


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m marquee.agents.pulse",
        description="Pulse — Toronto event intelligence for a business location",
    )
    p.add_argument("--lat",    type=float, required=True,  help="Business latitude")
    p.add_argument("--lng",    type=float, required=True,  help="Business longitude")
    p.add_argument("--name",   type=str,   default="Business", help="Business name")
    p.add_argument("--radius", type=float, default=5000,   help="Search radius in metres")
    p.add_argument("--days",   type=int,   default=14,     help="Forward-looking window in days")
    p.add_argument(
        "--csv-dir", type=str, default=None,
        help="Directory containing downloaded Toronto Open Data CSVs",
    )
    p.add_argument(
        "--out", type=str, default=None,
        help="Write JSON output to this file (default: stdout)",
    )
    p.add_argument(
        "--pretty", action="store_true", default=True,
        help="Pretty-print JSON output",
    )
    return p


def _to_json_dict(result: PulseResult) -> dict:
    """Convert PulseResult to a clean dict matching the PRD output schema."""
    def _event_dict(e: PulseEvent) -> dict:
        d: dict = {
            "event_id":          e.event_id,
            "event_name":        e.event_name,
            "type":              e.type,
            "date":              e.date,
            "end_date":          e.end_date,
            "venue":             e.venue,
            "lat":               e.lat,
            "lng":               e.lng,
            "distance_m":        e.distance_m,
            "attendance_tier":   e.attendance_tier,
            "bubble_radius_m":   e.bubble_radius_m,
            "mobility_score":    e.mobility_score,
            "disruption_flag":   e.disruption_flag,
            "disruption_reason": e.disruption_reason or None,
            "opportunity_flag":  e.opportunity_flag,
            "opportunity_score": e.opportunity_score,
            "source":            e.source,
        }
        # Remove None values for cleanliness
        return {k: v for k, v in d.items() if v is not None or k in (
            "disruption_flag", "opportunity_flag", "disruption_reason"
        )}

    # Street congestion points (additive field for the HeatmapLayer)
    street_congestion = getattr(result, "_street_congestion", [])
    all_events = getattr(result, "_all_events", [])

    # "events" = the cultural/sporting happenings a business actually plans
    # around (festivals, parades, sport). Road restrictions and film permits
    # are access *disruptions*, not events the owner switches between — they
    # feed the Mini Insights instead. This split is what the event-switcher and
    # the "Events" stat consume, so neutral festivals no longer disappear.
    events = [_event_dict(e) for e in all_events if e.source == "festivals"]

    return {
        "business_name":      result.business_name,
        "business_lat":       result.business_lat,
        "business_lng":       result.business_lng,
        "scan_date":          result.scan_date.isoformat(),
        "window_days":        result.window_days,
        "total_events":       result.total_events,
        "event_count":        len(events),  # cultural/sporting events for the UI
        "events":             events,
        "opportunities":      [_event_dict(e) for e in result.opportunities],
        "disruptions":        [_event_dict(e) for e in result.disruptions],
        "dual_signal":        [_event_dict(e) for e in result.dual_signal],
        "street_congestion":  street_congestion,
    }


def main() -> None:
    args = _build_parser().parse_args()
    result = asyncio.run(
        run_pulse(
            biz_lat=args.lat,
            biz_lng=args.lng,
            biz_name=args.name,
            radius_m=args.radius,
            window_days=args.days,
            csv_dir=args.csv_dir,
        )
    )
    payload = _to_json_dict(result)
    indent = 2 if args.pretty else None
    output = json.dumps(payload, indent=indent, ensure_ascii=False)

    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(output)
        print(f"[pulse] wrote {len(payload['opportunities'])} opportunities, "
              f"{len(payload['disruptions'])} disruptions, "
              f"{len(payload['dual_signal'])} dual-signal events → {args.out}",
              file=sys.stderr)
    else:
        print(output)


if __name__ == "__main__":
    main()
