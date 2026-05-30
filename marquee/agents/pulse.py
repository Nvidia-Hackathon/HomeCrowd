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

from marquee.data.toronto_open_data import fetch_dataset, haversine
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


def _mobility_score(
    event_type: str, tier: str, distance_m: float, bubble_radius_m: int
) -> float:
    """
    Proxy for street-level pedestrian pressure toward the business.
    In production this would incorporate Bike Share + TTC delay feeds.
    """
    tier_base = {"XS": 1.5, "S": 3.0, "M": 5.0, "L": 7.0, "XL": 9.0}
    base = tier_base.get(tier, 4.0)
    if event_type in ("film_permit", "road_restriction", "construction"):
        # These suppress rather than generate foot traffic
        base *= 0.4
    decay = max(0.0, 1.0 - distance_m / max(bubble_radius_m, 1))
    return round(min(10.0, max(0.0, base * (0.30 + 0.70 * decay))), 1)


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
) -> list[PulseEvent]:
    events: list[PulseEvent] = []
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

        dist = haversine(biz_lat, biz_lng, lat, lng)
        if dist > radius_m:
            continue

        name = (
            record.get("Event Name") or record.get("eventname") or
            record.get("name") or "Unnamed Event"
        )
        etype     = _classify_event_type(name, "festivals")
        attend    = _estimate_attendance(name, "festivals")
        tier      = _tier(attend)
        bubble    = _bubble_radius(etype, tier)
        opp_score = _opportunity_score(etype, tier, dist, bubble)
        mob_score = _mobility_score(etype, tier, dist, bubble)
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
) -> list[PulseEvent]:
    events: list[PulseEvent] = []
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

        dist = haversine(biz_lat, biz_lng, lat, lng)
        if dist > radius_m:
            continue

        title = record.get("Title") or record.get("title") or "Production"
        name  = f"Film Permit: {title}"
        etype   = "film_permit"
        attend  = 150
        tier    = _tier(attend)
        bubble  = _bubble_radius(etype, tier)
        opp_score = _opportunity_score(etype, tier, dist, bubble)
        mob_score = _mobility_score(etype, tier, dist, bubble)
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
) -> list[PulseEvent]:
    events: list[PulseEvent] = []
    for record in records:
        lat, lng = _extract_coords(record)
        raw_addr = _address_from_record(record, "road_restrictions")
        if lat is None or lng is None:
            lat, lng = await _geocode_address(raw_addr, geo_client)
        if lat is None or lng is None:
            continue

        dist = haversine(biz_lat, biz_lng, lat, lng)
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
        mob_score = _mobility_score(etype, tier, dist, bubble)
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
# Main Pulse runner
# ---------------------------------------------------------------------------

async def run_pulse(
    biz_lat: float,
    biz_lng: float,
    biz_name: str = "Business",
    radius_m: float = 1500,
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

            festivals_raw, film_raw, road_raw = await asyncio.gather(
                _get("festivals-events",  ["festival", "event"],      500),
                _get("film-permits",      ["film", "permit"],         500),
                _get("road-restrictions", ["road", "restriction"],    300),
            )

            # ---- Process each source ------------------------------------
            festivals_events, film_events, road_events = await asyncio.gather(
                _process_festivals(
                    festivals_raw, biz_lat, biz_lng, radius_m,
                    now, window_end, geo_client,
                ),
                _process_film_permits(
                    film_raw, biz_lat, biz_lng, radius_m,
                    now, window_end, geo_client,
                ),
                _process_road_restrictions(
                    road_raw, biz_lat, biz_lng, radius_m, geo_client
                ),
            )

    all_events: list[PulseEvent] = festivals_events + film_events + road_events
    all_events.sort(key=lambda e: (e.date or "9999", -(e.opportunity_score)))

    opportunities = [e for e in all_events if e.opportunity_flag and not e.disruption_flag]
    disruptions   = [e for e in all_events if e.disruption_flag and not e.opportunity_flag]
    dual_signal   = [e for e in all_events if e.opportunity_flag and e.disruption_flag]

    return PulseResult(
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
    p.add_argument("--radius", type=float, default=1500,   help="Search radius in metres")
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

    return {
        "business_name":  result.business_name,
        "business_lat":   result.business_lat,
        "business_lng":   result.business_lng,
        "scan_date":      result.scan_date.isoformat(),
        "window_days":    result.window_days,
        "total_events":   result.total_events,
        "opportunities":  [_event_dict(e) for e in result.opportunities],
        "disruptions":    [_event_dict(e) for e in result.disruptions],
        "dual_signal":    [_event_dict(e) for e in result.dual_signal],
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
