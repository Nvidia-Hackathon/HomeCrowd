"""
Event Scanner — sweeps Toronto Open Data nightly to build a 14-day forward
calendar of events, closures, and construction zones near the business.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta
from typing import Optional

import httpx
from dateutil.parser import parse as parse_dt

from marquee.data.toronto_open_data import fetch_dataset, filter_by_radius
from marquee.models import BusinessProfile, EventScannerResult, TorontoEvent


async def scan_events(profile: BusinessProfile) -> EventScannerResult:
    now = datetime.utcnow()
    window_end = now + timedelta(days=14)
    events: list[TorontoEvent] = []

    async with httpx.AsyncClient(timeout=30.0) as client:
        for batch in await _gather_all(profile, client, now, window_end):
            events.extend(batch)

    return EventScannerResult(
        business_name=profile.name,
        scan_date=now,
        radius_meters=profile.search_radius_meters,
        events=[e for e in events if not e.disruption_flag],
        disruptions=[e for e in events if e.disruption_flag],
    )


async def _gather_all(
    profile: BusinessProfile,
    client: httpx.AsyncClient,
    start: datetime,
    end: datetime,
) -> list[list[TorontoEvent]]:
    import asyncio

    return await asyncio.gather(
        _scan_festivals(profile, client, start, end),
        _scan_film_permits(profile, client, start, end),
        _scan_road_restrictions(profile, client),
        _scan_building_permits(profile, client),
    )


async def _scan_festivals(
    profile: BusinessProfile,
    client: httpx.AsyncClient,
    start: datetime,
    end: datetime,
) -> list[TorontoEvent]:
    records = await fetch_dataset("festivals-events", client, limit=500)
    nearby = filter_by_radius(records, profile.lat, profile.lng, profile.search_radius_meters)

    events = []
    for record, dist in nearby:
        start_date = _parse_date(
            record.get("Start Date") or record.get("startdate") or record.get("start_date")
        )
        end_date = _parse_date(
            record.get("End Date") or record.get("enddate") or record.get("end_date")
        )
        if end_date and end_date < start:
            continue
        if start_date and start_date > end:
            continue

        name = (
            record.get("Event Name")
            or record.get("eventname")
            or record.get("name")
            or "Unnamed Event"
        )
        events.append(
            TorontoEvent(
                event_id=str(record.get("_id", uuid.uuid4())),
                name=name,
                event_type="festival",
                start_date=start_date,
                end_date=end_date,
                location=record.get("Location Description") or record.get("location") or "",
                lat=_safe_float(record.get("Latitude") or record.get("latitude")),
                lng=_safe_float(record.get("Longitude") or record.get("longitude")),
                distance_meters=dist,
                predicted_attendance=_estimate_attendance(name),
                disruption_flag=False,
                description=(record.get("Description") or record.get("description") or "")[:500],
                source="festivals",
            )
        )
    return events


async def _scan_film_permits(
    profile: BusinessProfile,
    client: httpx.AsyncClient,
    start: datetime,
    end: datetime,
) -> list[TorontoEvent]:
    records = await fetch_dataset("film-permits", client, limit=500)
    nearby = filter_by_radius(records, profile.lat, profile.lng, profile.search_radius_meters)

    events = []
    for record, dist in nearby:
        start_date = _parse_date(record.get("StartDate") or record.get("start_date"))
        end_date = _parse_date(record.get("EndDate") or record.get("end_date"))
        if end_date and end_date < start:
            continue
        if start_date and start_date > end:
            continue

        events.append(
            TorontoEvent(
                event_id=str(record.get("_id", uuid.uuid4())),
                name=f"Film Permit: {record.get('Title') or record.get('title') or 'Production'}",
                event_type="film_permit",
                start_date=start_date,
                end_date=end_date,
                location=record.get("Address") or record.get("address") or "",
                distance_meters=dist,
                disruption_flag=True,
                source="film_permits",
            )
        )
    return events


async def _scan_road_restrictions(
    profile: BusinessProfile,
    client: httpx.AsyncClient,
) -> list[TorontoEvent]:
    records = await fetch_dataset("road-restrictions", client, limit=300)
    nearby = filter_by_radius(records, profile.lat, profile.lng, profile.search_radius_meters)

    events = []
    for record, dist in nearby:
        events.append(
            TorontoEvent(
                event_id=str(record.get("_id", uuid.uuid4())),
                name=f"Road Restriction: {record.get('DESCRIPTION') or record.get('description') or 'Closure'}",
                event_type="road_restriction",
                location=record.get("ROAD") or record.get("road") or "",
                distance_meters=dist,
                disruption_flag=True,
                source="road_restrictions",
            )
        )
    return events


async def _scan_building_permits(
    profile: BusinessProfile,
    client: httpx.AsyncClient,
) -> list[TorontoEvent]:
    records = await fetch_dataset("building-permits-active-permits", client, limit=300)
    nearby = filter_by_radius(records, profile.lat, profile.lng, profile.search_radius_meters)

    events = []
    for record, dist in nearby:
        events.append(
            TorontoEvent(
                event_id=str(record.get("_id", uuid.uuid4())),
                name=f"Construction: {record.get('DESCRIPTION') or record.get('description') or 'Active Building Permit'}",
                event_type="construction",
                location=record.get("STREET_NAME") or record.get("street_name") or "",
                distance_meters=dist,
                disruption_flag=True,
                source="building_permits",
            )
        )
    return events


def _parse_date(val) -> Optional[datetime]:
    if not val:
        return None
    if isinstance(val, datetime):
        return val
    try:
        return parse_dt(str(val), fuzzy=True)
    except Exception:
        return None


def _safe_float(val) -> Optional[float]:
    try:
        return float(val) if val is not None else None
    except (ValueError, TypeError):
        return None


_LARGE_EVENTS = {"caribana", "pride", "world cup", "nuit blanche", "taste of", "tiff"}
_MEDIUM_EVENTS = {"festival", "fair", "parade", "carnival"}
_SMALL_EVENTS = {"market", "run", "race", "walk"}


def _estimate_attendance(name: str) -> Optional[int]:
    n = name.lower()
    if any(k in n for k in _LARGE_EVENTS):
        return 100_000
    if any(k in n for k in _MEDIUM_EVENTS):
        return 10_000
    if any(k in n for k in _SMALL_EVENTS):
        return 2_000
    return None
