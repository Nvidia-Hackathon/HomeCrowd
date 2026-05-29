from __future__ import annotations

import math
from typing import Optional

import httpx

BASE_URL = "https://ckan0.cf.opendata.inter.prod-toronto.ca/api/3/action"


async def _get_datastore_resource_id(package_id: str, client: httpx.AsyncClient) -> Optional[str]:
    try:
        r = await client.get(f"{BASE_URL}/package_show", params={"id": package_id}, timeout=15.0)
        r.raise_for_status()
        data = r.json()
        if data.get("success"):
            for resource in data["result"].get("resources", []):
                if resource.get("datastore_active"):
                    return resource["id"]
    except Exception:
        pass
    return None


async def fetch_dataset(package_id: str, client: httpx.AsyncClient, limit: int = 500) -> list[dict]:
    resource_id = await _get_datastore_resource_id(package_id, client)
    if not resource_id:
        return []
    try:
        r = await client.get(
            f"{BASE_URL}/datastore_search",
            params={"resource_id": resource_id, "limit": limit},
            timeout=20.0,
        )
        r.raise_for_status()
        data = r.json()
        if data.get("success"):
            return data["result"].get("records", [])
    except Exception:
        pass
    return []


def haversine(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    R = 6_371_000
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    return 2 * R * math.asin(math.sqrt(a))


def _coerce_float(val) -> Optional[float]:
    if val is None:
        return None
    try:
        return float(val)
    except (ValueError, TypeError):
        return None


def extract_lat_lng(record: dict) -> tuple[Optional[float], Optional[float]]:
    lat_keys = ["latitude", "lat", "Latitude", "LAT", "geo_lat", "y", "LATITUDE"]
    lng_keys = ["longitude", "lng", "lon", "Longitude", "LNG", "LON", "geo_lon", "x", "LONGITUDE"]

    lat = None
    for k in lat_keys:
        v = _coerce_float(record.get(k))
        if v is not None and -90 <= v <= 90:
            lat = v
            break

    lng = None
    for k in lng_keys:
        v = _coerce_float(record.get(k))
        if v is not None and -180 <= v <= 180:
            lng = v
            break

    return lat, lng


def filter_by_radius(
    records: list[dict], lat: float, lng: float, radius_meters: float
) -> list[tuple[dict, float]]:
    result = []
    for record in records:
        rec_lat, rec_lng = extract_lat_lng(record)
        if rec_lat is not None and rec_lng is not None:
            dist = haversine(lat, lng, rec_lat, rec_lng)
            if dist <= radius_meters:
                result.append((record, dist))
    return sorted(result, key=lambda x: x[1])
