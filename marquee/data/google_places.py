from __future__ import annotations

from marquee.config import settings
from marquee.models import BusinessHours, BusinessProfile


_GOOGLE_TYPE_MAP = {
    "restaurant": "restaurant",
    "cafe": "cafe",
    "bar": "bar",
    "bakery": "bakery",
    "food": "food",
    "grocery_or_supermarket": "grocery",
    "clothing_store": "retail",
    "shoe_store": "retail",
    "jewelry_store": "retail",
    "book_store": "retail",
    "store": "retail",
    "hair_care": "salon",
    "beauty_salon": "salon",
    "spa": "wellness",
    "gym": "fitness",
    "pharmacy": "pharmacy",
    "hardware_store": "hardware",
    "florist": "florist",
    "pet_store": "pet",
}

_DAY_NAMES = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]


def get_place_details(place_id: str) -> BusinessProfile:
    import googlemaps

    gmaps = googlemaps.Client(key=settings.google_maps_api_key)
    result = gmaps.place(
        place_id,
        fields=[
            "name",
            "formatted_address",
            "geometry",
            "types",
            "opening_hours",
            "website",
            "formatted_phone_number",
            "price_level",
            "rating",
        ],
    )
    place = result.get("result", {})
    geometry = place.get("geometry", {}).get("location", {})
    types = place.get("types", [])

    category = "retail"
    for t in types:
        if t in _GOOGLE_TYPE_MAP:
            category = _GOOGLE_TYPE_MAP[t]
            break

    hours: BusinessHours | None = None
    weekday_text = place.get("opening_hours", {}).get("weekday_text", [])
    if weekday_text:
        hours_dict: dict[str, str] = {}
        for i, text in enumerate(weekday_text[:7]):
            hours_dict[_DAY_NAMES[i]] = text.split(": ", 1)[-1] if ": " in text else text
        hours = BusinessHours(**hours_dict)

    return BusinessProfile(
        place_id=place_id,
        name=place.get("name", ""),
        address=place.get("formatted_address", ""),
        lat=geometry.get("lat", 0.0),
        lng=geometry.get("lng", 0.0),
        category=category,
        subcategory=types[0] if types else None,
        hours=hours,
        website=place.get("website"),
        phone=place.get("formatted_phone_number"),
        price_level=place.get("price_level"),
        rating=place.get("rating"),
    )
