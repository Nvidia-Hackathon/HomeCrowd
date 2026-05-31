"""
Scout — Business Onboarding & Scraping Agent
=============================================
Takes a business name + city (Toronto) and assembles a structured ScoutProfile:

  • Geocode + address + neighbourhood via OpenStreetMap Nominatim (no API key).
    If a real GOOGLE_MAPS_API_KEY is configured, Google Places is used instead
    for richer data (hours, rating, review snippets).
  • Website discovery + scrape (httpx + BeautifulSoup) for products/menu, price
    hints and brand copy.
  • Local Nemotron inference to distil category, price tier, brand voice,
    products and review themes from whatever text was gathered.

Every step degrades gracefully: if the network, a website, or the model is
unavailable, Scout still returns a usable profile built from sensible defaults
so the downstream Signal → Cue pipeline never breaks.

Scraped profiles are cached to marquee/data/businesses/<id>.json; a returning
business is loaded from disk instead of re-scraped.
"""

from __future__ import annotations

import asyncio
import json
import re
import sys
from typing import Optional

import httpx

from marquee.agents.llm import complete
from marquee.data.business_store import load_profile, save_profile, slugify
from marquee.models import ScoutProfile

_UA = "Marquee-Scout/1.0 (Toronto small-business intelligence; local research)"

# Default operating hours per normalized category: (open, close) for
# weekday / friday / saturday / sunday. Used when real hours aren't found.
_DEFAULT_HOURS = {
    "cafe":       ((7, 19), (7, 20), (8, 19), (8, 18)),
    "restaurant": ((11, 22), (11, 23), (11, 23), (11, 21)),
    "retail":     ((10, 19), (10, 20), (10, 20), (11, 18)),
}


def _log(msg: str) -> None:
    print(f"[scout] {msg}", file=sys.stderr)


# ---------------------------------------------------------------------------
# Category normalization
# ---------------------------------------------------------------------------

def normalize_category(*hints: str) -> str:
    """Map free-text category hints to one of cafe | restaurant | retail.

    Signal's POS generator only knows those three avg-order tiers, so every
    scraped business must resolve to one of them.
    """
    text = " ".join(h for h in hints if h).lower()
    cafe_kw = ("cafe", "café", "coffee", "espresso", "bakery", "patisserie",
               "tea house", "teahouse", "bubble tea", "dessert")
    rest_kw = ("restaurant", "bar ", "pub", "bistro", "grill", "eatery",
               "diner", "pizzeria", "pizza", "ramen", "sushi", "kitchen",
               "tavern", "brunch", "brewery", "taqueria", "steakhouse",
               "food", "bbq", "deli", "noodle", "wine bar")
    if any(k in text for k in cafe_kw):
        return "cafe"
    if any(k in text for k in rest_kw):
        return "restaurant"
    return "retail"


# ---------------------------------------------------------------------------
# Geocoding — OpenStreetMap Nominatim (no key) + optional Google Places
# ---------------------------------------------------------------------------

async def _geocode_nominatim(name: str, city: str, address: str = "") -> dict:
    """Look up a business by name+city. Returns a dict of whatever we found.

    When *address* is supplied it anchors the query for a more precise geocode.
    """
    q = f"{name}, {address}, Ontario, Canada" if address.strip() else \
        f"{name}, {city}, Ontario, Canada"
    params = {
        "q": q,
        "format": "jsonv2",
        "addressdetails": "1",
        "extratags": "1",
        "namedetails": "1",
        "limit": "1",
    }
    try:
        async with httpx.AsyncClient(timeout=15.0, headers={"User-Agent": _UA}) as client:
            r = await client.get("https://nominatim.openstreetmap.org/search", params=params)
            r.raise_for_status()
            results = r.json()
    except Exception as exc:
        _log(f"nominatim lookup failed ({exc.__class__.__name__}: {exc})")
        return {}

    if not results:
        _log("nominatim: no match")
        return {}

    hit = results[0]
    addr = hit.get("address", {}) or {}
    extras = hit.get("extratags", {}) or {}

    neighbourhood = (
        addr.get("neighbourhood") or addr.get("suburb") or addr.get("quarter")
        or addr.get("city_district") or addr.get("borough") or "Toronto"
    )
    website = extras.get("website") or extras.get("contact:website") or extras.get("url")
    category_hint = " ".join(filter(None, [
        hit.get("type", ""), hit.get("category", ""),
        extras.get("amenity", ""), extras.get("shop", ""),
        extras.get("cuisine", ""), extras.get("craft", ""),
    ]))

    return {
        "lat": float(hit["lat"]) if hit.get("lat") else 0.0,
        "lng": float(hit["lon"]) if hit.get("lon") else 0.0,
        "address": hit.get("display_name", ""),
        "neighbourhood": neighbourhood,
        "website": website,
        "category_hint": category_hint.strip(),
        "opening_hours_raw": extras.get("opening_hours", ""),
        "source": "nominatim",
    }


def _try_google_places(name: str, city: str) -> dict:
    """Use Google Places if a real key is configured. Returns {} otherwise."""
    try:
        from marquee.config import settings
        key = settings.google_maps_api_key
        if not key or key.startswith("your_"):
            return {}
        import googlemaps

        gmaps = googlemaps.Client(key=key)
        found = gmaps.find_place(
            input=f"{name} {city}", input_type="textquery",
            fields=["place_id"],
        )
        candidates = found.get("candidates", [])
        if not candidates:
            return {}
        place_id = candidates[0]["place_id"]
        detail = gmaps.place(place_id, fields=[
            "name", "formatted_address", "geometry", "types", "opening_hours",
            "website", "price_level", "rating", "review",
        ]).get("result", {})

        geo = detail.get("geometry", {}).get("location", {})
        reviews = [rv.get("text", "") for rv in detail.get("reviews", [])][:6]
        weekday_text = detail.get("opening_hours", {}).get("weekday_text", [])
        hours = {}
        days = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
        for line in weekday_text:
            for d in days:
                if line.lower().startswith(d):
                    hours[d] = line.split(": ", 1)[-1]
        price_map = {0: "budget", 1: "budget", 2: "mid", 3: "upscale", 4: "upscale"}
        return {
            "lat": geo.get("lat", 0.0),
            "lng": geo.get("lng", 0.0),
            "address": detail.get("formatted_address", ""),
            "website": detail.get("website"),
            "rating": detail.get("rating"),
            "review_snippets": [r for r in reviews if r],
            "opening_hours": hours,
            "price_tier": price_map.get(detail.get("price_level"), "mid"),
            "category_hint": " ".join(detail.get("types", [])),
            "source": "google_places",
        }
    except Exception as exc:
        _log(f"google places skipped ({exc.__class__.__name__}: {exc})")
        return {}


# ---------------------------------------------------------------------------
# Website scrape
# ---------------------------------------------------------------------------

async def _discover_website(name: str, city: str) -> Optional[str]:
    """Best-effort website discovery via DuckDuckGo's HTML endpoint."""
    try:
        async with httpx.AsyncClient(timeout=7.0, headers={"User-Agent": _UA},
                                     follow_redirects=True) as client:
            r = await client.get("https://duckduckgo.com/html/",
                                  params={"q": f"{name} {city} official website"})
            r.raise_for_status()
            from bs4 import BeautifulSoup
            soup = BeautifulSoup(r.text, "html.parser")
            for a in soup.select("a.result__url, a.result__a"):
                href = a.get("href", "")
                m = re.search(r"uddg=([^&]+)", href)
                if m:
                    from urllib.parse import unquote
                    href = unquote(m.group(1))
                if href.startswith("http") and "duckduckgo" not in href:
                    return href
    except Exception as exc:
        _log(f"website discovery failed ({exc.__class__.__name__}: {exc})")
    return None


async def _scrape_website(url: str) -> dict:
    """Fetch a business website and pull out copy, products and price hints."""
    try:
        # verify=False: many small-business sites have misconfigured/expired certs;
        # we're only reading public marketing copy, so don't fail the scrape on that.
        async with httpx.AsyncClient(timeout=9.0, headers={"User-Agent": _UA},
                                     follow_redirects=True, verify=False) as client:
            r = await client.get(url)
            r.raise_for_status()
            html = r.text
    except Exception as exc:
        _log(f"website scrape failed for {url} ({exc.__class__.__name__}: {exc})")
        return {}

    from bs4 import BeautifulSoup
    soup = BeautifulSoup(html, "html.parser")

    for tag in soup(["script", "style", "noscript", "svg"]):
        tag.decompose()

    title = (soup.title.string or "").strip() if soup.title else ""
    meta_desc = ""
    md = soup.find("meta", attrs={"name": "description"}) or soup.find(
        "meta", attrs={"property": "og:description"})
    if md and md.get("content"):
        meta_desc = md["content"].strip()

    # Candidate product / menu lines: short list items and headings.
    items: list[str] = []
    for el in soup.select("li, h2, h3, h4"):
        t = " ".join(el.get_text(" ", strip=True).split())
        if 3 <= len(t) <= 60 and not t.lower().startswith(("http", "©", "copyright")):
            items.append(t)
    # De-dup, keep order, cap.
    seen = set()
    products = []
    for it in items:
        k = it.lower()
        if k not in seen:
            seen.add(k)
            products.append(it)
        if len(products) >= 25:
            break

    body_text = " ".join(soup.get_text(" ", strip=True).split())
    prices = re.findall(r"\$\s?(\d{1,3}(?:\.\d{2})?)", body_text)
    price_vals = [float(p) for p in prices[:50]]

    return {
        "title": title,
        "meta_desc": meta_desc,
        "products": products,
        "price_values": price_vals,
        "text_excerpt": body_text[:4000],
        "source": "website",
    }


def _price_tier_from_values(values: list[float], category: str) -> Optional[str]:
    """Infer a price tier from observed $ values on the website."""
    if not values:
        return None
    values = sorted(values)
    mid = values[len(values) // 2]
    # Thresholds differ by category (a $15 coffee ≠ a $15 entrée).
    if category == "cafe":
        return "budget" if mid < 8 else "mid" if mid < 16 else "upscale"
    if category == "restaurant":
        return "budget" if mid < 18 else "mid" if mid < 34 else "upscale"
    return "budget" if mid < 25 else "mid" if mid < 80 else "upscale"


# ---------------------------------------------------------------------------
# Nemotron inference
# ---------------------------------------------------------------------------

def _infer_with_model(name: str, city: str, scraped: dict) -> dict:
    """
    Ask local Nemotron to distil structured fields from the gathered text.
    Returns {} on any failure (caller falls back to heuristics).
    """
    web = scraped.get("website_data", {})
    context_parts = [
        f"Business name: {name}",
        f"City: {city}",
        f"Neighbourhood: {scraped.get('neighbourhood', 'Toronto')}",
        f"Category hint: {scraped.get('category_hint', '')}",
    ]
    if web.get("title"):
        context_parts.append(f"Website title: {web['title']}")
    if web.get("meta_desc"):
        context_parts.append(f"Website description: {web['meta_desc']}")
    if web.get("products"):
        context_parts.append("Website menu/product lines: " + " | ".join(web["products"][:20]))
    if web.get("text_excerpt"):
        context_parts.append(f"Website copy excerpt: {web['text_excerpt'][:1500]}")
    if scraped.get("review_snippets"):
        context_parts.append("Customer reviews: " + " || ".join(scraped["review_snippets"][:5]))
    context = "\n".join(context_parts)

    prompt = f"""You are profiling a Toronto small business for a local intelligence system.
Using ONLY the information below, infer a structured profile. If something is unknown,
make a reasonable, specific guess based on the business type — never leave fields empty.

{context}

Return ONLY this JSON (no markdown, no text outside the JSON):
{{
  "category_label": "human-readable type, e.g. 'Third-wave coffee bar' or 'Portuguese bakery'",
  "price_tier": "budget | mid | upscale",
  "brand_voice": "one sentence describing the brand's tone of voice and personality",
  "products_or_menu": ["5-8 specific signature products, menu items, or product lines"],
  "top_review_themes": ["3-5 short themes customers would praise, e.g. 'fast friendly service', 'best croissants in the west end'"]
}}"""

    try:
        raw = complete(prompt, max_tokens=1200, temperature=0.3)
        data = _extract_json(raw)
        return data if isinstance(data, dict) else {}
    except Exception as exc:
        _log(f"model inference failed ({exc.__class__.__name__}: {exc})")
        return {}


def _extract_json(text: str) -> dict:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    m = re.search(r"\{[\s\S]*\}", text)
    if m:
        try:
            return json.loads(m.group())
        except json.JSONDecodeError:
            pass
    return {}


# ---------------------------------------------------------------------------
# Main entry
# ---------------------------------------------------------------------------

async def run_scout(business_name: str, city: str = "Toronto",
                    force: bool = False, address: str = "") -> ScoutProfile:
    """
    Scrape and assemble a ScoutProfile for *business_name* in *city*.

    *address* (optional) anchors the geocode for a more precise lat/lng.
    Cached profiles are returned directly unless force=True.
    """
    business_id = slugify(business_name)

    if not force:
        cached = load_profile(business_id)
        if cached is not None:
            _log(f"cache hit for {business_id}")
            return cached

    _log(f"scraping '{business_name}' in {city} → {business_id}")
    sources: list[str] = []

    # 1) Location + place data. Google Places (if a real key exists) and OSM
    #    Nominatim run concurrently; Nominatim is the always-on backstop.
    place, osm = await asyncio.gather(
        asyncio.to_thread(_try_google_places, business_name, city),
        _geocode_nominatim(business_name, city, address),
    )
    if place:
        sources.append("google_places")
    if osm:
        sources.append("nominatim")

    lat = place.get("lat") or osm.get("lat") or 43.6532
    lng = place.get("lng") or osm.get("lng") or -79.3832
    address = place.get("address") or osm.get("address") or address or f"{city}, Ontario"
    neighbourhood = osm.get("neighbourhood") or "Toronto"
    rating = place.get("rating")
    review_snippets = place.get("review_snippets", [])
    opening_hours = place.get("opening_hours", {})

    # 2) Website discovery + scrape.
    website = place.get("website") or osm.get("website")
    if not website:
        website = await _discover_website(business_name, city)
    website_data = {}
    if website:
        website_data = await _scrape_website(website)
        if website_data:
            sources.append("website")

    category_hint = place.get("category_hint") or osm.get("category_hint") or ""
    category = normalize_category(category_hint, website_data.get("title", ""),
                                  website_data.get("meta_desc", ""), business_name)
    # The category is "confident" only when a real signal (a place/OSM category
    # hint, scraped website copy, or the model's inference below) backed it —
    # not when it silently defaulted to "retail". Drives the onboarding fallback
    # dropdown so the owner can correct a blind guess.
    category_confident = bool(
        category_hint or website_data.get("title") or website_data.get("meta_desc")
    )

    # 3) Nemotron inference (runs in a thread — complete() is sync).
    scraped_ctx = {
        "neighbourhood": neighbourhood,
        "category_hint": category_hint,
        "website_data": website_data,
        "review_snippets": review_snippets,
    }
    inferred = await asyncio.to_thread(_infer_with_model, business_name, city, scraped_ctx)
    if inferred:
        sources.append("nemotron")

    # 4) Assemble with layered fallbacks.
    category_label = inferred.get("category_label") or category_hint.title() or "Local Business"
    price_tier = (
        place.get("price_tier")
        or inferred.get("price_tier")
        or _price_tier_from_values(website_data.get("price_values", []), category)
        or "mid"
    )
    if price_tier not in ("budget", "mid", "upscale"):
        price_tier = "mid"

    products = inferred.get("products_or_menu") or website_data.get("products", [])[:8]
    brand_voice = inferred.get("brand_voice") or (
        website_data.get("meta_desc") or
        f"Warm, local {category} serving the {neighbourhood} community."
    )
    review_themes = inferred.get("top_review_themes") or []

    profile = ScoutProfile(
        business_id=business_id,
        name=business_name,
        address=address,
        lat=float(lat),
        lng=float(lng),
        neighbourhood=neighbourhood,
        category=category,
        category_label=category_label,
        # Confident if a real hint backed the category OR the model inferred a
        # specific label (not the generic "Local Business" default).
        category_confident=category_confident or bool(inferred.get("category_label")),
        products_or_menu=[str(p) for p in products][:10],
        price_tier=price_tier,
        brand_voice=str(brand_voice),
        top_review_themes=[str(t) for t in review_themes][:6],
        opening_hours=opening_hours,
        website=website,
        rating=rating,
        review_snippets=[str(r) for r in review_snippets][:6],
        sources=sources or ["fallback"],
    )

    save_profile(profile)
    _log(f"profile saved: {business_id} (category={category}, tier={price_tier}, "
         f"sources={','.join(profile.sources)})")
    return profile
