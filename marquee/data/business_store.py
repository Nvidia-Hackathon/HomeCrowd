"""
Persistence for Scout-onboarded businesses.

Each ScoutProfile is written to marquee/data/businesses/<business_id>.json so a
returning user doesn't trigger a re-scrape. This is a thin, dependency-free
wrapper around the filesystem; the directory is created on demand.
"""

from __future__ import annotations

import json
import os
import re
import unicodedata
from typing import Optional

from marquee.models import ScoutProfile

_STORE_DIR = os.path.join(os.path.dirname(__file__), "businesses")


def slugify(name: str) -> str:
    """Turn a business name into a filesystem- and URL-safe business_id."""
    norm = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    norm = norm.lower().strip()
    norm = re.sub(r"[^a-z0-9]+", "-", norm).strip("-")
    return norm or "business"


def _path(business_id: str) -> str:
    return os.path.join(_STORE_DIR, f"{business_id}.json")


def profile_exists(business_id: str) -> bool:
    return os.path.isfile(_path(business_id))


def save_profile(profile: ScoutProfile) -> str:
    os.makedirs(_STORE_DIR, exist_ok=True)
    path = _path(profile.business_id)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(profile.model_dump_json(indent=2))
    return path


def load_profile(business_id: str) -> Optional[ScoutProfile]:
    path = _path(business_id)
    if not os.path.isfile(path):
        return None
    try:
        with open(path, encoding="utf-8") as fh:
            return ScoutProfile.model_validate(json.load(fh))
    except Exception:
        return None


def list_profiles() -> list[ScoutProfile]:
    if not os.path.isdir(_STORE_DIR):
        return []
    out: list[ScoutProfile] = []
    for fname in sorted(os.listdir(_STORE_DIR)):
        if fname.endswith(".json"):
            p = load_profile(fname[:-5])
            if p:
                out.append(p)
    return out
