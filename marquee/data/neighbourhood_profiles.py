"""
Neighbourhood Profiles — demographic context for cultural register switching.

In production this data is fetched from the City of Toronto Open Data
Neighbourhood Profiles CSV (open.toronto.ca/dataset/neighbourhood-profiles/).
For the demo we ship hardcoded profiles for the three business locations;
the API fetch is wired but not required to run.

Data shape mirrors the Toronto 2021 Census Neighbourhood Profile:
  - languages spoken most often at home
  - median household income
  - age distribution
  - cultural community identity notes

Each profile also contains event_registers: a per-event-type dict that
specifies the language, tone, cultural references, and gradient theme that
the Cue agent should use when generating marketing copy.
"""

from __future__ import annotations

from typing import Optional

# ---------------------------------------------------------------------------
# Gradient themes (fed directly to the phone-mockup React component)
# ---------------------------------------------------------------------------

GRADIENT_THEMES: dict[str, dict] = {
    "portugal_red_green": {
        "css": "linear-gradient(135deg, #DC143C 0%, #1a5c1a 100%)",
        "accent": "#FFFFFF",
        "emoji_overlay": "🇵🇹⚽",
    },
    "caribbean_warmth": {
        "css": "linear-gradient(135deg, #FF6B35 0%, #FFD700 100%)",
        "accent": "#1a1a1a",
        "emoji_overlay": "🌴🎉",
    },
    "film_noir": {
        "css": "linear-gradient(135deg, #1a1a1a 0%, #C0A060 100%)",
        "accent": "#F5F5DC",
        "emoji_overlay": "🎬✨",
    },
    "sports_dark": {
        "css": "linear-gradient(135deg, #1a1a2e 0%, #e94560 100%)",
        "accent": "#FFFFFF",
        "emoji_overlay": "🏟️🔥",
    },
    "summer_warm": {
        "css": "linear-gradient(135deg, #f7971e 0%, #ffd200 100%)",
        "accent": "#1a1a1a",
        "emoji_overlay": "☀️🎊",
    },
    "neutral_warm": {
        "css": "linear-gradient(135deg, #667eea 0%, #764ba2 100%)",
        "accent": "#FFFFFF",
        "emoji_overlay": "✨",
    },
}


# ---------------------------------------------------------------------------
# Hardcoded neighbourhood profiles (Toronto 2021 Census data)
# ---------------------------------------------------------------------------

NEIGHBOURHOOD_PROFILES: dict[str, dict] = {
    "cafe_roncesvalles": {
        "neighbourhood": "Roncesvalles Village / Little Portugal",
        "city_neighbourhood_id": "86",
        "top_language_non_english": "Portuguese",
        "top_language_pct": 34,
        "second_language": "Spanish",
        "second_language_pct": 8,
        "third_language": "Polish",
        "third_language_pct": 5,
        "median_household_income": 72_000,
        "age_profile": "28–45 skew; young families and long-time residents",
        "cultural_identity": (
            "Strong Portuguese-Canadian community; futebol culture, "
            "pastelerias, mercearias, tascas. The neighbourhood turns out "
            "entirely for Portugal matches. Caribana and Pride draw large "
            "crowds down Roncesvalles Ave."
        ),
        "event_registers": {
            "major_sporting": {
                "language": "Portuguese",
                "language_reason_template": (
                    "Roncesvalles top home language is Portuguese ({pct}% of households). "
                    "World Cup matches draw the entire Portuguese-Canadian community."
                ),
                "tone": "celebratory, community-rooted, informal, futebol-passionate",
                "cultural_refs": [
                    "pastéis de nata", "Sagres", "Super Bock",
                    "futebol", "festa", "saudade", "bolo rei",
                ],
                "example_vocab": [
                    "Vem celebrar", "a gente festeja", "vai Brasil / vai Portugal",
                    "portas abertas", "gelada", "joga bonito",
                ],
                "avoid": "corporate English, generic sports copy",
                "gradient_theme": "portugal_red_green",
                "instagram_char_limit": 150,
            },
            "cultural_festival": {
                "language": "English",
                "language_reason_template": (
                    "English-primary copy for broad Roncesvalles community; "
                    "Portuguese accent welcome for local warmth."
                ),
                "tone": "neighbourhood-proud, welcoming, local pride",
                "cultural_refs": ["Roncesvalles village", "community", "neighbours"],
                "example_vocab": ["come join us", "your neighbourhood", "local"],
                "avoid": "tourist-facing language",
                "gradient_theme": "summer_warm",
                "instagram_char_limit": 150,
            },
            "default": {
                "language": "English",
                "language_reason_template": "English primary for general Roncesvalles audience.",
                "tone": "warm, local, casual",
                "cultural_refs": ["Roncesvalles", "neighbourhood cafe"],
                "example_vocab": [],
                "avoid": "",
                "gradient_theme": "neutral_warm",
                "instagram_char_limit": 150,
            },
        },
    },

    "parkdale_restaurant": {
        "neighbourhood": "Parkdale",
        "city_neighbourhood_id": "85",
        "top_language_non_english": "Tibetan",
        "top_language_pct": 9,
        "second_language": "Tamil",
        "second_language_pct": 7,
        "third_language": "Portuguese",
        "third_language_pct": 5,
        "caribbean_community_pct": 18,
        "median_household_income": 48_000,
        "age_profile": "25–45 diverse mix; artists, immigrants, long-time residents",
        "cultural_identity": (
            "One of Toronto's most diverse neighbourhoods. Strong Caribbean-Canadian "
            "diaspora — Caribana is a neighbourhood holiday. Tibetan and Tamil "
            "communities. Arts and live music scene on Queen St W. Gentrifying but "
            "retains grit and community roots."
        ),
        "event_registers": {
            "cultural_festival": {
                "language": "English",
                "language_reason_template": (
                    "English primary; Caribbean-Canadian register activated for Caribana "
                    "— {pct}% Caribbean community in Parkdale neighbourhood."
                ),
                "tone": "Caribbean-Canadian register: warm, celebratory, community-facing, lightly patois-inflected",
                "cultural_refs": [
                    "jerk chicken", "rum punch", "roti", "Caribana",
                    "big tings", "vibes", "likkle more", "dutty wine",
                    "ting", "bashment",
                ],
                "example_vocab": [
                    "big tings happening", "vibes only", "come through",
                    "the whole crew", "nuff love",
                ],
                "avoid": "corporate language, bland English, cultural appropriation",
                "gradient_theme": "caribbean_warmth",
                "instagram_char_limit": 150,
            },
            "major_sporting": {
                "language": "English",
                "language_reason_template": (
                    "English primary; sports-hype register for Parkdale's "
                    "diverse watch-party crowd."
                ),
                "tone": "hype, sports energy, inclusive, group-gathering",
                "cultural_refs": ["game day", "wings", "cold ones", "watch party"],
                "example_vocab": ["let's go", "come watch with us", "patio's open"],
                "avoid": "corporate sports copy",
                "gradient_theme": "sports_dark",
                "instagram_char_limit": 150,
            },
            "default": {
                "language": "English",
                "language_reason_template": "English primary for Parkdale's diverse, community-oriented audience.",
                "tone": "Parkdale local, arts-adjacent, unpretentious",
                "cultural_refs": ["Queen West", "neighbourhood", "community"],
                "example_vocab": [],
                "avoid": "upscale pretension",
                "gradient_theme": "neutral_warm",
                "instagram_char_limit": 150,
            },
        },
    },

    "entertainment_boutique": {
        "neighbourhood": "Entertainment District / King West",
        "city_neighbourhood_id": "76",
        "top_language_non_english": "French",
        "top_language_pct": 7,
        "second_language": "Mandarin",
        "second_language_pct": 5,
        "median_household_income": 95_000,
        "age_profile": "25–40 young professionals; media, tech, arts workers",
        "cultural_identity": (
            "Toronto's film and entertainment hub. TIFF, Hot Docs, NXNE, "
            "Nuit Blanche. Young professionals in media, tech, finance. "
            "King St W restaurant and bar scene. High disposable income. "
            "Culturally literate, international-facing audience."
        ),
        "event_registers": {
            "cultural_festival": {
                "language": "English",
                "language_reason_template": (
                    "English primary for sophisticated Entertainment District audience; "
                    "TIFF crowd is internationally-minded, culturally fluent."
                ),
                "tone": "upscale casual, film-adjacent, culturally-fluent, aspirational without being pretentious",
                "cultural_refs": [
                    "TIFF", "festival circuit", "premiere", "auteur",
                    "curated", "screening", "directors", "after-party",
                ],
                "example_vocab": [
                    "between screenings", "festival crowd", "opening night",
                    "your next scene", "the red carpet is outside",
                ],
                "avoid": "lowbrow, sports-bar language, anything that feels chain-restaurant",
                "gradient_theme": "film_noir",
                "instagram_char_limit": 150,
            },
            "major_sporting": {
                "language": "English",
                "language_reason_template": (
                    "English primary; upscale King West sports-bar register."
                ),
                "tone": "upscale sports bar, King West edge, elevated pre-game",
                "cultural_refs": ["watch party", "cocktails", "King West style"],
                "example_vocab": ["elevated game day", "King West", "pre-game"],
                "avoid": "dive-bar energy, generic sports copy",
                "gradient_theme": "sports_dark",
                "instagram_char_limit": 150,
            },
            "film_permit": {
                "language": "English",
                "language_reason_template": (
                    "English primary; lean into the film-shoot energy — "
                    "cast and crew are nearby shoppers."
                ),
                "tone": "film-adjacent, playful insider reference",
                "cultural_refs": ["on set", "between takes", "the crew", "film life"],
                "example_vocab": ["cut to us", "scene steal", "on location nearby"],
                "avoid": "ignoring the film context entirely",
                "gradient_theme": "film_noir",
                "instagram_char_limit": 150,
            },
            "default": {
                "language": "English",
                "language_reason_template": "English primary for Entertainment District's aspirational, professional audience.",
                "tone": "aspirational, professional, downtown Toronto",
                "cultural_refs": ["King West", "downtown", "the city"],
                "example_vocab": [],
                "avoid": "lowbrow or chain-brand language",
                "gradient_theme": "neutral_warm",
                "instagram_char_limit": 150,
            },
        },
    },
}


def get_profile(business_id: str) -> dict:
    """Return the neighbourhood profile for a business. Falls back to a generic English profile."""
    return NEIGHBOURHOOD_PROFILES.get(business_id, {
        "neighbourhood": "Toronto",
        "top_language_non_english": "English",
        "top_language_pct": 0,
        "median_household_income": 65_000,
        "age_profile": "25–50 mixed",
        "cultural_identity": "General Toronto neighbourhood.",
        "event_registers": {
            "default": {
                "language": "English",
                "language_reason_template": "English primary for general Toronto audience.",
                "tone": "warm, local, community-minded",
                "cultural_refs": ["Toronto", "neighbourhood"],
                "example_vocab": [],
                "avoid": "",
                "gradient_theme": "neutral_warm",
                "instagram_char_limit": 150,
            }
        },
    })


def get_event_register(business_id: str, event_type: str) -> dict:
    """Return the cultural register dict for a given business + event type combination."""
    profile = get_profile(business_id)
    registers = profile.get("event_registers", {})
    return registers.get(event_type) or registers.get("default") or {}


def format_language_reason(business_id: str, event_type: str) -> str:
    profile   = get_profile(business_id)
    register  = get_event_register(business_id, event_type)
    template  = register.get("language_reason_template", "")
    pct       = profile.get("top_language_pct", 0)
    return template.format(pct=pct)
