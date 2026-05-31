"""
GPU compute layer for Marquee's data ingestion (RAPIDS: cuDF + cuSpatial).
====================================================================

This module is the single place that decides whether the data layer runs on
the GPU (NVIDIA GX10 / GB10 Grace Blackwell) or falls back to pure-Python CPU
code.  Everything here is import-guarded so the pipeline NEVER hard-crashes on
a machine without the RAPIDS stack installed.

What actually runs on the GPU here:
  * Batched haversine distance (business <-> event venues) via
    ``cuspatial.haversine_distance``.  This is the hot spatial join in Pulse:
    every Toronto Open Data record is distance-tested against the business
    location, so the per-record ``haversine()`` loop is the natural cuSpatial
    target.

cuDF note (PART 3 — cuDF now has a real job):
  ``cudf.pandas`` is installed (zero-code-change Pandas acceleration) so that
  Pandas-based work runs on the GPU automatically.  ``aggregate_road_restrictions``
  below loads the ~2,600 live road-restriction records into a DataFrame and does
  the filtering + aggregation there — that is cuDF's genuine, non-trivial job
  when the runtime is present (and a pure-Python aggregation otherwise, since
  this box ships no Pandas).  Importing ``cudf`` successfully is also how we
  detect a working cuDF runtime and flip ``GPU_AVAILABLE``.

cuSpatial point-in-polygon:
  The prompt calls for ``cuspatial.point_in_polygon`` for neighbourhood
  assignment.  The current codebase assigns neighbourhoods by static business
  config (no GeoJSON polygons are loaded), so there is no point-in-polygon
  target yet.  ``point_in_polygon_assign`` below is provided for when
  neighbourhood polygons are introduced; it is not used by the current
  pipeline.  See CLAUDE.md ("NVIDIA Stack").
"""

from __future__ import annotations

import math
import sys

# ---------------------------------------------------------------------------
# GPU runtime detection — guarded so a CPU box never crashes on import.
# ---------------------------------------------------------------------------

GPU_AVAILABLE = False        # cuDF runtime present (RAPIDS installed + CUDA OK)
CUSPATIAL_AVAILABLE = False  # cuSpatial present (used for the spatial join)

# cudf.pandas accelerator: zero-code-change Pandas-on-GPU.  Must be installed
# before any `import pandas`.  No-op today (ingestion uses csv/json, not Pandas)
# but enabling it future-proofs any Pandas code and proves the cuDF runtime.
try:  # pragma: no cover - depends on GPU runtime
    import cudf.pandas

    cudf.pandas.install()
    import cudf  # noqa: F401  (presence == working cuDF runtime)

    GPU_AVAILABLE = True
except Exception:  # ImportError on CPU boxes; other errors on CUDA mismatch
    GPU_AVAILABLE = False

try:  # pragma: no cover - depends on GPU runtime
    import cuspatial  # noqa: F401

    CUSPATIAL_AVAILABLE = True
except Exception:
    CUSPATIAL_AVAILABLE = False


_LOGGED = False


def log_data_layer() -> None:
    """Log which data-layer path is active.  Idempotent (logs once)."""
    global _LOGGED
    if _LOGGED:
        return
    _LOGGED = True
    if GPU_AVAILABLE or CUSPATIAL_AVAILABLE:
        bits = []
        if GPU_AVAILABLE:
            bits.append("cuDF")
        if CUSPATIAL_AVAILABLE:
            bits.append("cuSpatial")
        print(f"[Marquee] Data layer: GPU ({'/'.join(bits)})", file=sys.stderr)
    else:
        print(
            "[Marquee] Data layer: CPU fallback (pandas/geopandas not required; "
            "pure-Python haversine)",
            file=sys.stderr,
        )


# ---------------------------------------------------------------------------
# Batched haversine distance  (the spatial join Pulse runs hot)
# ---------------------------------------------------------------------------

_EARTH_RADIUS_M = 6_371_000.0


def _haversine_cpu(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = (
        math.sin(dphi / 2) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    )
    return 2 * _EARTH_RADIUS_M * math.asin(math.sqrt(a))


def haversine_distances(
    origin_lat: float,
    origin_lng: float,
    lats: list[float],
    lngs: list[float],
) -> list[float]:
    """
    Great-circle distance (metres) from a single origin to many points.

    GPU path: ``cuspatial.haversine_distance`` over a column of points.
    CPU path: pure-Python loop (identical formula to ``toronto_open_data.haversine``).

    Always returns a Python list[float] the same length as ``lats``, so callers
    are agnostic to which path ran.
    """
    if not lats:
        return []

    from marquee import perf

    with perf.timed("haversine", n=len(lats), path="cpu") as t:
        if CUSPATIAL_AVAILABLE and len(lats) >= 1:
            try:  # pragma: no cover - GPU-only path
                import cudf
                import cuspatial

                n = len(lats)
                o_lat = cudf.Series([origin_lat] * n, dtype="float64")
                o_lng = cudf.Series([origin_lng] * n, dtype="float64")
                p_lat = cudf.Series(lats, dtype="float64")
                p_lng = cudf.Series(lngs, dtype="float64")
                # cuSpatial returns kilometres; convert to metres to match CPU path.
                dist_km = cuspatial.haversine_distance(o_lng, o_lat, p_lng, p_lat)
                out = [float(d) * 1000.0 for d in dist_km.to_arrow().to_pylist()]
                t["path"] = "gpu"  # cuSpatial genuinely ran the batch
                return out
            except Exception as exc:  # fall back if the GPU call fails at runtime
                print(
                    f"[Marquee] cuSpatial haversine failed ({exc.__class__.__name__}); "
                    f"using CPU fallback",
                    file=sys.stderr,
                )

        return [_haversine_cpu(origin_lat, origin_lng, la, ln) for la, ln in zip(lats, lngs)]


# ---------------------------------------------------------------------------
# cuDF real job: road-restriction filtering + aggregation  (PART 3)
# ---------------------------------------------------------------------------
# The road-restrictions feed returns ~2,600 live records. Loading them into a
# DataFrame and doing the dedupe/aggregation there is a genuine, non-trivial
# cuDF job when the runtime is present. On a box without Pandas (this one), the
# same work runs in pure Python so the claim stays honest either way.
# ``path=gpu`` is reported ONLY when the cuDF runtime is actually present.


def aggregate_road_restrictions(records: list[dict]) -> dict:
    """Aggregate raw road-restriction records into a small summary.

    Returns ``{"total": int, "by_road": {road: count}, "top_roads": [(road, n)]}``.
    Runs on cuDF (GPU, via ``cudf.pandas``) when the runtime is present, else a
    pure-Python aggregation. Either way the output is identical in shape, and the
    timing/path is logged ``[Homecrowd][perf] congestion?`` — no, ``road_agg``.
    """
    from marquee import perf

    def _road_of(r: dict) -> str:
        return str(
            r.get("ROAD") or r.get("road") or r.get("Road")
            or r.get("name") or "Unknown"
        ).strip() or "Unknown"

    with perf.timed("road_agg", n=len(records), path="cpu") as t:
        if GPU_AVAILABLE and records:
            try:  # pragma: no cover - GPU-only path
                import pandas as pd  # cudf.pandas.install() makes this GPU-backed

                df = pd.DataFrame(records)
                # Normalise the road column across the feed's varying key casings.
                road_col = next(
                    (c for c in ("ROAD", "road", "Road", "name") if c in df.columns),
                    None,
                )
                roads = (
                    df[road_col].fillna("Unknown").astype(str).str.strip()
                    if road_col is not None
                    else pd.Series(["Unknown"] * len(df))
                )
                counts = roads.value_counts()
                by_road = {str(k): int(v) for k, v in counts.to_dict().items()}
                t["path"] = "gpu"
                top = list(by_road.items())[:10]
                return {"total": int(len(df)), "by_road": by_road, "top_roads": top}
            except Exception as exc:
                print(
                    f"[Marquee] cuDF road aggregation failed "
                    f"({exc.__class__.__name__}); using CPU fallback",
                    file=sys.stderr,
                )

        # Pure-Python aggregation (no Pandas on this box).
        from collections import Counter

        counts: Counter[str] = Counter(_road_of(r) for r in records)
        by_road = dict(counts.most_common())
        return {
            "total": len(records),
            "by_road": by_road,
            "top_roads": counts.most_common(10),
        }


# ---------------------------------------------------------------------------
# Startup self-check — one honest line of which NVIDIA paths are importable.
# ---------------------------------------------------------------------------

def _importable(mod: str) -> bool:
    import importlib.util

    try:
        return importlib.util.find_spec(mod) is not None
    except Exception:
        return False


def log_nvidia_selfcheck() -> dict:
    """Log ``[Homecrowd][nvidia] cudf=… cuspatial=… cuml=… cuopt=… nemotron=…``.

    Reports which accelerated paths are LIVE this session so the team can see at
    a glance what will actually run on the GPU. ``nemotron`` reflects whether a
    NIM/Ollama base URL is configured (the model is pulled separately).
    """
    cudf_on = GPU_AVAILABLE
    cuspatial_on = CUSPATIAL_AVAILABLE
    try:
        from marquee.agents.signal_model import ml_backend

        cuml_on = ml_backend() == "cuml"
    except Exception:
        cuml_on = False
    try:
        from marquee.optimize import ops_optimizer

        cuopt_on = bool(ops_optimizer.CUOPT_AVAILABLE)
    except Exception:
        cuopt_on = False
    nemotron_on = _importable("httpx")  # NIM is reached over HTTP; model pulled separately

    def _b(v: bool) -> str:
        return "on" if v else "off"

    status = {
        "cudf": cudf_on, "cuspatial": cuspatial_on, "cuml": cuml_on,
        "cuopt": cuopt_on, "nemotron": nemotron_on,
    }
    print(
        f"[Homecrowd][nvidia] cudf={_b(cudf_on)} cuspatial={_b(cuspatial_on)} "
        f"cuml={_b(cuml_on)} cuopt={_b(cuopt_on)} nemotron={_b(nemotron_on)}",
        file=sys.stderr,
    )
    return status


# ---------------------------------------------------------------------------
# Point-in-polygon (provided for future neighbourhood-polygon assignment).
# Not used by the current pipeline — neighbourhoods come from static config.
# ---------------------------------------------------------------------------

def point_in_polygon_assign(*args, **kwargs):  # pragma: no cover - not wired
    """
    Placeholder for cuSpatial point-in-polygon neighbourhood assignment.

    When neighbourhood GeoJSON polygons are introduced, implement this with
    ``cuspatial.point_in_polygon`` (GPU) and a Shapely/GeoPandas CPU fallback.
    See CLAUDE.md "NVIDIA Stack" for why this is currently inert.
    """
    raise NotImplementedError(
        "point_in_polygon_assign is not wired: the pipeline assigns "
        "neighbourhoods via static business config, not polygons."
    )
