"""Real walking distances and paths from OpenStreetMap (OSRM foot router), fetched once and stored.

Why stored: the public router is for low volume use and needs the OSM credit, and the API must not
depend on an external service. `atox-opt fetch-walks` writes `src/atox_opt/data/walking_paths.json`
(committed); `atox-opt load-walks` copies it to the `walking_paths` table; the optimizer reads the JSON.

Findings that shaped the rules below (checked 2026-12-02 against routing.openstreetmap.de):
* Stadium -> SP17 628 m, -> SP18 1,381 m (straight line 388 m / 895 m), so a flat 1.3x factor is wrong
  by 130 to 220 m. The measured ratio near the stadium runs from 1.11 to 1.62.
* Stadium -> PYL29 / PYL31 route 25.6 km / 14.3 km around expressways: no practical pedestrian path.
* OSM has gaps: SP16 and PYL29 are 39 m apart (a real interchange) but route 27.6 km.
So: a path far longer than the straight line is "unreachable (unverified)", interchange pairs fall back
to the data layer's assumed transfer walk, and pairs with no stored path use straight line x 1.3,
flagged `estimate`.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import httpx
import numpy as np
import polars as pl

from atox_data.transform.geo import haversine_km
from atox_opt import config as C

log = logging.getLogger("atox.walks")


# ----------------------------------------------------------------------------- reference points

def load_points() -> tuple[pl.DataFrame, pl.DataFrame]:
    """(stations, venues). Stations: the 142 rail/BRT stations in demand scope. Venues: from `events`."""
    st = pl.read_parquet(C.OUT_DIR / "stations.parquet").filter(
        pl.col("in_demand_scope") & (pl.col("mode") != "bus")).select(
        "station_id", "name", "line_id", "mode", "lat", "lon", "is_interchange").sort("station_id")
    ev = pl.read_parquet(C.OUT_DIR / "events.parquet")
    venues = ev.group_by("venue_key").agg(
        pl.col("venue").first().alias("venue"), pl.col("lat").first(), pl.col("lon").first()).sort("venue_key")
    return st, venues


def _straight_m(lat1, lon1, lat2, lon2) -> np.ndarray:
    return haversine_km(lat1, lon1, lat2, lon2) * 1000.0


def pair_plan(stations: pl.DataFrame, venues: pl.DataFrame) -> list[dict]:
    """Every (from, to) to fetch: venue -> station within VENUE_RADIUS_M, station -> station within
    STATION_PAIR_RADIUS_M (one record per unordered station pair, ids in sorted order)."""
    ids = stations["station_id"].to_list()
    lat, lon = stations["lat"].to_numpy(), stations["lon"].to_numpy()
    plan: list[dict] = []
    for v in venues.iter_rows(named=True):
        d = _straight_m(v["lat"], v["lon"], lat, lon)
        for i in np.nonzero(d <= C.VENUE_RADIUS_M)[0]:
            plan.append(dict(from_kind="venue", from_id=v["venue_key"], to_id=ids[i], straight_m=float(d[i]),
                             a=(v["lon"], v["lat"]), b=(float(lon[i]), float(lat[i]))))
    d = _straight_m(lat[:, None], lon[:, None], lat[None, :], lon[None, :])
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            if d[i, j] <= C.STATION_PAIR_RADIUS_M:
                plan.append(dict(from_kind="station", from_id=ids[i], to_id=ids[j], straight_m=float(d[i, j]),
                                 a=(float(lon[i]), float(lat[i])), b=(float(lon[j]), float(lat[j]))))
    return plan


def key_of(kind: str, a: str, b: str) -> str:
    if kind == "station" and a > b:
        a, b = b, a
    return f"{kind}|{a}|{b}"


def is_reachable(distance_m: float, straight_m: float) -> bool:
    """A real walk is at most WALK_RATIO_MAX x the straight line (or 600 m more for very short pairs)."""
    return distance_m <= max(C.WALK_RATIO_MAX * straight_m, straight_m + 600.0)


# ----------------------------------------------------------------------------- fetching

def _route(client: httpx.Client, base: str, a, b) -> dict | None:
    url = f"{base}/route/v1/driving/{a[0]:.6f},{a[1]:.6f};{b[0]:.6f},{b[1]:.6f}"
    last: Exception | None = None
    for attempt in range(4):
        try:
            r = client.get(url, params=dict(overview="simplified", geometries="geojson", steps="false"))
            if r.status_code == 429:
                time.sleep(5 * (attempt + 1))
                continue
            if r.status_code == 400:
                # OSRM answers 400 with code NoSegment / NoRoute when a point cannot be snapped to a path.
                try:
                    if r.json().get("code") in ("NoSegment", "NoRoute"):
                        return None
                except ValueError:
                    pass
            r.raise_for_status()
            body = r.json()
            if body.get("code") == "NoRoute":
                return None
            if body.get("code") != "Ok":
                raise RuntimeError(f"OSRM code {body.get('code')}")
            return body
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"OSRM request failed after retries: {last}")


def fetch_walks(osrm_url: str | None = None, path: Path | None = None, limit: int | None = None,
                only_venue: bool = False, progress=print) -> dict:
    """Fetch every missing pair (resumable: pairs already in the JSON are skipped)."""
    import os
    base = (osrm_url or os.environ.get("OSRM_URL") or C.OSRM_DEFAULT_URL).rstrip("/")
    path = path or C.WALKS_PATH
    stations, venues = load_points()
    plan = pair_plan(stations, venues)
    if only_venue:
        plan = [p for p in plan if p["from_kind"] == "venue"]
    doc = json.loads(path.read_text()) if path.exists() else dict(meta={}, paths=[])
    have = {key_of(p["from_kind"], p["from_id"], p["to_id"]) for p in doc["paths"]}
    todo = [p for p in plan if key_of(p["from_kind"], p["from_id"], p["to_id"]) not in have]
    if limit:
        todo = todo[:limit]
    progress(f"{len(plan)} pairs planned, {len(have)} already stored, {len(todo)} to fetch from {base}")
    path.parent.mkdir(parents=True, exist_ok=True)
    t_last = 0.0
    with httpx.Client(timeout=30.0, headers={"User-Agent": C.OSRM_USER_AGENT}) as client:
        for n, p in enumerate(todo, 1):
            wait = C.OSRM_MIN_INTERVAL_S - (time.time() - t_last)
            if wait > 0:
                time.sleep(wait)
            t_last = time.time()
            body = _route(client, base, p["a"], p["b"])
            if body is None:
                rec = dict(distance_m=None, duration_s=None, reachable=False, geometry=None, snap_from_m=None,
                           snap_to_m=None)
            else:
                rt = body["routes"][0]
                wp = body["waypoints"]
                coords = [[round(x, 5), round(y, 5)] for x, y in rt["geometry"]["coordinates"]]
                rec = dict(distance_m=round(rt["distance"], 1), duration_s=round(rt["duration"], 1),
                           reachable=is_reachable(rt["distance"], p["straight_m"]),
                           geometry=coords if is_reachable(rt["distance"], p["straight_m"]) else None,
                           snap_from_m=round(wp[0].get("distance", 0.0), 1), snap_to_m=round(wp[1].get("distance", 0.0), 1))
            doc["paths"].append(dict(from_kind=p["from_kind"], from_id=p["from_id"], to_id=p["to_id"],
                                     straight_m=round(p["straight_m"], 1), **rec))
            if n % 25 == 0 or n == len(todo):
                _save(doc, path, base)
                progress(f"  {n}/{len(todo)} fetched")
    _save(doc, path, base)
    return doc


def _save(doc: dict, path: Path, base: str) -> None:
    doc["meta"] = dict(
        source="OpenStreetMap via OSRM foot profile", osrm_url=base, fetched_at=datetime.now(C.TZ).isoformat(),
        credit=C.OSM_CREDIT, walk_ratio_max=C.WALK_RATIO_MAX, n_paths=len(doc["paths"]),
        note="distance_m / duration_s are the router's values (OSRM walking speed 1.25 m/s). The optimizer recomputes "
             "walking time from distance_m at the requested walking speed.")
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(doc, separators=(",", ":")))
    tmp.replace(path)


# ----------------------------------------------------------------------------- lookup

@dataclass(frozen=True)
class Walk:
    from_kind: str
    from_id: str
    to_id: str
    straight_m: float
    distance_m: float | None          # None when excluded
    basis: str                        # osm | interchange_assumption | estimate | unreachable
    geometry: list | None             # [[lon, lat], ...]
    note: str | None = None

    @property
    def usable(self) -> bool:
        return self.distance_m is not None

    def minutes(self, speed_mps: float) -> float:
        return float("inf") if self.distance_m is None else self.distance_m / speed_mps / 60.0


class WalkTable:
    """Lookup of walking paths with the fallback rules documented in the module docstring."""

    def __init__(self, doc: dict, stations: pl.DataFrame, venues: pl.DataFrame):
        self.meta = doc.get("meta", {})
        self.recs = {key_of(p["from_kind"], p["from_id"], p["to_id"]): p for p in doc["paths"]}
        self.coords = {r["station_id"]: (r["lat"], r["lon"]) for r in stations.iter_rows(named=True)}
        self.coords_v = {r["venue_key"]: (r["lat"], r["lon"]) for r in venues.iter_rows(named=True)}

    @classmethod
    def load(cls, path: Path | None = None) -> "WalkTable":
        path = path or C.WALKS_PATH
        if not path.exists():
            raise FileNotFoundError(f"{path} not found. Run `uv run atox-opt fetch-walks` first.")
        st, ve = load_points()
        return cls(json.loads(path.read_text()), st, ve)

    def straight_m(self, kind: str, a: str, b: str) -> float:
        la, oa = (self.coords_v if kind == "venue" else self.coords)[a]
        lb, ob = self.coords[b]
        return float(_straight_m(la, oa, lb, ob))

    def get(self, kind: str, a: str, b: str) -> Walk:
        if kind == "station" and a == b:
            return Walk(kind, a, b, 0.0, 0.0, "osm", None)
        straight = self.straight_m(kind, a, b)
        rec = self.recs.get(key_of(kind, a, b))
        if rec is None:
            return Walk(kind, a, b, straight, straight * C.ESTIMATE_DETOUR, "estimate", None,
                        "no stored OpenStreetMap path for this pair; straight line x "
                        f"{C.ESTIMATE_DETOUR} is used")
        if rec["reachable"] and rec["distance_m"] is not None:
            geom = rec["geometry"]
            if kind == "station" and a > b and geom:
                geom = geom[::-1]
            return Walk(kind, a, b, straight, float(rec["distance_m"]), "osm", geom)
        if kind == "station" and straight <= C.INTERCHANGE_M:
            # Known interchange (the data layer links stations within 300 m) that OSM cannot route.
            return Walk(kind, a, b, straight, C.TRANSFER_WALK_S * C.WALK_SPEED_MPS_DEFAULT, "interchange_assumption",
                        None, f"stations are {straight:.0f} m apart; OSM has no usable path, so the data layer's "
                              f"assumed {C.TRANSFER_WALK_S} s interchange walk is used")
        raw = rec.get("distance_m")
        extra = f" (OSM routes {raw / 1000:.1f} km)" if raw else ""
        return Walk(kind, a, b, straight, None, "unreachable", None,
                    f"no practical pedestrian path in OpenStreetMap{extra}; unverified on the ground")


def stored_summary(table: WalkTable) -> dict:
    counts: dict[str, int] = {}
    for r in table.recs.values():
        k = "osm_reachable" if r["reachable"] else "unreachable"
        counts[k] = counts.get(k, 0) + 1
    return dict(paths=len(table.recs), **counts, **{k: table.meta.get(k) for k in ("fetched_at", "osrm_url")})
