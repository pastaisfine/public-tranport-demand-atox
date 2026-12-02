"""Stations, OD<->GTFS crosswalk, routes, route stops, schedules and network travel times.

PRD 4.1 "Integrate station and route information"; PRD 6 "Every station must have a unique
identifier" and "Every route must reference valid stations".
Station identifier = the OD station code (e.g. KJ10) for rail/BRT, 'B<stop_id>' for Rapid KL bus stops.
"""

from __future__ import annotations

import heapq
import re
from dataclasses import dataclass

import numpy as np
import polars as pl

from atox_data import config
from atox_data.extract.gtfs import Feed
from atox_data.transform.geo import haversine_km

OD_PREFIX_TO_LINE = {"AG": "AG", "SP": "PH", "KJ": "KJ", "KG": "KGL", "PYL": "PYL", "BRT": "BRT", "MR": "MR", "SA": "SA"}
LINE_MODE = {"AG": "lrt", "PH": "lrt", "KJ": "lrt", "KGL": "mrt", "PYL": "mrt", "BRT": "brt", "MR": "monorail", "SA": "lrt"}
TRANSFER_WALK_S = 300  # assumed walk between interchange platforms
MEAN_INITIAL_WAIT_S = 180  # assumed mean wait for first train (half a typical 6-min headway)


class CrosswalkError(RuntimeError):
    pass


def _split(code: str) -> tuple[str, int, str]:
    m = re.fullmatch(r"([A-Z]+?)(\d+)([A-Z]?)", code)
    if not m:
        raise CrosswalkError(f"Unparseable station code {code!r}")
    return m.group(1), int(m.group(2)), m.group(3)


def od_to_gtfs_candidates(od_code: str) -> list[str]:
    """Normalisation rules from OD codes to GTFS rapid-rail-kl stop_ids.

    AG01 -> AG1 (+ SP1 for the shared Ampang/Sri Petaling trunk AG01-AG11), KJ01 -> KJ1,
    KG18 -> KG18 or KG18A, PYL03 -> PY03, BRT01 -> BRT1, SP12 -> SP12.
    """
    prefix, num, _ = _split(od_code)
    if prefix == "AG":
        return [f"AG{num}"] + ([f"SP{num}"] if num <= 11 else [])
    if prefix in ("SP", "KJ", "BRT", "MR", "SA"):
        return [f"{prefix}{num}"]
    if prefix == "KG":
        return [f"KG{num:02d}", f"KG{num:02d}A"]
    if prefix == "PYL":
        return [f"PY{num:02d}"]
    raise CrosswalkError(f"Out-of-scope prefix {prefix!r}")


def _norm_name(s: str) -> str:
    s = s.upper().replace("-", " ")
    s = re.sub(r"[^A-Z0-9 ]", "", s)
    return re.sub(r"\s+", " ", s).strip()


def build_rail_stations(od_codes: pl.DataFrame, rail: Feed) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Return (stations, station_gtfs_map) for in-scope rail/BRT stations."""
    in_scope_routes = set(config.RAIL_ROUTES) | {"MRT"}  # stops.txt labels Kajang stops 'MRT'
    stops = rail.stops.filter(pl.col("route_id").is_in(list(in_scope_routes)))
    stop_by_id = {r["stop_id"]: r for r in stops.iter_rows(named=True)}

    # Out-of-scope lines (Monorail, Shah Alam) are kept as reference stations so travel times and
    # cross-scope trips work. Add any of their GTFS stops that never appear in the OD data.
    have = set(od_codes["station_id"])
    extra = []
    for gid, s in stop_by_id.items():
        if s["route_id"] in ("MR", "SA"):
            pre, num, _ = _split(gid)
            code = f"{pre}{num:02d}"
            if code not in have:
                extra.append(dict(station_id=code, name=s["stop_name"].title()))
                have.add(code)
    if extra:
        od_codes = pl.concat([od_codes, pl.DataFrame(extra)]).sort("station_id")

    rows, mapping, used = [], [], set()
    for rec in od_codes.iter_rows(named=True):
        code, name = rec["station_id"], rec["name"]
        prefix = _split(code)[0]
        matched = [c for c in od_to_gtfs_candidates(code) if c in stop_by_id]
        if not matched:
            raise CrosswalkError(f"No GTFS stop for OD station {code} {name}")
        primary = stop_by_id[matched[0]]
        for gid in matched:
            mapping.append(dict(station_id=code, feed="rapid-rail-kl", gtfs_stop_id=gid,
                                gtfs_stop_name=stop_by_id[gid]["stop_name"], match_rule="code"))
            used.add(gid)
        line = OD_PREFIX_TO_LINE[prefix]
        rows.append(dict(station_id=code, name=name, mode=LINE_MODE[line], line_id=line,
                         lat=primary["stop_lat"], lon=primary["stop_lon"],
                         in_scope=line in config.IN_SCOPE_ROUTES))
    stations = pl.DataFrame(rows)

    # GTFS stops without an OD code of their own (e.g. PY01 Kwasa Damansara is OD KG04,
    # KJ37 Putra Heights is OD SP31) map to the same-named OD station within 300 m.
    lat, lon = stations["lat"].to_numpy(), stations["lon"].to_numpy()
    names = [_norm_name(n) for n in stations["name"]]
    for gid, s in stop_by_id.items():
        if gid in used:
            continue
        d = haversine_km(s["stop_lat"], s["stop_lon"], lat, lon) * 1000
        gname = _norm_name(s["stop_name"])
        cands = [i for i in np.argsort(d) if d[i] <= config.INTERCHANGE_RADIUS_M
                 and (names[i] in gname or gname in names[i] or gname.split()[0] == names[i].split()[0])]
        if not cands:
            raise CrosswalkError(f"GTFS stop {gid} {s['stop_name']} has no OD station match")
        mapping.append(dict(station_id=stations["station_id"][int(cands[0])], feed="rapid-rail-kl",
                            gtfs_stop_id=gid, gtfs_stop_name=s["stop_name"], match_rule="name_within_300m"))
    return stations, pl.DataFrame(mapping)


def add_station_attributes(stations: pl.DataFrame, rail_route_stops: pl.DataFrame,
                           od_exits_missing: set[str]) -> pl.DataFrame:
    lat, lon = stations["lat"].to_numpy(), stations["lon"].to_numpy()
    d = haversine_km(lat[:, None], lon[:, None], lat[None, :], lon[None, :]) * 1000
    np.fill_diagonal(d, np.inf)
    is_interchange = (d <= config.INTERCHANGE_RADIUS_M).any(axis=1)
    # Shared trunk stations (AG01-AG11) serve two lines.
    lines_per_station = rail_route_stops.group_by("station_id").agg(pl.col("route_id").n_unique().alias("n"))
    multi = set(lines_per_station.filter(pl.col("n") > 1)["station_id"])
    ends = rail_route_stops.group_by("route_id", "direction_id").agg(
        pl.col("station_id").sort_by("stop_sequence").first().alias("first"),
        pl.col("station_id").sort_by("stop_sequence").last().alias("last"))
    terminals = set(ends["first"]) | set(ends["last"])
    centre = config.CITY_CENTRE
    dist_centre = haversine_km(lat, lon, centre[0], centre[1])
    centrality = np.clip(1.0 - dist_centre / config.CENTRALITY_RADIUS_KM, 0.0, 1.0)
    wl = list(config.WEATHER_LOCATIONS.items())
    wlat = np.array([v[1] for _, v in wl]); wlon = np.array([v[2] for _, v in wl])
    nearest_w = np.argmin(haversine_km(lat[:, None], lon[:, None], wlat[None, :], wlon[None, :]), axis=1)
    ids = stations["station_id"].to_list()
    return stations.with_columns(
        pl.Series("is_interchange", [bool(x) or sid in multi for x, sid in zip(is_interchange, ids)]),
        pl.Series("is_terminal", [sid in terminals for sid in ids]),
        pl.Series("centrality", np.round(centrality, 3)),
        pl.Series("weather_location_id", [wl[i][0] for i in nearest_w]),
        pl.Series("od_exits_available", [sid not in od_exits_missing for sid in ids]),
    )


def rail_routes(rail: Feed) -> pl.DataFrame:
    r = rail.routes.filter(pl.col("route_id").is_in(list(config.RAIL_ROUTES)))
    return r.with_columns(pl.col("route_id").is_in(list(config.IN_SCOPE_ROUTES)).alias("in_scope")).select(
        "route_id",
        pl.col("route_id").replace_strict({k: v[0] for k, v in config.RAIL_ROUTES.items()}).alias("mode"),
        pl.col("route_short_name").alias("short_name"),
        pl.col("route_id").replace_strict({k: v[1] for k, v in config.RAIL_ROUTES.items()}).alias("long_name"),
        pl.col("route_color").alias("color"),
        pl.lit("rapid-rail-kl").alias("feed"), "in_scope",
    )


def _template_trips(feed: Feed, route_col_map: dict[str, str] | None) -> pl.DataFrame:
    """One representative trip per (route, direction): the weekday trip with the most stops."""
    st = feed.stop_times.join(feed.trips.select("trip_id", pl.col("route_id").alias("rid"), "direction_id",
                                                "service_id"), on="trip_id", suffix="_trip")
    counts = st.group_by("rid", "direction_id", "trip_id", "service_id").agg(pl.len().alias("n"))
    counts = counts.with_columns(pl.col("service_id").is_in(["MonFri", "weekday"]).alias("wk"))
    best = counts.sort(["rid", "direction_id", "wk", "n"], descending=[False, False, True, True]).group_by(
        "rid", "direction_id", maintain_order=True).first()
    return st.join(best.select("trip_id"), on="trip_id")


def route_stops(feed: Feed, stop_to_station: dict[str, str], keep_routes: set[str]) -> pl.DataFrame:
    st = _template_trips(feed, None).filter(pl.col("rid").is_in(list(keep_routes)))
    st = st.with_columns(pl.col("stop_id").replace_strict(stop_to_station, default=None).alias("station_id"))
    missing = st.filter(pl.col("station_id").is_null())
    if missing.height:
        raise CrosswalkError(f"route_stops reference unknown stops: {missing['stop_id'].unique().to_list()[:10]}")
    st = st.sort("rid", "direction_id", "stop_sequence")
    first_arr = pl.col("arrival_s").first().over("rid", "direction_id")
    out = st.select(
        pl.col("rid").alias("route_id"), pl.col("direction_id").cast(pl.Int16),
        pl.col("stop_sequence").cast(pl.Int16), "station_id",
        (pl.col("arrival_s") - first_arr).alias("travel_s"),
    )
    # Drop consecutive duplicate stations (two GTFS stops collapsing to one OD station).
    prev = pl.col("station_id").shift(1).over("route_id", "direction_id")
    return out.filter(prev.is_null() | (pl.col("station_id") != prev)).with_columns(pl.int_range(1, pl.len() + 1).over("route_id", "direction_id").cast(pl.Int16)
                   .alias("stop_sequence"))


def schedules(feed: Feed, route_map: dict[str, str] | None = None) -> pl.DataFrame:
    """Headway windows per route, direction and day type (GTFS frequencies.txt + calendar.txt)."""
    f = feed.frequencies.join(feed.trips.select("trip_id", "route_id", "direction_id", "service_id"), on="trip_id")
    rows = []
    for r in f.iter_rows(named=True):
        for dt in config.GTFS_SERVICE_TO_DAY_TYPES.get(r["service_id"], ()):
            rows.append(dict(route_id=r["route_id"], direction_id=r["direction_id"], day_type=dt,
                             trip_id=r["trip_id"], start_s=r["start_s"], end_s=r["end_s"], headway_s=r["headway_secs"]))
    df = pl.DataFrame(rows)
    return df.with_columns(pl.col("direction_id").cast(pl.Int16))


def departures(sched: pl.DataFrame) -> pl.DataFrame:
    """Expand headway windows into origin-terminal departure times (seconds after midnight)."""
    out = []
    for r in sched.iter_rows(named=True):
        t = np.arange(r["start_s"], r["end_s"], r["headway_s"], dtype=np.int32)
        out.append(pl.DataFrame({"route_id": r["route_id"], "direction_id": r["direction_id"],
                                 "day_type": r["day_type"], "trip_id": r["trip_id"], "dep_s": t}))
    return pl.concat(out).with_columns(pl.col("direction_id").cast(pl.Int16))


@dataclass
class TravelTimes:
    ids: list[str]
    index: dict[str, int]
    seconds: np.ndarray  # [origin, dest] door-to-door in-network time incl. initial wait

    def slots(self, origin: str, dest: str) -> int:
        return int(round(self.seconds[self.index[origin], self.index[dest]] / (config.SLOT_MINUTES * 60)))


def travel_times(stations: pl.DataFrame, rail_route_stops: pl.DataFrame) -> TravelTimes:
    """All-pairs shortest in-vehicle + transfer times over the rail/BRT network (Dijkstra)."""
    ids = stations["station_id"].to_list()
    idx = {s: i for i, s in enumerate(ids)}
    adj: list[dict[int, float]] = [dict() for _ in ids]
    for (_, _), g in rail_route_stops.sort("stop_sequence").group_by(["route_id", "direction_id"]):
        sids, ts = g["station_id"].to_list(), g["travel_s"].to_list()
        for a, b, ta, tb in zip(sids, sids[1:], ts, ts[1:]):
            w = max(float(tb - ta), 60.0)
            i, j = idx[a], idx[b]
            adj[i][j] = min(adj[i].get(j, np.inf), w)
    lat, lon = stations["lat"].to_numpy(), stations["lon"].to_numpy()
    d = haversine_km(lat[:, None], lon[:, None], lat[None, :], lon[None, :]) * 1000
    for i, j in zip(*np.where((d <= config.INTERCHANGE_RADIUS_M) & (d > 0))):
        adj[i][j] = min(adj[i].get(j, np.inf), TRANSFER_WALK_S + MEAN_INITIAL_WAIT_S)
    n = len(ids)
    dist = np.full((n, n), np.inf)
    for s in range(n):
        ds = dist[s]; ds[s] = 0.0
        pq = [(0.0, s)]
        while pq:
            dv, v = heapq.heappop(pq)
            if dv > ds[v]:
                continue
            for w, c in adj[v].items():
                nd = dv + c
                if nd < ds[w]:
                    ds[w] = nd
                    heapq.heappush(pq, (nd, w))
    unreachable = int((~np.isfinite(dist)).sum())
    if unreachable:
        raise CrosswalkError(f"{unreachable} station pairs are unreachable in the rail/BRT network")
    dist = dist + MEAN_INITIAL_WAIT_S
    np.fill_diagonal(dist, 0.0)
    return TravelTimes(ids, idx, dist)


def bus_network(bus: Feed) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Rapid KL bus stops (as stations), station_gtfs_map rows, routes and route_stops."""
    stops = bus.stops.with_columns(("B" + pl.col("stop_id")).alias("station_id"))
    stations = stops.select(
        "station_id", pl.col("stop_name").str.to_titlecase().alias("name"), pl.lit("bus").alias("mode"),
        pl.lit(None, pl.String).alias("line_id"), pl.col("stop_lat").alias("lat"), pl.col("stop_lon").alias("lon"),
        pl.lit(True).alias("in_scope"))
    mapping = stops.select("station_id", pl.lit("rapid-bus-kl").alias("feed"), pl.col("stop_id").alias("gtfs_stop_id"),
                           pl.col("stop_name").alias("gtfs_stop_name"), pl.lit("code").alias("match_rule"))
    keep = set(bus.routes["route_id"]) - config.BUS_EXCLUDED_ROUTES
    routes = bus.routes.filter(pl.col("route_id").is_in(list(keep))).select(
        "route_id", pl.lit("bus").alias("mode"), pl.col("route_short_name").alias("short_name"),
        pl.col("route_long_name").alias("long_name"), pl.col("route_color").alias("color"),
        pl.lit("rapid-bus-kl").alias("feed"), pl.lit(True).alias("in_scope"))
    s2s = dict(zip(stops["stop_id"], stops["station_id"]))
    rs = route_stops(bus, s2s, keep)
    return stations, mapping, routes, rs
