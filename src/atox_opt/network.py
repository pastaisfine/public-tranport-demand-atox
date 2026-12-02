"""Static network reference for the optimizer: stations, lines, ride times, capacity per slot, walking.

Everything is read from data/out/*.parquet (the same tables as the database), so the optimizer runs
without the database. Capacity follows the data layer exactly (`station_capacity` by day type, replaced by
`station_capacity_override` on concert nights) and adds the same concert-night service extension at run
time for stadium events that have no stored override rows (for example BTS on 2026-12-12).
"""

from __future__ import annotations

import functools
import logging
from dataclasses import dataclass, field
from datetime import date

import numpy as np
import polars as pl

from atox_data import config as DC
from atox_data.transform import capacity as dcap
from atox_data.transform import demand as ddem
from atox_data.transform import network as dnet
from atox_opt import config as C
from atox_opt.walks import WalkTable

log = logging.getLogger("atox.opt.network")
NS = C.SLOTS_PER_DAY
STADIUM_VENUE = "national_stadium"   # venue whose concert nights get the service extension (data layer rule)


@dataclass
class CapacityDay:
    """Boarding capacity of every station for one (service date, scenario), arrays of 96 slots."""
    station_ids: list[str]
    cap: np.ndarray            # (stations, 96) boarding capacity per 15 minutes
    services: np.ndarray       # (stations, 96) trains or buses passing per 15 minutes (both directions)
    max_occ: np.ndarray        # (stations,) assumed safe number of waiting people
    headway_min: np.ndarray    # (stations, 96)
    basis: dict[str, str]      # station -> base | override | runtime_extension
    routes: dict[str, list[str]]

    def pos(self, sid: str) -> int:
        return self.station_ids.index(sid)


@dataclass
class Network:
    stations: pl.DataFrame        # 142 rail and BRT stations in demand scope
    all_rail: pl.DataFrame        # 173 rail-feed stations (incl. Monorail / Shah Alam reference stations)
    names: dict[str, str]
    tt_index: dict[str, int]
    tt_seconds: np.ndarray        # door-to-door in-network seconds between every pair incl. initial wait
    cap_base: pl.DataFrame
    cap_override: pl.DataFrame
    route_stops: pl.DataFrame
    events: pl.DataFrame
    calendar: pl.DataFrame
    lines: dict[str, dict]        # route_id -> name, colour
    walks: WalkTable
    rows: dict = field(default_factory=dict)   # station_id -> row of `stations`

    @property
    def station_ids(self) -> list[str]:
        return self.stations["station_id"].to_list()

    def info(self, sid: str) -> dict:
        r = self.rows[sid]
        ln = self.lines.get(r["line_id"], {})
        return dict(id=sid, name=r["name"], line_id=r["line_id"], line_name=ln.get("name"), line_color=ln.get("color"),
                    mode=r["mode"], lat=r["lat"], lon=r["lon"],
                    capacity_confidence="low" if r["mode"] == "brt" else "approximate")

    def day_type(self, d: date) -> str:
        return self.calendar.filter(pl.col("cal_date") == d)["day_type"][0]

    def ride_minutes(self, a: str, b: str) -> float:
        return float(self.tt_seconds[self.tt_index[a], self.tt_index[b]]) / 60.0

    def network_minutes(self, a: str, b: str) -> float:
        """In-network travel time between two stations (in-vehicle plus transfers, without the initial platform wait)."""
        if a == b:
            return 0.0
        return max(0.0, (float(self.tt_seconds[self.tt_index[a], self.tt_index[b]]) - dnet.MEAN_INITIAL_WAIT_S) / 60.0)

    def stadium_event_on(self, d: date) -> dict | None:
        e = self.events.filter((pl.col("event_date") == d) & (pl.col("venue_key") == STADIUM_VENUE)
                               ).sort("event_id")
        return e.row(0, named=True) if e.height else None

    # -------------------------------------------------------------------- capacity
    def capacity_day(self, d: date, scenario: str, station_ids: list[str] | None = None) -> CapacityDay:
        ids = station_ids or self.station_ids
        dtype = self.day_type(d)
        base = self.cap_base.filter((pl.col("day_type") == dtype) & pl.col("station_id").is_in(ids))
        ovr = self.cap_override.filter((pl.col("service_date") == d) & (pl.col("scenario") == scenario))
        runtime = False
        if ovr.height == 0:
            ev = self.stadium_event_on(d)
            # Runtime extension, as the data layer does for stored stadium nights. The demo scenario only exists
            # for the demo event; historical dates of other events follow the same rule.
            if ev is not None and (scenario == "demo") == (ev["role"] == "demo"):
                full = self.cap_base.filter(pl.col("day_type") == dtype)
                ovr = dcap.event_night_overrides(full, self.route_stops, [dict(
                    service_date=d, scenario=scenario, event_id=int(ev["event_id"]), day_type=dtype)])
                runtime = ovr.height > 0
                if ovr.height:
                    ovr = ovr.filter(pl.col("station_id").is_in(ids))
        pos = {s: i for i, s in enumerate(ids)}
        cap = np.zeros((len(ids), NS)); svc = np.zeros((len(ids), NS)); occ = np.zeros(len(ids))
        routes: dict[str, list[str]] = {}
        for sid, g in base.group_by("station_id"):
            i = pos[sid[0]]
            g = g.sort("slot")
            cap[i] = g["boarding_capacity_15min"].to_numpy()
            svc[i] = g["services_15min"].to_numpy()
            occ[i] = float(g["max_occupancy"][0])
            rs = sorted({r for lst in g["routes"].to_list() for r in lst})
            routes[sid[0]] = rs
        basis = {s: "base" for s in ids}
        if ovr.height:
            for r in ovr.iter_rows(named=True):
                i = pos.get(r["station_id"])
                if i is None:
                    continue
                cap[i, r["slot"]] = r["boarding_capacity_15min"]
                svc[i, r["slot"]] = r["services_15min"]
                basis[r["station_id"]] = "runtime_extension" if runtime else "override"
        hw = np.vstack([ddem.headway_minutes(svc[i]) for i in range(len(ids))])
        return CapacityDay(ids, cap, svc, occ, hw, basis, routes)


@functools.lru_cache(maxsize=1)
def load_network() -> Network:
    st_all = pl.read_parquet(C.OUT_DIR / "stations.parquet")
    stations = st_all.filter(pl.col("in_demand_scope") & (pl.col("mode") != "bus")).sort("station_id")
    all_rail = st_all.filter(pl.col("feed") == "rapid-rail-kl").sort("station_id")
    route_stops = pl.read_parquet(C.OUT_DIR / "route_stops.parquet")
    rail_rs = route_stops.filter(pl.col("route_id").is_in(list(DC.RAIL_ROUTES)))
    tt = dnet.travel_times(all_rail, rail_rs)
    routes = pl.read_parquet(C.OUT_DIR / "routes.parquet")
    lines = {r["route_id"]: dict(name=r["long_name"] or r["short_name"],
                                 color=("#" + r["color"].lstrip("#")) if r["color"] else None)
             for r in routes.iter_rows(named=True) if r["route_id"] in DC.IN_SCOPE_ROUTES}
    events = pl.read_parquet(C.OUT_DIR / "events.parquet")
    net = Network(
        stations=stations, all_rail=all_rail, names=dict(zip(st_all["station_id"], st_all["name"])),
        tt_index=tt.index, tt_seconds=tt.seconds,
        cap_base=pl.read_parquet(C.OUT_DIR / "station_capacity.parquet"),
        cap_override=pl.read_parquet(C.OUT_DIR / "station_capacity_override.parquet"),
        route_stops=route_stops, events=events, calendar=pl.read_parquet(C.OUT_DIR / "calendar.parquet"),
        lines=lines, walks=WalkTable.load(), rows={r["station_id"]: r for r in stations.iter_rows(named=True)})
    return net


def vehicle_capacity(route_id: str) -> float:
    return float(DC.VEHICLE_CAPACITY[route_id]["capacity"])
