"""Turn a demand forecast plus the network into the arrays the optimizer needs (PRD 4.3 inputs).

Two modes share one structure, a list of *sources* (a crowd that must be assigned to a station):
* event   one source: the venue. Its crowd is the concert part of the forecast at the nearest station. The
          baseline demand of every station stays where it is.
* station each overloaded station is a source: all people forecast to enter it can be redirected.

A source has a home station (where the crowd goes without intervention) and candidate alternatives within
walking distance. Closed stations, stations without service, stations beyond the walking limit and stations
that OpenStreetMap cannot reach on foot are never candidates; each exclusion is recorded with its reason.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime

import numpy as np

from atox_ml.window import WindowForecast
from atox_opt import config as C
from atox_opt.evaluate import Group, simulate
from atox_opt.network import CapacityDay, Network, vehicle_capacity
from atox_opt.walks import Walk

NS = C.SLOTS_PER_DAY


class PlanBlocked(Exception):
    """The optimizer must not produce a recommendation (PRD 8). `status` is returned to the caller."""

    def __init__(self, status: str, message: str):
        super().__init__(message)
        self.status, self.message = status, message


@dataclass(frozen=True)
class Params:
    max_walk_m: float = C.MAX_WALK_M_DEFAULT
    walk_speed_mps: float = C.WALK_SPEED_MPS_DEFAULT
    max_divert_share: float = C.MAX_DIVERT_SHARE_DEFAULT
    closed_stations: tuple[str, ...] = ()
    line_pool_share: float = C.LINE_POOL_SHARE_DEFAULT
    threshold: float = C.CONGESTION_THRESHOLD_DEFAULT

    def validate(self) -> None:
        if not 0 < self.max_walk_m <= C.MAX_WALK_LIMIT_M:
            raise ValueError(f"max_walk_m must be in (0, {C.MAX_WALK_LIMIT_M}]: the stored OpenStreetMap paths cover "
                             f"pairs up to {C.STATION_PAIR_RADIUS_M} m")
        if not 0.2 <= self.walk_speed_mps <= 2.0:
            raise ValueError("walk_speed_mps must be between 0.2 and 2.0")
        if not 0.0 <= self.max_divert_share <= 1.0:
            raise ValueError("max_divert_share must be between 0 and 1")
        if not 0.3 <= self.line_pool_share <= 1.0:
            raise ValueError("line_pool_share must be between 0.3 and 1.0")


@dataclass
class Candidate:
    station_id: str
    walk: Walk
    walk_m: float
    walk_min: float            # whole walk from the source (venue or station)
    lag_min: float             # extra walking minutes compared with the home station
    extra_ride_min: float      # mean extra in-vehicle minutes to the crowd's destinations (>= 0)
    is_home: bool

    @property
    def cost_min(self) -> float:
        return 0.0 if self.is_home else self.lag_min + self.extra_ride_min


@dataclass
class Source:
    kind: str                  # venue | station
    id: str
    name: str
    lat: float
    lon: float
    home: str
    demand: np.ndarray         # (H,) whole people who can be redirected
    candidates: list[Candidate]
    considered: list[dict]
    dest_mix: dict[str, float]

    def cand(self, sid: str) -> Candidate:
        return next(c for c in self.candidates if c.station_id == sid)


@dataclass
class GroupSpec:
    key: str
    members: list[int]
    services: np.ndarray       # (H,) trains per slot (both directions) serving any member
    vehicle_capacity: float


@dataclass
class Problem:
    mode: str
    service_date: date
    scenario: str
    slot0: int
    ts: list[datetime]
    station_ids: list[str]
    base: np.ndarray           # (J, H) demand that stays where it is
    cap: np.ndarray            # (J, H)
    headway: np.ndarray        # (J, H)
    max_occ: np.ndarray        # (J,)
    q0: np.ndarray             # (J,) people already waiting when the window starts
    group_specs: list[GroupSpec]
    sources: list[Source]
    params: Params
    capacity_basis: dict[str, str]
    event: dict | None
    forecast: dict
    ride_note: str = ""
    extra: dict = field(default_factory=dict)

    @property
    def h(self) -> int:
        return len(self.ts)

    def groups(self, pool_share: float | None = None) -> list[Group]:
        share = self.params.line_pool_share if pool_share is None else pool_share
        return [Group(g.key, g.members, share * g.services * g.vehicle_capacity) for g in self.group_specs]

    def pos(self, sid: str) -> int:
        return self.station_ids.index(sid)

    def before_arrivals(self) -> np.ndarray:
        """Everyone uses their home station."""
        arr = self.base.copy()
        for s in self.sources:
            arr[self.pos(s.home)] += s.demand
        return arr


# ----------------------------------------------------------------------------- candidates

def _walk_candidates(net: Network, kind: str, origin: str, origin_xy: tuple[float, float], params: Params,
                     cap: CapacityDay, exclude: dict[str, str]) -> tuple[list[tuple[str, Walk]], list[dict]]:
    radius = C.VENUE_RADIUS_M if kind == "venue" else C.STATION_PAIR_RADIUS_M
    usable: list[tuple[str, Walk]] = []
    considered: list[dict] = []
    for sid in net.station_ids:
        if kind == "station" and sid == origin:
            continue
        w = net.walks.get(kind, origin, sid)
        if w.straight_m > radius:
            continue
        info = dict(station_id=sid, name=net.names[sid], straight_m=round(w.straight_m), walk_m=None if w.distance_m is None
                    else round(w.distance_m), walk_basis=w.basis)
        reason = None
        if sid in exclude:
            reason = exclude[sid]
        elif not w.usable:
            reason = w.note
        elif w.distance_m > params.max_walk_m:
            reason = f"walking distance {w.distance_m:,.0f} m is above the {params.max_walk_m:,.0f} m limit"
        elif cap.cap[cap.pos(sid)].sum() <= 0:
            reason = "no train service on this day"
        if reason:
            considered.append(dict(info, excluded_because=reason))
        else:
            usable.append((sid, w))
    return usable, considered


def _extra_ride(net: Network, home: str, alt: str, mix: dict[str, float]) -> float:
    """Mean extra in-vehicle minutes of `alt` versus `home` over the crowd's destinations (OD shares of the
    forecast). Shorter rides are not credited, so a diversion is never recommended for a ride-time gain alone."""
    if alt == home or not mix:
        return 0.0
    tot = 0.0
    wsum = 0.0
    for d, w in mix.items():
        if d not in net.tt_index or d == alt or d == home:
            continue
        tot += w * (net.ride_minutes(alt, d) - net.ride_minutes(home, d))
        wsum += w
    return max(0.0, tot / wsum) if wsum > 0 else 0.0


def _make_candidates(net: Network, kind: str, usable: list[tuple[str, Walk]], home: str, mix: dict[str, float],
                     params: Params, home_walk_min: float) -> list[Candidate]:
    out = []
    for sid, w in usable:
        wm = w.minutes(params.walk_speed_mps)
        out.append(Candidate(
            station_id=sid, walk=w, walk_m=float(w.distance_m), walk_min=wm,
            lag_min=0.0 if sid == home else max(0.0, wm - home_walk_min),
            extra_ride_min=_extra_ride(net, home, sid, mix), is_home=sid == home))
    out.sort(key=lambda c: (not c.is_home, c.walk_m))
    return out


# ----------------------------------------------------------------------------- pooled line capacity

def _group_specs(net: Network, cap: CapacityDay, station_ids: list[str], sl: slice) -> list[GroupSpec]:
    by_key: dict[tuple[str, ...], list[int]] = {}
    for i, sid in enumerate(station_ids):
        rs = tuple(cap.routes.get(sid, []))
        if rs:
            by_key.setdefault(rs, []).append(i)
    specs = []
    for rs, members in by_key.items():
        if len(members) < 2:
            continue   # one station: the data layer's station capacity already applies
        # Trains that serve any member. Adjacent stations see the same trains a minute apart, so at the first and last
        # slots of service their counts differ by one slot; the pool must not drop to zero while a member still has
        # trains (each member's own capacity already forces zero boarding where it has none).
        svc = np.max(np.vstack([cap.services[cap.pos(station_ids[i]), sl] for i in members]), axis=0)
        veh = float(np.mean([vehicle_capacity(r) for r in rs]))
        specs.append(GroupSpec("+".join(rs), members, svc, veh))
    return specs


# ----------------------------------------------------------------------------- window

def _first_last(mask: np.ndarray) -> tuple[int, int] | None:
    idx = np.nonzero(mask)[0]
    return (int(idx[0]), int(idx[-1])) if len(idx) else None


def _choose_window(demand_total: np.ndarray, queue_total: np.ndarray, floor_slot: int | None) -> tuple[int, int]:
    """[slot0, slot1) of the service day.

    Event mode (`floor_slot` None): starts two slots before the crowd becomes significant (2% of its peak),
    ends a few slots after the last queue. Station mode: starts at `floor_slot` (past slots cannot be
    redirected) and ends a few slots after the last queue.
    """
    if floor_slot is not None:
        q = queue_total.copy()
        q[:floor_slot] = 0.0
        last = _first_last(q > 0.5)
        if last is None:
            raise PlanBlocked("no_action_needed", "no queue is forecast from this time on")
        return floor_slot, min(NS, max(last[1] + 1 + C.WINDOW_SLACK_SLOTS, floor_slot + C.MIN_WINDOW_SLOTS))
    peak = float(demand_total.max()) if demand_total.size else 0.0
    sig = _first_last(demand_total >= max(1.0, 0.02 * peak))
    q = _first_last(queue_total > 0.5)
    if sig is None and q is None:
        raise PlanBlocked("no_action_needed", "no crowd to redirect in this day")
    first = sig[0] if sig else q[0]
    last = max(x[1] for x in (sig, q) if x is not None)
    slot0 = max(0, first - 2)
    return slot0, min(NS, max(last + 1 + C.WINDOW_SLACK_SLOTS, slot0 + C.MIN_WINDOW_SLOTS))


def _check_forecast(wf: WindowForecast, ids: list[str], sl: slice) -> None:
    pos = [wf.pos(s) for s in ids]
    if wf.failed[pos][:, sl].any():
        bad = sorted({ids[k] for k, p in enumerate(pos) if wf.failed[p, sl].any()})
        raise PlanBlocked("blocked_failed_forecast",
                          f"the demand forecast failed for {', '.join(bad[:5])}; a failed forecast must not trigger a "
                          "diversion (PRD 8)")


def _need_full_day(wf: WindowForecast) -> None:
    if wf.slots != list(range(NS)):
        raise ValueError("the optimizer needs the forecast of the whole service day (slots 0..95)")


def effective_event(net: Network, event_id: int, attendance: int | None = None, end_ts: datetime | None = None) -> dict:
    """Stored event row with what-if overrides applied (in memory only)."""
    rows = net.events.filter(net.events["event_id"] == event_id)
    if rows.height == 0:
        raise KeyError(f"unknown event_id {event_id}")
    ev = rows.row(0, named=True)
    stored = ev["attendance"] if ev["attendance"] is not None else ev["venue_capacity"]
    ev["attendance_filled"] = attendance if attendance is not None else stored
    if end_ts is not None:
        ev["end_ts"] = end_ts
    return ev


# ----------------------------------------------------------------------------- event mode

def build_event_problem(net: Network, wf: WindowForecast, event: dict, params: Params) -> Problem:
    """Crowd leaving `event`'s venue. `event` is the stored row with any what-if already applied."""
    params.validate()
    _need_full_day(wf)
    cap = net.capacity_day(wf.service_date, wf.scenario)
    exclude = {s: "closed by the operator for this plan (closed_stations)" for s in params.closed_stations}
    usable, considered = _walk_candidates(net, "venue", event["venue_key"], (event["lat"], event["lon"]), params, cap, exclude)
    if not usable:
        raise PlanBlocked("no_candidates", f"no station within {params.max_walk_m:,.0f} m of {event['venue']} is open "
                                           "and reachable on foot")
    home, home_walk = min(usable, key=lambda u: u[1].distance_m)
    d_all = np.round(wf.entries_event[wf.pos(home)]).astype(float)
    if d_all.sum() <= 0:
        raise PlanBlocked("no_action_needed", "the forecast has no concert crowd at the nearest station")
    keep = [home] + [s for s, _ in usable if s != home]
    ids = keep
    pos_all = [wf.pos(s) for s in ids]
    cap_pos = [cap.pos(s) for s in ids]

    base_full = np.round(wf.entries[pos_all]).astype(float)
    hi = ids.index(home)
    base_full[hi] = np.round(wf.entries_base[wf.pos(home)])
    cap_full, svc_full = cap.cap[cap_pos], cap.services[cap_pos]
    gspec_full = _group_specs(net, cap, ids, slice(0, NS))
    arr_full = base_full.copy()
    arr_full[hi] += d_all
    sim_full = simulate(arr_full, cap_full, None, [Group(g.key, g.members, params.line_pool_share * g.services * g.vehicle_capacity)
                                                   for g in gspec_full])
    slot0, slot1 = _choose_window(d_all, sim_full.queue.sum(axis=0), None)
    sl = slice(slot0, slot1)
    _check_forecast(wf, ids, slice(0, slot1))
    q0 = sim_full.queue[:, slot0 - 1] if slot0 > 0 else np.zeros(len(ids))

    mix = wf.dest_mix(home, d_all)
    cands = _make_candidates(net, "venue", [(s, w) for s, w in usable if s in ids], home, mix, params,
                             home_walk.minutes(params.walk_speed_mps))
    cands = [c for c in cands if c.station_id in ids]
    src = Source(kind="venue", id=event["venue_key"], name=event["venue"], lat=event["lat"], lon=event["lon"], home=home,
                 demand=d_all[sl].copy(), candidates=cands, considered=considered, dest_mix=mix)
    stray = float(d_all[:slot0].sum())
    ev_info = dict(event_id=int(event["event_id"]), name=event["name"], venue=event["venue"], venue_key=event["venue_key"],
                   lat=event["lat"], lon=event["lon"], attendance=int(event["attendance_filled"])
                   if event.get("attendance_filled") is not None else None,
                   start_ts=event["start_ts"].isoformat(), end_ts=event["end_ts"].isoformat(),
                   role=event["role"], overrides_applied=wf.overrides_applied)
    return Problem(
        mode="event", service_date=wf.service_date, scenario=wf.scenario, slot0=slot0, ts=wf.ts[sl],
        station_ids=ids, base=base_full[:, sl].copy(), cap=cap_full[:, sl].copy(), headway=cap.headway_min[cap_pos][:, sl].copy(),
        max_occ=cap.max_occ[cap_pos].copy(), q0=q0, group_specs=_group_specs(net, cap, ids, sl), sources=[src],
        params=params, capacity_basis={s: cap.basis[s] for s in ids}, event=ev_info,
        forecast=dict(weather_source=wf.weather_source, model_version=wf.model_version, scenario=wf.scenario),
        extra=dict(concert_before_window=round(stray)))


# ----------------------------------------------------------------------------- station mode

def build_station_problem(net: Network, wf: WindowForecast, source_ids: list[str], params: Params, at_slot: int,
                          event_info: dict | None = None) -> Problem:
    """Each station in `source_ids` is overloaded: everyone forecast to enter it from `at_slot` on can be
    redirected to a station within walking distance that is not itself overloaded."""
    params.validate()
    _need_full_day(wf)
    cap = net.capacity_day(wf.service_date, wf.scenario)
    exclude_base = {s: "closed by the operator for this plan (closed_stations)" for s in params.closed_stations}
    receivers_blocked = {s: "also overloaded in this window, so it cannot take more people" for s in source_ids}
    per_source: list[tuple[str, list[tuple[str, Walk]], list[dict]]] = []
    ids: list[str] = list(source_ids)
    for sid in source_ids:
        row = net.rows[sid]
        usable, considered = _walk_candidates(net, "station", sid, (row["lat"], row["lon"]), params, cap,
                                              {**exclude_base, **receivers_blocked})
        per_source.append((sid, usable, considered))
        for s, _ in usable:
            if s not in ids:
                ids.append(s)
    pos_all = [wf.pos(s) for s in ids]
    cap_pos = [cap.pos(s) for s in ids]
    arr_full = np.round(wf.entries[pos_all]).astype(float)
    cap_full = cap.cap[cap_pos]
    gspec_full = _group_specs(net, cap, ids, slice(0, NS))
    sim_full = simulate(arr_full, cap_full, None, [Group(g.key, g.members, params.line_pool_share * g.services * g.vehicle_capacity)
                                                   for g in gspec_full])
    src_idx = [ids.index(s) for s in source_ids]
    total_d = arr_full[src_idx].sum(axis=0)
    slot0, slot1 = _choose_window(total_d, sim_full.queue.sum(axis=0), at_slot)
    sl = slice(slot0, slot1)
    _check_forecast(wf, ids, slice(0, slot1))
    q0 = sim_full.queue[:, slot0 - 1] if slot0 > 0 else np.zeros(len(ids))

    base = arr_full[:, sl].copy()
    sources: list[Source] = []
    for sid, usable, considered in per_source:
        d = arr_full[ids.index(sid)].copy()
        base[ids.index(sid)] = 0.0          # all of its demand is the crowd that can be redirected
        w = d.copy()
        w[:slot0], w[slot1:] = 0.0, 0.0
        mix = wf.dest_mix(sid, w if w.sum() > 0 else np.where((np.arange(NS) >= slot0) & (np.arange(NS) < slot1), 1.0, 0.0))
        row = net.rows[sid]
        cands = _make_candidates(net, "station", [(sid, net.walks.get("station", sid, sid))] + usable, sid, mix, params, 0.0)
        sources.append(Source(kind="station", id=sid, name=net.names[sid], lat=row["lat"], lon=row["lon"], home=sid,
                              demand=d[sl].copy(), candidates=cands, considered=considered, dest_mix=mix))
    return Problem(
        mode="station", service_date=wf.service_date, scenario=wf.scenario, slot0=slot0, ts=wf.ts[sl], station_ids=ids,
        base=base, cap=cap_full[:, sl].copy(), headway=cap.headway_min[cap_pos][:, sl].copy(), max_occ=cap.max_occ[cap_pos].copy(),
        q0=q0, group_specs=_group_specs(net, cap, ids, sl), sources=sources, params=params,
        capacity_basis={s: cap.basis[s] for s in ids}, event=event_info,
        forecast=dict(weather_source=wf.weather_source, model_version=wf.model_version, scenario=wf.scenario))
