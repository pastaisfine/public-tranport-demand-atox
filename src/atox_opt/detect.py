"""Congestion detection and the network scan (PRD 4.3 item 3, FR-07, PRD 4.5C).

For every one of the 142 stations the forecast of the whole service day is run through the queue evaluator
(queues carry over from earlier slots). A station is judged over the requested window of five slots:

    ok               load ratio below the threshold (default 0.9)
    warning          load ratio between the threshold and 1.0
    overloaded       load ratio above 1.0: more people want to board than the trains can take
    forecast_failed  the forecast is not usable; this never triggers a proposal (PRD 8)

Load ratio = (people already waiting + people arriving) / boarding capacity, per 15-minute slot.
Overloaded stations whose walking neighbourhoods overlap are planned together as one cluster, so two
overloaded stations never count the same spare room twice.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np
import polars as pl

from atox_ml import features as F
from atox_ml.live import Forecaster
from atox_ml.window import WindowForecast
from atox_opt import config as C
from atox_opt import plan as PL
from atox_opt import problem as P
from atox_opt.evaluate import NO_CAPACITY, simulate
from atox_opt.network import Network

NS = C.SLOTS_PER_DAY
WINDOW_SLOTS = 5


@dataclass
class ScanResult:
    payload: dict
    wf: WindowForecast
    overloaded: list[str]


def _status(failed: bool, ratio_max: float, thr: float) -> str:
    if failed:
        return "forecast_failed"
    if ratio_max > 1.0 + C.EPS:
        return "overloaded"
    if ratio_max >= thr:
        return "warning"
    return "ok"


def default_at(net: Network, scenario: str, now: datetime) -> datetime:
    """Without `at`: the real clock, or for the demo scenario 15 minutes after the demo show ends."""
    if scenario == "demo":
        ev = net.events.filter(pl.col("role") == "demo")
        return ev["end_ts"][0] + timedelta(minutes=15)
    return now


def clusters(net: Network, over: list[str], params: P.Params, cap) -> list[list[str]]:
    """Group overloaded stations whose candidate sets overlap (or that are candidates of each other)."""
    nbr: dict[str, set[str]] = {}
    for sid in over:
        row = net.rows[sid]
        usable, _ = P._walk_candidates(net, "station", sid, (row["lat"], row["lon"]), params, cap,
                                       {s: "closed" for s in params.closed_stations})
        nbr[sid] = {s for s, _ in usable}
    parent = {s: s for s in over}

    def find(a: str) -> str:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a in over:
        for b in over:
            if a < b and (b in nbr[a] or a in nbr[b] or nbr[a] & nbr[b]):
                parent[find(a)] = find(b)
    groups: dict[str, list[str]] = {}
    for s in over:
        groups.setdefault(find(s), []).append(s)
    return sorted(sorted(g) for g in groups.values())


def scan(fc: Forecaster, net: Network, at: datetime, scenario: str, params: P.Params, line_id: str | None = None,
         station_id: str | None = None, with_proposals: bool = True) -> ScanResult:
    params.validate()
    at = at.replace(tzinfo=C.TZ) if at.tzinfo is None else at.astimezone(C.TZ)    # a naive time means Kuala Lumpur time
    service_date, slot = F.service_slot_of(at)
    wf = fc.forecast_window(service_date, 0, NS, scenario)
    ids = wf.station_ids
    cap = net.capacity_day(service_date, scenario, ids)
    arrivals = np.round(wf.entries)
    sim = simulate(arrivals, cap.cap, None, ())
    sl = slice(slot, min(NS, slot + WINDOW_SLOTS))
    n = sl.stop - sl.start
    failed_any = wf.failed[:, sl].any(axis=1)
    rows = []
    over: list[str] = []
    counts = {"ok": 0, "warning": 0, "overloaded": 0, "forecast_failed": 0}
    for i, sid in enumerate(ids):
        info = net.info(sid)
        if station_id and sid != station_id:
            continue
        if line_id and info["line_id"] != line_id:
            continue
        ratio = sim.load_ratio[i, sl]
        st = _status(bool(failed_any[i]), float(ratio.max()) if n else 0.0, params.threshold)
        if sid in params.closed_stations:
            st = "ok"
        counts[st] += 1
        if st == "overloaded":
            over.append(sid)
        rows.append(dict(
            **info, status=st, peak_load_ratio=None if st == "forecast_failed" else PL._num(ratio.max(), 2),
            peak_queue=PL._num(sim.queue[i, sl].max(), 0), in_service=bool(wf.in_service[i, sl].any()),
            entries=PL._arr(arrivals[i, sl]), capacity=PL._arr(cap.cap[i, sl]), queue=PL._arr(sim.queue[i, sl]),
            load_ratio=PL._arr(np.where(ratio >= NO_CAPACITY, np.nan, ratio), 2),
            forecast_failed=bool(failed_any[i])))
    rows.sort(key=lambda r: ({"overloaded": 0, "warning": 1, "forecast_failed": 2, "ok": 3}[r["status"]],
                             -(r["peak_load_ratio"] or 0)))
    proposals, notes = [], []
    if with_proposals and over:
        for group in clusters(net, over, params, cap):
            try:
                prob = P.build_station_problem(net, wf, group, params, slot)
                plan = PL.build_plan(net, prob, include_sensitivity=False)
                proposals.append(plan)
            except P.PlanBlocked as e:
                notes.append(dict(stations=group, status=e.status, message=e.message))
    payload = dict(
        generated_at=datetime.now(C.TZ).isoformat(), at=at.isoformat(), scenario=scenario, service_date=str(service_date),
        threshold=params.threshold, simulation_based=True,
        window=dict(slot_minutes=C.SLOT_MINUTES, slots=[dict(index=k, slot=slot + k, ts=wf.ts[slot + k].isoformat(),
                                                             label=wf.ts[slot + k].strftime("%H:%M")) for k in range(n)]),
        forecast=dict(weather_source=wf.weather_source, model_version=wf.model_version, scenario=scenario),
        summary=counts, stations=rows, proposals=proposals, proposal_notes=notes,
        notes=["Status is judged from the forecast through the queue model; no queue measurements exist.",
               "Stations with capacity_confidence 'low' (BRT) use a capacity that is below actual ridership; treat their "
               "status as indicative."], osm_credit=C.OSM_CREDIT)
    return ScanResult(payload, wf, over)
