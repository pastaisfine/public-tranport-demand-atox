"""Orchestration used by the API and the command line: forecast -> problem -> plan."""

from __future__ import annotations

from datetime import datetime

from atox_ml.live import Forecaster
from atox_ml.window import EventOverride
from atox_opt import config as C
from atox_opt import detect as D
from atox_opt import plan as PL
from atox_opt import problem as P
from atox_opt.network import Network


def params_dict(p: P.Params) -> dict:
    return dict(max_walk_m=p.max_walk_m, walk_speed_mps=p.walk_speed_mps, max_divert_share=p.max_divert_share,
                closed_stations=list(p.closed_stations), line_pool_share=p.line_pool_share, threshold=p.threshold)


def blocked_plan(mode: str, status: str, message: str, params: P.Params, event: dict | None = None,
                 forecast: dict | None = None) -> dict:
    """A plan without routes: the optimizer refuses to recommend (PRD 8) or has nothing to do."""
    return dict(mode=mode, status=status, simulation_based=True, notes=[message], forecast=forecast, event=event,
                parameters=params_dict(params), window=None, sources=[], stations=[], kpis=None, solver=None,
                sensitivity=None, assumptions=[dict(key="simulation_based", text="All figures are simulation-based.")],
                osm_credit=C.OSM_CREDIT, map=None)


def _local(ts: datetime | None) -> datetime | None:
    if ts is None:
        return None
    return ts.replace(tzinfo=C.TZ) if ts.tzinfo is None else ts.astimezone(C.TZ)


def make_event_plan(fc: Forecaster, net: Network, event_id: int, attendance: int | None, end_time: datetime | None,
                    params: P.Params, include_sensitivity: bool = True) -> tuple[dict, P.Problem | None]:
    params.validate()
    end_ts = _local(end_time)
    ev = P.effective_event(net, event_id, attendance, end_ts)
    scenario = "demo" if ev["role"] == "demo" else "historical"
    override = EventOverride(event_id, attendance, end_ts) if (attendance is not None or end_ts is not None) else None
    wf = fc.forecast_window(ev["event_date"], 0, C.SLOTS_PER_DAY, scenario, override)
    ev_info = dict(event_id=int(ev["event_id"]), name=ev["name"], venue=ev["venue"], venue_key=ev["venue_key"], lat=ev["lat"],
                   lon=ev["lon"], attendance=int(ev["attendance_filled"]) if ev["attendance_filled"] is not None else None,
                   start_ts=ev["start_ts"].isoformat(), end_ts=ev["end_ts"].isoformat(), role=ev["role"],
                   overrides_applied=wf.overrides_applied)
    forecast = dict(weather_source=wf.weather_source, model_version=wf.model_version, scenario=scenario)
    try:
        problem = P.build_event_problem(net, wf, ev, params)
    except P.PlanBlocked as e:
        return blocked_plan("event", e.status, e.message, params, ev_info, forecast), None
    return PL.build_plan(net, problem, include_sensitivity), problem


def make_station_plan(fc: Forecaster, net: Network, station_ids: list[str] | None, at: datetime | None, scenario: str,
                      params: P.Params, now: datetime, include_sensitivity: bool = False) -> tuple[dict, P.Problem | None]:
    params.validate()
    when = _local(at) or D.default_at(net, scenario, now)
    for s in station_ids or []:
        if s not in net.rows:
            raise KeyError(f"unknown station_id '{s}'. Optimization covers the 142 rail and BRT stations.")
    scan = D.scan(fc, net, when, scenario, params, with_proposals=False)
    sources = sorted(station_ids) if station_ids else scan.overloaded
    forecast = dict(weather_source=scan.wf.weather_source, model_version=scan.wf.model_version, scenario=scenario)
    if not sources:
        return blocked_plan("station", "no_action_needed", "No station is overloaded in the next five 15-minute slots.",
                            params, None, forecast), None
    from atox_ml import features as F
    _, slot = F.service_slot_of(when)
    try:
        problem = P.build_station_problem(net, scan.wf, sources, params, slot)
    except P.PlanBlocked as e:
        return blocked_plan("station", e.status, e.message, params, None, forecast), None
    return PL.build_plan(net, problem, include_sensitivity), problem
