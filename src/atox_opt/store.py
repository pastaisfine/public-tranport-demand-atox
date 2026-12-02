"""Persistence and the human approval workflow (PRD 4.5E, PRD 8 safety, FR-13, FR-14, FR-15).

A run is stored in `optimization_runs`; each redirected route becomes a `recommendations` row (status
`proposed`) with its per-slot `allocations` (status `planned`). People approve or reject recommendations,
then simulate: only approved allocations are applied (marked `simulated`) and the evaluator returns the
after-state. Every action writes `operations_log`. Nothing here controls real passengers.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict
from datetime import date, datetime, timedelta

import numpy as np
import psycopg
from psycopg.types.json import Jsonb

from atox_opt import config as C
from atox_opt import plan as PL
from atox_opt.evaluate import Group
from atox_opt.problem import Candidate, GroupSpec, Params, Problem, Source
from atox_opt.walks import Walk

log = logging.getLogger("atox.opt.store")


class NotFound(LookupError):
    pass


class Conflict(RuntimeError):
    pass


def _connect() -> psycopg.Connection:
    from atox_data.load.db import connect
    return connect()


# ----------------------------------------------------------------------------- walking paths

def load_walks(conn: psycopg.Connection | None = None) -> int:
    doc = json.loads(C.WALKS_PATH.read_text())
    meta = doc["meta"]
    rows = []
    for p in doc["paths"]:
        a, b = p["from_id"], p["to_id"]
        rows.append((p["from_kind"], a, b, p["straight_m"], p["distance_m"], p["duration_s"], p["reachable"],
                     Jsonb(p["geometry"]) if p["geometry"] else None, p["snap_from_m"], p["snap_to_m"],
                     f"{meta['source']} ({meta['osrm_url']}); {meta['credit']}", meta["fetched_at"]))
    own = conn is None
    conn = conn or _connect()
    try:
        with conn.cursor() as cur:
            cur.executemany(
                """insert into public.walking_paths (from_kind, from_id, to_station_id, straight_m, distance_m, duration_s,
                                                     reachable, geometry, snap_from_m, snap_to_m, source, fetched_at)
                   values (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                   on conflict (from_kind, from_id, to_station_id) do update set
                     straight_m = excluded.straight_m, distance_m = excluded.distance_m, duration_s = excluded.duration_s,
                     reachable = excluded.reachable, geometry = excluded.geometry, snap_from_m = excluded.snap_from_m,
                     snap_to_m = excluded.snap_to_m, source = excluded.source, fetched_at = excluded.fetched_at""", rows)
        conn.commit()
    finally:
        if own:
            conn.close()
    return len(rows)


# ----------------------------------------------------------------------------- problem (de)serialisation

def problem_to_json(p: Problem) -> dict:
    return dict(
        mode=p.mode, service_date=str(p.service_date), scenario=p.scenario, slot0=p.slot0,
        ts=[t.isoformat() for t in p.ts], station_ids=p.station_ids, base=p.base.tolist(), cap=p.cap.tolist(),
        headway=p.headway.tolist(), max_occ=p.max_occ.tolist(), q0=p.q0.tolist(),
        groups=[dict(key=g.key, members=g.members, services=g.services.tolist(), vehicle_capacity=g.vehicle_capacity)
                for g in p.group_specs],
        params=asdict(p.params), capacity_basis=p.capacity_basis,
        sources=[dict(kind=s.kind, id=s.id, name=s.name, lat=s.lat, lon=s.lon, home=s.home, demand=s.demand.tolist(),
                      dest_mix=s.dest_mix,
                      candidates=[dict(station_id=c.station_id, walk_m=c.walk_m, walk_min=c.walk_min, lag_min=c.lag_min,
                                       extra_ride_min=c.extra_ride_min, is_home=c.is_home, basis=c.walk.basis)
                                  for c in s.candidates]) for s in p.sources])


def problem_from_json(d: dict) -> Problem:
    params = Params(**{**d["params"], "closed_stations": tuple(d["params"]["closed_stations"])})
    sources = []
    for s in d["sources"]:
        cands = [Candidate(station_id=c["station_id"], walk=Walk("station", s["id"], c["station_id"], 0.0, c["walk_m"],
                                                                   c["basis"], None),
                           walk_m=c["walk_m"], walk_min=c["walk_min"], lag_min=c["lag_min"],
                           extra_ride_min=c["extra_ride_min"], is_home=c["is_home"]) for c in s["candidates"]]
        sources.append(Source(kind=s["kind"], id=s["id"], name=s["name"], lat=s["lat"], lon=s["lon"], home=s["home"],
                              demand=np.array(s["demand"]), candidates=cands, considered=[], dest_mix=s["dest_mix"]))
    return Problem(
        mode=d["mode"], service_date=date.fromisoformat(d["service_date"]), scenario=d["scenario"], slot0=d["slot0"],
        ts=[datetime.fromisoformat(t) for t in d["ts"]], station_ids=d["station_ids"], base=np.array(d["base"]),
        cap=np.array(d["cap"]), headway=np.array(d["headway"]), max_occ=np.array(d["max_occ"]), q0=np.array(d["q0"]),
        group_specs=[GroupSpec(g["key"], g["members"], np.array(g["services"]), g["vehicle_capacity"]) for g in d["groups"]],
        sources=sources, params=params, capacity_basis=d["capacity_basis"], event=None, forecast={})


# ----------------------------------------------------------------------------- runs

def save_run(plan: dict, problem: Problem | None, request: dict, conn: psycopg.Connection | None = None) -> dict:
    """Store a plan. Returns the plan with run_id, created_at, recommendation ids and statuses filled in."""
    own = conn is None
    conn = conn or _connect()
    try:
        with conn.cursor() as cur:
            event_id = (plan.get("event") or {}).get("event_id")
            homes = [s["source"]["home_station_id"] for s in plan["sources"]]
            if event_id is not None:
                cur.execute("update public.recommendations set status = 'expired' where status = 'proposed' "
                            "and source_layer = 'optimization' and run_id is not null and event_id = %s", (event_id,))
            elif homes:
                cur.execute("update public.recommendations set status = 'expired' where status = 'proposed' "
                            "and source_layer = 'optimization' and run_id is not null and event_id is null "
                            "and congested_station_id = any(%s)", (homes,))
            cur.execute(
                "insert into public.optimization_runs (mode, event_id, parameters, status, model_version, result) "
                "values (%s, %s, %s, %s, %s, '{}') returning run_id, created_at",
                (plan["mode"], event_id, Jsonb(request), plan["status"], plan["forecast"].get("model_version")
                 if plan.get("forecast") else None))
            run_id, created_at = cur.fetchone()
            red = plan["kpis"]["reduction"] if plan.get("kpis") else {}
            for src in plan["sources"]:
                home = src["source"]["home_station_id"]
                for r in src["routes"]:
                    if r["role"] != "alternative" or r["total_passengers"] <= 0:
                        continue
                    start = datetime.fromisoformat(r["first_slot_ts"])
                    end = datetime.fromisoformat(r["last_slot_ts"]) + timedelta(minutes=C.SLOT_MINUTES)
                    cur.execute(
                        """insert into public.recommendations
                             (event_id, congested_station_id, alternative_station_id, route_id, window_start, window_end,
                              suggested_passengers, expected_congestion_reduction_pct, est_wait_min, est_walk_m,
                              capacity_utilization, reason, assumptions, source_layer, status, run_id)
                           values (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,'optimization','proposed',%s)
                           returning recommendation_id""",
                        (event_id, home, r["station"]["id"], r["station"]["line_id"], start, end, r["total_passengers"],
                         red.get("peak_total_queue_pct"), r["est_wait_min"], r["walk_m"], r["peak_load_ratio_after"],
                         r["reason"], Jsonb(dict(assumptions=plan["assumptions"], parameters=plan["parameters"],
                                                 route_label=r["label"], walk_basis=r["walk_basis"])), run_id))
                    rec_id = cur.fetchone()[0]
                    r["recommendation_id"], r["status"] = rec_id, "proposed"
                    slots = plan["window"]["slots"]
                    cur.executemany(
                        "insert into public.allocations (recommendation_id, from_station_id, to_station_id, route_id, slot_ts, "
                        "passengers, status) values (%s,%s,%s,%s,%s,%s,'planned')",
                        [(rec_id, home, r["station"]["id"], r["station"]["line_id"], slots[i]["ts"], n)
                         for i, n in enumerate(r["passengers_per_slot"]) if n > 0])
            plan["run_id"], plan["created_at"] = run_id, created_at.isoformat()
            stored = dict(plan)
            if problem is not None:
                stored["_eval"] = problem_to_json(problem)
            cur.execute("update public.optimization_runs set result = %s where run_id = %s", (Jsonb(stored), run_id))
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        if own:
            conn.close()
    return plan


def _with_statuses(cur, plan: dict, run_id: int) -> dict:
    cur.execute("select recommendation_id, status from public.recommendations where run_id = %s", (run_id,))
    status = dict(cur.fetchall())
    for src in plan.get("sources", []):
        for r in src["routes"]:
            if r.get("recommendation_id") in status:
                r["status"] = status[r["recommendation_id"]]
    return plan


def get_run(run_id: int, conn: psycopg.Connection | None = None) -> dict:
    own = conn is None
    conn = conn or _connect()
    try:
        with conn.cursor() as cur:
            cur.execute("select result, created_at from public.optimization_runs where run_id = %s", (run_id,))
            row = cur.fetchone()
            if row is None:
                raise NotFound(f"run {run_id} not found")
            plan, created = row
            plan.pop("_eval", None)
            plan["run_id"], plan["created_at"] = run_id, created.isoformat()
            return _with_statuses(cur, plan, run_id)
    finally:
        if own:
            conn.close()


def list_runs(event_id: int | None = None, mode: str | None = None, limit: int = 50,
              conn: psycopg.Connection | None = None) -> list[dict]:
    own = conn is None
    conn = conn or _connect()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """select run_id, created_at, mode, event_id, status, model_version,
                          (result #>> '{kpis,diverted}')::int, (result #>> '{kpis,crowd}')::int,
                          (result #>> '{kpis,reduction,peak_total_queue_pct}')::float,
                          (result #>> '{kpis,reduction,crowd_avg_wait_pct}')::float,
                          (select count(*) from public.recommendations r where r.run_id = o.run_id)
                   from public.optimization_runs o
                   where (%s::int is null or event_id = %s) and (%s::text is null or mode = %s)
                   order by run_id desc limit %s""", (event_id, event_id, mode, mode, limit))
            return [dict(run_id=r[0], created_at=r[1].isoformat(), mode=r[2], event_id=r[3], status=r[4], model_version=r[5],
                         diverted=r[6], crowd=r[7], peak_total_queue_reduction_pct=r[8], crowd_avg_wait_reduction_pct=r[9],
                         recommendations=r[10]) for r in cur.fetchall()]
    finally:
        if own:
            conn.close()


# ----------------------------------------------------------------------------- approval workflow

def decide(recommendation_id: int, action: str, actor: str, comment: str | None,
           conn: psycopg.Connection | None = None) -> dict:
    """Approve or reject a proposed recommendation. One operations_log row per call."""
    if action not in ("approve", "reject"):
        raise ValueError(action)
    own = conn is None
    conn = conn or _connect()
    new = "approved" if action == "approve" else "rejected"
    try:
        with conn.cursor() as cur:
            cur.execute("select status, run_id from public.recommendations where recommendation_id = %s for update",
                        (recommendation_id,))
            row = cur.fetchone()
            if row is None:
                raise NotFound(f"recommendation {recommendation_id} not found")
            if row[0] != "proposed":
                raise Conflict(f"recommendation {recommendation_id} is '{row[0]}'; only 'proposed' recommendations can be {new}")
            cur.execute("update public.recommendations set status = %s where recommendation_id = %s", (new, recommendation_id))
            cur.execute("insert into public.operations_log (actor, action, recommendation_id, details) values (%s,%s,%s,%s) "
                        "returning log_id, ts", (actor, action, recommendation_id, Jsonb(dict(comment=comment, run_id=row[1]))))
            log_id, ts = cur.fetchone()
        conn.commit()
        return dict(recommendation_id=recommendation_id, status=new, run_id=row[1], log_id=log_id, ts=ts.isoformat(), actor=actor)
    except Exception:
        conn.rollback()
        raise
    finally:
        if own:
            conn.close()


def simulate_run(run_id: int, actor: str, conn: psycopg.Connection | None = None) -> dict:
    """Apply only the approved recommendations to the stored run and return the evaluator's after-state."""
    own = conn is None
    conn = conn or _connect()
    try:
        with conn.cursor() as cur:
            cur.execute("select result, status from public.optimization_runs where run_id = %s for update", (run_id,))
            row = cur.fetchone()
            if row is None:
                raise NotFound(f"run {run_id} not found")
            result, run_status = row
            if run_status != "optimal" or "_eval" not in result:
                raise Conflict(f"run {run_id} has status '{run_status}' and no recommendations to simulate")
            cur.execute("select recommendation_id, congested_station_id, alternative_station_id from public.recommendations "
                        "where run_id = %s and status = 'approved' order by recommendation_id", (run_id,))
            approved = cur.fetchall()
            if not approved:
                raise Conflict(f"run {run_id} has no approved recommendation; approve at least one first")
            rec_ids = [a[0] for a in approved]
            cur.execute("select count(*) from public.allocations where recommendation_id = any(%s) and status = 'simulated'",
                        (rec_ids,))
            if cur.fetchone()[0]:
                raise Conflict(f"run {run_id} was already simulated")
            problem = problem_from_json(result["_eval"])
            after = _simulate_approved(problem, result, {(a[1], a[2]) for a in approved})
            cur.execute("update public.allocations set status = 'simulated' where recommendation_id = any(%s) and status = 'planned'",
                        (rec_ids,))
            logs = []
            for rid, home, alt in approved:
                cur.execute("insert into public.operations_log (actor, action, recommendation_id, details) values "
                            "(%s,'initiate_diversion',%s,%s) returning log_id", (actor, rid, Jsonb(dict(
                                run_id=run_id, from_station_id=home, to_station_id=alt, simulated=True,
                                kpis_after=after["kpis"]["after"]))))
                logs.append(cur.fetchone()[0])
            plan = {k: v for k, v in result.items() if k != "_eval"}
            _with_statuses(cur, plan, run_id)
        conn.commit()
        after.update(run_id=run_id, approved_recommendations=rec_ids, log_ids=logs, actor=actor)
        return after
    except Exception:
        conn.rollback()
        raise
    finally:
        if own:
            conn.close()


def _simulate_approved(problem: Problem, result: dict, approved_pairs: set[tuple[str, str]]) -> dict:
    """After-state when only approved (source home, alternative) routes are applied; every other passenger
    stays at the home station."""
    alloc = []
    for si, s in enumerate(problem.sources):
        home_j = problem.pos(s.home)
        demand = np.round(s.demand).astype(np.int64)
        routes = {r["station"]["id"]: r for r in result["sources"][si]["routes"]}
        per = {}
        away = np.zeros(problem.h, dtype=np.int64)
        for c in s.candidates:
            if c.is_home:
                continue
            if (s.home, c.station_id) in approved_pairs:
                x = np.array(routes[c.station_id]["passengers_per_slot"], dtype=np.int64)
                per[problem.pos(c.station_id)] = x
                away += x
        per[home_j] = demand - away
        alloc.append(per)
    sim, k_after, crowd_after = PL.evaluate_allocation(problem, alloc)
    # Re-evaluate "before" (everyone at the nearest station) at full precision, so percentages match the plan's.
    home_only = [{problem.pos(s.home): np.round(s.demand).astype(np.int64)} for s in problem.sources]
    _, k_before_obj, crowd_before = PL.evaluate_allocation(problem, home_only)
    k_before = result["kpis"]["before"]
    ts = problem.ts
    ka = PL._kpi_dict(k_after, crowd_after, ts)
    gain = PL._minutes_between(k_before.get("clears_at"), ka["clears_at"])
    red = dict(
        peak_queue_pct=PL._pct(k_before_obj.peak_queue, k_after.peak_queue),
        peak_total_queue_pct=PL._pct(k_before_obj.peak_total_queue, k_after.peak_total_queue),
        queue_person_minutes_pct=PL._pct(k_before_obj.queue_person_minutes, k_after.queue_person_minutes),
        crowd_avg_wait_pct=PL._pct(crowd_before["avg_wait_min"], crowd_after["avg_wait_min"]),
        crowd_avg_total_delay_pct=PL._pct(crowd_before["avg_total_delay_min"], crowd_after["avg_total_delay_min"]),
        max_load_ratio_pct=PL._pct(k_before_obj.max_load_ratio, k_after.max_load_ratio),
        clears_minutes_earlier=PL._num(gain, 0))
    stations = []
    by_id = {s["id"]: s for s in result["stations"]}
    for j, sid in enumerate(problem.station_ids):
        b = by_id[sid]
        stations.append(dict(id=sid, name=b["name"], line_id=b["line_id"], line_color=b["line_color"], lat=b["lat"], lon=b["lon"],
                             capacity=b["capacity"], arrivals_before=b["arrivals_before"],
                             arrivals_after=PL._arr(sim.arrivals[j]), queue_before=b["queue_before"],
                             queue_after=PL._arr(sim.queue[j]), load_ratio_before=b["load_ratio_before"],
                             load_ratio_after=PL._arr(sim.load_ratio[j], 2), utilisation_after=PL._arr(sim.utilisation[j], 2)))
    diverted = int(sum(int(x.sum()) for si, per in enumerate(alloc) for j, x in per.items()
                       if j != problem.pos(problem.sources[si].home)))
    return dict(simulation_based=True, status="simulated", window=result["window"],
                kpis=dict(before=k_before, after=ka, reduction=red, diverted=diverted, crowd=result["kpis"]["crowd"]),
                stations=stations, notes=["Only approved recommendations were applied. This is a simulation: no real passenger "
                                          "is redirected (PRD 8)."])


def run_log(run_id: int, conn: psycopg.Connection | None = None) -> list[dict]:
    own = conn is None
    conn = conn or _connect()
    try:
        with conn.cursor() as cur:
            cur.execute("select 1 from public.optimization_runs where run_id = %s", (run_id,))
            if cur.fetchone() is None:
                raise NotFound(f"run {run_id} not found")
            cur.execute(
                """select l.log_id, l.ts, l.actor, l.action, l.recommendation_id, l.details, r.alternative_station_id
                   from public.operations_log l join public.recommendations r using (recommendation_id)
                   where r.run_id = %s order by l.log_id""", (run_id,))
            return [dict(log_id=r[0], ts=r[1].isoformat(), actor=r[2], action=r[3], recommendation_id=r[4], details=r[5],
                         alternative_station_id=r[6]) for r in cur.fetchall()]
    finally:
        if own:
            conn.close()
