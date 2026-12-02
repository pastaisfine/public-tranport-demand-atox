"""FastAPI router for the optimization layer (PRD 4.3) and the approval workflow (PRD 4.5E, PRD 8).

Mounted under /optimization by `atox_ml.api.create_app`, so the dashboard has one base URL. All results are
simulation-based and nothing here redirects real passengers: a recommendation only becomes a simulated
diversion after a person approves it.
"""

from __future__ import annotations

import logging
from contextlib import contextmanager
from datetime import datetime
from typing import Callable, Literal

import psycopg
from fastapi import APIRouter, HTTPException, Query

from atox_opt import config as C
from atox_opt import detect as D
from atox_opt import problem as P
from atox_opt import schemas as S
from atox_opt import service as SV
from atox_opt import store
from atox_opt.network import load_network

log = logging.getLogger("atox.opt.api")


@contextmanager
def _errors():
    """Map domain errors to HTTP status codes."""
    try:
        yield
    except store.NotFound as e:
        raise HTTPException(404, str(e)) from e
    except store.Conflict as e:
        raise HTTPException(409, str(e)) from e
    except KeyError as e:
        raise HTTPException(404, str(e.args[0]) if e.args else "not found") from e
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
    except psycopg.OperationalError as e:
        raise HTTPException(503, f"database not reachable: {e}") from e
    except FileNotFoundError as e:
        raise HTTPException(503, str(e)) from e


def build_router(get_service: Callable[[], object]) -> APIRouter:
    """`get_service()` returns the live service (with `.forecaster` and `.clock`) or raises HTTP 503."""
    router = APIRouter(prefix="/optimization", tags=["optimization"])

    def params_of(req) -> P.Params:
        return P.Params(max_walk_m=req.max_walk_m, walk_speed_mps=req.walk_speed_mps, max_divert_share=req.max_divert_share,
                        closed_stations=tuple(req.closed_stations), line_pool_share=req.line_pool_share)

    @router.get(
        "/congestion", response_model=S.Scan, summary="Congestion scan of all stations, with proposed plans",
        responses={422: {"description": "invalid parameter, or `at` is not on the demo date for scenario=demo"},
                   503: {"description": "model not loaded"}})
    def congestion(
        at: datetime | None = Query(None, description="Time to judge, ISO 8601 with offset. Default: now "
                                                      "(scenario=demo: 22:45 on the demo date, 15 minutes after the show ends)."),
        scenario: Literal["historical", "demo"] = Query("historical", description="`demo` is the synthetic 85,000-person concert on 2026-11-30."),
        line_id: str | None = Query(None, description="Only stations of this line: AG, PH, KJ, KGL, PYL or BRT."),
        station_id: str | None = Query(None, description="Only this station."),
        threshold: float = Query(C.CONGESTION_THRESHOLD_DEFAULT, ge=0.3, le=1.0, description="Load ratio at which a station becomes `warning`."),
        max_walk_m: float = Query(C.MAX_WALK_M_DEFAULT, gt=0, le=C.MAX_WALK_LIMIT_M),
        walk_speed_mps: float = Query(C.WALK_SPEED_MPS_DEFAULT, ge=0.2, le=2.0),
        max_divert_share: float = Query(C.MAX_DIVERT_SHARE_DEFAULT, ge=0, le=1),
        line_pool_share: float = Query(C.LINE_POOL_SHARE_DEFAULT, ge=0.3, le=1.0),
        closed_stations: list[str] = Query([], description="Repeat the parameter for several stations."),
        proposals: bool = Query(True, description="Include an in-memory plan for each cluster of overloaded stations (not stored)."),
    ):
        """Status of every rail and BRT station for the next five 15-minute slots, from the ML forecast and the queue model.

        `ok` / `warning` / `overloaded` / `forecast_failed`. A failed forecast never produces a proposal (PRD 8).
        Proposals are computed on demand and **not stored**; create a run (`POST /optimization/runs`) to store one.
        """
        svc = get_service()
        net = load_network()
        params = P.Params(max_walk_m=max_walk_m, walk_speed_mps=walk_speed_mps, max_divert_share=max_divert_share,
                          closed_stations=tuple(closed_stations), line_pool_share=line_pool_share, threshold=threshold)
        with _errors():
            if station_id and station_id not in net.rows:
                raise KeyError(f"unknown station_id '{station_id}'. Optimization covers the 142 rail and BRT stations.")
            if line_id and line_id not in net.lines:
                raise KeyError(f"unknown line_id '{line_id}'. Valid: {sorted(net.lines)}")
            when = at or D.default_at(net, scenario, svc.clock())
            return D.scan(svc.forecaster, net, when, scenario, params, line_id, station_id, proposals).payload

    @router.post(
        "/runs", response_model=S.Plan, summary="Create an optimization run (recommended alternative routes)",
        responses={404: {"description": "unknown event or station"}, 422: {"description": "invalid parameters"},
                   503: {"description": "model not loaded"}})
    def create_run(req: S.RunRequest = S.RunRequest()):
        """Solve the passenger redistribution and, by default, store the plan.

        **Event mode** (default): `{}` plans the demo concert (event 100). The crowd is the concert part of the ML forecast at
        the nearest station. **Station mode**: plans for stations whose forecast exceeds capacity at `at`.

        The result lists Route A (the nearest station) and alternatives with the passengers sent per 15-minute slot, walking
        distance, estimated wait, utilisation, reason, before/after KPIs and a map layer. Stored recommendations start as
        `proposed`; nothing is applied until a person approves and simulates them.
        """
        svc = get_service()
        net = load_network()
        params = params_of(req)
        with _errors():
            if req.mode == "event":
                if req.event_id is None:
                    raise ValueError("event mode needs event_id")
                plan, problem = SV.make_event_plan(svc.forecaster, net, req.event_id, req.attendance, req.end_time, params)
            else:
                plan, problem = SV.make_station_plan(svc.forecaster, net, req.station_ids, req.at, req.scenario or "historical",
                                                     params, svc.clock())
        plan["persisted"], plan["persist_error"] = False, None
        if req.persist:
            try:
                plan = store.save_run(plan, problem, req.model_dump(mode="json"))
                plan["persisted"] = True
            except Exception as e:  # noqa: BLE001 - a plan is still useful when the database is down
                log.exception("could not store the run")
                plan["persist_error"] = f"{type(e).__name__}: {e}"
        return plan

    @router.get("/runs", response_model=list[S.RunSummary], summary="List stored runs, newest first")
    def list_runs(event_id: int | None = Query(None), mode: Literal["event", "station"] | None = Query(None),
                  limit: int = Query(50, ge=1, le=200)):
        with _errors():
            return store.list_runs(event_id, mode, limit)

    @router.get("/runs/{run_id}", response_model=S.Plan, summary="One stored run, with current recommendation statuses",
                responses={404: {"description": "run not found"}})
    def get_run(run_id: int):
        with _errors():
            plan = store.get_run(run_id)
            plan["persisted"] = True
            return plan

    @router.post("/recommendations/{recommendation_id}/approve", response_model=S.Decision,
                 summary="Approve a proposed recommendation",
                 responses={404: {"description": "unknown recommendation"}, 409: {"description": "not in status `proposed`"}})
    def approve(recommendation_id: int, body: S.DecisionRequest):
        """Human approval (PRD 8). Writes `operations_log`. Does not move any passenger: call `simulate` for that."""
        with _errors():
            return store.decide(recommendation_id, "approve", body.actor, body.comment)

    @router.post("/recommendations/{recommendation_id}/reject", response_model=S.Decision,
                 summary="Reject a proposed recommendation",
                 responses={404: {"description": "unknown recommendation"}, 409: {"description": "not in status `proposed`"}})
    def reject(recommendation_id: int, body: S.DecisionRequest):
        with _errors():
            return store.decide(recommendation_id, "reject", body.actor, body.comment)

    @router.post("/runs/{run_id}/simulate", response_model=S.Simulation, summary="Simulate the approved diversions",
                 responses={404: {"description": "run not found"},
                            409: {"description": "nothing approved, run has no recommendations, or already simulated"}})
    def simulate(run_id: int, body: S.SimulateRequest):
        """Apply **only the approved** recommendations in the queue model and return the after-state (queues, load ratio,
        KPIs against the before case). Allocations become `simulated`. This is a simulation (PRD 5.2 steps 7 to 9)."""
        with _errors():
            return store.simulate_run(run_id, body.actor)

    @router.get("/runs/{run_id}/log", response_model=list[S.LogEntry], summary="Approval and simulation history of a run (FR-15)",
                responses={404: {"description": "run not found"}})
    def run_log(run_id: int):
        with _errors():
            return store.run_log(run_id)

    return router
