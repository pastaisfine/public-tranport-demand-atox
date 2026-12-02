"""FastAPI service: live 15-minute demand and origin-destination forecasts (PRD 4.2).

Run:  uv run atox-ml serve        then open http://127.0.0.1:8000/docs

APScheduler refreshes the forecast at :00, :15, :30 and :45 (Asia/Kuala_Lumpur) and stores it in
the `predictions` table. `GET /live-demand` serves the cached forecast; if the cache belongs to an
earlier slot (for example the scheduler was delayed) the endpoint refreshes it first, so every call
returns the slot that contains the current clock time. Run with a single worker: each worker would
start its own scheduler.

The PRD 4.3 optimization router (`atox_opt.api`) is mounted on the same app under /optimization, so the
dashboard has one base URL and the optimizer reuses the loaded forecast model.
"""

from __future__ import annotations

import json
import logging
import os
import threading
from contextlib import asynccontextmanager
from datetime import datetime, timedelta
from typing import Callable

from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.cron import CronTrigger
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from atox_ml import config as C
from atox_ml import live, store
from atox_ml.live import Forecaster, Snapshot, StationForecast

log = logging.getLogger("atox.api")

NOTES = [
    "Forecasts, not measurements. The model is trained on a synthetic 15-minute reconstruction of daily "
    "ridership, so accuracy is simulation-based (evaluation_basis = simulation).",
    "Advisory only. Rows with is_failed = true carry no numbers and must never trigger a diversion; every "
    "diversion needs approval by authorised personnel.",
    "Origin-destination figures split each station's forecast entries by historical destination shares "
    "(synthetic OD flows) for the same day type, slot and event state.",
]


# ----------------------------------------------------------------------------- response models

class Destination(BaseModel):
    dest_id: str
    dest_name: str | None
    passengers: int = Field(description="Forecast passengers from this origin to this destination in the slot")
    share_of_origin: float | None = Field(description="passengers / predicted_entries of the origin")


class StationDemand(BaseModel):
    station_id: str
    name: str | None
    line_id: str
    mode: str
    in_service: bool = Field(description="False outside timetable hours; entries are then forecast as 0")
    event_window: bool = Field(description="Slot lies in the event window (4 h before the start to 90 min after the end)")
    is_failed: bool = Field(description="True if the forecast failed; numbers are null and must not be acted on")
    predicted_entries: int | None
    predicted_exits: int | None = Field(description="Null for 32 Putrajaya Line stations: the source has no exit data")
    top_destinations: list[Destination]
    other_passengers: int | None = Field(description="predicted_entries not covered by top_destinations")


class EventInfo(BaseModel):
    event_id: int
    name: str | None
    event_type: str | None
    attendance: int | None = Field(description="Published attendance, else the venue capacity")
    minutes_from_start: int
    minutes_from_end: int


class SlotDemand(BaseModel):
    target_ts: datetime = Field(description="Start of the 15-minute slot (Asia/Kuala_Lumpur)")
    horizon_min: int = Field(description="Minutes ahead of the current slot start (0 = current slot)")
    is_current: bool
    service_date: str = Field(description="Service day (04:00 to 04:00) the slot belongs to")
    slot: int = Field(description="Slot index within the service day: 0 = 04:00, 8 = 06:00, 80 = 00:00")
    day_type: str
    event: EventInfo | None
    total_predicted_entries: int | None
    stations: list[StationDemand]


class ModelInfo(BaseModel):
    name: str
    version: str
    evaluation_basis: str
    provenance: str


class LiveDemand(BaseModel):
    server_time: datetime
    generated_at: datetime = Field(description="When this forecast was computed")
    current_slot_start: datetime
    next_refresh_at: datetime | None
    stale: bool = Field(description="True if a refresh failed and an earlier slot is being served")
    last_error: str | None
    weather_source: str
    persisted_to_database: bool | None
    persist_error: str | None
    model: ModelInfo
    notes: list[str]
    slots: list[SlotDemand]


# ----------------------------------------------------------------------------- service

class LiveService:
    def __init__(self, forecaster: Forecaster | None, persist: Callable[[Snapshot], int] | None = store.persist,
                 clock: Callable[[], datetime] | None = None, fetch=None):
        self.forecaster = forecaster
        self.persist = persist
        self.clock = clock or (lambda: datetime.now(C.TZ))
        self.fetch = fetch
        self.snapshot: Snapshot | None = None
        self.last_error: str | None = None
        self.scheduler: BackgroundScheduler | None = None
        self._lock = threading.Lock()

    def refresh(self) -> Snapshot | None:
        """Forecast the slot containing the current time and store it. Never raises."""
        if self.forecaster is None:
            return None
        with self._lock:
            now = self.clock()
            try:
                kwargs = {"fetch": self.fetch} if self.fetch else {}
                snap = self.forecaster.forecast(now, **kwargs)
            except Exception as e:  # noqa: BLE001 - keep serving the last good forecast
                self.last_error = f"{type(e).__name__}: {e}"
                log.exception("forecast failed")
                self._persist_failure(now)
                return None
            self.last_error = None
            if self.persist:
                try:
                    self.persist(snap)
                    snap.persisted = True
                except Exception as e:  # noqa: BLE001 - serving must not depend on the database
                    snap.persisted, snap.persist_error = False, f"{type(e).__name__}: {e}"
                    log.exception("could not store predictions")
            self.snapshot = snap
            return snap

    def _persist_failure(self, now: datetime) -> None:
        """Record failed forecasts (null numbers, is_failed = true) so they are visible downstream (PRD 8)."""
        if not self.persist or self.forecaster is None:
            return
        try:
            start = live.floor_slot(now)
            b = self.forecaster.bundle
            rows = [StationForecast(s, start + timedelta(minutes=C.SLOT_MINUTES * h), h * C.SLOT_MINUTES,
                                    False, False, True, None, None)
                    for h in range(C.AHEAD_SLOTS + 1) for s in b.station_ids]
            self.persist(Snapshot(datetime.now(C.TZ), start, b.meta["model_name"], b.version, "none", [], rows))
        except Exception:  # noqa: BLE001
            log.exception("could not store failed-forecast markers")

    def current(self) -> tuple[Snapshot | None, bool]:
        """(snapshot, stale). Refreshes first if the cache is not for the slot containing now."""
        want = live.floor_slot(self.clock())
        if self.snapshot is None or self.snapshot.current_slot_start != want:
            self.refresh()
        snap = self.snapshot
        return snap, snap is None or snap.current_slot_start != want

    def next_refresh(self) -> datetime | None:
        if self.scheduler and self.scheduler.running:
            job = self.scheduler.get_job("refresh-forecast")
            return job.next_run_time if job else None
        return None

    def start_scheduler(self) -> None:
        self.scheduler = BackgroundScheduler(timezone=C.TZ_NAME)
        self.scheduler.add_job(self.refresh, CronTrigger(minute="0,15,30,45", second=2, timezone=C.TZ_NAME),
                               id="refresh-forecast", max_instances=1, coalesce=True, misfire_grace_time=120)
        self.scheduler.start()

    def stop(self) -> None:
        if self.scheduler and self.scheduler.running:
            self.scheduler.shutdown(wait=False)


def build_response(svc: LiveService, snap: Snapshot, stale: bool, station_id: str | None, line_id: str | None,
                   top_n: int, n_slots: int) -> LiveDemand:
    ref = svc.forecaster.ref
    meta = {r["station_id"]: r for r in ref.stations.iter_rows(named=True)}
    by_slot: dict[int, list[StationForecast]] = {}
    for r in snap.rows:
        m = meta[r.station_id]
        if station_id and r.station_id != station_id:
            continue
        if line_id and m["line_id"] != line_id:
            continue
        by_slot.setdefault(r.horizon_min, []).append(r)
    slots = []
    for s in snap.slots[:n_slots]:
        stations = []
        for r in by_slot.get(s.horizon_min, []):
            m = meta[r.station_id]
            dest = r.od[:top_n]
            ents = r.entries
            stations.append(StationDemand(
                station_id=r.station_id, name=m["name"], line_id=m["line_id"], mode=m["mode"],
                in_service=r.in_service, event_window=r.event_indicator, is_failed=r.is_failed,
                predicted_entries=ents, predicted_exits=r.exits,
                top_destinations=[Destination(dest_id=d, dest_name=ref.names.get(d), passengers=p,
                                              share_of_origin=round(p / ents, 4) if ents else None)
                                  for d, p in dest],
                other_passengers=None if ents is None else max(0, ents - sum(p for _, p in dest))))
        total = None if any(x.is_failed for x in stations) else sum(x.predicted_entries or 0 for x in stations)
        slots.append(SlotDemand(
            target_ts=s.target_ts, horizon_min=s.horizon_min, is_current=s.horizon_min == 0,
            service_date=s.service_date, slot=s.slot, day_type=s.day_type,
            event=EventInfo(**s.event) if s.event else None, total_predicted_entries=total, stations=stations))
    notes = list(NOTES)
    if snap.weather_source != "open-meteo-forecast":
        notes.append(f"Weather source is '{snap.weather_source}': the Open-Meteo forecast was unavailable for some or all "
                     "hours, so typical values from the 2026 archive were used.")
    if any(not r.in_service for r in snap.rows if r.horizon_min == 0):
        notes.append("Outside service hours some stations have in_service = false and 0 forecast entries. "
                     "Exits can still be non-zero shortly after the last trains.")
    return LiveDemand(
        server_time=svc.clock(), generated_at=snap.generated_at, current_slot_start=snap.current_slot_start,
        next_refresh_at=svc.next_refresh(), stale=stale, last_error=svc.last_error,
        weather_source=snap.weather_source, persisted_to_database=snap.persisted, persist_error=snap.persist_error,
        model=ModelInfo(name=snap.model_name, version=snap.model_version, evaluation_basis=C.EVALUATION_BASIS,
                        provenance=C.PROVENANCE),
        notes=notes, slots=slots)


# ----------------------------------------------------------------------------- app

def create_app(service: LiveService | None = None, start_scheduler: bool = True,
               include_optimization: bool = True) -> FastAPI:
    holder: dict[str, LiveService] = {}

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        svc = service
        if svc is None:
            try:
                svc = LiveService(Forecaster.from_disk())
            except FileNotFoundError as e:
                log.error("%s", e)
                svc = LiveService(None)
        holder["svc"] = svc
        if svc.forecaster is not None:
            svc.refresh()  # first forecast before serving
            if start_scheduler:
                svc.start_scheduler()
        yield
        svc.stop()

    app = FastAPI(
        title="Atox demand forecast and passenger redistribution (PRD 4.2, 4.3)",
        version="1.1.0",
        description=(
            "**/live-demand**: live 15-minute passenger demand per station with origin-destination splits, for the Klang "
            "Valley rail and BRT network, refreshed every 15 minutes by APScheduler.\n\n"
            "**/optimization**: congestion scan, recommended alternative stations (Google OR-Tools) and the human approval "
            "workflow.\n\n"
            "**All figures are simulation-based** (models trained on synthetic 15-minute data); they are not measurements "
            "and not real-world accuracy. Nothing here controls real passengers."),
        lifespan=lifespan)
    # Local dashboard development (React/Next.js or Vite). Override with CORS_ORIGINS="https://a.example,https://b.example".
    origins = [o.strip() for o in os.environ.get(
        "CORS_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000,http://localhost:5173,http://127.0.0.1:5173").split(",")
        if o.strip()]
    app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["GET", "POST"], allow_headers=["*"])

    def svc_() -> LiveService:
        s = holder.get("svc") or service
        if s is None or s.forecaster is None:
            raise HTTPException(503, "Model not loaded. Run `uv run atox-ml train`, then restart the service.")
        return s

    @app.get("/live-demand", response_model=LiveDemand, tags=["live"], summary="Live demand and OD forecast")
    def live_demand(
        station_id: str | None = Query(None, description="Only this origin station, e.g. SP17 (LRT Bukit Jalil)"),
        line_id: str | None = Query(None, description="Only this line: AG, PH, KJ, KGL, PYL or BRT"),
        top_n: int = Query(C.TOP_N_DEFAULT, ge=0, le=C.TOP_K_STORED, description="Destinations listed per origin"),
        slots: int = Query(C.AHEAD_SLOTS + 1, ge=1, le=C.AHEAD_SLOTS + 1,
                           description="Number of 15-minute slots: the current one plus the following ones"),
    ) -> LiveDemand:
        """Forecast for the slot that contains the current time plus the next four (one hour ahead).

        Click **Execute** again after the next quarter hour to see new timestamps and predictions.
        """
        s = svc_()
        ref = s.forecaster.ref
        if station_id and station_id not in set(ref.station_ids):
            raise HTTPException(404, f"Unknown station_id '{station_id}'. Forecast stations: rail and BRT only.")
        if line_id and line_id not in set(ref.stations["line_id"].to_list()):
            raise HTTPException(404, f"Unknown line_id '{line_id}'. Valid: {sorted(set(ref.stations['line_id'].to_list()))}")
        snap, stale = s.current()
        if snap is None:
            raise HTTPException(503, f"No forecast available yet. Last error: {s.last_error}")
        return build_response(s, snap, stale, station_id, line_id, top_n, slots)

    @app.get("/health", tags=["service"])
    def health() -> dict:
        s = holder.get("svc") or service
        loaded = s is not None and s.forecaster is not None
        snap = s.snapshot if s else None
        return dict(status="ok" if loaded and snap else "degraded", model_loaded=loaded,
                    scheduler_running=bool(s and s.scheduler and s.scheduler.running),
                    last_forecast_slot=snap.current_slot_start if snap else None,
                    next_refresh_at=s.next_refresh() if s else None, last_error=s.last_error if s else None,
                    now=(s.clock() if s else datetime.now(C.TZ)))

    @app.get("/model-info", tags=["service"], summary="Model description and holdout metrics (simulation-based)")
    def model_info() -> dict:
        s = svc_()
        metrics = json.loads(C.METRICS_PATH.read_text()) if C.METRICS_PATH.exists() else None
        return dict(meta=s.forecaster.bundle.meta, holdout_metrics=metrics)

    if include_optimization:
        from atox_opt.api import build_router
        app.include_router(build_router(svc_))

    return app


app = create_app()
