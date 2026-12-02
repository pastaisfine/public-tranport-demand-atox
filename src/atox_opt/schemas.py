"""Pydantic models of the optimization API (the contract for the dashboard, PRD 4.5).

Conventions that make the payload easy to chart and map:
* `window.slots` is the one shared time axis. Every `*_per_slot`, `queue_*`, `load_ratio_*`, `capacity`,
  `arrivals_*` array has exactly one value per entry of `window.slots` (same order).
* People are whole numbers. `load_ratio` = (waiting + arriving) / boarding capacity; above 1 is overloaded, and 99 means
  people are waiting at a station with no capacity in that slot.
* Every station carries lat/lon and its line colour; `map` is ready-made GeoJSON for Leaflet or Mapbox.
* `simulation_based` is always true: forecasts come from a model trained on synthetic 15-minute data.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from atox_opt import config as C

Series = list[float | None]


class _Base(BaseModel):
    model_config = ConfigDict(extra="ignore")


# ----------------------------------------------------------------------------- requests

class RunRequest(_Base):
    mode: Literal["event", "station"] = Field("event", description="`event`: a crowd leaves a venue (default). `station`: stations "
                                                                   "whose forecast exceeds capacity.")
    event_id: int | None = Field(100, description="Event mode: id from the `events` table. 100 is the demo concert "
                                                  "(85,000 people, National Stadium, 2026-11-30 22:30).")
    attendance: int | None = Field(None, ge=0, description="What-if (in memory only): attendance of the event.")
    end_time: datetime | None = Field(None, description="What-if (in memory only): when the show ends, ISO 8601 with offset, e.g. "
                                                        "`2026-11-30T23:00:00+08:00`.")
    station_ids: list[str] | None = Field(None, description="Station mode: stations to plan for. Default: every station overloaded "
                                                            "at `at`.")
    at: datetime | None = Field(None, description="Station mode: planning time. Default: now (demo scenario: 15 minutes after the "
                                                  "demo show ends).")
    scenario: Literal["historical", "demo"] | None = Field(None, description="Station mode only. Event mode takes the scenario from "
                                                                              "the event (event 100 is `demo`).")
    max_walk_m: float = Field(C.MAX_WALK_M_DEFAULT, gt=0, le=C.MAX_WALK_LIMIT_M, description="Longest OpenStreetMap walking distance to an alternative station.")
    walk_speed_mps: float = Field(C.WALK_SPEED_MPS_DEFAULT, ge=0.2, le=2.0, description="Crowd walking speed in m/s.")
    max_divert_share: float = Field(C.MAX_DIVERT_SHARE_DEFAULT, ge=0, le=1, description="Most of each slot's crowd that crowd control can redirect.")
    closed_stations: list[str] = Field(default_factory=list, description="Stations that must not be used (safety or operations).")
    line_pool_share: float = Field(C.LINE_POOL_SHARE_DEFAULT, ge=0.3, le=1.0, description="Share of a train's full capacity that boarders at "
                                                                                           "stations of one line can use together (assumption).")
    persist: bool = Field(True, description="Store the run, its recommendations and allocations (status `proposed`/`planned`).")

    model_config = ConfigDict(extra="forbid", json_schema_extra={"examples": [
        {}, {"mode": "event", "event_id": 100, "max_walk_m": 1500, "max_divert_share": 0.5},
        {"mode": "event", "event_id": 21, "attendance": 60000},
        {"mode": "station", "scenario": "demo"}]})


class DecisionRequest(_Base):
    actor: str = Field(..., min_length=1, max_length=100, description="Who decides (security or operations personnel).")
    comment: str | None = Field(None, max_length=500)

    model_config = ConfigDict(extra="forbid", json_schema_extra={"examples": [{"actor": "ops.alice", "comment": "Marshals ready at the SP18 gate"}]})


class SimulateRequest(_Base):
    actor: str = Field(..., min_length=1, max_length=100)

    model_config = ConfigDict(extra="forbid", json_schema_extra={"examples": [{"actor": "ops.alice"}]})


# ----------------------------------------------------------------------------- plan

class SlotRef(_Base):
    index: int
    slot: int = Field(..., description="Slot of the service day (04:00 = 0).")
    ts: datetime
    label: str = Field(..., description="Local clock time, e.g. 23:15")


class Window(_Base):
    start: datetime
    end: datetime
    slot_minutes: int
    service_date: str
    slots: list[SlotRef]


class StationInfo(_Base):
    id: str
    name: str
    line_id: str
    line_name: str | None = None
    line_color: str | None = None
    mode: str
    lat: float
    lon: float
    capacity_confidence: str = Field(..., description="`low` for BRT, otherwise `approximate`.")


class Connection(_Base):
    dest_id: str
    name: str | None
    share: float = Field(..., description="Share of the crowd heading to this station (top destinations of the ML forecast).")
    network_min: float = Field(..., description="In-network travel time from this route's station, including transfers.")
    extra_vs_home_min: float = Field(..., description="Compared with travelling from Route A's station (negative = shorter).")


class Route(_Base):
    label: str = Field(..., description="Route A is the home (nearest) station; B, C ... are alternatives ordered by passengers.")
    role: Literal["home", "alternative"]
    recommendation_id: int | None = Field(None, description="Set when the run is stored and the route redirects people.")
    status: str | None = Field(None, description="Recommendation status: proposed, approved, rejected, expired.")
    station: StationInfo
    walk_m: float | None
    walk_min: float | None
    extra_walk_min: float | None = Field(None, description="Walking minutes more than Route A.")
    extra_ride_min: float | None = Field(None, description="Mean extra in-vehicle minutes to the crowd's destinations (never negative).")
    walk_basis: str = Field(..., description="osm | interchange_assumption | estimate")
    walk_path: dict[str, Any] | None = Field(None, description="GeoJSON LineString of the walking route, or null.")
    total_passengers: int
    share_of_crowd: float | None
    first_slot_ts: datetime | None
    last_slot_ts: datetime | None
    passengers_per_slot: list[int] = Field(..., description="People sent here, by the slot in which they would have used the home station.")
    arrivals_per_slot: Series = Field(..., description="When those people actually reach this station, after the walk.")
    queue_before: Series
    queue_after: Series
    utilisation_after: Series
    load_ratio_after: Series
    est_wait_before_min: float | None
    est_wait_min: float | None
    peak_utilisation: float | None
    peak_load_ratio_after: float | None
    connections: list[Connection] = Field([], description="Top destinations of the crowd and the travel time to each from this station.")
    reason: str


class Considered(_Base):
    station_id: str
    name: str
    straight_m: int
    walk_m: int | None
    walk_basis: str
    excluded_because: str


class SourceSummary(_Base):
    kind: Literal["venue", "station"]
    id: str
    name: str
    lat: float
    lon: float
    home_station_id: str


class DestinationShare(_Base):
    dest_id: str
    name: str | None
    share: float


class SourceBlock(_Base):
    source: SourceSummary
    crowd_total: int
    diverted_total: int
    crowd_per_slot: list[int]
    routes: list[Route]
    considered: list[Considered]
    destination_mix: list[DestinationShare]


class StationSeries(StationInfo):
    capacity_basis: str = Field(..., description="base | override | runtime_extension (concert-night service extension)")
    capacity: Series
    own_demand: Series
    arrivals_before: Series
    arrivals_after: Series
    queue_before: Series
    queue_after: Series
    load_ratio_before: Series
    load_ratio_after: Series
    utilisation_after: Series
    spare_capacity_before: Series
    wait_before_min: Series
    wait_after_min: Series
    est_wait_before_min: float | None
    est_wait_after_min: float | None
    peak_queue_before: float | None
    peak_queue_after: float | None
    peak_load_ratio_before: float | None
    peak_load_ratio_after: float | None
    max_occupancy: float | None
    pool_limited_slots: int


class KpiBlock(_Base):
    peak_queue: float | None
    peak_total_queue: float | None
    queue_person_minutes: float | None
    avg_wait_min: float | None
    crowd_avg_wait_min: float | None
    crowd_avg_extra_travel_min: float | None
    crowd_avg_total_delay_min: float | None
    clears_at: datetime | None
    clears_at_label: str | None
    queue_free: bool
    max_load_ratio: float | None
    peak_occupancy_ratio: float | None = Field(None, description="Largest queue divided by the station's safe occupancy; above 1 breaches the safety limit.")
    unserved: float | None


class Reduction(_Base):
    peak_queue_pct: float | None
    peak_total_queue_pct: float | None
    queue_person_minutes_pct: float | None
    crowd_avg_wait_pct: float | None
    crowd_avg_total_delay_pct: float | None
    max_load_ratio_pct: float | None
    clears_minutes_earlier: float | None = None


class Kpis(_Base):
    before: KpiBlock
    after: KpiBlock
    reduction: Reduction
    crowd: int
    diverted: int
    diverted_share: float | None


class Assumption(_Base):
    key: str
    text: str
    value: Any | None = None


class Sensitivity(_Base):
    line_pool_share: float
    assumed_through_load_share: float
    is_default: bool
    diverted: int
    peak_queue_after: float | None
    peak_queue_reduction_pct: float | None
    crowd_avg_wait_after_min: float | None
    crowd_avg_total_delay_after_min: float | None
    crowd_avg_total_delay_reduction_pct: float | None


class Plan(_Base):
    run_id: int | None = Field(None, description="Null in the congestion scan (proposals are not stored).")
    created_at: datetime | None = None
    persisted: bool | None = Field(None, description="Whether this response was stored in the database.")
    persist_error: str | None = None
    mode: Literal["event", "station"]
    status: str = Field(..., description="optimal | no_action_needed | blocked_failed_forecast | no_candidates | infeasible")
    simulation_based: bool = True
    notes: list[str] = []
    forecast: dict[str, Any] | None = None
    event: dict[str, Any] | None = None
    parameters: dict[str, Any]
    window: Window | None = None
    sources: list[SourceBlock] = []
    stations: list[StationSeries] = []
    kpis: Kpis | None = None
    solver: dict[str, Any] | None = None
    sensitivity: list[Sensitivity] | None = None
    assumptions: list[Assumption] = []
    osm_credit: str = C.OSM_CREDIT
    map: dict[str, Any] | None = Field(None, description="GeoJSON FeatureCollection: sources, stations and walking links.")


class RunSummary(_Base):
    run_id: int
    created_at: datetime
    mode: str
    event_id: int | None
    status: str
    model_version: str | None
    diverted: int | None
    crowd: int | None
    peak_total_queue_reduction_pct: float | None
    crowd_avg_wait_reduction_pct: float | None
    recommendations: int


# ----------------------------------------------------------------------------- scan

class ScanStation(StationInfo):
    status: Literal["ok", "warning", "overloaded", "forecast_failed"]
    peak_load_ratio: float | None
    peak_queue: float | None
    in_service: bool
    forecast_failed: bool
    entries: Series
    capacity: Series
    queue: Series
    load_ratio: Series


class ScanWindow(_Base):
    slot_minutes: int
    slots: list[SlotRef]


class ProposalNote(_Base):
    stations: list[str]
    status: str
    message: str


class Scan(_Base):
    generated_at: datetime
    at: datetime
    scenario: str
    service_date: str
    threshold: float
    simulation_based: bool = True
    window: ScanWindow
    forecast: dict[str, Any]
    summary: dict[str, int]
    stations: list[ScanStation]
    proposals: list[Plan]
    proposal_notes: list[ProposalNote]
    notes: list[str]
    osm_credit: str


# ----------------------------------------------------------------------------- workflow

class Decision(_Base):
    recommendation_id: int
    status: str
    run_id: int | None
    log_id: int
    ts: datetime
    actor: str


class AfterStation(_Base):
    id: str
    name: str
    line_id: str
    line_color: str | None
    lat: float
    lon: float
    capacity: Series
    arrivals_before: Series
    arrivals_after: Series
    queue_before: Series
    queue_after: Series
    load_ratio_before: Series
    load_ratio_after: Series
    utilisation_after: Series


class AfterKpis(_Base):
    before: KpiBlock
    after: KpiBlock
    reduction: Reduction
    diverted: int
    crowd: int


class Simulation(_Base):
    run_id: int
    status: str
    simulation_based: bool = True
    actor: str
    approved_recommendations: list[int]
    log_ids: list[int]
    window: Window
    kpis: AfterKpis
    stations: list[AfterStation]
    notes: list[str]


class LogEntry(_Base):
    log_id: int
    ts: datetime
    actor: str
    action: str
    recommendation_id: int
    alternative_station_id: str | None
    details: dict[str, Any]
