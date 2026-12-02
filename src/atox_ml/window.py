"""Forecast any service-day window (PRD 4.2), for the optimization layer (PRD 4.3).

`live.Forecaster.forecast` answers "now plus one hour" from the real clock and never includes the demo
event. The optimizer needs other windows: the demo night (2026-11-30), a coming concert (BTS on
2026-12-12) or a what-if (different attendance or show end time). This module builds those with the same
feature builder and the same trained models, and returns the baseline and the concert part separately,
because only the concert part of a crowd can be redirected.

What-if overrides change an in-memory copy of the `events` table only.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date, datetime

import numpy as np
import polars as pl

from atox_ml import config as C
from atox_ml import features as F
from atox_ml import model as M
from atox_ml import weather as W
from atox_ml.live import Forecaster
from atox_ml.od import OdShares


@dataclass(frozen=True)
class EventOverride:
    """In-memory what-if for one event. None keeps the stored value."""
    event_id: int
    attendance: int | None = None
    end_ts: datetime | None = None


@dataclass
class WindowForecast:
    service_date: date
    scenario: str
    station_ids: list[str]
    slots: list[int]
    ts: list[datetime]
    day_type: str
    entries_base: np.ndarray      # (stations, slots) normal travel, floats >= 0
    entries_event: np.ndarray     # (stations, slots) extra concert passengers, floats >= 0
    entries: np.ndarray           # base + event
    exits: np.ndarray             # NaN where the station has no exit data
    failed: np.ndarray            # bool (stations, slots): forecast not finite, must never trigger a diversion
    in_service: np.ndarray        # bool (stations, slots)
    event_slot: np.ndarray        # bool (slots): inside the event window
    event_by_slot: list[dict | None]
    weather_source: str
    model_version: str
    shares: OdShares
    overrides_applied: dict

    def pos(self, station_id: str) -> int:
        return self.station_ids.index(station_id)

    def dest_mix(self, station_id: str, weights: np.ndarray, top_k: int = C.TOP_K_STORED) -> dict[str, float]:
        """Destination mix of an origin, averaged over the window slots with `weights` (e.g. the crowd per
        slot). Shares of the stored top-K destinations, renormalised to sum to 1."""
        o = self.shares.origin_ids.index(station_id)
        dt = C.DAY_TYPE_IDX[self.day_type]
        mix: dict[str, float] = {}
        total_w = float(weights.sum())
        if total_w <= 0:
            return mix
        for i, slot in enumerate(self.slots):
            w = float(weights[i])
            if w <= 0:
                continue
            state = 1 if self.event_slot[i] else 0
            idx = self.shares.idx[o, dt, state, slot, :top_k]
            sh = self.shares.share[o, dt, state, slot, :top_k]
            for a, b in zip(idx, sh):
                d = self.shares.dest_ids[int(a)]
                mix[d] = mix.get(d, 0.0) + w * float(b)
        s = sum(mix.values())
        return {d: v / s for d, v in mix.items()} if s > 0 else {}


def apply_override(events: pl.DataFrame, ov: EventOverride | None) -> tuple[pl.DataFrame, dict]:
    if ov is None:
        return events, {}
    row = events.filter(pl.col("event_id") == ov.event_id)
    if row.height == 0:
        raise KeyError(f"unknown event_id {ov.event_id}")
    applied: dict = {}
    out = events
    if ov.attendance is not None:
        if ov.attendance < 0:
            raise ValueError("attendance must be >= 0")
        out = out.with_columns(pl.when(pl.col("event_id") == ov.event_id).then(pl.lit(ov.attendance, pl.Int64))
                               .otherwise(pl.col("attendance_filled")).alias("attendance_filled"))
        applied["attendance"] = dict(stored=row["attendance_filled"][0], used=ov.attendance)
    if ov.end_ts is not None:
        start = row["start_ts"][0]
        end = ov.end_ts.astimezone(C.TZ)
        if end <= start:
            raise ValueError("the show end time must be after the show start time")
        out = out.with_columns(pl.when(pl.col("event_id") == ov.event_id).then(pl.lit(end).dt.cast_time_unit("us"))
                               .otherwise(pl.col("end_ts")).alias("end_ts"))
        applied["end_ts"] = dict(stored=row["end_ts"][0].isoformat(), used=end.isoformat())
    return out, applied


def window_weather(archive: pl.DataFrame, hours: list[datetime]) -> tuple[pl.DataFrame, str]:
    """Archive weather where it exists (past dates), typical (climatology) values elsewhere. Never calls a
    network service, so the result is deterministic."""
    clim = W.climatology(archive, hours)
    arch = archive.select("location_id", "ts", "temperature_c", "precipitation_mm", "weather_condition")
    m = (clim.join(arch, on=["location_id", "ts"], how="left", suffix="_a")
         .with_columns(pl.col("temperature_c_a").is_not_null().alias("from_archive")))
    out = m.select("location_id", "ts",
                   pl.coalesce("temperature_c_a", "temperature_c").alias("temperature_c"),
                   pl.coalesce("precipitation_mm_a", "precipitation_mm").alias("precipitation_mm"),
                   pl.when(pl.col("from_archive")).then(pl.col("weather_condition_a"))
                   .otherwise(pl.col("weather_condition")).alias("weather_condition"))
    n = int(m["from_archive"].sum())
    source = "archive" if n == m.height else ("climatology" if n == 0 else "mixed")
    return out, source


def forecast_window(fc: Forecaster, service_date: date, slot_from: int = 0, slot_to: int = C.SLOTS_PER_DAY,
                    scenario: str = "historical", override: EventOverride | None = None) -> WindowForecast:
    if scenario not in ("historical", "demo"):
        raise ValueError("scenario must be 'historical' or 'demo'")
    if not 0 <= slot_from < slot_to <= C.SLOTS_PER_DAY:
        raise ValueError("need 0 <= slot_from < slot_to <= 96")
    ref = fc.ref
    events, applied = apply_override(ref.events, override)
    if scenario == "demo":
        demo_dates = events.filter(pl.col("role") == "demo")["event_date"].to_list()
        if service_date not in demo_dates:
            raise ValueError(f"scenario 'demo' only exists on {sorted(map(str, demo_dates))}")
    ref = replace(ref, events=events)
    slots = list(range(slot_from, slot_to))
    grid = F.pairs_grid([(service_date, s) for s in slots])
    hours = grid["ts"].to_list()
    weather, wsrc = window_weather(ref.weather, hours)
    feats = F.assemble(ref, grid, weather, scale=fc.bundle.scale, include_demo=scenario == "demo")
    pred = M.predict_station_parts(fc.bundle.models, feats)
    order = {s: i for i, s in enumerate(fc.bundle.station_ids)}
    pred = pred.with_columns(pl.col("station_id").replace_strict(order, return_dtype=pl.Int32).alias("o_idx")
                             ).sort("o_idx", "slot")
    j, n = len(fc.bundle.station_ids), len(slots)

    def mat(col: str, dtype=np.float64) -> np.ndarray:
        return pred[col].to_numpy().astype(dtype).reshape(j, n)

    base, event, tot = mat("pred_entries_base"), mat("pred_entries_event"), mat("pred_entries")
    exits = pred["pred_exits"].fill_null(float("nan")).to_numpy().astype(np.float64).reshape(j, n)
    failed = ~np.isfinite(tot) | ~np.isfinite(base) | ~np.isfinite(event)
    base, event, tot = (np.where(failed, 0.0, a) for a in (base, event, tot))
    per_slot = pred.unique(subset=["slot"]).sort("slot")
    ev_names = dict(zip(ref.events["event_id"], ref.events["name"]))
    ev_by_slot: list[dict | None] = []
    for r in per_slot.iter_rows(named=True):
        if r["event_id"] is None:
            ev_by_slot.append(None)
        else:
            ev_by_slot.append(dict(event_id=int(r["event_id"]), name=ev_names.get(r["event_id"]),
                                   event_type=r["event_type"],
                                   attendance=int(r["event_attendance"]) if r["event_attendance"] is not None else None,
                                   minutes_from_start=round(r["min_from_event_start"]),
                                   minutes_from_end=round(r["min_from_event_end"])))
    return WindowForecast(
        service_date=service_date, scenario=scenario, station_ids=list(fc.bundle.station_ids), slots=slots,
        ts=[t.astimezone(C.TZ) for t in per_slot["ts"].to_list()], day_type=per_slot["day_type"][0],
        entries_base=base, entries_event=event, entries=tot, exits=exits, failed=failed,
        in_service=mat("in_service", bool), event_slot=per_slot["event_indicator"].to_numpy().astype(bool),
        event_by_slot=ev_by_slot, weather_source=wsrc, model_version=fc.bundle.version,
        shares=fc.bundle.shares, overrides_applied=applied)
