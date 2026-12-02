"""Live forecasting: current 15-minute slot plus the next AHEAD_SLOTS, from the real wall clock.

The clock is real (Asia/Kuala_Lumpur) even outside service hours; outside service hours entries are
forecast as 0 and the response says so. Features for future slots come from the calendar, the events
table and the weather forecast. The model has no lag features, so no observed history is needed.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta

import numpy as np
import polars as pl

from atox_ml import config as C
from atox_ml import features as F
from atox_ml import model as M
from atox_ml import weather as W

log = logging.getLogger("atox.live")


@dataclass
class StationForecast:
    station_id: str
    target_ts: datetime
    horizon_min: int
    in_service: bool
    event_indicator: bool
    is_failed: bool
    entries: int | None
    exits: int | None
    od: list[tuple[str, int]] = field(default_factory=list)   # top-K destinations, descending, integer passengers


@dataclass
class SlotInfo:
    target_ts: datetime
    horizon_min: int
    service_date: str
    slot: int
    day_type: str
    event: dict | None


@dataclass
class Snapshot:
    generated_at: datetime
    current_slot_start: datetime
    model_name: str
    model_version: str
    weather_source: str
    slots: list[SlotInfo]
    rows: list[StationForecast]
    persisted: bool | None = None
    persist_error: str | None = None
    error: str | None = None


def floor_slot(now: datetime) -> datetime:
    local = now.astimezone(C.TZ).replace(second=0, microsecond=0)
    return local.replace(minute=local.minute - local.minute % C.SLOT_MINUTES)


class Forecaster:
    def __init__(self, bundle: M.Bundle, ref: F.Reference):
        self.bundle = bundle
        self.ref = ref

    @classmethod
    def from_disk(cls) -> "Forecaster":
        bundle = M.load()
        return cls(bundle, F.load_reference(bundle.station_ids))

    def forecast_window(self, service_date, slot_from: int = 0, slot_to: int = C.SLOTS_PER_DAY,
                        scenario: str = "historical", override=None):
        """Forecast any service-day window, baseline and concert part separately (see atox_ml.window).

        `scenario='demo'` includes the synthetic demo event; `live.forecast` never does.
        """
        from atox_ml.window import forecast_window
        return forecast_window(self, service_date, slot_from, slot_to, scenario, override)

    def forecast(self, now: datetime | None = None, fetch=W.fetch_forecast) -> Snapshot:
        now = (now or datetime.now(C.TZ)).astimezone(C.TZ)
        start = floor_slot(now)
        targets = [start + timedelta(minutes=C.SLOT_MINUTES * i) for i in range(C.AHEAD_SLOTS + 1)]
        pairs = [F.service_slot_of(t) for t in targets]
        grid = F.pairs_grid(pairs)

        weather, source = W.get_weather(self.ref.weather, targets, fetch=fetch)
        feats = F.assemble(self.ref, grid, weather, scale=self.bundle.scale)
        pred = M.predict_stations(self.bundle.models, feats)

        ts_pos = {t: i for i, t in enumerate(targets)}
        order = {s: i for i, s in enumerate(self.bundle.station_ids)}
        pred = pred.with_columns(
            pl.col("ts").map_elements(lambda t: ts_pos[t.astimezone(C.TZ)], return_dtype=pl.Int32).alias("h_idx"),
            pl.col("station_id").replace_strict(order, return_dtype=pl.Int32).alias("o_idx"),
            pl.col("day_type").replace_strict(C.DAY_TYPE_IDX, return_dtype=pl.Int32).alias("dt_idx"),
        ).sort("h_idx", "o_idx")

        pe = pred["pred_entries"].to_numpy()
        px = pred["pred_exits"].to_numpy()
        ok = np.isfinite(pe)
        sh = self.bundle.shares
        o = pred["o_idx"].to_numpy()
        dt = pred["dt_idx"].to_numpy()
        st = pred["event_indicator"].to_numpy().astype(int)
        sl = pred["slot"].to_numpy()
        top_idx = sh.idx[o, dt, st, sl]                      # (rows, K)
        top_share = sh.share[o, dt, st, sl]
        od_pax = np.where(ok[:, None], pe[:, None], 0.0) * top_share

        rows: list[StationForecast] = []
        sid = pred["station_id"].to_list()
        tgt = pred["ts"].to_list()
        hz = pred["h_idx"].to_list()
        ins = pred["in_service"].to_list()
        evi = pred["event_indicator"].to_list()
        for i in range(pred.height):
            if not ok[i]:
                rows.append(StationForecast(sid[i], tgt[i], hz[i] * C.SLOT_MINUTES, bool(ins[i]), bool(evi[i]), True, None, None))
                continue
            entries = int(round(pe[i]))
            od = [(sh.dest_ids[int(d)], int(round(p))) for d, p in zip(top_idx[i], od_pax[i])]
            # rounding must never make the listed destinations exceed the station total
            total = sum(p for _, p in od)
            k = 0
            while total > entries and k < len(od) * 4:
                j = max(range(len(od)), key=lambda x: od[x][1])
                od[j] = (od[j][0], od[j][1] - 1)
                total -= 1
                k += 1
            ex = None if (px[i] is None or (isinstance(px[i], float) and math.isnan(px[i]))) else int(round(px[i]))
            rows.append(StationForecast(sid[i], tgt[i], hz[i] * C.SLOT_MINUTES, bool(ins[i]), bool(evi[i]), False,
                                        entries, ex, od))

        ev_names = dict(zip(self.ref.events["event_id"], self.ref.events["name"]))
        slot_rows = pred.unique(subset=["h_idx"]).sort("h_idx")
        slots = []
        for r in slot_rows.iter_rows(named=True):
            ev = None
            if r["event_id"] is not None:
                ev = dict(event_id=int(r["event_id"]), name=ev_names.get(r["event_id"]), event_type=r["event_type"],
                          attendance=int(r["event_attendance"]) if r["event_attendance"] is not None else None,
                          minutes_from_start=round(r["min_from_event_start"]),
                          minutes_from_end=round(r["min_from_event_end"]))
            slots.append(SlotInfo(r["ts"].astimezone(C.TZ), r["h_idx"] * C.SLOT_MINUTES, str(r["service_date"]),
                                  int(r["slot"]), r["day_type"], ev))
        return Snapshot(datetime.now(C.TZ), start, self.bundle.meta["model_name"], self.bundle.version, source,
                        slots, rows)


def summarise(snap: Snapshot, station_id: str) -> dict:
    """Compact view of one station, for the CLI."""
    return dict(
        generated_at=snap.generated_at, current_slot_start=snap.current_slot_start, model=snap.model_version,
        weather_source=snap.weather_source,
        station=[dict(target_ts=r.target_ts, horizon_min=r.horizon_min, in_service=r.in_service,
                      event_window=r.event_indicator, entries=r.entries, exits=r.exits, top_destinations=r.od[:5])
                 for r in snap.rows if r.station_id == station_id])
