"""Feature construction for the station-level demand model (PRD 4.2).

One code path builds features for training (history from data/out/*.parquet) and for live
inference (future timestamps, forecast weather), so the two cannot drift apart.

Features follow the `ml_features` view of the database (docs/database_overview.md, 8), with these
documented differences:

* No `entries_lag_1` / `entries_lag_96`. They do not exist for a live timestamp (the data ends on
  2026-11-30), so the model is lag-free (decision agreed with the user, option 4a).
* Added `min_from_event_start` / `min_from_event_end` (minutes relative to the published show
  times) and `station_scale` (typical daily entries of the station on non-event days of the same
  day type, computed from training days only). All are known in advance.
* `event_attendance` falls back to the venue capacity when attendance is unpublished.
* Weather enters as one binary `rain_flag` (precipitation >= RAIN_FLAG_MM per hour) instead of the
  condition label, temperature and rainfall amount. On 56 days those continuous values let the
  model memorise individual concert nights: scored with typical (climatology) weather instead of the
  archive, the 2026-10-17 night fell to 59% of the actual passengers. The flag cannot do that, and
  holdout error is unchanged (docs/ml_overview.md, 5).
* The leakage columns (`event_entries`, `est_queue`, daily totals, OD `component`) are never used.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date, datetime, timedelta

import numpy as np
import polars as pl

from atox_data.config import slot_of_minute
from atox_data.extract.context import build_calendar
from atox_ml import config as C

_STATION = ["station_code", "line_code", "centrality", "is_interchange", "is_terminal", "lat", "lon", "station_scale"]
# Baseline model: normal travel. Wall-clock and calendar features only.
FEATURES_BASE = _STATION + ["slot", "hour", "dow", "is_weekend", "is_holiday", "rain_flag"]
CATEGORICAL_BASE = ["station_code", "line_code"]
# Event model: the extra concert demand. Time is relative to the show, never the wall clock, so a show
# that ends at 22:30 behaves like one that ends at 23:00 shifted by 30 minutes.
# Attendance is the exposure, not a feature: the model predicts passengers per attendee and the
# forecast is rate x attendance, so a bigger show scales the effect instead of hitting a tree leaf.
FEATURES_EVENT = _STATION + ["event_type_code", "km_to_event", "min_from_event_start", "min_from_event_end"]
CATEGORICAL_EVENT = ["station_code", "line_code", "event_type_code"]
FEATURES = list(dict.fromkeys(FEATURES_BASE + FEATURES_EVENT + ["event_indicator", "event_attendance"]))  # documentation


def feature_spec(kind: str) -> tuple[list[str], list[int]]:
    feats, cats = (FEATURES_BASE, CATEGORICAL_BASE) if kind == "base" else (FEATURES_EVENT, CATEGORICAL_EVENT)
    return feats, [feats.index(c) for c in cats]


@dataclass
class Reference:
    """Static tables shared by training and live inference."""

    stations: pl.DataFrame      # 142 rail/BRT stations with integer codes
    events: pl.DataFrame
    capacity: pl.DataFrame      # station_id, day_type, slot, services_15min (timetable)
    weather: pl.DataFrame       # archive weather (also used for the climatology fallback)
    names: dict[str, str]       # station_id -> name, for every station including out-of-scope ones

    @property
    def station_ids(self) -> list[str]:
        return self.stations["station_id"].to_list()


def load_reference(station_ids: list[str] | None = None) -> Reference:
    """Load reference tables. `station_ids` pins the station vocabulary of a trained model."""
    st_all = pl.read_parquet(C.OUT_DIR / "stations.parquet")
    st = st_all.filter(pl.col("in_demand_scope") & ~pl.col("mode").is_in(C.EXCLUDED_MODES))
    if station_ids is not None:
        st = st.filter(pl.col("station_id").is_in(station_ids))
        missing = set(station_ids) - set(st["station_id"].to_list())
        if missing:
            raise ValueError(f"stations from the trained model are missing from the data: {sorted(missing)[:5]}")
    st = st.sort("station_id")
    if station_ids is not None:
        st = st.sort(pl.col("station_id").replace_strict({s: i for i, s in enumerate(station_ids)}))
    lines = sorted(st["line_id"].unique().to_list())
    st = st.with_columns(
        pl.int_range(pl.len()).cast(pl.Int32).alias("station_code"),
        pl.col("line_id").replace_strict({ln: i for i, ln in enumerate(lines)}, return_dtype=pl.Int32).alias("line_code"),
    ).select("station_id", "name", "mode", "line_id", "lat", "lon", "centrality", "is_interchange",
             "is_terminal", "weather_location_id", "od_exits_available", "station_code", "line_code")
    events = pl.read_parquet(C.OUT_DIR / "events.parquet").with_columns(
        pl.coalesce("attendance", "venue_capacity").alias("attendance_filled"))
    capacity = pl.read_parquet(C.OUT_DIR / "station_capacity.parquet").select(
        "station_id", "day_type", pl.col("slot").cast(pl.Int32), "services_15min")
    weather = pl.read_parquet(C.OUT_DIR / "weather.parquet")
    return Reference(st, events, capacity, weather, dict(zip(st_all["station_id"], st_all["name"])))


# ----------------------------------------------------------------------------- time grid

def slot_grid(dates: list[date]) -> pl.DataFrame:
    """Every 15-minute slot of the given service days (service day = 04:00 to 04:00)."""
    d = pl.DataFrame({"service_date": sorted(dates)})
    g = d.join(pl.DataFrame({"slot": pl.Series(range(C.SLOTS_PER_DAY), dtype=pl.Int32)}), how="cross")
    return _with_ts(g)


def pairs_grid(pairs: list[tuple[date, int]]) -> pl.DataFrame:
    """Grid for specific (service_date, slot) pairs, for live inference."""
    g = pl.DataFrame({"service_date": [p[0] for p in pairs],
                      "slot": pl.Series([p[1] for p in pairs], dtype=pl.Int32)})
    return _with_ts(g)


def _with_ts(g: pl.DataFrame) -> pl.DataFrame:
    return g.with_columns(
        (pl.col("service_date").cast(pl.Datetime("us"))
         + pl.duration(minutes=C.DAY_START_MIN + C.SLOT_MINUTES * pl.col("slot")))
        .dt.replace_time_zone(C.TZ_NAME).alias("ts"))


def service_slot_of(ts: datetime) -> tuple[date, int]:
    """(service_date, slot) containing a timezone-aware instant. 00:00-03:59 belongs to the previous day."""
    local = ts.astimezone(C.TZ)
    minute = local.hour * 60 + local.minute
    d = local.date()
    if minute < C.DAY_START_MIN:
        d = d - timedelta(days=1)
    return d, slot_of_minute(minute)


# ----------------------------------------------------------------------------- feature blocks

def haversine_km(lat1: pl.Expr, lon1: pl.Expr, lat2: pl.Expr, lon2: pl.Expr) -> pl.Expr:
    k = math.pi / 180.0
    dlat = (lat2 - lat1) * k
    dlon = (lon2 - lon1) * k
    a = (dlat / 2).sin().pow(2) + (lat1 * k).cos() * (lat2 * k).cos() * (dlon / 2).sin().pow(2)
    return 2 * 6371.0088 * a.sqrt().arcsin()


def event_columns(grid: pl.DataFrame, events: pl.DataFrame, include_demo: bool = False) -> pl.DataFrame:
    """Per slot: the event active in the ml_features window (4 h before the start to 90 min after the end).

    When several events share a service date the one with the largest attendance wins, as in the view.
    """
    ev = events if include_demo else events.filter(pl.col("role") != "demo")
    j = (grid.join(ev.select("event_id", "event_type", "event_date", "start_ts", "end_ts",
                             "attendance_filled", pl.col("lat").alias("ev_lat"), pl.col("lon").alias("ev_lon")),
                   left_on="service_date", right_on="event_date")
         .filter(pl.col("ts").is_between(
             pl.col("start_ts") - pl.duration(hours=C.EVENT_WINDOW_BEFORE_H),
             pl.col("end_ts") + pl.duration(minutes=C.EVENT_WINDOW_AFTER_MIN)))
         .sort("attendance_filled", descending=True, nulls_last=True)
         .unique(subset=["service_date", "slot"], keep="first", maintain_order=True))
    j = j.select(
        "service_date", "slot", "event_id", "event_type", "ev_lat", "ev_lon",
        pl.col("attendance_filled").alias("event_attendance"),
        ((pl.col("ts") - pl.col("start_ts")).dt.total_seconds() / 60.0).alias("min_from_event_start"),
        ((pl.col("ts") - pl.col("end_ts")).dt.total_seconds() / 60.0).alias("min_from_event_end"),
    )
    out = grid.join(j, on=["service_date", "slot"], how="left")
    return out.with_columns(pl.col("event_id").is_not_null().alias("event_indicator"))


def calendar_columns(dates: list[date]) -> pl.DataFrame:
    """Calendar for any date. Uses the same holiday logic as the data layer (KL + Selangor)."""
    cal = build_calendar(min(dates), max(dates))
    return cal.select(pl.col("cal_date").alias("service_date"), "dow", "is_weekend", "is_holiday", "day_type")


def assemble(ref: Reference, grid: pl.DataFrame, weather: pl.DataFrame, scale: pl.DataFrame | None = None,
             include_demo: bool = False) -> pl.DataFrame:
    """Station x slot feature table for `grid` (service_date, slot, ts).

    `weather` columns: location_id, ts (hourly, tz-aware), temperature_c, precipitation_mm, weather_condition.
    `scale` columns: station_id, day_type, scale_entries, scale_exits (from training days).
    """
    dates = grid["service_date"].unique().to_list()
    g = grid.join(calendar_columns(dates), on="service_date")
    g = event_columns(g, ref.events, include_demo=include_demo)
    f = g.join(ref.stations, how="cross")
    w = weather.select(
        pl.col("location_id").alias("weather_location_id"), pl.col("ts").alias("ts_hour"),
        "temperature_c", "precipitation_mm", "weather_condition")
    f = (f.with_columns(pl.col("ts").dt.truncate("1h").alias("ts_hour"))
         .join(w, on=["weather_location_id", "ts_hour"], how="left")
         .join(ref.capacity.rename({"services_15min": "base_services"}), on=["station_id", "day_type", "slot"], how="left"))
    f = f.with_columns(
        pl.col("ts").dt.hour().cast(pl.Int32).alias("hour"),
        haversine_km(pl.col("lat"), pl.col("lon"), pl.col("ev_lat"), pl.col("ev_lon")).alias("km_to_event"),
        pl.col("event_type").replace_strict(
            {t: i for i, t in enumerate(C.EVENT_TYPE_VOCAB)}, default=None, return_dtype=pl.Int32).alias("event_type_code"),
        (pl.col("precipitation_mm").fill_null(0.0) >= C.RAIN_FLAG_MM).cast(pl.Int32).alias("rain_flag"),
        # Timetable service plus the assumed concert-night extension (config.EVENT_EXTENSION_*).
        ((pl.col("base_services").fill_null(0) > 0)
         | (pl.col("event_indicator") & pl.col("line_id").is_in(C.EVENT_EXTENSION_ROUTES)
            & (pl.col("slot") < (C.EVENT_EXTENSION_UNTIL_MIN - C.DAY_START_MIN) // C.SLOT_MINUTES))
         ).alias("in_service"),
    )
    return attach_scale(f, scale) if scale is not None else f


def attach_scale(f: pl.DataFrame, scale: pl.DataFrame) -> pl.DataFrame:
    """Join the per-station daily scale; a day type without history falls back to the station mean."""
    f = f.join(scale, on=["station_id", "day_type"], how="left")
    return f.with_columns(
        pl.col("scale_entries").fill_null(pl.col("scale_entries").mean().over("station_id")),
        pl.col("scale_exits").fill_null(pl.col("scale_exits").mean().over("station_id")))


def to_matrix(df: pl.DataFrame, target: str, kind: str) -> np.ndarray:
    """Model input matrix for the baseline or event model. `station_scale` is the entries or exits
    scale depending on the target."""
    scale_col = "scale_entries" if target == "entries" else "scale_exits"
    feats, _ = feature_spec(kind)
    cols = [pl.col(scale_col if c == "station_scale" else c).cast(pl.Float32).alias(c) for c in feats]
    return df.select(cols).to_numpy().astype(np.float32, copy=False)


# ----------------------------------------------------------------------------- training data

def load_history(ref: Reference) -> pl.DataFrame:
    """Historical station x slot rows with targets and the same-slot-last-week baseline values."""
    sd = pl.read_parquet(C.OUT_DIR / "station_demand_15min.parquet").filter(
        (pl.col("scenario") == "historical") & pl.col("station_id").is_in(ref.station_ids))
    zeros = pl.lit(pl.Series([[0] * C.SLOTS_PER_DAY], dtype=pl.List(pl.Int32)))
    # Exits are null for PYL stations without exit data (masked below).
    long = (sd.select("station_id", "service_date", "entries", "event_entries",
                      pl.col("exits").fill_null(zeros), pl.col("event_exits").fill_null(zeros))
            .explode(["entries", "event_entries", "exits", "event_exits"])
            .with_columns(pl.int_range(pl.len(), dtype=pl.Int32).over(["station_id", "service_date"]).alias("slot"))
            .sort("station_id", "service_date", "slot"))
    # 672 slots = 7 service days. The window has 56 consecutive days per station, so a row shift is exact.
    long = long.with_columns(
        pl.col("entries").shift(672).over("station_id").alias("entries_lag_672"),
        pl.col("exits").shift(672).over("station_id").alias("exits_lag_672"))
    # event_entries / event_exits are used only as training TARGETS of the event model, never as inputs.
    return long.rename({"entries": "y_entries", "exits": "y_exits",
                        "event_entries": "y_event_entries", "event_exits": "y_event_exits"})


def build_training_frame(ref: Reference) -> pl.DataFrame:
    hist = load_history(ref)
    dates = hist["service_date"].unique().sort().to_list()
    grid = slot_grid(dates)
    f = assemble(ref, grid, ref.weather)
    f = f.join(hist, on=["station_id", "service_date", "slot"], how="inner")
    # PYL stations have no exit data (docs 7): their exits are not a valid target.
    f = f.with_columns(
        pl.when(pl.col("od_exits_available")).then(pl.col("y_exits")).otherwise(None).alias("y_exits"),
        pl.when(pl.col("od_exits_available")).then(pl.col("y_event_exits")).otherwise(None).alias("y_event_exits"))
    # baseline component = total minus the concert component
    return f.with_columns((pl.col("y_entries") - pl.col("y_event_entries")).alias("y_base_entries"),
                          (pl.col("y_exits") - pl.col("y_event_exits")).alias("y_base_exits"))


def station_scale(frame: pl.DataFrame) -> pl.DataFrame:
    """Typical daily entries/exits per station and day type on days without an event window.

    Computed from the rows it is given, so evaluation passes training rows only.
    """
    event_days = frame.filter(pl.col("event_indicator")).select("service_date").unique().with_columns(pl.lit(True).alias("_ev"))
    daily = (frame.join(event_days, on="service_date", how="left")
             .filter(pl.col("_ev").is_null())
             .group_by("station_id", "day_type", "service_date")
             .agg(pl.col("y_entries").sum().alias("e"), pl.col("y_exits").sum().alias("x"),
                  pl.col("y_exits").is_not_null().any().alias("has_x")))
    return (daily.group_by("station_id", "day_type")
            .agg(pl.col("e").mean().alias("scale_entries"),
                 pl.col("x").filter(pl.col("has_x")).mean().alias("scale_exits"))
            .with_columns(pl.col("scale_entries").log1p(), pl.col("scale_exits").log1p()))
