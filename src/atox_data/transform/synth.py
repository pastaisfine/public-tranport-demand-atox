"""Synthetic 15-minute origin-destination flows (PRD 4.1 synthetic data requirements).

Rules (PRD 6 data integrity):
* Integer, non-negative counts (multinomial draws).
* scenario='historical' rows reconcile exactly to the actual daily OD total for that pair and date.
* On real event days the actual daily total is split into a `baseline` component (normal demand,
  normal time-of-day profile) and an `event` component (excess over the pair's normal level, with
  pre-show arrival / post-show departure timing). Both sum to the actual total.
* scenario='demo' is a complete synthetic day for the PRD 5.1 demonstration: a copy of the
  historical rows of the demo date plus an additional synthetic `event` surge. Demo rows are never
  part of the historical reconciliation.
Slot k (0-based) covers [04:00 + 15k min, +15 min) local time (service day 04:00-04:00, see
config.DAY_START_MIN); counts are tap-ins at the origin.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
import polars as pl

from atox_data import config
from atox_data.transform import events as ev
from atox_data.transform.network import TravelTimes
from atox_data.transform.profiles import pair_profiles

NOISE_SIGMA = 0.15  # day-to-day variation in each origin's intraday shape (lognormal, assumed)
EARLY_LEAVER_SHARE = 0.08  # share of post-show departures leaving in the final hour (assumed)
# Service hours for out-of-scope origins (Monorail / Shah Alam) whose timetables are not modelled.
DEFAULT_MASK = np.zeros(96, bool)
DEFAULT_MASK[config.slot_of_minute(6 * 60):config.slot_of_minute(0)] = True  # 06:00-24:00


@dataclass
class EventShapes:
    arrival: np.ndarray    # [96] arrival time at the venue station
    departure: np.ndarray  # [96] tap-in time at the venue station


def _minute_weights_to_slots(w: np.ndarray) -> np.ndarray:
    """[1440] weights on the service-day minute axis -> [96] slot shares."""
    s = w.reshape(96, config.SLOT_MINUTES).sum(axis=1)
    return s / s.sum()


def service_minute(minute_of_day: int) -> int:
    """Clock minute -> minutes after the service date's midnight (00:00-03:59 count as 24:00-27:59)."""
    return minute_of_day if minute_of_day >= config.DAY_START_MIN else minute_of_day + 24 * 60


def event_shapes(start_min: int, end_min: int, venue_key: str) -> EventShapes:
    """Pre-show arrival and post-show departure timing (assumed shapes, documented in events).

    start_min / end_min are clock minutes; a show ending after midnight is handled by service_minute.
    """
    start_min, end_min = service_minute(start_min), service_minute(end_min)
    m = config.DAY_START_MIN + np.arange(24 * 60, dtype=float)
    lead = 240 if venue_key == ev.STADIUM else 150
    a0, peak, a1 = start_min - lead, start_min - 60, start_min + 30
    arr = np.where((m >= a0) & (m < peak), (m - a0) / (peak - a0), 0.0)
    arr += np.where((m >= peak) & (m < a1), (a1 - m) / (a1 - peak), 0.0)
    tail = 90 if venue_key == ev.STADIUM else 60
    d_peak, d1 = end_min + 20, end_min + tail
    main = np.where((m >= end_min) & (m < d_peak), (m - end_min + 1) / (d_peak - end_min), 0.0)
    main += np.where((m >= d_peak) & (m < d1), (d1 - m) / (d1 - d_peak), 0.0)
    early = np.where((m >= end_min - 60) & (m < end_min), 1.0, 0.0)
    dep = (1 - EARLY_LEAVER_SHARE) * main / main.sum() + EARLY_LEAVER_SHARE * early / early.sum()
    return EventShapes(_minute_weights_to_slots(arr), _minute_weights_to_slots(dep))


def _shift_earlier(p: np.ndarray, k: int) -> np.ndarray:
    """Shift a [96] distribution k slots earlier; mass before slot 0 piles into slot 0."""
    if k <= 0:
        return p
    out = np.zeros_like(p)
    out[: 96 - k] = p[k:]
    out[0] += p[:k].sum()
    return out


def _normalise(p: np.ndarray) -> np.ndarray:
    s = p.sum(axis=1, keepdims=True)
    s[s == 0] = 1.0
    return p / s


def allocate(rng: np.random.Generator, totals: np.ndarray, probs: np.ndarray) -> np.ndarray:
    """Exact integer split of each total across 96 slots (multinomial). Returns int16 [n, 96]."""
    probs = _normalise(np.clip(probs, 0, None))
    out = rng.multinomial(totals.astype(np.int64), probs)
    if out.max(initial=0) > np.iinfo(np.int16).max:
        raise OverflowError("slot count exceeds int2 range")
    return out.astype(np.int16)


def normal_levels(od: pl.DataFrame, cal: pl.DataFrame, event_dates: set[date]) -> pl.DataFrame:
    """Median actual daily ridership per pair and day type over non-event window days."""
    d = od.join(cal.select(pl.col("cal_date").alias("service_date"), "day_type"), on="service_date")
    return d.filter(~pl.col("service_date").is_in(list(event_dates))).group_by(
        "origin_id", "dest_id", "day_type").agg(pl.col("ridership").median().alias("normal"))


def event_excess(day: pl.DataFrame, normals: pl.DataFrame, day_type: str) -> pl.DataFrame:
    """Excess = max(0, actual - normal) for pairs arriving at / departing from the venue station."""
    v = ev.VENUE_STATION
    j = day.join(normals.filter(pl.col("day_type") == day_type).drop("day_type"),
                 on=["origin_id", "dest_id"], how="left").with_columns(pl.col("normal").fill_null(0.0))
    touches = ((pl.col("dest_id") == v) | (pl.col("origin_id") == v)) & (pl.col("origin_id") != pl.col("dest_id"))
    return j.with_columns(
        pl.when(touches).then((pl.col("ridership") - pl.col("normal").round(0)).clip(lower_bound=0))
        .otherwise(0).cast(pl.Int64).alias("excess"))


def _rows(o, d, dt, scenario, component, event_id, slots) -> pl.DataFrame:
    return pl.DataFrame({
        "origin_id": o, "dest_id": d, "service_date": [dt] * len(o), "scenario": scenario,
        "component": component, "event_id": pl.Series([event_id] * len(o), dtype=pl.Int32),
        "slots": pl.Series(slots.tolist(), dtype=pl.List(pl.Int16)),
        "total": slots.sum(axis=1).astype(np.int32),
    })


def generate_historical(od: pl.DataFrame, cal: pl.DataFrame, stations: pl.DataFrame,
                        profiles: dict[str, np.ndarray], masks: dict[str, dict[str, np.ndarray]],
                        tt: TravelTimes, event_days: dict[date, dict], seed: int = config.SEED
                        ) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Return (od_15min rows, per-pair event excess table used for calibration)."""
    rng = np.random.default_rng(seed)
    cent = dict(zip(stations["station_id"], stations["centrality"]))
    day_types = dict(zip(cal["cal_date"], cal["day_type"]))
    normals = normal_levels(od, cal, set(event_days))
    frames, excess_log = [], []
    origins_all = stations["station_id"].to_list()
    for dt_, day in od.partition_by("service_date", as_dict=True, maintain_order=True).items():
        dt_ = dt_[0]
        dtype = day_types[dt_]
        if dt_ in event_days:
            day = event_excess(day, normals, dtype)
        else:
            day = day.with_columns(pl.lit(0, pl.Int64).alias("excess"))
        o = day["origin_id"].to_list(); d = day["dest_id"].to_list()
        base_n = (day["ridership"] - day["excess"]).to_numpy()
        prof = pair_profiles(dtype, np.array([cent[x] for x in o]), np.array([cent[x] for x in d]), profiles)
        noise = {s: np.convolve(rng.lognormal(0, NOISE_SIGMA, 98), [0.25, 0.5, 0.25], "valid") for s in origins_all}
        mask = np.stack([masks[dtype].get(x, DEFAULT_MASK) for x in o])
        nz = np.stack([noise[x] for x in o])
        p = prof * mask * nz
        empty = p.sum(axis=1) == 0
        if empty.any():  # origin without service on this day type: fall back to the unmasked profile
            p[empty] = prof[empty]
        frames.append(_rows(o, d, dt_, "historical", "baseline", None, allocate(rng, base_n, p)))

        if dt_ in event_days and day["excess"].sum() > 0:
            e = event_days[dt_]
            shapes = event_shapes(ev.minutes(e["start_ts"]), ev.minutes(e["end_ts"]), e["venue_key"])
            ex = day.filter(pl.col("excess") > 0)
            eo, ed = ex["origin_id"].to_list(), ex["dest_id"].to_list()
            probs = np.stack([
                shapes.departure if a == ev.VENUE_STATION else _shift_earlier(shapes.arrival, tt.slots(a, b))
                for a, b in zip(eo, ed)])
            frames.append(_rows(eo, ed, dt_, "historical", "event", e["event_id"],
                                allocate(rng, ex["excess"].to_numpy(), probs)))
            excess_log.append(ex.select("origin_id", "dest_id", "service_date", "excess").with_columns(
                pl.lit(e["event_id"]).alias("event_id"), pl.lit(e["venue_key"]).alias("venue_key"),
                pl.lit(e["attendance"]).alias("attendance")))
    out = pl.concat(frames)
    log = pl.concat(excess_log) if excess_log else pl.DataFrame()
    return out, log


def calibrate_rail_share(excess_log: pl.DataFrame) -> dict:
    """Observed rail trips per attendee at the venue station, from real stadium events."""
    v = ev.VENUE_STATION
    s = excess_log.filter(pl.col("venue_key") == ev.STADIUM, pl.col("attendance").is_not_null())
    per = s.group_by("event_id", "attendance").agg(
        pl.col("excess").filter(pl.col("dest_id") == v).sum().alias("arrivals"),
        pl.col("excess").filter(pl.col("origin_id") == v).sum().alias("departures"))
    return dict(
        arrivals_per_attendee=float((per["arrivals"] / per["attendance"]).mean()),
        departures_per_attendee=float((per["departures"] / per["attendance"]).mean()),
        events=per.sort("event_id").to_dicts(),
    )


def generate_demo(historical: pl.DataFrame, excess_log: pl.DataFrame, calib: dict, demo: dict,
                  tt: TravelTimes, seed: int = config.SEED + 1) -> pl.DataFrame:
    """Demo day = historical rows of the demo date + synthetic post-concert surge (PRD 5.1).

    Surge size = attendance x observed rail trips per attendee; its OD distribution is pooled from
    the real stadium events' excess flows at the venue station.
    """
    rng = np.random.default_rng(seed)
    base = historical.filter(pl.col("service_date") == demo["event_date"]).with_columns(
        pl.lit("demo").alias("scenario"))
    v = ev.VENUE_STATION
    stadium = excess_log.filter(pl.col("venue_key") == ev.STADIUM)
    shapes = event_shapes(ev.minutes(demo["start_ts"]), ev.minutes(demo["end_ts"]), demo["venue_key"])
    frames = []
    for kind, key, share_key in (("arr", "dest_id", "arrivals_per_attendee"),
                                 ("dep", "origin_id", "departures_per_attendee")):
        pool = stadium.filter(pl.col(key) == v).group_by("origin_id", "dest_id").agg(pl.sum("excess"))
        n_total = int(round(demo["attendance"] * calib[share_key]))
        per_pair = rng.multinomial(n_total, (pool["excess"] / pool["excess"].sum()).to_numpy())
        pool = pool.with_columns(pl.Series("n", per_pair)).filter(pl.col("n") > 0)
        eo, ed = pool["origin_id"].to_list(), pool["dest_id"].to_list()
        probs = np.stack([shapes.departure if kind == "dep" else _shift_earlier(shapes.arrival, tt.slots(a, b))
                          for a, b in zip(eo, ed)])
        frames.append(_rows(eo, ed, demo["event_date"], "demo", "event", demo["event_id"],
                            allocate(rng, pool["n"].to_numpy(), probs)))
    surge = pl.concat(frames).group_by("origin_id", "dest_id", maintain_order=True).agg(
        pl.all().exclude("slots", "total").first(),
        pl.col("slots").map_batches(lambda s: pl.Series([np.asarray(s.to_list()).sum(axis=0).tolist()]),
                                    returns_scalar=True).alias("slots"))
    surge = surge.with_columns(pl.col("slots").cast(pl.List(pl.Int16)),
                               pl.col("slots").list.sum().cast(pl.Int32).alias("total"))
    if base.filter(pl.col("event_id").is_not_null()).height:
        raise ValueError("demo date must not be a real event day")
    return pl.concat([base, surge.select(base.columns)])
