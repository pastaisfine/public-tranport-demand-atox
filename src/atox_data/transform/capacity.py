"""Route and station capacity per 15-minute slot, from GTFS service counts x vehicle capacity.

PRD 4.3 constraints "Maximum station capacity" / "Maximum estimated route capacity";
PRD 8 "Recommendations must include their underlying assumptions" -> every row carries `assumptions`.
"""

from __future__ import annotations

import json

import numpy as np
import polars as pl

from atox_data import config

SLOT_S = config.SLOT_MINUTES * 60
DAY_START_S = config.DAY_START_MIN * 60
# Assumed safe holding capacity (people waiting on platforms/concourse) = this many slots of
# peak boarding throughput. Operator data is unavailable (PRD 11.3).
HOLDING_SLOTS = 1.5


def _vehicle(route_id: str, mode: str) -> dict:
    key = route_id if route_id in config.VEHICLE_CAPACITY else "BUS"
    if mode == "bus":
        key = "BUS"
    return config.VEHICLE_CAPACITY[key]


def stop_passings(deps: pl.DataFrame, rstops: pl.DataFrame) -> pl.DataFrame:
    """Count vehicles departing each stop per (route, direction, day_type, slot).

    A vehicle leaving the origin terminal at dep_s passes stop k at dep_s + travel_s(k).
    The final stop of a direction is excluded (no boarding there).
    """
    last = rstops.group_by("route_id", "direction_id").agg(pl.col("stop_sequence").max().alias("last_seq"))
    rs = rstops.join(last, on=["route_id", "direction_id"]).filter(pl.col("stop_sequence") < pl.col("last_seq"))
    j = deps.join(rs, on=["route_id", "direction_id"])
    j = j.with_columns(((pl.col("dep_s") + pl.col("travel_s") - DAY_START_S) // SLOT_S).alias("slot"))
    j = j.filter(pl.col("slot").is_between(0, config.SLOTS_PER_DAY - 1))  # service day 04:00-04:00
    return j.group_by("route_id", "direction_id", "day_type", "station_id", "stop_sequence", "slot").agg(
        pl.len().alias("services_15min")).with_columns(pl.col("slot").cast(pl.Int16))


def route_capacity(deps: pl.DataFrame, routes: pl.DataFrame) -> pl.DataFrame:
    modes = dict(zip(routes["route_id"], routes["mode"]))
    counts = deps.with_columns(((pl.col("dep_s") - DAY_START_S) // SLOT_S).cast(pl.Int16).alias("slot")).filter(
        pl.col("slot").is_between(0, config.SLOTS_PER_DAY - 1)).group_by("route_id", "direction_id", "day_type", "slot").agg(
        pl.len().alias("services_15min"))
    # Full grid so slots without service have explicit zero capacity.
    keys = counts.select("route_id", "direction_id", "day_type").unique()
    grid = keys.join(pl.DataFrame({"slot": np.arange(config.SLOTS_PER_DAY, dtype=np.int16)}), how="cross")
    out = grid.join(counts, on=["route_id", "direction_id", "day_type", "slot"], how="left").with_columns(
        pl.col("services_15min").fill_null(0).cast(pl.Int16))
    veh = {r: _vehicle(r, modes.get(r, "bus")) for r in out["route_id"].unique()}
    out = out.with_columns(
        pl.col("route_id").replace_strict({r: v["capacity"] for r, v in veh.items()}).cast(pl.Int32)
        .alias("vehicle_capacity"),
        pl.col("route_id").replace_strict({r: json.dumps(dict(
            method="services_15min x vehicle_capacity", services_source="GTFS frequencies.txt (Prasarana)",
            vehicle=v["vehicle"], vehicle_capacity=v["capacity"], capacity_confidence=v["confidence"],
            note=v["note"], sources=v["sources"])) for r, v in veh.items()}).alias("assumptions"),
    )
    return out.with_columns((pl.col("services_15min") * pl.col("vehicle_capacity")).alias("capacity_15min"))


def station_capacity(passings: pl.DataFrame, stations: pl.DataFrame, routes: pl.DataFrame,
                     station_ids: set[str]) -> pl.DataFrame:
    """Boarding capacity per station per slot = sum over passing vehicles of capacity x free-space factor."""
    modes = dict(zip(routes["route_id"], routes["mode"]))
    p = passings.filter(pl.col("station_id").is_in(list(station_ids)))
    p = p.with_columns(
        pl.col("route_id").map_elements(lambda r: _vehicle(r, modes.get(r, "bus"))["capacity"],
                                        return_dtype=pl.Int32).alias("veh_cap"),
        pl.when(pl.col("stop_sequence") == 1).then(pl.lit(config.FREE_SPACE_FACTOR_TERMINAL))
        .otherwise(pl.lit(config.FREE_SPACE_FACTOR_REGULAR)).alias("free_factor"),
    )
    agg = p.group_by("station_id", "day_type", "slot").agg(
        pl.col("services_15min").sum().cast(pl.Int16).alias("services_15min"),
        (pl.col("services_15min") * pl.col("veh_cap") * pl.col("free_factor")).sum().round(0).cast(pl.Int32)
        .alias("boarding_capacity_15min"),
        pl.col("route_id").unique().sort().alias("routes"),
    )
    keys = pl.DataFrame({"station_id": sorted(station_ids)}).join(
        pl.DataFrame({"day_type": list(config.DAY_TYPES)}), how="cross").join(
        pl.DataFrame({"slot": np.arange(config.SLOTS_PER_DAY, dtype=np.int16)}), how="cross")
    out = keys.join(agg, on=["station_id", "day_type", "slot"], how="left").with_columns(
        pl.col("services_15min").fill_null(0), pl.col("boarding_capacity_15min").fill_null(0))
    peak = out.group_by("station_id", "day_type").agg(pl.col("boarding_capacity_15min").max().alias("peak"))
    out = out.join(peak, on=["station_id", "day_type"]).with_columns(
        (pl.col("peak") * HOLDING_SLOTS).round(0).cast(pl.Int32).alias("max_occupancy")).drop("peak")
    assumptions = json.dumps(dict(
        method="sum over passing vehicles of vehicle_capacity x free_space_factor",
        services_source="GTFS frequencies.txt + stop_times.txt travel offsets (Prasarana)",
        free_space_factor=dict(origin_terminal=config.FREE_SPACE_FACTOR_TERMINAL,
                               intermediate=config.FREE_SPACE_FACTOR_REGULAR),
        vehicle_capacity={k: v["capacity"] for k, v in config.VEHICLE_CAPACITY.items()},
        max_occupancy=f"{HOLDING_SLOTS} x peak 15-min boarding capacity for the day type (assumed)",
        confidence="assumed: operator capacity data unavailable (PRD 11.3)"))
    return out.with_columns(pl.lit(assumptions).alias("assumptions"), pl.col("routes").fill_null([]))


def event_night_overrides(station_cap: pl.DataFrame, route_stops: pl.DataFrame, nights: list[dict]) -> pl.DataFrame:
    """Date-specific boarding capacity for stadium concert nights (assumption, not in GTFS).

    Stations on config.EVENT_EXTENSION_ROUTES keep their late-evening (22:00-24:00) peak capacity
    until EVENT_EXTENSION_UNTIL_MIN. `nights` holds dicts with service_date, scenario and event_id.
    Only slots where the extension raises capacity are returned.
    """
    sids = route_stops.filter(pl.col("route_id").is_in(list(config.EVENT_EXTENSION_ROUTES)))["station_id"].unique()
    lo, hi = config.slot_of_minute(22 * 60), config.slot_of_minute(0)
    until = (config.EVENT_EXTENSION_UNTIL_MIN - config.DAY_START_MIN) // config.SLOT_MINUTES
    c = station_cap.filter(pl.col("station_id").is_in(sids.to_list()))
    level = c.filter(pl.col("slot").is_between(lo, hi - 1)).group_by("station_id", "day_type").agg(
        pl.col("services_15min").max().alias("ext_services"),
        pl.col("boarding_capacity_15min").max().alias("ext_capacity"))
    ext = c.filter(pl.col("slot").is_between(lo, until - 1)).join(level, on=["station_id", "day_type"]).filter(
        pl.col("ext_capacity") > pl.col("boarding_capacity_15min"))
    detail = json.dumps(dict(
        method="late-evening (22:00-24:00) peak boarding capacity held until "
               f"{config.EVENT_EXTENSION_UNTIL_MIN // 60 - 24:02d}:00 on stadium concert nights",
        routes=list(config.EVENT_EXTENSION_ROUTES),
        confidence="assumed: Rapid KL extended hours are announced per event and are not in GTFS"))
    frames = []
    for n in nights:
        frames.append(ext.filter(pl.col("day_type") == n["day_type"]).select(
            "station_id", pl.lit(n["service_date"]).alias("service_date"), pl.lit(n["scenario"]).alias("scenario"),
            "slot", pl.col("ext_services").alias("services_15min"),
            pl.col("ext_capacity").alias("boarding_capacity_15min"),
            pl.lit(n["event_id"], pl.Int32).alias("event_id"), pl.lit(detail).alias("assumptions")))
    return pl.concat(frames) if frames else pl.DataFrame()
