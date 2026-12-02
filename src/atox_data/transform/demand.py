"""Station-level 15-minute arrivals/exits, bus-stop demand near the venue, occupancy and queues.

PRD 4.1: "Station-level passenger arrivals", "Estimated station occupancy", "Estimated passenger queues".
Station entries are the sum of OD tap-ins by origin; exits are OD flows shifted by the network
travel time to the destination, so station and OD figures always agree.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import polars as pl

from atox_data import config
from atox_data.transform.network import TravelTimes
from atox_data.transform.synth import allocate

EXIT_DWELL_MIN = 2.0  # assumed minutes an exiting passenger spends inside the station


def _shift_later(m: np.ndarray, k: np.ndarray) -> np.ndarray:
    """Row-wise shift of [n,96] counts k slots later; overflow past the last slot piles into slot 95."""
    out = np.zeros_like(m)
    for kk in np.unique(k):
        rows = k == kk
        if kk == 0:
            out[rows] = m[rows]
            continue
        out[rows, kk:] = m[rows, : 96 - kk]
        out[rows, 95] += m[rows, 96 - kk:].sum(axis=1)
    return out


def station_arrays(od15: pl.DataFrame, tt: TravelTimes, station_ids: list[str]) -> dict:
    """Aggregate OD slots to station entries/exits per (scenario, date, station)."""
    idx = {s: i for i, s in enumerate(station_ids)}
    n = len(station_ids)
    result: dict[tuple, dict[str, np.ndarray]] = {}
    for (scenario, dt_), part in od15.partition_by(["scenario", "service_date"], as_dict=True).items():
        slots = np.asarray(part["slots"].to_list(), dtype=np.int32)
        # Out-of-scope endpoints (Monorail / Shah Alam) go to a discarded overflow row n.
        oi = np.array([idx.get(x, n) for x in part["origin_id"]]); di = np.array([idx.get(x, n) for x in part["dest_id"]])
        k = tt.seconds[[tt.index[x] for x in part["origin_id"]], [tt.index[x] for x in part["dest_id"]]]
        k = np.rint(k / (config.SLOT_MINUTES * 60)).astype(int).clip(0, 95)
        is_event = (part["component"] == "event").to_numpy()
        exits_shifted = _shift_later(slots, k)
        ent = np.zeros((n + 1, 96), np.int64); ext = np.zeros((n + 1, 96), np.int64)
        eent = np.zeros((n + 1, 96), np.int64); eext = np.zeros((n + 1, 96), np.int64)
        np.add.at(ent, oi, slots); np.add.at(ext, di, exits_shifted)
        np.add.at(eent, oi[is_event], slots[is_event]); np.add.at(eext, di[is_event], exits_shifted[is_event])
        ent, ext, eent, eext = ent[:n], ext[:n], eent[:n], eext[:n]
        ev_ids = part.filter(pl.col("event_id").is_not_null())["event_id"].unique().to_list()
        result[(scenario, dt_)] = dict(entries=ent, exits=ext, event_entries=eent, event_exits=eext,
                                       event_id=ev_ids[0] if ev_ids else None)
    return result


def bus_daily_totals(headline: pl.DataFrame, cal: pl.DataFrame) -> pl.DataFrame:
    """Rapid KL bus network daily totals for the window; dates after the published series are filled
    with the mean of the same day type in the window (synthetic, flagged)."""
    bus = headline.filter(pl.col("line_id") == "BUS").select("service_date", "ridership")
    w = cal.filter(pl.col("cal_date").is_between(config.WINDOW_START, config.WINDOW_END)).select(
        pl.col("cal_date").alias("service_date"), "day_type")
    j = w.join(bus, on="service_date", how="left")
    means = j.filter(pl.col("ridership").is_not_null()).group_by("day_type").agg(
        pl.col("ridership").mean().round(0).cast(pl.Int64).alias("fill"))
    j = j.join(means, on="day_type", how="left")
    return j.with_columns(
        pl.col("ridership").is_null().alias("filled"),
        pl.coalesce("ridership", "fill").alias("ridership")).drop("fill")


def bus_stop_demand(bus_totals: pl.DataFrame, passings: pl.DataFrame, stop_ids: list[str],
                    profiles: dict, masks: dict, seed: int = config.SEED + 2) -> tuple[pl.DataFrame, dict]:
    """Apportion the network daily total to stops by share of daily bus services, then to slots.

    Boardings follow the day-type profile; alightings the same profile one slot later (assumed).
    """
    rng = np.random.default_rng(seed)
    svc = passings.group_by("day_type", "station_id").agg(pl.col("services_15min").sum().alias("svc"))
    tot = svc.group_by("day_type").agg(pl.col("svc").sum().alias("all"))
    share = svc.join(tot, on="day_type").with_columns((pl.col("svc") / pl.col("all")).alias("share"))
    share = share.filter(pl.col("station_id").is_in(stop_ids))
    daily_rows, arrays = [], {}
    for r in bus_totals.iter_rows(named=True):
        dt_, dtype = r["service_date"], r["day_type"]
        sh = share.filter(pl.col("day_type") == dtype)
        sh_map = dict(zip(sh["station_id"], sh["share"]))
        n = np.array([int(round(r["ridership"] * sh_map.get(s, 0.0))) for s in stop_ids])
        base = profiles["weekday_all" if dtype == "weekday" else dtype]
        p = np.stack([base * masks[dtype][s] for s in stop_ids])
        p[p.sum(axis=1) == 0] = base
        board = allocate(rng, n, p).astype(np.int64)
        alight = allocate(rng, n, np.roll(p, 1, axis=1)).astype(np.int64)
        arrays[("historical", dt_)] = dict(entries=board, exits=alight)
        for s, v in zip(stop_ids, n):
            daily_rows.append(dict(station_id=s, service_date=dt_, entries=int(v), exits=int(v),
                                   filled=r["filled"]))
    return pl.DataFrame(daily_rows), arrays


def simulate_queue(entries: np.ndarray, exits: np.ndarray, capacity: np.ndarray,
                   headway_min: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic slot-by-slot queue: boarded = min(waiting + new, capacity); rest waits.

    occupancy = queue left at slot end + passengers waiting for their train within the slot
                (boarded x mean wait / 15 min) + exiting passengers inside the station.
    """
    q = 0
    queue = np.zeros(96, np.int64); occ = np.zeros(96, np.int64)
    for t in range(96):
        waiting = q + int(entries[t])
        boarded = min(waiting, int(capacity[t]))
        q = waiting - boarded
        wait_share = min(headway_min[t] / 2.0, 15.0) / 15.0
        queue[t] = q
        occ[t] = q + int(round(boarded * wait_share)) + int(round(exits[t] * EXIT_DWELL_MIN / 15.0))
    return queue, occ


def headway_minutes(services: np.ndarray) -> np.ndarray:
    """Mean headway per slot from services per slot (all directions); 15 when no service."""
    with np.errstate(divide="ignore"):
        hw = np.where(services > 0, 15.0 / np.maximum(services, 1) * 2, 15.0)
    return np.clip(hw, 0.5, 15.0)


def build_station_15min(arrays: dict, station_ids: list[str], cap: pl.DataFrame, cal: pl.DataFrame,
                        no_exit_data: set[str], overrides: pl.DataFrame | None = None) -> pl.DataFrame:
    """Rows: one per (station, date, scenario) with [96] arrays and simulated queue/occupancy.

    `overrides` (capacity.event_night_overrides) replaces capacity for specific dates and scenarios.
    """
    day_types = dict(zip(cal["cal_date"], cal["day_type"]))
    cap_arr, svc_arr = {}, {}
    for (sid, dtype), g in cap.sort("slot").group_by(["station_id", "day_type"]):
        cap_arr[(sid, dtype)] = g["boarding_capacity_15min"].to_numpy()
        svc_arr[(sid, dtype)] = g["services_15min"].to_numpy()
    ovr: dict[tuple, list] = {}
    if overrides is not None and overrides.height:
        for r in overrides.iter_rows(named=True):
            ovr.setdefault((r["scenario"], r["service_date"], r["station_id"]), []).append(
                (r["slot"], r["boarding_capacity_15min"], r["services_15min"]))
    rows = []
    zeros = np.zeros(96, np.int64)
    for (scenario, dt_), a in arrays.items():
        dtype = day_types[dt_]
        for i, sid in enumerate(station_ids):
            ent, ext = a["entries"][i], a["exits"][i]
            capv = cap_arr.get((sid, dtype), zeros); svc = svc_arr.get((sid, dtype), zeros)
            if (scenario, dt_, sid) in ovr:
                capv, svc = capv.copy(), svc.copy()
                for slot, c, n in ovr[(scenario, dt_, sid)]:
                    capv[slot], svc[slot] = c, n
            queue, occ = simulate_queue(ent, ext, capv, headway_minutes(svc))
            has_exits = sid not in no_exit_data
            rows.append(dict(
                station_id=sid, service_date=dt_, scenario=scenario,
                entries=ent.tolist(), exits=ext.tolist() if has_exits else None,
                event_entries=a.get("event_entries", None)[i].tolist() if "event_entries" in a else None,
                event_exits=(a["event_exits"][i].tolist() if has_exits else None) if "event_exits" in a else None,
                est_queue=queue.tolist(), est_occupancy=occ.tolist(),
                event_id=a.get("event_id") if "event_entries" in a and a["event_entries"][i].any() else None,
            ))
    return pl.DataFrame(rows, schema_overrides={
        "entries": pl.List(pl.Int32), "exits": pl.List(pl.Int32), "event_entries": pl.List(pl.Int32),
        "event_exits": pl.List(pl.Int32), "est_queue": pl.List(pl.Int32), "est_occupancy": pl.List(pl.Int32),
        "event_id": pl.Int32})


def merge_arrays(rail: dict, bus: dict, n_rail: int, n_bus: int) -> dict:
    """Stack rail and bus station arrays per (scenario, date). Demo rows copy the historical bus day."""
    out = {}
    for key, a in rail.items():
        b = bus.get(key) or bus.get(("historical", key[1]))
        zb = np.zeros((n_bus, 96), np.int64)
        out[key] = dict(
            entries=np.vstack([a["entries"], b["entries"] if b else zb]),
            exits=np.vstack([a["exits"], b["exits"] if b else zb]),
            event_entries=np.vstack([a["event_entries"], zb]),
            event_exits=np.vstack([a["event_exits"], zb]),
            event_id=a["event_id"])
    return out
