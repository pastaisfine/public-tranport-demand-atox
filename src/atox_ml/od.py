"""Origin-destination split of station forecasts (PRD 4.2 item 3).

OD forecast = station entries forecast x destination share. The share of each destination is
estimated per origin, day type, slot and event state from the synthetic 15-minute OD flows of the
training days. Event state is "inside the event window" (same window as `ml_features`).

Smoothing: sparse cells borrow from a prior so a destination mix never rests on a handful of trips.
    normal share = (trips + L x origin day-type mix) / (slot total + L)
    event  share = (trips + L x normal share)        / (slot total + L)
with L = config.OD_PRIOR_TRIPS. Only the top K destinations per cell are stored; the remainder of
the origin's forecast is reported as "other".

The OD data is a synthetic reconstruction (all 15-minute data is). Results are simulation-based.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
import polars as pl

from atox_ml import config as C
from atox_ml import features as F
from atox_ml.metrics import mae, rmse, wape

NS = C.SLOTS_PER_DAY


@dataclass
class OdShares:
    origin_ids: list[str]
    dest_ids: list[str]
    idx: np.ndarray    # int16  (origins, 3 day types, 2 event states, 96 slots, K) -> index into dest_ids
    share: np.ndarray  # float32 same shape, descending along the last axis


def event_mask(dates: list[date], events: pl.DataFrame) -> np.ndarray:
    """bool (dates, 96): slot inside an event window (global, not station specific)."""
    g = F.event_columns(F.slot_grid(dates), events)
    m = np.zeros((len(dates), NS), dtype=bool)
    pos = {d: i for i, d in enumerate(dates)}
    for d, s in g.filter(pl.col("event_indicator")).select("service_date", "slot").iter_rows():
        m[pos[d], s] = True
    return m


def day_type_index(dates: list[date]) -> np.ndarray:
    cal = F.calendar_columns(dates)
    lookup = dict(zip(cal["service_date"], cal["day_type"]))
    return np.array([C.DAY_TYPE_IDX[lookup[d]] for d in dates], dtype=np.int8)


def origin_tensors(ref: F.Reference, dates: list[date]) -> tuple[list[str], dict[str, np.ndarray]]:
    """Per origin a dense int array (dates, destinations, 96) of historical OD trips (baseline + event)."""
    od = pl.read_parquet(C.OUT_DIR / "od_flows_15min.parquet").filter(
        (pl.col("scenario") == "historical") & pl.col("origin_id").is_in(ref.station_ids))
    dest_ids = sorted(od["dest_id"].unique().to_list())
    d_pos = {d: i for i, d in enumerate(dates)}
    t_pos = {d: i for i, d in enumerate(dest_ids)}
    arr = od["slots"].list.to_array(NS).to_numpy()
    di = np.array([d_pos[x] for x in od["service_date"].to_list()], dtype=np.int32)
    ti = np.array([t_pos[x] for x in od["dest_id"].to_list()], dtype=np.int32)
    origins = np.array(od["origin_id"].to_list())
    out: dict[str, np.ndarray] = {}
    for o in ref.station_ids:
        rows = np.nonzero(origins == o)[0]
        a = np.zeros((len(dates), len(dest_ids), NS), dtype=np.int16)
        # baseline and event rows of the same pair and day are summed
        np.add.at(a, (di[rows], ti[rows]), arr[rows].astype(np.int16))
        out[o] = a
    return dest_ids, out


def _cell_shares(a: np.ndarray, days: np.ndarray, dtype_idx: np.ndarray, ev: np.ndarray) -> np.ndarray:
    """Smoothed shares (3 day types, 2 states, destinations, 96) from the given training days."""
    lam = C.OD_PRIOR_TRIPS
    nd = a.shape[1]
    out = np.zeros((3, 2, nd, NS), dtype=np.float64)
    overall = a[days].sum(axis=(0, 2)).astype(np.float64)
    overall = overall / overall.sum() if overall.sum() > 0 else np.full(nd, 1.0 / nd)
    for t in range(3):
        d_t = days[dtype_idx[days] == t]
        if len(d_t) == 0:
            prior = overall
            m_n = np.zeros((nd, NS))
            m_e = np.zeros((nd, NS))
        else:
            ev_t = ev[d_t]                                              # (days, 96)
            a_t = a[d_t].astype(np.float64)                             # (days, nd, 96)
            m_n = (a_t * (~ev_t)[:, None, :]).sum(axis=0)
            m_e = (a_t * ev_t[:, None, :]).sum(axis=0)
            mix = m_n.sum(axis=1)
            prior = mix / mix.sum() if mix.sum() > 0 else overall
        normal = (m_n + lam * prior[:, None]) / (m_n.sum(axis=0) + lam)
        event = (m_e + lam * normal) / (m_e.sum(axis=0) + lam)
        out[t, 0] = normal
        out[t, 1] = event
    return out


def build_shares(ref: F.Reference, tensors: dict[str, np.ndarray], dest_ids: list[str], days: np.ndarray,
                 dtype_idx: np.ndarray, ev: np.ndarray) -> OdShares:
    k = C.TOP_K_STORED
    n_o = len(ref.station_ids)
    idx = np.zeros((n_o, 3, 2, NS, k), dtype=np.int16)
    share = np.zeros((n_o, 3, 2, NS, k), dtype=np.float32)
    for oi, o in enumerate(ref.station_ids):
        s = _cell_shares(tensors[o], days, dtype_idx, ev)               # (3, 2, nd, 96)
        top = np.argsort(-s, axis=2)[:, :, :k, :]                       # (3, 2, k, 96)
        vals = np.take_along_axis(s, top, axis=2)
        idx[oi] = np.moveaxis(top, 2, -1)
        share[oi] = np.moveaxis(vals, 2, -1)
    return OdShares(list(ref.station_ids), dest_ids, idx, share.astype(np.float32))


def evaluate(ref: F.Reference, shares: OdShares, tensors: dict[str, np.ndarray], hold_days: np.ndarray,
             dtype_idx: np.ndarray, ev: np.ndarray, pred_entries: dict[str, np.ndarray]) -> dict:
    """OD accuracy on held-out days, on the top-N destination cells the API returns.

    `pred_entries[origin]` is (dates, 96) with station forecasts for the held-out days.
    Compared: the model end to end, the split alone (given the true station total), and the baseline
    "same origin, destination and slot one week earlier".
    """
    n = C.TOP_N_DEFAULT
    buckets = ("all", "non_event", "event")
    acc = {name: {b: dict(abs=0.0, sq=0.0, n=0, act=0.0) for b in buckets}
           for name in ("model", "split_only", "baseline_last_week")}
    covered = {b: 0.0 for b in buckets}
    total_act = {b: 0.0 for b in buckets}
    slots = np.arange(NS)

    def add(name: str, b: str, y: np.ndarray, p: np.ndarray) -> None:
        r = acc[name][b]
        r["abs"] += float(np.abs(y - p).sum())
        r["sq"] += float(((y - p) ** 2).sum())
        r["n"] += y.size
        r["act"] += float(y.sum())

    for oi, o in enumerate(shares.origin_ids):
        a = tensors[o]
        for d in hold_days:
            state = ev[d].astype(int)
            idx = shares.idx[oi, dtype_idx[d], state, slots, :n].astype(int)    # (96, n)
            sh = shares.share[oi, dtype_idx[d], state, slots, :n].astype(np.float64)
            actual = a[d][idx, slots[:, None]].astype(np.float64)               # (96, n)
            actual_total = a[d].sum(axis=0).astype(np.float64)                  # (96,)
            model = pred_entries[o][d][:, None] * sh
            split = actual_total[:, None] * sh
            base = a[d - 7][idx, slots[:, None]].astype(np.float64)
            for b, sel in (("all", np.ones(NS, bool)), ("non_event", ~ev[d]), ("event", ev[d])):
                if not sel.any():
                    continue
                add("model", b, actual[sel], model[sel])
                add("split_only", b, actual[sel], split[sel])
                add("baseline_last_week", b, actual[sel], base[sel])
                covered[b] += float(actual[sel].sum())
                total_act[b] += float(actual_total[sel].sum())
    result: dict = {"top_n": n, "cells": "origin x destination x slot, top-N destinations of each cell"}
    for name, per in acc.items():
        result[name] = {}
        for b, r in per.items():
            if r["n"] == 0:
                continue
            result[name][b] = dict(
                n=r["n"], mae=round(r["abs"] / r["n"], 3), rmse=round((r["sq"] / r["n"]) ** 0.5, 3),
                wape=round(r["abs"] / r["act"], 4) if r["act"] > 0 else None, actual_total=int(r["act"]))
    result["top_n_coverage_of_trips"] = {b: round(covered[b] / total_act[b], 4) for b in buckets if total_act[b] > 0}
    return result


def top_destinations(shares: OdShares, origin_pos: int, day_type: int, state: int, slot: int, top_n: int
                     ) -> list[tuple[str, float]]:
    i = shares.idx[origin_pos, day_type, state, slot, :top_n]
    s = shares.share[origin_pos, day_type, state, slot, :top_n]
    return [(shares.dest_ids[int(a)], float(b)) for a, b in zip(i, s)]


__all__ = ["OdShares", "event_mask", "day_type_index", "origin_tensors", "build_shares", "evaluate",
           "top_destinations", "mae", "rmse", "wape"]
