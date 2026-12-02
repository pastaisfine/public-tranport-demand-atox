"""Train and evaluate the station demand model (PRD 4.2).

Procedure
1. Split by time: the last HOLDOUT_DAYS service days are held out.
2. Fit on the earlier days, evaluate on the held-out days against two simple baselines.
3. Refit on every historical day and save the bundle used by the live service.

Everything here uses the synthetic 15-minute reconstruction as ground truth, so every number is a
simulation-based result, not real-world predictive accuracy (PRD 4.2, 10). The demo scenario
(2026-11-30, event 100) is never used.
"""

from __future__ import annotations

import json
import logging
import platform
import time
from datetime import datetime

import numpy as np
import polars as pl
import sklearn

from atox_ml import config as C
from atox_ml import features as F
from atox_ml import model as M
from atox_ml import od as OD
from atox_ml.metrics import summary

log = logging.getLogger("atox.train")

SUBSETS = {
    "all": lambda d: pl.lit(True),
    "non_event": lambda d: ~pl.col("event_indicator"),
    "event": lambda d: pl.col("event_indicator"),
    "event_near_venue": lambda d: pl.col("event_indicator") & (pl.col("km_to_event") <= C.EVENT_NEAR_VENUE_KM),
}


def _subset_metrics(df: pl.DataFrame, y: str, preds: dict[str, str]) -> dict:
    out: dict = {}
    for name, col in preds.items():
        out[name] = {}
        for sub, cond in SUBSETS.items():
            part = df.filter(cond(df))
            part = part.filter(pl.col(col).is_not_null() & pl.col(y).is_not_null())
            if part.height:
                out[name][sub] = summary(part[y].to_numpy(), part[col].to_numpy())
    return out


def _fit_one(frame: pl.DataFrame, target: str, kind: str):
    """Fit the baseline or the event model for entries or exits."""
    ev = f"y_event_{target}"
    rows = frame.filter(pl.col(f"y_{target}").is_not_null())
    if target == "entries":
        rows = rows.filter(pl.col("in_service"))
    if kind == "base":
        y = rows[f"y_base_{target}"].to_numpy().astype(np.float64).clip(0)
        w = None
    else:
        rows = rows.filter(pl.col("event_indicator") & pl.col("event_attendance").is_not_null() & pl.col(ev).is_not_null())
        att = rows["event_attendance"].to_numpy().astype(np.float64)
        # Passengers per 1,000 attendees, weighted by attendance. Weights are normalised to mean 1 and the
        # target is scaled to ~1-150: raw weights of ~60,000 made the Poisson boosting diverge on some fits.
        y, w = rows[ev].to_numpy().astype(np.float64) / att * M.EVENT_RATE_SCALE, att / att.mean()
    t = time.time()
    mdl = M.new_regressor(kind).fit(F.to_matrix(rows, target, kind), y, sample_weight=w)
    log.info("fitted %s/%s model on %d rows in %.0fs", target, kind, rows.height, time.time() - t)
    return mdl


def _fit(frame: pl.DataFrame) -> M.Models:
    return M.Models(_fit_one(frame, "entries", "base"), _fit_one(frame, "entries", "event"),
                    _fit_one(frame, "exits", "base"), _fit_one(frame, "exits", "event"))


def _training_scale(frame: pl.DataFrame) -> pl.DataFrame:
    return F.station_scale(frame)


def evaluate_holdout(ref: F.Reference, frame: pl.DataFrame) -> tuple[dict, pl.DataFrame]:
    dates = sorted(frame["service_date"].unique().to_list())
    hold_dates = dates[-C.HOLDOUT_DAYS:]
    train_dates = dates[:-C.HOLDOUT_DAYS]
    tr = frame.filter(pl.col("service_date").is_in(train_dates))
    ho = frame.filter(pl.col("service_date").is_in(hold_dates))
    scale = _training_scale(tr)
    tr, ho = F.attach_scale(tr, scale), F.attach_scale(ho, scale)

    ho = M.predict_stations(_fit(tr), ho)

    prof = (tr.filter(~pl.col("event_indicator"))
            .group_by("station_id", "day_type", "slot")
            .agg(pl.col("y_entries").mean().alias("prof_entries"), pl.col("y_exits").mean().alias("prof_exits")))
    ho = ho.join(prof, on=["station_id", "day_type", "slot"], how="left")
    ho = ho.with_columns(pl.when(pl.col("in_service")).then(pl.col("prof_entries")).otherwise(0.0).alias("prof_entries"),
                         pl.when(pl.col("in_service")).then(pl.col("entries_lag_672")).otherwise(0.0).alias("lag_entries"))

    scored = ho.filter(pl.col("in_service"))
    result: dict = dict(
        evaluation_basis=C.EVALUATION_BASIS,
        note=("All 15-minute ground truth is a synthetic reconstruction of daily totals (docs/database_overview.md 2). "
              "These are simulation-based errors, not real-world predictive accuracy."),
        split=dict(train_days=[str(train_dates[0]), str(train_dates[-1])], holdout_days=[str(hold_dates[0]), str(hold_dates[-1])],
                   n_train_rows=tr.height, n_holdout_rows=ho.height, scored_rows="rows where the station is in service"),
        entries=_subset_metrics(scored, "y_entries", {
            "model": "pred_entries", "baseline_last_week_same_slot": "lag_entries", "baseline_historical_profile": "prof_entries"}),
        exits=_subset_metrics(scored.filter(pl.col("od_exits_available")), "y_exits", {
            "model": "pred_exits", "baseline_last_week_same_slot": "exits_lag_672", "baseline_historical_profile": "prof_exits"}),
    )
    result["event_nights"] = _event_nights(ho)

    # --- OD split on the held-out days
    all_dates = sorted(pl.read_parquet(C.OUT_DIR / "station_demand_15min.parquet")
                       .filter(pl.col("scenario") == "historical")["service_date"].unique().to_list())
    dest_ids, tensors = OD.origin_tensors(ref, all_dates)
    dtype_idx = OD.day_type_index(all_dates)
    ev = OD.event_mask(all_dates, ref.events)
    pos = {d: i for i, d in enumerate(all_dates)}
    train_idx = np.array([pos[d] for d in train_dates])
    hold_idx = np.array([pos[d] for d in hold_dates])
    shares = OD.build_shares(ref, tensors, dest_ids, train_idx, dtype_idx, ev)
    pred = {o: np.zeros((len(all_dates), C.SLOTS_PER_DAY)) for o in ref.station_ids}
    for o, d, s, p in ho.select("station_id", "service_date", "slot", "pred_entries").iter_rows():
        pred[o][pos[d], s] = p
    result["od"] = OD.evaluate(ref, shares, tensors, hold_idx, dtype_idx, ev, pred)
    return result, ho


def _event_nights(ho: pl.DataFrame) -> list[dict]:
    """Per held-out concert night: peak at the station closest to the venue, and error near the venue."""
    out = []
    ev = ho.filter(pl.col("event_indicator"))
    for (eid,), g in ev.group_by(["event_id"], maintain_order=True):
        near = g.filter((pl.col("km_to_event") <= C.EVENT_NEAR_VENUE_KM) & pl.col("in_service"))
        if near.is_empty():
            continue
        station = near.sort("km_to_event").row(0, named=True)["station_id"]
        s = g.filter(pl.col("station_id") == station).sort("slot")
        pk = s.sort("y_entries", descending=True).row(0, named=True)
        out.append(dict(
            event_id=int(eid), service_date=str(s["service_date"][0]), nearest_station=station,
            actual_peak_entries=int(pk["y_entries"]), actual_peak_slot=int(pk["slot"]),
            predicted_at_actual_peak=int(round(pk["pred_entries"])),
            predicted_peak_entries=int(round(s["pred_entries"].max())),
            predicted_peak_slot=int(s.sort("pred_entries", descending=True)["slot"][0]),
            near_venue_wape_model=summary(near["y_entries"].to_numpy(), near["pred_entries"].to_numpy())["wape"],
            near_venue_wape_last_week=summary(near["y_entries"].to_numpy(), near["lag_entries"].to_numpy())["wape"],
        ))
    return out


def train(evaluate_only: bool = False) -> dict:
    t0 = time.time()
    ref = F.load_reference()
    frame = F.build_training_frame(ref)
    log.info("training frame: %d rows, %d stations, %s to %s", frame.height, len(ref.station_ids),
             frame["service_date"].min(), frame["service_date"].max())
    metrics, _ = evaluate_holdout(ref, frame)
    if evaluate_only:
        return metrics

    # --- refit on every historical day for the live service
    scale = F.station_scale(frame)
    full = F.attach_scale(frame, scale)
    models = _fit(full)
    all_dates = sorted(frame["service_date"].unique().to_list())
    dest_ids, tensors = OD.origin_tensors(ref, all_dates)
    shares = OD.build_shares(ref, tensors, dest_ids, np.arange(len(all_dates)),
                             OD.day_type_index(all_dates), OD.event_mask(all_dates, ref.events))
    version = datetime.now(C.TZ).strftime("%Y%m%d-%H%M")
    meta = dict(
        model_name=C.MODEL_NAME, model_version=version, trained_at=datetime.now(C.TZ).isoformat(),
        algorithm=("baseline + concert model, each sklearn HistGradientBoostingRegressor (loss=poisson), "
                   "plus OD destination shares"),
        features=dict(baseline=F.FEATURES_BASE, event=F.FEATURES_EVENT, event_exposure="event_attendance"), n_stations=len(ref.station_ids),
        training_days=[str(all_dates[0]), str(all_dates[-1])], evaluation_basis=C.EVALUATION_BASIS,
        holdout_days=C.HOLDOUT_DAYS, lag_features="none (lag-free, valid for any future timestamp)",
        libraries=dict(scikit_learn=sklearn.__version__, python=platform.python_version()),
        provenance=C.PROVENANCE,
    )
    metrics["model_version"] = version
    bundle = M.Bundle(meta, models, scale, list(ref.station_ids), shares)
    M.save(bundle)
    C.METRICS_PATH.write_text(json.dumps(metrics, indent=2, default=str))
    log.info("saved %s and %s (%.0fs total)", C.MODEL_PATH, C.METRICS_PATH, time.time() - t0)
    return metrics
