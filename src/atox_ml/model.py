"""Trained model bundle and station-level prediction (PRD 4.2 items 1, 2, 6, 7).

Design: demand(station, slot) = baseline demand + concert demand.
* Baseline model: normal travel, from clock, calendar, rain and station descriptors.
* Event model:    extra concert passengers per attendee, from time relative to the show, distance to the
                  venue and station descriptors. Multiplied by the attendance, active only inside the
                  event window.
Both are scikit-learn HistGradientBoostingRegressor with a Poisson loss (counts, native NaN and
categorical handling). The split exists because a single model tied concert peaks to the clock time
of the few large shows in 56 days and mis-forecast a show that ends earlier (docs/ml_overview.md, 5).
"""

from __future__ import annotations

from dataclasses import dataclass

import joblib
import numpy as np
import polars as pl
from sklearn.ensemble import HistGradientBoostingRegressor

from atox_ml import config as C
from atox_ml import features as F
from atox_ml.od import OdShares

EVENT_RATE_SCALE = 1000.0  # event model target = passengers per 1,000 attendees

# No early stopping: its validation split is random, which leaks across neighbouring 15-minute slots.
PARAMS = {
    "base": dict(learning_rate=0.08, max_iter=350, max_leaf_nodes=63, min_samples_leaf=40, l2_regularization=1.0),
    "event": dict(learning_rate=0.08, max_iter=300, max_leaf_nodes=15, min_samples_leaf=20, l2_regularization=1.0),
}


def new_regressor(kind: str) -> HistGradientBoostingRegressor:
    _, cat_idx = F.feature_spec(kind)
    return HistGradientBoostingRegressor(loss="poisson", categorical_features=cat_idx, early_stopping=False,
                                         random_state=C.SEED, **PARAMS[kind])


@dataclass
class Models:
    entries_base: HistGradientBoostingRegressor
    entries_event: HistGradientBoostingRegressor
    exits_base: HistGradientBoostingRegressor
    exits_event: HistGradientBoostingRegressor


@dataclass
class Bundle:
    meta: dict
    models: Models
    scale: pl.DataFrame
    station_ids: list[str]
    shares: OdShares

    @property
    def version(self) -> str:
        return self.meta["model_version"]


def save(bundle: Bundle) -> None:
    C.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, C.MODEL_PATH, compress=3)


def load() -> Bundle:
    if not C.MODEL_PATH.exists():
        raise FileNotFoundError(f"{C.MODEL_PATH} not found. Run `uv run atox-ml train` first.")
    return joblib.load(C.MODEL_PATH)


def _predict_parts(base: HistGradientBoostingRegressor, event: HistGradientBoostingRegressor, feats: pl.DataFrame,
                   target: str) -> tuple[np.ndarray, np.ndarray]:
    """(baseline, concert) forecast per row. The concert part is 0 outside the event window."""
    pred = np.clip(base.predict(F.to_matrix(feats, target, "base")), 0, None).astype(np.float64)
    concert = np.zeros_like(pred)
    in_event = feats["event_indicator"].to_numpy()
    if in_event.any():
        sub = feats.filter(pl.col("event_indicator"))
        rate = np.clip(event.predict(F.to_matrix(sub, target, "event")), 0, None)
        att = sub["event_attendance"].fill_null(0).to_numpy().astype(np.float64)
        concert[in_event] = rate / EVENT_RATE_SCALE * att
    return pred, concert


def _predict_target(base: HistGradientBoostingRegressor, event: HistGradientBoostingRegressor, feats: pl.DataFrame,
                    target: str) -> np.ndarray:
    b, c = _predict_parts(base, event, feats, target)
    return b + c


def predict_station_parts(models: Models, feats: pl.DataFrame) -> pl.DataFrame:
    """Like `predict_stations`, with the entries split into `pred_entries_base` and `pred_entries_event`.

    The PRD 4.3 optimizer needs the split: only the concert part of a crowd can be redirected, the
    baseline is a station's own normal demand. Same service-hour gating as `predict_stations`;
    `pred_entries` = base + event.
    """
    pb, pc = _predict_parts(models.entries_base, models.entries_event, feats, "entries")
    px = _predict_target(models.exits_base, models.exits_event, feats, "exits")
    in_service = feats["in_service"].to_numpy()
    has_exits = feats["od_exits_available"].to_numpy()
    pb, pc = np.where(in_service, pb, 0.0), np.where(in_service, pc, 0.0)
    return feats.with_columns(
        pl.Series("pred_entries_base", pb), pl.Series("pred_entries_event", pc), pl.Series("pred_entries", pb + pc),
        pl.Series("pred_exits", np.where(has_exits, px, np.nan)).fill_nan(None))


def predict_stations(models: Models, feats: pl.DataFrame) -> pl.DataFrame:
    """Add `pred_entries` / `pred_exits` (floats >= 0) to a feature table from `features.assemble`.

    Entries are forced to 0 where the station has no service (timetable plus the concert-night
    extension). Entries never occur there in the data. Exits are not gated, because passengers
    still alight shortly after the last departures. Stations without exit data get null exits.
    """
    pe = _predict_target(models.entries_base, models.entries_event, feats, "entries")
    px = _predict_target(models.exits_base, models.exits_event, feats, "exits")
    in_service = feats["in_service"].to_numpy()
    has_exits = feats["od_exits_available"].to_numpy()
    return feats.with_columns(
        pl.Series("pred_entries", np.where(in_service, pe, 0.0)),
        pl.Series("pred_exits", np.where(has_exits, px, np.nan)).fill_nan(None),
    )
