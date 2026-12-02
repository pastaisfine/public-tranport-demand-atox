"""ML layer configuration (PRD 4.2). Data-layer constants are reused from atox_data.config."""

from __future__ import annotations

from atox_data.config import (  # noqa: F401  (re-exported for the ML modules)
    DAY_START_MIN,
    EVENT_EXTENSION_ROUTES,
    EVENT_EXTENSION_UNTIL_MIN,
    OUT_DIR,
    ROOT,
    SEED,
    SLOT_MINUTES,
    SLOTS_PER_DAY,
    TZ,
)

TZ_NAME = str(TZ)
MODEL_DIR = ROOT / "data" / "models"
MODEL_PATH = MODEL_DIR / "model.joblib"
METRICS_PATH = MODEL_DIR / "metrics.json"

MODEL_NAME = "atox-hgb-share"

# Scope: rail + BRT stations with 15-minute demand (142). Bus stops are excluded because all of
# their demand is synthetic and apportioned from a network total (docs/database_overview.md, 9).
EXCLUDED_MODES = ("bus",)

# Time split: the last HOLDOUT_DAYS service days are held out for evaluation, then the final model
# is refit on every historical day. 14 days contain two full weeks plus the 2026-11-19/20 stadium
# nights and the 2026-11-28/29 arena nights.
HOLDOUT_DAYS = 14

# Live service.
AHEAD_SLOTS = 4          # current slot + the next 4 slots (one hour ahead)
TOP_N_DEFAULT = 5        # destinations returned per origin station
TOP_K_STORED = 10        # destinations kept in the share table (upper bound for ?top_n=)
EVENT_WINDOW_BEFORE_H = 4      # same window as the ml_features view
EVENT_WINDOW_AFTER_MIN = 90
EVENT_NEAR_VENUE_KM = 3.0      # "near venue" subset in the evaluation report

# OD share smoothing: pseudo-trips of prior mass blended into each (origin, day type, slot) cell.
OD_PRIOR_TRIPS = 50.0

DAY_TYPES = ("weekday", "saturday", "sunday_holiday")
DAY_TYPE_IDX = {d: i for i, d in enumerate(DAY_TYPES)}

# Fixed vocabularies so categorical codes are identical in training and live inference.
RAIN_FLAG_MM = 1.0       # hourly precipitation at or above this counts as rain
EVENT_TYPE_VOCAB = ("concert", "festival", "sports", "other")

PROVENANCE = "derived"
EVALUATION_BASIS = "simulation"
