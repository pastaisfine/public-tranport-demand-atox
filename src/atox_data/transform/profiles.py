"""15-minute time-of-day demand profiles.

Rapid Rail OD is published only as daily totals, so intraday shape must be assumed (PRD 11.1-11.4).
To keep the assumption grounded, profiles are derived from the only hourly OD ridership published
for the Klang Valley: KTM Komuter (data.gov.my `ridership_od_komuter`, 2026). Hourly shares are
smoothed, interpolated to 15-minute slots (service day 04:00-04:00) and masked to each station's
GTFS service hours. The weekday direction blend strength is config.TIDAL_GAIN.

Profiles:
  weekday_all        all weekday Komuter trips
  weekday_to_centre  weekday trips starting outside central KL (morning-heavy)
  weekday_from_centre weekday trips starting in central KL (evening-heavy)
  saturday, sunday_holiday
"""

from __future__ import annotations

import numpy as np
import polars as pl

from atox_data import config
from atox_data.extract.http import download

KOMUTER_URL = "https://storage.data.gov.my/transportation/ktmb/komuter_2026.parquet"
KOMUTER_CENTRAL = ["KL Sentral", "Kuala Lumpur", "Bank Negara", "Mid Valley", "Abdullah Hukum"]
PROFILE_NAMES = ("weekday_all", "weekday_to_centre", "weekday_from_centre", "saturday", "sunday_holiday")


def _hourly_to_slots(hourly: np.ndarray) -> np.ndarray:
    """24 hourly shares (clock hours 0-23) -> 96 service-day slot shares starting at DAY_START_MIN.
    Light smoothing removes Komuter's 30-min-headway bumps."""
    h = np.convolve(np.r_[hourly[-1], hourly, hourly[0]], [0.2, 0.6, 0.2], mode="valid")
    centres = np.arange(24) + 0.5
    x = (config.DAY_START_MIN / 60 + (np.arange(96) + 0.5) / 4.0) % 24
    s = np.interp(x, centres, h, period=24)
    s = np.clip(s, 0, None)
    return s / s.sum()


def komuter_profiles(holiday_dates: set, force: bool = False) -> dict[str, np.ndarray]:
    path = download(KOMUTER_URL, config.RAW_DIR / "komuter_2026.parquet", force=force)
    df = pl.read_parquet(path).with_columns(
        pl.col("date").cast(pl.Date), pl.col("time").str.slice(0, 2).cast(pl.Int8).alias("h"))
    df = df.with_columns(
        pl.when(pl.col("date").is_in(list(holiday_dates)) | (pl.col("date").dt.weekday() == 7))
        .then(pl.lit("sunday_holiday"))
        .when(pl.col("date").dt.weekday() == 6).then(pl.lit("saturday"))
        .otherwise(pl.lit("weekday")).alias("day_type"),
        pl.col("origin").is_in(KOMUTER_CENTRAL).alias("central_origin"),
    )

    def hourly(frame: pl.DataFrame) -> np.ndarray:
        g = frame.group_by("h").agg(pl.sum("ridership")).sort("h")
        arr = np.zeros(24)
        arr[g["h"].to_numpy()] = g["ridership"].to_numpy()
        return arr / arr.sum()

    wd = df.filter(pl.col("day_type") == "weekday")
    return {
        "weekday_all": _hourly_to_slots(hourly(wd)),
        "weekday_to_centre": _hourly_to_slots(hourly(wd.filter(~pl.col("central_origin")))),
        "weekday_from_centre": _hourly_to_slots(hourly(wd.filter(pl.col("central_origin")))),
        "saturday": _hourly_to_slots(hourly(df.filter(pl.col("day_type") == "saturday"))),
        "sunday_holiday": _hourly_to_slots(hourly(df.filter(pl.col("day_type") == "sunday_holiday"))),
    }


def pair_profiles(day_type: str, c_origin: np.ndarray, c_dest: np.ndarray,
                  profiles: dict[str, np.ndarray], gain: float | None = None) -> np.ndarray:
    """Profile matrix [n_pairs, 96] for OD pairs on a day type.

    Weekdays blend the all-trips profile with the tidal profile by direction score
    s = gain x (centrality(dest) - centrality(origin)), clipped to [-1, 1]: trips towards the centre
    are morning-heavy, trips away from it evening-heavy. Weekends/holidays are direction-neutral.
    """
    n = len(c_origin)
    if day_type != "weekday":
        return np.broadcast_to(profiles[day_type], (n, 96)).copy()
    g = config.TIDAL_GAIN if gain is None else gain
    s = np.clip(g * (c_dest - c_origin), -1.0, 1.0)[:, None]
    base = profiles["weekday_all"][None, :]
    toward = profiles["weekday_to_centre"][None, :]
    away = profiles["weekday_from_centre"][None, :]
    return np.where(s >= 0, (1 - s) * base + s * toward, (1 + s) * base + (-s) * away)


def service_masks(stations_ids: list[str], passings: pl.DataFrame) -> dict[str, dict[str, np.ndarray]]:
    """Boolean [96] mask per day_type per station: slots with at least one departing vehicle."""
    masks: dict[str, dict[str, np.ndarray]] = {dt: {} for dt in config.DAY_TYPES}
    g = passings.group_by("day_type", "station_id").agg(pl.col("slot").unique())
    for r in g.iter_rows(named=True):
        m = np.zeros(96, dtype=bool)
        m[np.asarray(r["slot"], dtype=int)] = True
        masks[r["day_type"]][r["station_id"]] = m
    for dt in config.DAY_TYPES:
        for sid in stations_ids:
            masks[dt].setdefault(sid, np.zeros(96, dtype=bool))
    return masks

