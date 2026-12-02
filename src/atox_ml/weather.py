"""Weather for live slots: Open-Meteo forecast API, with a labelled climatology fallback.

Source labels returned with every forecast:
    open-meteo-forecast    every needed hour came from the forecast API
    climatology-fallback   the API failed; hourly means of the 2026 archive in data/out/weather.parquet
    mixed                  the API answered but some hours were missing and were filled from climatology
"""

from __future__ import annotations

import logging
import time
from datetime import datetime

import httpx
import polars as pl

from atox_data import config as DC
from atox_data.extract.context import weather_condition
from atox_ml import config as C

log = logging.getLogger("atox.weather")

FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
HOURLY = "temperature_2m,precipitation,rain,weather_code,relative_humidity_2m"
MIN_ROWS_FOR_MONTH_CLIMATOLOGY = 7


def fetch_forecast(timeout: float = 8.0, retries: int = 2) -> pl.DataFrame:
    """Hourly forecast for the six weather points. Raises on failure (caller falls back)."""
    locs = list(DC.WEATHER_LOCATIONS.items())
    params = dict(latitude=",".join(str(v[1]) for _, v in locs), longitude=",".join(str(v[2]) for _, v in locs),
                  hourly=HOURLY, timezone=C.TZ_NAME, forecast_days=2)
    last: Exception | None = None
    for attempt in range(retries + 1):
        try:
            r = httpx.get(FORECAST_URL, params=params, timeout=timeout)
            r.raise_for_status()
            body = r.json()
            body = body if isinstance(body, list) else [body]
            if len(body) != len(locs):
                raise ValueError(f"expected {len(locs)} locations, got {len(body)}")
            frames = []
            for (loc_id, _), data in zip(locs, body):
                h = data["hourly"]
                frames.append(pl.DataFrame({
                    "location_id": loc_id, "ts_local": h["time"], "temperature_c": h["temperature_2m"],
                    "precipitation_mm": h["precipitation"], "weather_code": h["weather_code"]},
                    schema_overrides={"temperature_c": pl.Float64, "precipitation_mm": pl.Float64,
                                      "weather_code": pl.Int16}))
            df = pl.concat(frames).with_columns(
                pl.col("ts_local").str.to_datetime("%Y-%m-%dT%H:%M").dt.replace_time_zone(C.TZ_NAME).alias("ts"))
            return df.drop("ts_local").with_columns(weather_condition(pl.col("weather_code")).alias("weather_condition"))
        except Exception as e:  # noqa: BLE001 - any failure triggers the fallback
            last = e
            log.warning("Open-Meteo forecast attempt %d/%d failed: %s", attempt + 1, retries + 1, e)
            time.sleep(0.5 * (attempt + 1))
    raise RuntimeError(f"Open-Meteo forecast unavailable: {last}")


def climatology(archive: pl.DataFrame, hours: list[datetime]) -> pl.DataFrame:
    """Typical weather per location for the requested hours, from the archive in data/out/weather.parquet."""
    a = archive.with_columns(pl.col("ts").dt.month().alias("m"), pl.col("ts").dt.hour().alias("h"))
    by_month = a.group_by("location_id", "m", "h").agg(
        pl.len().alias("n"), pl.col("temperature_c").mean(), pl.col("precipitation_mm").mean(),
        pl.col("weather_condition").mode().first())
    by_hour = a.group_by("location_id", "h").agg(
        pl.col("temperature_c").mean(), pl.col("precipitation_mm").mean(), pl.col("weather_condition").mode().first())
    local = [h.astimezone(C.TZ) for h in hours]
    want = pl.DataFrame({"ts": local}, schema={"ts": pl.Datetime("us", C.TZ_NAME)})
    want = want.with_columns(pl.col("ts").dt.truncate("1h"), pl.col("ts").dt.month().alias("m"),
                             pl.col("ts").dt.hour().alias("h")).unique()
    locs = pl.DataFrame({"location_id": list(DC.WEATHER_LOCATIONS)})
    w = want.join(locs, how="cross")
    w = (w.join(by_month, on=["location_id", "m", "h"], how="left")
         .join(by_hour, on=["location_id", "h"], how="left", suffix="_h"))
    use_m = pl.col("n").fill_null(0) >= MIN_ROWS_FOR_MONTH_CLIMATOLOGY
    return w.select(
        "location_id", "ts",
        pl.when(use_m).then(pl.col("temperature_c")).otherwise(pl.col("temperature_c_h")).alias("temperature_c"),
        pl.when(use_m).then(pl.col("precipitation_mm")).otherwise(pl.col("precipitation_mm_h")).alias("precipitation_mm"),
        pl.when(use_m).then(pl.col("weather_condition")).otherwise(pl.col("weather_condition_h")).alias("weather_condition"))


def get_weather(archive: pl.DataFrame, hours: list[datetime], fetch=fetch_forecast) -> tuple[pl.DataFrame, str]:
    """Weather rows (location_id, ts, temperature_c, precipitation_mm, weather_condition) for `hours`.

    `fetch` is injectable so tests do not touch the network.
    """
    clim = climatology(archive, hours)
    try:
        fc = fetch().select("location_id", "ts", "temperature_c", "precipitation_mm", "weather_condition")
    except Exception as e:  # noqa: BLE001
        log.warning("using climatology fallback: %s", e)
        return clim, "climatology-fallback"
    merged = (clim.join(fc, on=["location_id", "ts"], how="left", suffix="_fc")
              .with_columns(pl.col("temperature_c_fc").is_not_null().alias("from_fc")))
    out = merged.select(
        "location_id", "ts",
        pl.coalesce("temperature_c_fc", "temperature_c").alias("temperature_c"),
        pl.coalesce("precipitation_mm_fc", "precipitation_mm").alias("precipitation_mm"),
        pl.when(pl.col("from_fc")).then(pl.col("weather_condition_fc")).otherwise(pl.col("weather_condition"))
        .alias("weather_condition"))
    n_fc = int(merged["from_fc"].sum())
    source = "open-meteo-forecast" if n_fc == merged.height else ("climatology-fallback" if n_fc == 0 else "mixed")
    return out, source
