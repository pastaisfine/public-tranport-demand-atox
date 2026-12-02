"""Calendar (public holidays), weather (Open-Meteo archive) and headline line ridership."""

from __future__ import annotations

from datetime import date, timedelta

import holidays
import polars as pl

from atox_data import config
from atox_data.extract.http import download, get_json


def day_type(d: date, is_holiday: bool) -> str:
    if is_holiday or d.weekday() == 6:
        return "sunday_holiday"
    if d.weekday() == 5:
        return "saturday"
    return "weekday"


def build_calendar(start: date, end: date) -> pl.DataFrame:
    """One row per date. Holiday = gazetted holiday in KL (KUL) or Selangor (SGR), incl. observed days."""
    years = list(range(start.year, end.year + 1))
    kul = holidays.Malaysia(subdiv="KUL", years=years)
    sgr = holidays.Malaysia(subdiv="SGR", years=years)
    rows = []
    d = start
    while d <= end:
        names = sorted({*(kul.get_list(d)), *(sgr.get_list(d))})
        is_hol = bool(names)
        rows.append(dict(
            cal_date=d, dow=d.isoweekday(), is_weekend=d.weekday() >= 5, is_holiday=is_hol,
            holiday_name="; ".join(names) if names else None,
            holiday_kl=d in kul, holiday_selangor=d in sgr, day_type=day_type(d, is_hol),
        ))
        d += timedelta(days=1)
    return pl.DataFrame(rows)


def fetch_weather(start: date, end: date, force: bool = False) -> pl.DataFrame:
    """Hourly reanalysis weather per location from the Open-Meteo archive (CC BY 4.0)."""
    frames = []
    for loc_id, (_name, lat, lon) in config.WEATHER_LOCATIONS.items():
        cache = config.RAW_DIR / f"weather_{loc_id}_{start}_{end}.json"
        if cache.exists() and not force:
            import json
            data = json.loads(cache.read_text())
        else:
            data = get_json(config.OPEN_METEO_ARCHIVE, dict(
                latitude=lat, longitude=lon, start_date=str(start), end_date=str(end),
                hourly="temperature_2m,precipitation,rain,weather_code,relative_humidity_2m",
                timezone="Asia/Kuala_Lumpur"))
            import json
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps(data))
        h = data["hourly"]
        frames.append(pl.DataFrame({
            "location_id": loc_id,
            "ts_local": h["time"],
            "temperature_c": h["temperature_2m"],
            "precipitation_mm": h["precipitation"],
            "rain_mm": h["rain"],
            "weather_code": h["weather_code"],
            "relative_humidity_pct": h["relative_humidity_2m"],
        }))
    df = pl.concat(frames).with_columns(
        pl.col("ts_local").str.to_datetime("%Y-%m-%dT%H:%M").dt.replace_time_zone(str(config.TZ)).alias("ts"),
    ).drop("ts_local")
    return df.with_columns(
        pl.col("weather_code").cast(pl.Int16),
        pl.col("relative_humidity_pct").cast(pl.Int16),
        weather_condition=weather_condition(pl.col("weather_code")),
    )


def weather_condition(code: pl.Expr) -> pl.Expr:
    """WMO weather code -> coarse condition label (Open-Meteo documentation)."""
    return (
        pl.when(code <= 1).then(pl.lit("clear"))
        .when(code <= 3).then(pl.lit("cloudy"))
        .when(code <= 48).then(pl.lit("fog"))
        .when(code <= 57).then(pl.lit("drizzle"))
        .when(code <= 67).then(pl.lit("rain"))
        .when(code <= 77).then(pl.lit("snow"))
        .when(code <= 82).then(pl.lit("rain_showers"))
        .otherwise(pl.lit("thunderstorm"))
    )


HEADLINE_COLUMNS = {
    "rail_lrt_ampang": "AG_PH",  # Ampang + Sri Petaling reported together as "LRT Ampang Line"
    "rail_lrt_kj": "KJ",
    "rail_mrt_kajang": "KGL",
    "rail_mrt_pjy": "PYL",
    "bus_rkl": "BUS",
}


def fetch_headline(force: bool = False) -> pl.DataFrame:
    """Daily line totals (ridership_headline), long format, in-scope lines only."""
    path = download(config.HEADLINE_URL, config.RAW_DIR / "ridership_headline.parquet", force=force)
    df = pl.read_parquet(path).with_columns(pl.col("date").cast(pl.Date))
    long = df.select(["date", *HEADLINE_COLUMNS]).unpivot(index="date", variable_name="column",
                                                          value_name="ridership")
    return long.with_columns(
        pl.col("column").replace_strict(HEADLINE_COLUMNS).alias("line_id"),
    ).filter(pl.col("ridership").is_not_null()).rename({"date": "service_date"})
