"""GTFS Static (Prasarana) extraction: rapid-rail-kl and rapid-bus-kl feeds from data.gov.my."""

from __future__ import annotations

import io
import zipfile
from dataclasses import dataclass
from pathlib import Path

import polars as pl

from atox_data import config
from atox_data.extract.http import download


@dataclass
class Feed:
    name: str
    stops: pl.DataFrame
    routes: pl.DataFrame
    trips: pl.DataFrame
    stop_times: pl.DataFrame
    frequencies: pl.DataFrame
    calendar: pl.DataFrame


def fetch_zip(category: str, force: bool = False) -> Path:
    dest = config.RAW_DIR / f"gtfs_{category}.zip"
    return download(config.GTFS_URL.format(category=category), dest, force=force, rate_limited=True)


def _read(zf: zipfile.ZipFile, name: str) -> pl.DataFrame:
    # Skip __MACOSX resource-fork entries shipped inside the Prasarana zips.
    member = next(n for n in zf.namelist() if n.split("/")[-1] == name and "__MACOSX" not in n)
    raw = zf.read(member).decode("utf-8-sig")
    df = pl.read_csv(io.StringIO(raw), infer_schema_length=0)  # all strings; cast explicitly below
    return df.with_columns(pl.col(pl.String).str.strip_chars())


def time_to_seconds(col: str) -> pl.Expr:
    """GTFS H:MM:SS (not zero-padded, may exceed 24h) -> seconds after midnight."""
    parts = pl.col(col).str.split(":")
    return (
        parts.list.get(0).cast(pl.Int32) * 3600
        + parts.list.get(1).cast(pl.Int32) * 60
        + parts.list.get(2).cast(pl.Int32)
    )


def load_feed(category: str, force: bool = False) -> Feed:
    path = fetch_zip(category, force=force)
    with zipfile.ZipFile(path) as zf:
        stops = _read(zf, "stops.txt").with_columns(
            pl.col("stop_lat").cast(pl.Float64), pl.col("stop_lon").cast(pl.Float64)
        )
        routes = _read(zf, "routes.txt")
        trips = _read(zf, "trips.txt").with_columns(pl.col("direction_id").cast(pl.Int8))
        stop_times = _read(zf, "stop_times.txt").with_columns(
            pl.col("stop_sequence").cast(pl.Int32),
            time_to_seconds("arrival_time").alias("arrival_s"),
            time_to_seconds("departure_time").alias("departure_s"),
        )
        frequencies = _read(zf, "frequencies.txt").with_columns(
            time_to_seconds("start_time").alias("start_s"),
            time_to_seconds("end_time").alias("end_s"),
            pl.col("headway_secs").cast(pl.Int32),
        )
        calendar = _read(zf, "calendar.txt")
    return Feed(category, stops, routes, trips, stop_times, frequencies, calendar)
