"""Rapid Rail and BRT daily origin-destination ridership (data.gov.my, local CSV copies).

Source files: csv data/rapidrail_2026_daily.csv (ridership_od_rapidrail_daily) and
csv data/brt_2026_daily.csv (ridership_od_brt_daily). Columns: origin,destination,date,ridership.
Station values are "<CODE>: <Name>"; "A0: All Stations" is the station-total aggregate.
"""

from __future__ import annotations

from datetime import date

import polars as pl

from atox_data import config

CODE_RE = r"^([A-Z]+\d*[A-Z]?):"


def _scan(path) -> pl.LazyFrame:
    return (
        pl.scan_csv(path, schema={"origin": pl.String, "destination": pl.String, "date": pl.String,
                                  "ridership": pl.Int64})
        .with_columns(
            pl.col("date").str.to_date("%Y-%m-%d %H:%M:%S").alias("service_date"),
            pl.col("origin").str.extract(CODE_RE).alias("origin_id"),
            pl.col("destination").str.extract(CODE_RE).alias("dest_id"),
            pl.col("origin").str.replace(CODE_RE, "").str.strip_chars().alias("origin_name"),
            pl.col("destination").str.replace(CODE_RE, "").str.strip_chars().alias("dest_name"),
        )
    )


def _prefix(col: str) -> pl.Expr:
    return pl.col(col).str.extract(r"^([A-Z]+)")


def scan_all() -> pl.LazyFrame:
    """Rail + BRT OD rows with at least one PRD 3.2 in-scope end (A0 aggregates kept).

    Trips between an in-scope station and the Monorail / Shah Alam line are kept so that in-scope
    station entries and exits reconcile with the actual A0 totals; trips with both ends out of
    scope are dropped.
    """
    lf = pl.concat([_scan(config.RAIL_OD_CSV), _scan(config.BRT_OD_CSV)])
    ins = list(config.IN_SCOPE_OD_PREFIXES)
    o_in = _prefix("origin_id").is_in(ins); d_in = _prefix("dest_id").is_in(ins)
    o_a0 = pl.col("origin_id") == config.A0_CODE; d_a0 = pl.col("dest_id") == config.A0_CODE
    return lf.filter((o_in | d_in) & ~(o_a0 & d_a0))


def station_codes() -> pl.DataFrame:
    """Distinct in-scope OD station codes with their OD-file display names."""
    lf = scan_all()
    codes = pl.concat([
        lf.select(pl.col("origin_id").alias("station_id"), pl.col("origin_name").alias("name")),
        lf.select(pl.col("dest_id").alias("station_id"), pl.col("dest_name").alias("name")),
    ]).filter(pl.col("station_id") != config.A0_CODE).unique().collect()
    return codes.sort("station_id")


def station_daily(start: date, end: date) -> pl.DataFrame:
    """Actual daily entries/exits per in-scope station from the A0 aggregate rows.

    X -> A0 is entries at X; A0 -> X is exits at X. A0 equals the sum of OD pairs in the source.
    """
    lf = scan_all().filter(pl.col("service_date").is_between(start, end))
    entries = lf.filter(pl.col("dest_id") == config.A0_CODE).select(
        pl.col("origin_id").alias("station_id"), "service_date", pl.col("ridership").alias("entries"))
    exits = lf.filter(pl.col("origin_id") == config.A0_CODE).select(
        pl.col("dest_id").alias("station_id"), "service_date", pl.col("ridership").alias("exits"))
    out = entries.join(exits, on=["station_id", "service_date"], how="full", coalesce=True)
    return out.filter(_prefix("station_id").is_in(list(config.IN_SCOPE_OD_PREFIXES))).collect()


def od_daily(start: date, end: date, drop_zero: bool = True) -> pl.DataFrame:
    """Actual daily station-to-station flows (A0 aggregate rows removed)."""
    lf = scan_all().filter(
        pl.col("service_date").is_between(start, end),
        pl.col("origin_id") != config.A0_CODE,
        pl.col("dest_id") != config.A0_CODE,
    )
    if drop_zero:
        lf = lf.filter(pl.col("ridership") > 0)
    return lf.select("origin_id", "dest_id", "service_date", "ridership").collect().sort(
        "service_date", "origin_id", "dest_id")
