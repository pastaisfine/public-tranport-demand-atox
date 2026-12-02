"""Bulk load data/out/*.parquet into PostgreSQL with COPY (DATABASE_URL from .env)."""

from __future__ import annotations

import json
import logging
import os
import time

import polars as pl
import psycopg
from dotenv import load_dotenv

from atox_data import config

log = logging.getLogger("atox.load")

# Load order respects foreign keys. Downstream-layer tables are never truncated here.
TABLE_COLUMNS: dict[str, list[str]] = {
    "weather_locations": ["location_id", "name", "lat", "lon"],
    "stations": ["station_id", "name", "mode", "line_id", "lat", "lon", "in_scope", "in_demand_scope",
                 "is_interchange", "is_terminal", "centrality", "weather_location_id", "od_exits_available", "feed"],
    "station_gtfs_map": ["feed", "gtfs_stop_id", "station_id", "gtfs_stop_name", "match_rule"],
    "routes": ["route_id", "mode", "short_name", "long_name", "color", "feed", "in_scope"],
    "route_stops": ["route_id", "direction_id", "stop_sequence", "station_id", "travel_s"],
    "schedules": ["route_id", "direction_id", "day_type", "trip_id", "start_s", "end_s", "headway_s"],
    "calendar": ["cal_date", "dow", "is_weekend", "is_holiday", "holiday_name", "holiday_kl", "holiday_selangor",
                 "day_type"],
    "weather": ["location_id", "ts", "temperature_c", "precipitation_mm", "rain_mm", "weather_code",
                "weather_condition", "relative_humidity_pct"],
    "line_ridership_daily": ["line_id", "service_date", "ridership"],
    "events": ["event_id", "name", "event_type", "venue", "venue_key", "lat", "lon", "venue_capacity",
               "nearest_station_id", "event_date", "start_ts", "end_ts", "time_basis", "attendance",
               "attendance_basis", "role", "rail_share", "observed_excess_arrivals", "observed_excess_departures",
               "assumptions", "provenance", "source_url"],
    "assumptions": ["assumption_id", "scope", "details"],
    "station_capacity": ["station_id", "day_type", "slot", "services_15min", "boarding_capacity_15min",
                         "max_occupancy", "routes", "assumption_id"],
    "station_capacity_override": ["station_id", "service_date", "scenario", "slot", "services_15min",
                                  "boarding_capacity_15min", "event_id", "assumption_id"],
    "route_capacity": ["route_id", "direction_id", "day_type", "slot", "services_15min", "vehicle_capacity",
                       "capacity_15min", "assumption_id"],
    "station_demand_daily": ["station_id", "service_date", "entries", "exits", "provenance", "source"],
    "od_flows": ["origin_id", "dest_id", "service_date", "ridership"],
    "od_flows_15min": ["origin_id", "dest_id", "service_date", "scenario", "component", "event_id", "slots", "total"],
    "station_demand_15min": ["station_id", "service_date", "scenario", "entries", "exits", "event_entries",
                             "event_exits", "est_queue", "est_occupancy", "event_id"],
}
# Downstream layers: truncated with the data layer because they reference its tables.
# `walking_paths` is not listed: it has no foreign keys and survives a rebuild (reload it with `atox-opt load-walks`).
DOWNSTREAM = ("operations_log", "allocations", "recommendations", "optimization_runs", "predictions")
CHUNK_ROWS = 25_000


def connect() -> psycopg.Connection:
    load_dotenv(config.ROOT / ".env")
    url = os.environ.get("DATABASE_URL")
    if not url:
        raise SystemExit("DATABASE_URL is not set. Add it to .env, e.g. "
                         "postgresql://postgres:postgres@127.0.0.1:5432/atox")
    return psycopg.connect(url, autocommit=False, connect_timeout=20)


def migrate() -> list[str]:
    """Apply db/migrations/*.sql in filename order, once each (tracked in util.schema_migrations)."""
    applied = []
    with connect() as conn:
        conn.execute("create schema if not exists util")
        conn.execute("create table if not exists util.schema_migrations "
                     "(name text primary key, applied_at timestamptz not null default now())")
        done = {r[0] for r in conn.execute("select name from util.schema_migrations")}
        for path in sorted(config.MIGRATIONS_DIR.glob("*.sql")):
            if path.name in done:
                continue
            conn.execute(path.read_text())
            conn.execute("insert into util.schema_migrations (name) values (%s)", (path.name,))
            conn.commit()
            applied.append(path.name)
    return applied


def db_size_mb(conn: psycopg.Connection) -> float:
    return float(conn.execute("select pg_database_size(current_database()) / 1048576.0").fetchone()[0])


def _frames() -> dict[str, pl.DataFrame]:
    o = {p.stem: pl.read_parquet(p) for p in config.OUT_DIR.glob("*.parquet")}
    o["weather_locations"] = pl.DataFrame(
        [dict(location_id=k, name=v[0], lat=v[1], lon=v[2]) for k, v in config.WEATHER_LOCATIONS.items()])
    st_assump = o["station_capacity"]["assumptions"].unique()
    if len(st_assump) != 1:
        raise ValueError("expected a single station-capacity assumption set")
    ovr = o["station_capacity_override"]
    ovr_assump = ovr["assumptions"].unique()
    if len(ovr_assump) != 1:
        raise ValueError("expected a single event-night capacity assumption set")
    rc = o["route_capacity"].with_columns(("route_capacity:" + pl.col("route_id")).alias("assumption_id"))
    assumptions = pl.concat([
        pl.DataFrame({"assumption_id": ["station_capacity:v1"], "scope": ["station_capacity"],
                      "details": [st_assump[0]]}),
        pl.DataFrame({"assumption_id": ["event_service_extension:v1"], "scope": ["station_capacity_override"],
                      "details": [ovr_assump[0]]}),
        rc.select("assumption_id", pl.lit("route_capacity").alias("scope"), pl.col("assumptions").alias("details"))
        .unique("assumption_id"),
    ])
    o["assumptions"] = assumptions
    o["route_capacity"] = rc
    o["station_capacity"] = o["station_capacity"].with_columns(pl.lit("station_capacity:v1").alias("assumption_id"))
    o["station_capacity_override"] = ovr.with_columns(pl.lit("event_service_extension:v1").alias("assumption_id"))
    return o


def _copy(cur: psycopg.Cursor, table: str, df: pl.DataFrame, cols: list[str]) -> None:
    jsonish = {"assumptions", "details"} & set(cols)
    df = df.select(cols)
    with cur.copy(f"copy public.{table} ({', '.join(cols)}) from stdin") as cp:
        for row in df.iter_rows():
            if jsonish:
                row = tuple(json.dumps(json.loads(v)) if (c in jsonish and isinstance(v, str)) else v
                            for c, v in zip(cols, row))
            cp.write_row(row)


def load_all(force: bool = False) -> dict:
    frames = _frames()
    t0 = time.time()
    with connect() as conn:
        with conn.cursor() as cur:
            busy = {t: cur.execute(f"select count(*) from public.{t}").fetchone()[0] for t in DOWNSTREAM}
            if any(busy.values()) and not force:
                raise SystemExit(f"Downstream tables contain data {busy}; refusing to reload (use --force).")
            before = db_size_mb(conn)
            cur.execute("set statement_timeout = 0")
            # Downstream tables reference this layer's tables, so they must be truncated together.
            # Guarded above: they are empty, or the user passed --force.
            tables = ", ".join(f"public.{t}" for t in [*reversed(list(TABLE_COLUMNS)), *DOWNSTREAM])
            cur.execute(f"truncate {tables}")
        conn.commit()
        # COPY in chunks of CHUNK_ROWS. Postgres queues one foreign-key trigger event per row until
        # the statement ends, and a single 800k-row COPY exhausted the free-tier instance's memory
        # and crashed it. A failed run leaves a partial load: rerun `load`, which truncates first.
        with conn.cursor() as cur:
            cur.execute("set statement_timeout = 0")
            for table, cols in TABLE_COLUMNS.items():
                t = time.time()
                df = frames[table]
                for start in range(0, max(df.height, 1), CHUNK_ROWS):
                    _copy(cur, table, df.slice(start, CHUNK_ROWS), cols)
                    conn.commit()
                log.info("copied %-22s %9d rows %6.1fs", table, df.height, time.time() - t)
        with conn.cursor() as cur:
            conn.autocommit = True
            for table in TABLE_COLUMNS:
                cur.execute(f"analyze public.{table}")
        after = db_size_mb(conn)
    if after > config.DB_SIZE_BUDGET_MB:
        log.warning("database size %.0f MB exceeds the %d MB budget", after, config.DB_SIZE_BUDGET_MB)
    return dict(seconds=round(time.time() - t0, 1), size_before_mb=round(before, 1), size_after_mb=round(after, 1))
