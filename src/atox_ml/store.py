"""Persist live forecasts in the `predictions` table (idempotent upsert, see migration 005)."""

from __future__ import annotations

import logging

import psycopg

from atox_ml import config as C
from atox_ml.live import Snapshot

log = logging.getLogger("atox.store")

UPSERT = """
insert into public.predictions
  (model_name, model_version, station_id, dest_id, target_ts, horizon_min, predicted_entries, predicted_exits,
   scenario, is_failed, evaluation_basis, provenance)
values (%s, %s, %s, %s, %s, %s, %s, %s, 'historical', %s, 'simulation', 'derived')
on conflict (model_name, model_version, station_id, dest_id, target_ts, horizon_min, scenario)
do update set created_at = now(), predicted_entries = excluded.predicted_entries,
              predicted_exits = excluded.predicted_exits, is_failed = excluded.is_failed
"""


def snapshot_rows(snap: Snapshot, top_n: int = C.TOP_N_DEFAULT) -> list[tuple]:
    """Station-level rows (dest_id null) plus the top-N OD rows for each station and slot.

    Failed forecasts are stored with null numbers and is_failed = true so a consumer can never
    mistake them for a prediction (PRD 8).
    """
    rows: list[tuple] = []
    for r in snap.rows:
        base = (snap.model_name, snap.model_version, r.station_id)
        rows.append((*base, None, r.target_ts, r.horizon_min, r.entries, r.exits, r.is_failed))
        if not r.is_failed:
            for dest, pax in r.od[:top_n]:
                rows.append((*base, dest, r.target_ts, r.horizon_min, pax, None, False))
    return rows


def persist(snap: Snapshot, conn: psycopg.Connection | None = None, top_n: int = C.TOP_N_DEFAULT) -> int:
    rows = snapshot_rows(snap, top_n)
    own = conn is None
    if own:
        from atox_data.load.db import connect
        conn = connect()
    try:
        with conn.cursor() as cur:
            cur.executemany(UPSERT, rows)
        conn.commit()
    finally:
        if own:
            conn.close()
    log.info("stored %d prediction rows for slot %s", len(rows), snap.current_slot_start)
    return len(rows)
