"""Tests for the ML layer (PRD 4.2): features, weather fallback, OD split, live forecast, API, storage.

Tests that need the trained model (`uv run atox-ml train`) or the database skip themselves when it is
missing. Nothing here calls the Open-Meteo API: the fetcher is injected.
"""

from __future__ import annotations

import os
from datetime import date, datetime, timedelta

import numpy as np
import polars as pl
import pytest
from fastapi.testclient import TestClient

from atox_ml import config as C
from atox_ml import features as F
from atox_ml import live, metrics, store, weather
from atox_ml.api import LiveService, create_app

TZ = C.TZ


def at(y, m, d, hh, mm=0) -> datetime:
    return datetime(y, m, d, hh, mm, tzinfo=TZ)


def offline():
    raise RuntimeError("offline in tests")


@pytest.fixture(scope="module")
def forecaster():
    if not C.MODEL_PATH.exists():
        pytest.skip("trained model not found; run `uv run atox-ml train`")
    return live.Forecaster.from_disk()


@pytest.fixture(scope="module")
def db():
    from dotenv import load_dotenv
    import psycopg
    load_dotenv(C.ROOT / ".env")
    try:
        conn = psycopg.connect(os.environ["DATABASE_URL"], connect_timeout=3)
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"database not reachable: {e}")
    yield conn
    conn.close()


# ----------------------------------------------------------------------------- time and metrics

@pytest.mark.parametrize("ts,expected", [
    (at(2026, 12, 2, 4, 0), (date(2026, 12, 2), 0)),
    (at(2026, 12, 2, 6, 0), (date(2026, 12, 2), 8)),
    (at(2026, 12, 2, 22, 0), (date(2026, 12, 2), 72)),
    (at(2026, 12, 3, 0, 0), (date(2026, 12, 2), 80)),     # after midnight belongs to the previous service day
    (at(2026, 12, 3, 3, 59), (date(2026, 12, 2), 95)),
    (at(2026, 12, 3, 4, 0), (date(2026, 12, 3), 0)),
])
def test_service_slot_mapping(ts, expected):
    assert F.service_slot_of(ts) == expected


def test_floor_slot_rounds_down_to_quarter_hour():
    assert live.floor_slot(at(2026, 12, 2, 13, 14)) == at(2026, 12, 2, 13, 0)
    assert live.floor_slot(at(2026, 12, 2, 13, 15)) == at(2026, 12, 2, 13, 15)
    assert live.floor_slot(at(2026, 12, 2, 13, 44)) == at(2026, 12, 2, 13, 30)


def test_metrics_known_values():
    y, p = np.array([10.0, 20.0, 30.0]), np.array([12.0, 18.0, 33.0])
    assert metrics.mae(y, p) == pytest.approx(7 / 3)
    assert metrics.rmse(y, p) == pytest.approx(np.sqrt((4 + 4 + 9) / 3))
    assert metrics.wape(y, p) == pytest.approx(7 / 60)
    assert np.isnan(metrics.wape(np.zeros(3), p))


# ----------------------------------------------------------------------------- features and leakage

def test_features_exclude_leakage_columns():
    used = set(F.FEATURES_BASE) | set(F.FEATURES_EVENT)
    banned = {"event_entries", "event_exits", "est_queue", "est_occupancy", "component", "y_entries", "y_exits",
              "y_event_entries", "y_event_exits", "entries_lag_672", "entries_lag_1", "entries_lag_96"}
    assert not used & banned
    assert not (set(F.FEATURES_EVENT) & {"slot", "hour"}), "event model must not see the wall clock"


@pytest.fixture(scope="module")
def training_frame():
    return F.build_training_frame(F.load_reference())


def test_training_frame_is_historical_rail_and_brt_only(training_frame):
    assert training_frame["service_date"].min() == date(2026, 10, 6)
    assert training_frame["service_date"].max() == date(2026, 11, 30)
    assert training_frame["station_id"].n_unique() == 142
    assert not training_frame.filter(pl.col("event_id") == 100).height, "demo event must never be in training"
    assert training_frame.filter(pl.col("mode") == "bus").is_empty()


def test_no_entries_outside_service_rule(training_frame):
    bad = training_frame.filter((pl.col("y_entries") > 0) & ~pl.col("in_service"))
    assert bad.is_empty()


def test_baseline_plus_event_equals_total(training_frame):
    d = training_frame.filter((pl.col("y_base_entries") + pl.col("y_event_entries") != pl.col("y_entries")))
    assert d.is_empty()
    assert training_frame["y_base_entries"].min() >= 0


def test_features_match_database_view(training_frame, db):
    rows = db.execute(
        "select station_id, service_date, slot, hour, dow, is_holiday, event_indicator, km_to_event, target_entries "
        "from ml_features where training_eligible and service_date = any(%s::date[]) and station_id in ('SP17','KJ10','KG18')",
        ([date(2026, 11, 4), date(2026, 11, 25)],)).fetchall()
    dbf = pl.DataFrame(rows, schema=["station_id", "service_date", "slot", "h", "d", "hol", "ev", "km", "t"], orient="row")
    m = training_frame.join(dbf, on=["station_id", "service_date", "slot"])
    assert m.height == dbf.height > 0
    assert m.filter((pl.col("hour") != pl.col("h")) | (pl.col("dow") != pl.col("d")) | (pl.col("is_holiday") != pl.col("hol"))
                    | (pl.col("event_indicator") != pl.col("ev")) | (pl.col("y_entries") != pl.col("t"))).is_empty()
    assert m.filter(pl.col("km").is_not_null() & ((pl.col("km_to_event") - pl.col("km").cast(pl.Float64)).abs() > 0.011)).is_empty()


# ----------------------------------------------------------------------------- weather fallback

def _archive():
    return pl.read_parquet(C.OUT_DIR / "weather.parquet")


def test_weather_falls_back_to_climatology_when_api_fails():
    hours = [at(2026, 12, 2, 13, 0) + timedelta(minutes=15 * i) for i in range(5)]
    df, source = weather.get_weather(_archive(), hours, fetch=offline)
    assert source == "climatology-fallback"
    assert df["temperature_c"].null_count() == 0
    assert df["location_id"].n_unique() == 6


def test_weather_uses_forecast_when_available_and_labels_mixed():
    hours = [at(2026, 12, 2, 13, 0), at(2026, 12, 2, 14, 0)]
    full = pl.DataFrame({"location_id": ["KL_CITY", "KL_CITY"], "ts": [h.replace(minute=0) for h in hours],
                         "temperature_c": [33.0, 34.0], "precipitation_mm": [0.0, 2.0], "weather_condition": ["clear", "rain"]},
                        schema_overrides={"ts": pl.Datetime("us", C.TZ_NAME)})
    df, source = weather.get_weather(_archive(), hours, fetch=lambda: full)
    assert source == "mixed"      # only one of six locations is covered by the fake forecast
    kl = df.filter(pl.col("location_id") == "KL_CITY").sort("ts")
    assert kl["temperature_c"].to_list() == [33.0, 34.0]


# ----------------------------------------------------------------------------- OD split

def test_od_shares_are_valid_probabilities(forecaster):
    sh = forecaster.bundle.shares
    assert sh.share.shape[1:4] == (3, 2, C.SLOTS_PER_DAY)
    assert (sh.share >= 0).all() and (sh.share.sum(axis=-1) <= 1.0001).all()
    assert (np.diff(sh.share, axis=-1) <= 1e-7).all(), "top destinations must be in descending order"


# ----------------------------------------------------------------------------- live forecast

def test_forecast_has_current_plus_four_slots_for_every_station(forecaster):
    snap = forecaster.forecast(at(2026, 12, 2, 14, 7), fetch=offline)
    assert snap.current_slot_start == at(2026, 12, 2, 14, 0)
    assert [s.horizon_min for s in snap.slots] == [0, 15, 30, 45, 60]
    assert len(snap.rows) == 142 * 5
    ok = [r for r in snap.rows if not r.is_failed]
    assert all(r.entries >= 0 for r in ok)
    assert all(sum(p for _, p in r.od) <= r.entries for r in ok), "OD passengers must not exceed station entries"
    assert snap.weather_source == "climatology-fallback"


def test_forecast_outside_service_hours_uses_real_clock_and_returns_zero_entries(forecaster):
    snap = forecaster.forecast(at(2026, 12, 3, 2, 30), fetch=offline)     # 02:30, nothing runs
    assert snap.current_slot_start == at(2026, 12, 3, 2, 30)
    assert all(r.entries == 0 and not r.in_service for r in snap.rows if r.horizon_min == 0)
    assert all(p == 0 for r in snap.rows for _, p in r.od)


def test_concert_night_peaks_at_nearest_station(forecaster):
    """BTS night 1 (events table, 2026-12-12, show ends 22:30): SP17 must surge, a far station must not."""
    snap = forecaster.forecast(at(2026, 12, 12, 22, 30), fetch=offline)
    sp = {r.horizon_min: r for r in snap.rows if r.station_id == "SP17"}
    far = {r.horizon_min: r for r in snap.rows if r.station_id == "BRT03"}
    assert snap.slots[0].event and snap.slots[0].event["event_id"] == 21
    assert max(r.entries for r in sp.values()) > 4000
    assert max(r.entries for r in far.values()) < 500
    assert sp[15].entries > sp[0].entries, "peak is shortly after the show ends"


def test_demo_event_is_never_used_for_live_forecasts(forecaster):
    snap = forecaster.forecast(at(2026, 11, 30, 22, 30), fetch=offline)    # demo day = 2026-11-30
    assert snap.slots[0].event is None or snap.slots[0].event["event_id"] != 100


# ----------------------------------------------------------------------------- API

class Clock:
    def __init__(self, t):
        self.t = t

    def __call__(self):
        return self.t


@pytest.fixture()
def client_and_clock(forecaster):
    clock = Clock(at(2026, 12, 2, 14, 7))
    svc = LiveService(forecaster, persist=None, clock=clock, fetch=offline)
    with TestClient(create_app(svc, start_scheduler=False)) as client:
        yield client, clock, svc


def test_live_demand_schema_and_defaults(client_and_clock):
    client, _, _ = client_and_clock
    r = client.get("/live-demand")
    assert r.status_code == 200
    body = r.json()
    assert body["model"]["evaluation_basis"] == "simulation" and body["model"]["provenance"] == "derived"
    assert [s["horizon_min"] for s in body["slots"]] == [0, 15, 30, 45, 60]
    assert body["slots"][0]["is_current"] and len(body["slots"][0]["stations"]) == 142
    st = body["slots"][0]["stations"][0]
    assert len(st["top_destinations"]) == C.TOP_N_DEFAULT
    assert any("simulation" in n.lower() for n in body["notes"])


def test_live_demand_filters_and_top_n(client_and_clock):
    client, _, _ = client_and_clock
    body = client.get("/live-demand", params={"station_id": "SP17", "top_n": 3, "slots": 2}).json()
    assert len(body["slots"]) == 2
    assert [s["station_id"] for s in body["slots"][0]["stations"]] == ["SP17"]
    assert len(body["slots"][0]["stations"][0]["top_destinations"]) == 3
    ph = client.get("/live-demand", params={"line_id": "PH", "slots": 1}).json()
    assert {s["line_id"] for s in ph["slots"][0]["stations"]} == {"PH"}


def test_live_demand_rejects_unknown_station_and_bad_params(client_and_clock):
    client, _, _ = client_and_clock
    assert client.get("/live-demand", params={"station_id": "NOPE"}).status_code == 404
    assert client.get("/live-demand", params={"line_id": "XX"}).status_code == 404
    assert client.get("/live-demand", params={"top_n": 99}).status_code == 422


def test_execute_again_after_15_minutes_returns_new_timestamps(client_and_clock):
    client, clock, _ = client_and_clock
    a = client.get("/live-demand", params={"station_id": "SP17"}).json()
    clock.t = at(2026, 12, 2, 14, 22)
    b = client.get("/live-demand", params={"station_id": "SP17"}).json()
    assert a["current_slot_start"] == "2026-12-02T14:00:00+08:00"
    assert b["current_slot_start"] == "2026-12-02T14:15:00+08:00"
    assert b["generated_at"] > a["generated_at"] and not b["stale"]
    assert b["slots"][0]["target_ts"] != a["slots"][0]["target_ts"]


def test_serves_last_good_forecast_marked_stale_if_refresh_fails(client_and_clock, monkeypatch):
    client, clock, svc = client_and_clock
    client.get("/live-demand")
    monkeypatch.setattr(svc.forecaster, "forecast", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    clock.t = at(2026, 12, 2, 14, 40)
    body = client.get("/live-demand", params={"station_id": "SP17", "slots": 1}).json()
    assert body["stale"] is True and "boom" in body["last_error"]
    assert body["current_slot_start"] == "2026-12-02T14:00:00+08:00"


def test_returns_503_when_model_missing():
    with TestClient(create_app(LiveService(None), start_scheduler=False)) as client:
        assert client.get("/live-demand").status_code == 503
        assert client.get("/health").json()["model_loaded"] is False


def test_scheduler_runs_every_quarter_hour(forecaster):
    svc = LiveService(forecaster, persist=None, fetch=offline)
    svc.start_scheduler()
    try:
        trig = svc.scheduler.get_job("refresh-forecast").trigger
        fields = {f.name: str(f) for f in trig.fields}
        assert fields["minute"] == "0,15,30,45"
        assert svc.next_refresh() is not None
    finally:
        svc.stop()


# ----------------------------------------------------------------------------- storage

def test_persist_is_idempotent_and_marks_failures(forecaster, db):
    snap = forecaster.forecast(at(2026, 12, 2, 14, 7), fetch=offline)
    snap.model_name, snap.model_version = "pytest-model", "pytest"
    snap.rows[0].is_failed, snap.rows[0].entries, snap.rows[0].exits, snap.rows[0].od = True, None, None, []
    try:
        n1 = store.persist(snap, db)
        n2 = store.persist(snap, db)
        assert n1 == n2
        rows = db.execute("select count(*), count(*) filter (where is_failed), count(*) filter (where dest_id is null), "
                          "bool_and(evaluation_basis = 'simulation' and provenance = 'derived') "
                          "from predictions where model_name = 'pytest-model'").fetchone()
        assert rows[0] == n1, "second persist must update, not duplicate"
        assert rows[1] == 1 and rows[2] == 142 * 5 and rows[3] is True
        failed = db.execute("select predicted_entries, predicted_exits from predictions where model_name = 'pytest-model' "
                            "and is_failed").fetchone()
        assert failed == (None, None)
    finally:
        db.rollback()
        db.execute("delete from predictions where model_name = 'pytest-model'")
        db.commit()
