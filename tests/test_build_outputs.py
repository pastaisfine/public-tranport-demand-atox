"""Integration tests on the built parquet outputs (run `uv run atox-data build` first).

Each test maps to a PRD requirement; see docs/prd_traceability.md.
"""

from datetime import date

import numpy as np
import polars as pl
import pytest

from atox_data import config

OUT = config.OUT_DIR
pytestmark = pytest.mark.skipif(not (OUT / "od_flows_15min.parquet").exists(), reason="run build first")


@pytest.fixture(scope="module")
def t():
    return {p.stem: pl.read_parquet(p) for p in OUT.glob("*.parquet")}


def test_station_ids_unique(t):  # PRD 6
    s = t["stations"]
    assert s["station_id"].n_unique() == s.height


def test_monorail_and_shah_alam_out_of_scope(t):  # PRD 3.2
    s = t["stations"]
    oos = s.filter(pl.col("station_id").str.contains(r"^(MR|SA)\d"))
    assert oos.height > 0 and not oos["in_scope"].any() and not oos["in_demand_scope"].any()
    ins = s.filter(pl.col("in_scope"), pl.col("mode") != "bus")
    assert set(ins["line_id"]) == {"AG", "PH", "KJ", "KGL", "PYL", "BRT"}
    d15 = set(t["station_demand_15min"]["station_id"])
    assert not any(x[:2] in ("MR", "SA") for x in d15)


def test_routes_reference_valid_stations(t):  # PRD 6
    assert set(t["route_stops"]["station_id"]) <= set(t["stations"]["station_id"])
    assert set(t["route_stops"]["route_id"]) <= set(t["routes"]["route_id"])


def test_every_in_scope_od_code_maps_to_one_station(t):
    od = t["od_flows"]
    codes = set(od["origin_id"]) | set(od["dest_id"])
    assert codes <= set(t["stations"]["station_id"])


def test_daily_reconciliation_exact(t):  # PRD 6 daily demand reconciliation
    h = t["od_flows_15min"].filter(pl.col("scenario") == "historical").group_by(
        "origin_id", "dest_id", "service_date").agg(pl.col("total").sum())
    j = t["od_flows"].join(h, on=["origin_id", "dest_id", "service_date"], how="full", coalesce=True)
    assert j.filter(pl.col("ridership").fill_null(-1) != pl.col("total").fill_null(-2)).height == 0


def test_slots_are_96_non_negative_and_sum_to_total(t):  # PRD 6 non-negative integers
    o = t["od_flows_15min"]
    assert (o["slots"].list.len() == 96).all()
    assert o["slots"].list.min().min() >= 0
    assert (o["slots"].list.sum() == o["total"]).all()


def test_no_demand_outside_operating_hours(t):
    # Service day starts 04:00. Nothing runs 02:00-06:00 (last MRT trains pass mid-line stations ~01:00).
    o = t["od_flows_15min"].filter(pl.col("component") == "baseline")
    a = np.asarray(o["slots"].to_list()).sum(axis=0)
    assert a[: config.slot_of_minute(6 * 60)].sum() == 0
    assert a[config.slot_of_minute(2 * 60):].sum() == 0


def test_station_entries_match_actual_daily(t):  # station 15-min reconciles to A0 entries
    s = t["station_demand_15min"].filter(pl.col("scenario") == "historical")
    s = s.with_columns(pl.col("entries").list.sum().alias("e15")).select("station_id", "service_date", "e15")
    d = t["station_demand_daily"].filter(pl.col("provenance") == "actual")
    j = s.join(d, on=["station_id", "service_date"])
    assert j.height > 7000
    assert (j["e15"] == j["entries"]).all()


def test_weekday_has_am_and_pm_peaks(t):
    s = t["station_demand_15min"].filter(pl.col("scenario") == "historical",
                                         pl.col("service_date") == date(2026, 11, 25),
                                         ~pl.col("station_id").str.starts_with("B"))
    tot = np.asarray(s["entries"].to_list()).sum(axis=0)
    hours = np.roll(tot.reshape(24, 4).sum(axis=1), config.DAY_START_MIN // 60)  # index = clock hour
    assert 7 <= int(np.argmax(hours[:12])) <= 8
    assert 17 <= int(np.argmax(hours[12:]) + 12) <= 19


def test_city_centre_stations_are_evening_heavy_on_weekdays(t):  # realism: tidal flow
    s = t["station_demand_15min"].filter(pl.col("scenario") == "historical",
                                         pl.col("service_date") == date(2026, 11, 25))
    am, pm = slice(config.slot_of_minute(360), config.slot_of_minute(600)), slice(
        config.slot_of_minute(1020), config.slot_of_minute(1200))
    for sid, morning_heavy in (("KJ10", False), ("KJ15", False), ("KJ01", True), ("SP31", True)):
        e = np.asarray(s.filter(pl.col("station_id") == sid)["entries"][0])
        assert (e[am].sum() > e[pm].sum()) == morning_heavy, sid


def test_late_concert_departures_extend_past_midnight_and_queue_clears(t):  # realism: event night
    s = t["station_demand_15min"].filter(pl.col("station_id") == "SP17", pl.col("service_date") == date(2026, 10, 17),
                                         pl.col("scenario") == "historical").row(0, named=True)
    after_midnight = sum(s["event_entries"][config.slot_of_minute(0):])
    assert after_midnight > 0.2 * sum(s["event_entries"])
    assert s["est_queue"][-1] == 0
    ovr = t["station_capacity_override"]
    assert ovr.filter(pl.col("service_date") == date(2026, 10, 17), pl.col("station_id") == "SP17").height > 0


def test_event_rows_only_on_event_dates(t):  # PRD 4.1 event-driven demand
    ev = t["events"]
    dates = set(ev.filter(pl.col("role").is_in(["window", "demo"]))["event_date"])
    e = t["od_flows_15min"].filter(pl.col("component") == "event")
    assert set(e["service_date"]) <= dates
    assert e["event_id"].null_count() == 0


def test_demo_route_a_overloaded_route_b_has_spare_capacity(t):  # PRD 5.1
    s = t["station_demand_15min"].filter(pl.col("scenario") == "demo")
    cap = t["station_capacity"].filter(pl.col("day_type") == "weekday")
    a = s.filter(pl.col("station_id") == "SP17").row(0, named=True)
    capa = cap.filter(pl.col("station_id") == "SP17").sort("slot")["boarding_capacity_15min"].to_numpy()
    peak = int(np.argmax(a["entries"]))
    assert a["entries"][peak] > capa[peak] and max(a["est_queue"]) > 0
    b = s.filter(pl.col("station_id") == "SP18").row(0, named=True)
    capb = cap.filter(pl.col("station_id") == "SP18").sort("slot")["boarding_capacity_15min"].to_numpy()
    assert capb[peak] - b["entries"][peak] > 1000 and max(b["est_queue"]) == 0
    assert a["est_queue"][-1] < max(a["est_queue"])  # queue clears after the surge


def test_demo_rows_never_marked_historical(t):  # PRD 4.1 synthetic not represented as actual
    o = t["od_flows_15min"]
    assert set(o.filter(pl.col("event_id") == 100)["scenario"]) == {"demo"}
    ev = t["events"].filter(pl.col("event_id") == 100).row(0, named=True)
    assert ev["provenance"] == "synthetic"


def test_capacity_has_assumptions_and_no_service_overnight(t):  # PRD 8
    c = t["station_capacity"]
    assert c["assumptions"].null_count() == 0
    # Nothing runs 02:00-05:30 (some Rapid KL buses start 05:30; rail starts 06:00).
    night = pl.col("slot").is_between(config.slot_of_minute(2 * 60), 95) | (pl.col("slot") < config.slot_of_minute(330))
    assert c.filter(night)["boarding_capacity_15min"].sum() == 0
    rail = c.filter(~pl.col("station_id").str.starts_with("B") | pl.col("station_id").str.starts_with("BRT"))
    assert rail.filter(pl.col("slot") < config.slot_of_minute(360))["boarding_capacity_15min"].sum() == 0
    r = t["route_capacity"]
    assert (r["capacity_15min"] >= 0).all() and r["assumptions"].null_count() == 0


def test_weather_hourly_complete(t):  # PRD 4.2 weather features
    w = t["weather"]
    hours = (date(2026, 12, 1) - date(2026, 1, 1)).days * 24 + 24  # one extra day for post-midnight slots
    assert w.group_by("location_id").len()["len"].min() == hours
    assert (w["precipitation_mm"] >= 0).all()


def test_route_stop_offsets_start_at_zero(t):
    r = t["route_stops"]
    assert (r["travel_s"] >= 0).all()
    assert (r.filter(pl.col("stop_sequence") == 1)["travel_s"] == 0).all()
