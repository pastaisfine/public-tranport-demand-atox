"""Tests for the optimization layer (PRD 4.3): walking data, capacity inputs, queue evaluator, OR-Tools model,
plans, congestion detection, API and the approval workflow.

Tests that need the trained ML model (`uv run atox-ml train`), the built data (`uv run atox-data build`) or the
database skip themselves when it is missing. Nothing here calls an external service: walking paths come from the
committed OpenStreetMap JSON and weather comes from the archive or climatology.
"""

from __future__ import annotations

import os
import time
from datetime import date, datetime

import numpy as np
import polars as pl
import pytest
from fastapi.testclient import TestClient

from atox_data.transform.demand import simulate_queue
from atox_ml import config as MC
from atox_ml import live
from atox_ml.api import LiveService, create_app
from atox_ml.window import EventOverride
from atox_opt import config as C
from atox_opt import detect as D
from atox_opt import plan as PL
from atox_opt import problem as P
from atox_opt import service as SV
from atox_opt.evaluate import Group, fifo_wait_min, shift_add, simulate
from atox_opt.model import LpProblem, LpSource, solve

TZ = C.TZ
DEMO_DATE = date(2026, 11, 30)

pytestmark = pytest.mark.skipif(not (C.OUT_DIR / "stations.parquet").exists() or not C.WALKS_PATH.exists(),
                                reason="built data or walking paths missing (uv run atox-data build; atox-opt fetch-walks)")


def at(y, m, d, hh, mm=0) -> datetime:
    return datetime(y, m, d, hh, mm, tzinfo=TZ)


def offline():
    raise RuntimeError("offline in tests")


@pytest.fixture(scope="module")
def net():
    from atox_opt.network import load_network
    return load_network()


@pytest.fixture(scope="module")
def forecaster():
    if not MC.MODEL_PATH.exists():
        pytest.skip("trained model not found; run `uv run atox-ml train`")
    return live.Forecaster.from_disk()


@pytest.fixture(scope="module")
def demo_plan(forecaster, net):
    plan, problem = SV.make_event_plan(forecaster, net, 100, None, None, P.Params())
    return plan, problem


@pytest.fixture(scope="module")
def db():
    from dotenv import load_dotenv
    import psycopg
    load_dotenv(MC.ROOT / ".env")
    try:
        conn = psycopg.connect(os.environ["DATABASE_URL"], connect_timeout=3)
        conn.execute("select 1 from public.optimization_runs limit 1")
        conn.execute("select 1 from public.walking_paths limit 1")
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"database or migrations 006/007 not available: {e}")
    yield conn
    conn.close()


@pytest.fixture
def cleanup(db):
    """Delete the rows a test created (runs, recommendations, allocations, log), whatever happens."""
    runs: list[int] = []
    yield runs
    db.rollback()
    for rid in runs:
        db.execute("delete from public.operations_log where recommendation_id in (select recommendation_id from public.recommendations where run_id = %s)", (rid,))
        db.execute("delete from public.allocations where recommendation_id in (select recommendation_id from public.recommendations where run_id = %s)", (rid,))
        db.execute("delete from public.recommendations where run_id = %s", (rid,))
        db.execute("delete from public.optimization_runs where run_id = %s", (rid,))
    db.commit()


# ============================================================================ walking (OpenStreetMap)

def test_stored_walks_match_the_researched_distances(net):
    sp17 = net.walks.get("venue", "national_stadium", "SP17")
    sp18 = net.walks.get("venue", "national_stadium", "SP18")
    assert sp17.basis == sp18.basis == "osm"
    assert sp17.distance_m == pytest.approx(628, abs=15)
    assert sp18.distance_m == pytest.approx(1381, abs=25)
    # a flat 1.3x straight-line factor would be off by 130-220 m near the stadium
    assert sp17.distance_m / sp17.straight_m > 1.5 and sp18.distance_m / sp18.straight_m > 1.5
    assert sp18.geometry and len(sp18.geometry) > 5


def test_mrt_stations_east_of_the_stadium_are_unreachable_on_foot(net):
    for sid in ("PYL29", "PYL31"):
        w = net.walks.get("venue", "national_stadium", sid)
        assert not w.usable and w.basis == "unreachable"
        assert "no practical pedestrian path" in w.note and "unverified" in w.note


def test_osm_gap_between_interchange_stations_uses_the_data_layer_transfer_walk(net):
    w = net.walks.get("station", "SP16", "PYL29")      # 39 m apart, OSM routes 27 km
    assert w.basis == "interchange_assumption" and w.usable
    assert w.distance_m == pytest.approx(C.TRANSFER_WALK_S * C.WALK_SPEED_MPS_DEFAULT)
    assert net.walks.get("station", "PYL29", "SP16").basis == "interchange_assumption"


def test_pair_without_stored_path_falls_back_to_a_flagged_estimate(net):
    w = net.walks.get("station", "KJ10", "SP17")        # far apart: never fetched
    assert w.basis == "estimate" and w.distance_m == pytest.approx(w.straight_m * C.ESTIMATE_DETOUR)


def test_station_pair_geometry_reverses_with_direction(net):
    a, b = net.walks.get("station", "SP17", "SP18"), net.walks.get("station", "SP18", "SP17")
    assert a.distance_m == b.distance_m and a.geometry[0] == b.geometry[-1]


def test_walk_minutes_follow_the_requested_speed(net):
    w = net.walks.get("venue", "national_stadium", "SP17")
    assert w.minutes(1.25) == pytest.approx(w.distance_m / 75.0)
    assert w.minutes(1.0) > w.minutes(1.25)


# ============================================================================ capacity inputs

def test_demo_night_capacity_uses_the_stored_override(net):
    cap = net.capacity_day(DEMO_DATE, "demo", ["SP17", "SP18", "KJ10"])
    i = cap.pos("SP17")
    assert cap.basis["SP17"] == "override" and cap.basis["KJ10"] == "base"
    assert cap.cap[i, 81:84].tolist() == [3600, 3600, 3600]     # 00:15-01:00 extension (base capacity is lower)
    assert cap.cap[i, 62:81].min() == 3600
    base = net.capacity_day(DEMO_DATE, "historical", ["SP17"])
    assert base.cap[0, 82] == 0 and base.basis["SP17"] == "base"


def test_future_stadium_night_gets_the_service_extension_at_run_time(net):
    cap = net.capacity_day(date(2026, 12, 12), "historical", ["SP17", "SP18", "KJ10"])    # BTS, no stored override rows
    assert cap.basis["SP17"] == "runtime_extension" and cap.basis["KJ10"] == "base"
    assert cap.cap[cap.pos("SP17"), 82] > 0
    normal = net.capacity_day(date(2026, 12, 9), "historical", ["SP17"])             # no event
    assert normal.cap[0, 82] == 0 and normal.basis["SP17"] == "base"


def test_event_candidates_at_1500_m_are_sp17_and_sp18_only(net, forecaster):
    ev = P.effective_event(net, 100)
    wf = forecaster.forecast_window(ev["event_date"], scenario="demo")
    pr = P.build_event_problem(net, wf, ev, P.Params())
    assert [c.station_id for c in pr.sources[0].candidates] == ["SP17", "SP18"]
    assert pr.sources[0].home == "SP17"
    why = {c["station_id"]: c["excluded_because"] for c in pr.sources[0].considered}
    assert "no practical pedestrian path" in why["PYL29"] and "no practical pedestrian path" in why["PYL31"]
    assert "above the 1,500 m limit" in why["SP16"]
    assert [g.key for g in pr.group_specs] == ["PH"] and pr.group_specs[0].members == [0, 1]
    assert pr.sources[0].cand("SP18").lag_min == pytest.approx(10.0, abs=0.5)   # 18.4 vs 8.4 min walk


def test_line_pool_does_not_drop_to_zero_while_a_member_still_has_trains(net):
    cap = net.capacity_day(date(2026, 12, 2), "historical")
    spec = P._group_specs(net, cap, ["AG06", "AG07", "AG08"], slice(0, 96))[0]
    each = np.vstack([cap.services[cap.pos(s)] for s in ("AG06", "AG07", "AG08")])
    assert (spec.services == each.max(axis=0)).all()
    assert not ((spec.services == 0) & (each.max(axis=0) > 0)).any()


def test_closed_station_is_never_a_candidate(net, forecaster):
    ev = P.effective_event(net, 100)
    wf = forecaster.forecast_window(ev["event_date"], scenario="demo")
    plan, _ = SV.make_event_plan(forecaster, net, 100, None, None, P.Params(closed_stations=("SP18",)))
    assert plan["status"] == "no_candidates"
    assert [r["station"]["id"] for r in plan["sources"][0]["routes"]] == ["SP17"]
    assert "closed" in {c["station_id"]: c["excluded_because"] for c in plan["sources"][0]["considered"]}["SP18"]


def test_walking_limit_is_enforced_and_validated(net, forecaster):
    with pytest.raises(ValueError):
        P.Params(max_walk_m=5000).validate()
    plan, _ = SV.make_event_plan(forecaster, net, 100, None, None, P.Params(max_walk_m=1000))
    assert plan["status"] == "optimal" or plan["sources"]
    assert [r["station"]["id"] for r in plan["sources"][0]["routes"]] == ["SP17"]


# ============================================================================ queue evaluator

def test_evaluator_equals_the_data_layer_queue_without_a_line_pool(net):
    sd = pl.read_parquet(MC.OUT_DIR / "station_demand_15min.parquet").filter(
        (pl.col("station_id") == "SP17") & (pl.col("scenario") == "demo"))
    ent = np.array(sd["entries"][0], dtype=float)
    ext = np.array(sd["exits"][0], dtype=float)
    cap = net.capacity_day(DEMO_DATE, "demo", ["SP17"])
    ref_q, _ = simulate_queue(ent, ext, cap.cap[0], cap.headway_min[0])
    sim = simulate(ent[None, :], cap.cap, None, ())
    assert np.allclose(sim.queue[0], ref_q)
    assert ref_q.max() > 3000          # the data layer's own demo night overloads SP17


def test_pooled_line_capacity_limits_stations_that_share_trains():
    arr = np.array([[100.0, 0.0], [100.0, 0.0]])
    cap = np.array([[100.0, 100.0], [100.0, 100.0]])
    free = simulate(arr, cap)
    pooled = simulate(arr, cap, None, [Group("PH", [0, 1], np.array([120.0, 120.0]))])
    assert free.board[:, 0].sum() == 200 and pooled.board[:, 0].sum() == pytest.approx(120)
    assert pooled.queue[:, 0].sum() == pytest.approx(80) and pooled.queue[:, 1].sum() == pytest.approx(0)   # drains next slot


def test_fifo_wait_matches_a_hand_worked_example():
    # 300 people arrive in slot 0, 100 board per slot. People are served in order; the median arrival (position 150)
    # boards in slot 1 at fraction 0.5 -> time 1.5, arrived at 0.5 -> waits 1.0 slot = 15 min, plus half a 6-min headway.
    arr = np.array([300.0, 0.0, 0.0, 0.0])
    board = np.array([100.0, 100.0, 100.0, 0.0])
    w = fifo_wait_min(arr, board, 0.0, np.full(4, 6.0))
    assert w[0] == pytest.approx(15.0 + 3.0)
    assert np.isnan(w[1:]).all()


def test_zero_demand_gives_zero_queue_and_no_wait():
    sim = simulate(np.zeros((2, 5)), np.full((2, 5), 100.0))
    assert sim.queue.sum() == 0 and sim.load_ratio.max() == 0
    assert np.isnan(fifo_wait_min(np.zeros(5), np.zeros(5), 0.0, np.full(5, 5.0))).all()


def test_queue_still_waiting_at_the_end_is_reported_not_hidden():
    w = fifo_wait_min(np.array([500.0, 0.0]), np.array([100.0, 100.0]), 0.0, np.full(2, 5.0))
    assert np.isnan(w[0])           # median passenger never boards inside the window


def test_extra_walk_delays_arrivals_and_keeps_every_person():
    x = np.array([0.0, 100.0, 0.0, 0.0, 0.0])
    out = np.zeros(5)
    shift_add(out, x, 10.0)          # 10 min = two thirds of a slot
    assert out.tolist() == pytest.approx([0, 33.333333, 66.666667, 0, 0])
    assert out.sum() == pytest.approx(100)


# ============================================================================ OR-Tools model (small, hand-checkable)

def _lp(demand, cap, home_cap=None, share=0.5, lag=10.0, cost=10.0 + C.DIVERSION_FRICTION_MIN, q0=None, groups=(), max_occ=1e9, base=None, n_alt=1):
    h = len(demand)
    j = 1 + n_alt
    caps = np.vstack([np.full(h, home_cap if home_cap is not None else cap)] + [np.full(h, cap)] * n_alt)
    src = LpSource(np.array(demand, dtype=float), 0, list(range(j)), {k: lag for k in range(1, j)}, {k: cost for k in range(1, j)})
    return LpProblem(np.zeros((j, h)) if base is None else base, caps, np.zeros(j) if q0 is None else q0, np.full(j, max_occ),
                     [src], list(groups), share)


def test_everyone_is_assigned_and_limits_hold():
    res = solve(_lp([0, 3000, 3000, 0, 0, 0, 0, 0, 0, 0], cap=2000, home_cap=1000))
    assert res.status == "optimal"
    x = res.x[0]
    d = np.array([0, 3000, 3000, 0, 0, 0, 0, 0, 0, 0.0])
    assert np.allclose(x[0] + x[1], d, atol=1e-6)                 # everyone gets a station
    assert (x[1] <= 0.5 * d + 1e-6).all()                         # diversion cap
    assert res.board[0].max() <= 1000 + 1e-6 and res.board[1].max() <= 2000 + 1e-6    # station capacity
    assert res.x[0][1].sum() > 0                                  # saturated nearest station: some go to the farther one


def test_nobody_is_diverted_without_congestion():
    res = solve(_lp([0, 100, 100, 0, 0, 0], cap=5000))
    assert res.status == "optimal" and res.x[0][1].sum() == pytest.approx(0, abs=1e-6)


def test_diversion_never_exceeds_the_share_cap_even_when_the_alternative_is_empty():
    res = solve(_lp([0, 10000, 0, 0, 0, 0, 0, 0], cap=9000, home_cap=500, share=0.3))
    assert res.x[0][1][1] <= 0.3 * 10000 + 1e-6


def test_a_station_with_no_service_receives_nobody():
    p = _lp([0, 4000, 4000, 0, 0, 0, 0, 0], cap=0, home_cap=1000)   # alternative has no trains (closed hours)
    res = solve(p)
    assert res.board[1].sum() == pytest.approx(0)
    assert res.x[0][1].sum() == pytest.approx(0, abs=1e-6)


def test_line_pool_caps_the_boardings_of_stations_sharing_trains():
    h = 8
    g = Group("PH", [0, 1], np.full(h, 1500.0))      # together at most 1,500 per slot although each station allows 1,000
    res = solve(_lp([0, 3000, 3000, 0, 0, 0, 0, 0], cap=1000, groups=[g]))
    assert (res.board[0] + res.board[1] <= 1500 + 1e-6).all()
    assert (res.board[0] + res.board[1]).max() > 1000      # the second station does add capacity up to the pool


def test_two_sources_sharing_one_alternative_do_not_double_count_its_room():
    h = 6
    cap = np.array([[500.0] * h, [500.0] * h, [1000.0] * h])
    srcs = [LpSource(np.array([0, 2000, 2000, 0, 0, 0.0]), 0, [0, 2], {2: 10.0}, {2: 10.0}),
            LpSource(np.array([0, 2000, 2000, 0, 0, 0.0]), 1, [1, 2], {2: 10.0}, {2: 10.0})]
    res = solve(LpProblem(np.zeros((3, h)), cap, np.zeros(3), np.full(3, 1e9), srcs, [], 1.0))
    assert res.board[2].max() <= 1000 + 1e-6                       # shared station never boards more than its capacity
    sent = res.x[0][2] + res.x[1][2]
    assert sent.sum() > 0 and res.board[2].sum() <= sent.sum() + 1e-6


def test_solution_is_deterministic():
    p = _lp([0, 3000, 3000, 500, 0, 0, 0, 0], cap=2000, home_cap=1000)
    a, b = solve(p), solve(p)
    assert a.objective == pytest.approx(b.objective) and np.allclose(a.x[0][1], b.x[0][1])


def test_station_balance_equals_the_evaluator_when_nothing_is_pooled():
    p = _lp([0, 3000, 3000, 0, 0, 0, 0, 0], cap=2000, home_cap=1000)
    res = solve(p)
    arr = np.zeros((2, 8))
    arr[0] = res.x[0][0]
    shift_add(arr[1], res.x[0][1], 10.0)
    sim = simulate(arr, p.cap)
    assert np.allclose(sim.queue, res.queue, atol=1e-5)


# ============================================================================ rounding

def test_largest_remainder_keeps_the_total_and_respects_the_mask():
    out = PL.largest_remainder(np.array([1.4, 2.4, 3.4]), 7)
    assert out.sum() == 7 and (out >= [1, 2, 3]).all()
    masked = PL.largest_remainder(np.array([5.6, 5.6]), 11, np.array([True, False]))
    assert masked[1] == 0 and masked.sum() == 11


# ============================================================================ forecast for any window

def test_demo_concert_part_peaks_within_45_minutes_after_the_show(forecaster):
    wf = forecaster.forecast_window(DEMO_DATE, scenario="demo")
    i = wf.pos("SP17")
    peak = wf.ts[int(np.argmax(wf.entries_event[i]))]
    assert at(2026, 11, 30, 22, 30) <= peak <= at(2026, 11, 30, 23, 15)
    assert wf.entries_event[i].sum() > 15000 and not wf.failed.any()


def test_window_forecast_is_split_into_baseline_and_concert_that_add_up(forecaster):
    wf = forecaster.forecast_window(DEMO_DATE, scenario="demo")
    assert np.allclose(wf.entries, wf.entries_base + wf.entries_event)
    normal = forecaster.forecast_window(date(2026, 12, 9))        # no event
    assert normal.entries_event.sum() == 0


def test_doubling_attendance_doubles_the_concert_part_and_leaves_the_baseline(forecaster):
    base = forecaster.forecast_window(DEMO_DATE, scenario="demo")
    half = forecaster.forecast_window(DEMO_DATE, scenario="demo", override=EventOverride(100, attendance=42500))
    assert np.allclose(half.entries_event * 2, base.entries_event, rtol=1e-6, atol=1e-6)
    assert np.allclose(half.entries_base, base.entries_base)
    assert half.overrides_applied["attendance"]["used"] == 42500


def test_later_show_end_moves_the_peak_later(forecaster):
    base = forecaster.forecast_window(DEMO_DATE, scenario="demo")
    late = forecaster.forecast_window(DEMO_DATE, scenario="demo", override=EventOverride(100, end_ts=at(2026, 11, 30, 23, 30)))
    i = base.pos("SP17")
    assert late.ts[int(np.argmax(late.entries_event[i]))] > base.ts[int(np.argmax(base.entries_event[i]))]


def test_window_forecast_matches_the_live_forecast_for_the_same_slots(forecaster):
    now = at(2026, 12, 5, 19, 0)
    snap = forecaster.forecast(now, fetch=offline)
    d, slot = live.F.service_slot_of(now)
    wf = forecaster.forecast_window(d, slot, slot + 5)
    rows = {(r.station_id, r.horizon_min): r.entries for r in snap.rows}
    worst = max(abs((rows[(s, h * 15)] or 0) - wf.entries[wf.pos(s), h]) for s in wf.station_ids for h in range(5))
    assert worst <= 0.5 + 1e-9            # live rounds to whole passengers


def test_demo_scenario_only_exists_on_the_demo_date(forecaster):
    with pytest.raises(ValueError):
        forecaster.forecast_window(date(2026, 12, 9), scenario="demo")


def test_live_forecast_still_never_includes_the_demo_event(forecaster):
    snap = forecaster.forecast(at(2026, 11, 30, 22, 45), fetch=offline)
    assert all(not r.event_indicator for r in snap.rows)


# ============================================================================ plan on the demo night

def test_demo_plan_reduces_queue_and_wait_with_integer_allocations(demo_plan):
    plan, problem = demo_plan
    assert plan["status"] == "optimal" and plan["simulation_based"] is True
    k = plan["kpis"]
    assert k["after"]["peak_queue"] < k["before"]["peak_queue"]
    assert k["after"]["crowd_avg_wait_min"] < k["before"]["crowd_avg_wait_min"]
    assert k["after"]["crowd_avg_total_delay_min"] < k["before"]["crowd_avg_total_delay_min"]     # net of walking, not just waiting
    src = plan["sources"][0]
    assert [r["label"] for r in src["routes"]] == ["Route A", "Route B"]
    assert src["routes"][0]["station"]["id"] == "SP17" and src["routes"][1]["station"]["id"] == "SP18"
    for si in range(problem.h):
        total = sum(r["passengers_per_slot"][si] for r in src["routes"])
        assert total == src["crowd_per_slot"][si]                             # everyone assigned, whole people
    assert all(isinstance(v, int) and v >= 0 for r in src["routes"] for v in r["passengers_per_slot"])
    assert src["crowd_total"] == sum(r["total_passengers"] for r in src["routes"])


def test_demo_plan_respects_walking_limit_cap_and_capacity(demo_plan):
    plan, problem = demo_plan
    src = plan["sources"][0]
    assert all(r["walk_m"] <= plan["parameters"]["max_walk_m"] for r in src["routes"])
    b = src["routes"][1]
    assert all(x <= 0.5 * c + 1e-9 for x, c in zip(b["passengers_per_slot"], src["crowd_per_slot"]))
    for st in plan["stations"]:
        assert max(st["utilisation_after"]) <= 1.0 + 1e-6                       # never boards above capacity
    # the pooled line limit holds in the after state (exact boarding numbers from the evaluator)
    after = PL.optimise(problem).after
    pool = problem.groups()[0]
    assert (after.board[pool.members].sum(axis=0) <= pool.cap + 1e-6).all()
    assert (after.board <= problem.cap + 1e-6).all()


def test_every_array_has_one_value_per_window_slot(demo_plan):
    plan, _ = demo_plan
    n = len(plan["window"]["slots"])
    for st in plan["stations"]:
        for k, v in st.items():
            if isinstance(v, list):
                assert len(v) == n, k
    for r in plan["sources"][0]["routes"]:
        for k in ("passengers_per_slot", "arrivals_per_slot", "queue_before", "queue_after", "utilisation_after", "load_ratio_after"):
            assert len(r[k]) == n, k


def test_reasons_use_numbers_from_the_plan_itself(demo_plan):
    plan, _ = demo_plan
    a, b = plan["sources"][0]["routes"]
    assert f"{a['walk_m']:,.0f} m" in a["reason"] and f"{a['total_passengers']:,}" in a["reason"]
    assert f"{b['total_passengers']:,}" in b["reason"] and f"{b['walk_m']:,.0f} m" in b["reason"]
    assert "shares trains" in b["reason"]
    assert any(f"{peak:,.0f}" in a["reason"] for peak in [max(a["queue_before"])])


def test_sensitivity_shows_that_the_gain_depends_on_the_train_sharing_assumption(demo_plan):
    plan, _ = demo_plan
    s = {x["line_pool_share"]: x for x in plan["sensitivity"]}
    assert s[0.6]["diverted"] == 0                                  # trains already 40% full: a same-line station adds nothing
    assert s[1.0]["peak_queue_after"] <= s[0.8]["peak_queue_after"] <= s[0.6]["peak_queue_after"]
    assert s[0.8]["is_default"]


def test_plan_has_map_layer_with_walking_paths_and_credit(demo_plan):
    plan, _ = demo_plan
    kinds = [f["properties"]["kind"] for f in plan["map"]["features"]]
    assert kinds.count("source") == 1 and kinds.count("station") == 2 and kinds.count("walk") == 2
    walk = [f for f in plan["map"]["features"] if f["properties"]["kind"] == "walk"][1]
    assert walk["geometry"]["type"] == "LineString" and walk["properties"]["geometry_basis"] == "osm_path"
    assert "OpenStreetMap" in plan["map"]["attribution"] == plan["osm_credit"]


def test_solve_time_is_well_under_a_second(demo_plan):
    plan, problem = demo_plan
    t = time.time()
    PL.optimise(problem)
    assert time.time() - t < 1.0 and plan["solver"]["seconds"] < 1.0


def test_no_queue_means_no_diversion(forecaster, net):
    plan, _ = SV.make_event_plan(forecaster, net, 12, None, None, P.Params())     # small arena show: SP17 copes
    assert plan["status"] == "no_action_needed" and plan["kpis"]["diverted"] == 0
    assert "No queue is forecast" in plan["notes"][0]


def test_plan_documents_assumptions_and_flags_the_extrapolation(demo_plan):
    plan, _ = demo_plan
    keys = {a["key"] for a in plan["assumptions"]}
    assert {"simulation_based", "station_capacity", "line_pool", "walking", "divert_cap", "service_extension",
            "extrapolation"} <= keys


def test_what_if_overrides_change_the_crowd_but_not_the_stored_event(forecaster, net):
    plan, _ = SV.make_event_plan(forecaster, net, 100, 40000, at(2026, 11, 30, 23, 0), P.Params())
    assert plan["event"]["attendance"] == 40000 and plan["event"]["end_ts"].startswith("2026-11-30T23:00")
    assert plan["event"]["overrides_applied"]["attendance"]["stored"] == 85000
    assert net.events.filter(pl.col("event_id") == 100)["attendance"][0] == 85000     # untouched


def test_bts_night_is_planned_from_the_stored_event(forecaster, net):
    plan, _ = SV.make_event_plan(forecaster, net, 21, None, None, P.Params())
    assert plan["status"] == "optimal" and plan["event"]["name"].startswith("BTS")
    assert {s["capacity_basis"] for s in plan["stations"]} == {"runtime_extension"}


def test_failed_forecast_never_produces_a_recommendation(forecaster, net, monkeypatch):
    real = forecaster.forecast_window

    def broken(*a, **k):
        wf = real(*a, **k)
        wf.failed[wf.pos("SP17"), 70:80] = True
        return wf

    monkeypatch.setattr(forecaster, "forecast_window", broken)
    plan, problem = SV.make_event_plan(forecaster, net, 100, None, None, P.Params())
    assert plan["status"] == "blocked_failed_forecast" and problem is None
    assert plan["sources"] == [] and "PRD 8" in plan["notes"][0]


# ============================================================================ congestion detection

def test_scan_flags_sp17_on_the_demo_night_and_plans_for_it(forecaster, net):
    res = D.scan(forecaster, net, D.default_at(net, "demo", at(2026, 12, 2, 12)), "demo", P.Params())
    st = {s["id"]: s for s in res.payload["stations"]}
    assert st["SP17"]["status"] == "overloaded" and st["SP18"]["status"] == "ok"
    assert res.payload["summary"]["overloaded"] == 1 and res.payload["summary"]["forecast_failed"] == 0
    assert len(res.payload["proposals"]) == 1
    routes = res.payload["proposals"][0]["sources"][0]["routes"]
    assert routes[0]["station"]["id"] == "SP17" and routes[1]["station"]["id"] == "SP18" and routes[1]["total_passengers"] > 0
    assert res.payload["proposals"][0]["run_id"] is None if "run_id" in res.payload["proposals"][0] else True


def test_normal_weekday_has_no_overloaded_rail_station_and_brt_is_flagged_low_confidence(forecaster, net):
    res = D.scan(forecaster, net, at(2026, 12, 2, 18), "historical", P.Params(), with_proposals=False)
    over = [s for s in res.payload["stations"] if s["status"] == "overloaded"]
    assert all(s["mode"] == "brt" and s["capacity_confidence"] == "low" for s in over)


def test_overloaded_neighbours_are_planned_as_one_cluster(net):
    cap = net.capacity_day(DEMO_DATE, "historical")
    groups = D.clusters(net, ["AG07", "KJ13"], P.Params(), cap)       # Masjid Jamek, 69 m apart
    assert groups == [["AG07", "KJ13"]]
    far = D.clusters(net, ["SP17", "KJ13"], P.Params(), cap)
    assert far == [["KJ13"], ["SP17"]]


def test_failed_forecast_station_is_reported_and_gets_no_proposal(forecaster, net, monkeypatch):
    real = forecaster.forecast_window

    def broken(*a, **k):
        wf = real(*a, **k)
        wf.failed[wf.pos("SP17"), :] = True
        return wf

    monkeypatch.setattr(forecaster, "forecast_window", broken)
    res = D.scan(forecaster, net, D.default_at(net, "demo", at(2026, 12, 2, 12)), "demo", P.Params())
    st = {s["id"]: s for s in res.payload["stations"]}
    assert st["SP17"]["status"] == "forecast_failed" and res.payload["proposals"] == []


def test_multi_source_station_plan_never_sends_people_to_another_overloaded_source(forecaster, net):
    wf = forecaster.forecast_window(DEMO_DATE, scenario="demo")
    pr = P.build_station_problem(net, wf, ["SP17", "SP18"], P.Params(), 75)      # pretend both are overloaded
    for s in pr.sources:
        assert [c.station_id for c in s.candidates] == [s.home]               # each is the other's blocked receiver
        assert any("also overloaded" in c["excluded_because"] for c in s.considered)


# ============================================================================ API (no database)

class Clock:
    def __init__(self, now):
        self.now = now

    def __call__(self):
        return self.now


@pytest.fixture(scope="module")
def client(forecaster):
    svc = LiveService(forecaster, persist=None, clock=Clock(at(2026, 12, 2, 12)), fetch=offline)
    return TestClient(create_app(svc, start_scheduler=False))


def test_post_runs_without_persisting_returns_the_demo_plan(client):
    r = client.post("/optimization/runs", json={"persist": False})
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "optimal" and body["run_id"] is None and body["persisted"] is False
    n = len(body["window"]["slots"])
    assert all(len(r_["passengers_per_slot"]) == n for r_ in body["sources"][0]["routes"])
    assert body["sources"][0]["routes"][0]["label"] == "Route A"
    assert body["osm_credit"] and body["simulation_based"] is True


def test_empty_body_defaults_to_the_demo_event(client):
    body = client.post("/optimization/runs", json={"persist": False}).json()
    assert body["event"]["event_id"] == 100 and body["mode"] == "event"


def test_bad_parameters_are_rejected_with_422_and_unknown_ids_with_404(client):
    assert client.post("/optimization/runs", json={"max_walk_m": 9000, "persist": False}).status_code == 422
    assert client.post("/optimization/runs", json={"max_divert_share": 1.5, "persist": False}).status_code == 422
    assert client.post("/optimization/runs", json={"bogus": 1}).status_code == 422
    assert client.post("/optimization/runs", json={"event_id": 999, "persist": False}).status_code == 404
    assert client.post("/optimization/runs", json={"mode": "station", "station_ids": ["NOPE"], "persist": False}).status_code == 404
    assert client.get("/optimization/congestion", params={"station_id": "NOPE"}).status_code == 404
    assert client.get("/optimization/congestion", params={"line_id": "ZZ"}).status_code == 404


def test_scan_endpoint_returns_statuses_and_a_proposal_for_the_demo(client):
    r = client.get("/optimization/congestion", params={"scenario": "demo"})
    assert r.status_code == 200
    body = r.json()
    assert body["summary"]["overloaded"] == 1 and body["proposals"][0]["run_id"] is None
    sp17 = next(s for s in body["stations"] if s["id"] == "SP17")
    n = len(body["window"]["slots"])
    assert sp17["status"] == "overloaded" and len(sp17["entries"]) == len(sp17["queue"]) == n == 5
    only = client.get("/optimization/congestion", params={"scenario": "demo", "station_id": "SP18", "proposals": False}).json()
    assert [s["id"] for s in only["stations"]] == ["SP18"] and only["proposals"] == []
    assert client.get("/optimization/congestion", params={"scenario": "historical", "at": "2026-12-02T12:00:00+08:00"}).status_code == 200


def test_scan_for_demo_on_another_date_is_422(client):
    assert client.get("/optimization/congestion", params={"scenario": "demo", "at": "2026-12-02T12:00:00+08:00"}).status_code == 422


def test_station_mode_run_plans_for_the_overloaded_demo_station(client):
    r = client.post("/optimization/runs", json={"mode": "station", "scenario": "demo", "persist": False})
    assert r.status_code == 200
    body = r.json()
    assert body["mode"] == "station" and body["sources"][0]["source"]["id"] == "SP17"
    assert body["sources"][0]["routes"][1]["total_passengers"] > 0


def test_station_mode_with_nothing_overloaded_says_so(client):
    body = client.post("/optimization/runs", json={"mode": "station", "at": "2026-12-02T10:00:00+08:00",
                                                    "station_ids": ["KJ15"], "persist": False}).json()
    assert body["status"] == "no_action_needed" and body["sources"] == []


def test_openapi_documents_every_optimization_endpoint(client):
    paths = client.get("/openapi.json").json()["paths"]
    for p in ("/optimization/congestion", "/optimization/runs", "/optimization/runs/{run_id}",
              "/optimization/recommendations/{recommendation_id}/approve", "/optimization/recommendations/{recommendation_id}/reject",
              "/optimization/runs/{run_id}/simulate", "/optimization/runs/{run_id}/log", "/live-demand"):
        assert p in paths, p


def test_cors_allows_the_local_dashboard(client):
    r = client.options("/optimization/runs", headers={"Origin": "http://localhost:3000", "Access-Control-Request-Method": "POST"})
    assert r.headers.get("access-control-allow-origin") == "http://localhost:3000"


# ============================================================================ storage and approval workflow (database)

def _create(client, cleanup, **body):
    r = client.post("/optimization/runs", json=body)
    assert r.status_code == 200, r.text
    plan = r.json()
    assert plan["persisted"] is True, plan.get("persist_error")
    cleanup.append(plan["run_id"])
    return plan


def test_stored_run_is_reproduced_by_get_and_rows_are_proposed_and_planned(client, db, cleanup):
    plan = _create(client, cleanup)
    again = client.get(f"/optimization/runs/{plan['run_id']}").json()
    assert again["kpis"] == plan["kpis"] and again["window"] == plan["window"]
    b = plan["sources"][0]["routes"][1]
    assert b["recommendation_id"] and b["status"] == "proposed"
    row = db.execute("select congested_station_id, alternative_station_id, route_id, suggested_passengers, status, source_layer, "
                     "est_walk_m, run_id from public.recommendations where recommendation_id = %s", (b["recommendation_id"],)).fetchone()
    assert row[:7] == ("SP17", "SP18", "PH", b["total_passengers"], "proposed", "optimization", pytest.approx(b["walk_m"], abs=1))
    alloc = db.execute("select sum(passengers), count(*), min(status), max(status) from public.allocations where recommendation_id = %s",
                       (b["recommendation_id"],)).fetchone()
    assert alloc[0] == b["total_passengers"] and alloc[2] == alloc[3] == "planned"
    assert any(r["run_id"] == plan["run_id"] for r in client.get("/optimization/runs", params={"event_id": 100}).json())


def test_new_run_for_the_same_event_expires_older_proposals(client, db, cleanup):
    first = _create(client, cleanup)
    second = _create(client, cleanup)
    old_rec = first["sources"][0]["routes"][1]["recommendation_id"]
    assert db.execute("select status from public.recommendations where recommendation_id = %s", (old_rec,)).fetchone()[0] == "expired"
    assert client.get(f"/optimization/runs/{first['run_id']}").json()["sources"][0]["routes"][1]["status"] == "expired"
    assert second["sources"][0]["routes"][1]["status"] == "proposed"


def test_approval_and_simulation_flow_writes_the_log(client, db, cleanup):
    plan = _create(client, cleanup)
    rid, rec = plan["run_id"], plan["sources"][0]["routes"][1]["recommendation_id"]
    assert client.post(f"/optimization/runs/{rid}/simulate", json={"actor": "ops"}).status_code == 409       # nothing approved
    ok = client.post(f"/optimization/recommendations/{rec}/approve", json={"actor": "ops.alice", "comment": "gate staffed"})
    assert ok.status_code == 200 and ok.json()["status"] == "approved"
    assert client.post(f"/optimization/recommendations/{rec}/approve", json={"actor": "ops"}).status_code == 409
    assert client.post(f"/optimization/recommendations/{rec}/reject", json={"actor": "ops"}).status_code == 409
    sim = client.post(f"/optimization/runs/{rid}/simulate", json={"actor": "ops.alice"})
    assert sim.status_code == 200
    s = sim.json()
    # approving the only recommendation reproduces the plan's after state
    assert s["kpis"]["after"]["peak_queue"] == plan["kpis"]["after"]["peak_queue"]
    assert s["kpis"]["after"]["crowd_avg_wait_min"] == plan["kpis"]["after"]["crowd_avg_wait_min"]
    assert s["kpis"]["reduction"]["peak_queue_pct"] == plan["kpis"]["reduction"]["peak_queue_pct"]
    assert client.post(f"/optimization/runs/{rid}/simulate", json={"actor": "ops"}).status_code == 409       # already simulated
    states = [r[0] for r in db.execute("select status from public.allocations where recommendation_id = %s", (rec,)).fetchall()]
    assert states and set(states) == {"simulated"}
    log = client.get(f"/optimization/runs/{rid}/log").json()
    assert [(e["action"], e["actor"]) for e in log] == [("approve", "ops.alice"), ("initiate_diversion", "ops.alice")]
    assert log[0]["details"]["comment"] == "gate staffed"
    assert client.get(f"/optimization/runs/{rid}").json()["sources"][0]["routes"][1]["status"] == "approved"


def test_rejected_recommendation_cannot_be_simulated_and_everything_stays_at_the_nearest_station(client, db, cleanup):
    plan = _create(client, cleanup)
    rid, rec = plan["run_id"], plan["sources"][0]["routes"][1]["recommendation_id"]
    assert client.post(f"/optimization/recommendations/{rec}/reject", json={"actor": "ops.bob"}).json()["status"] == "rejected"
    assert client.post(f"/optimization/runs/{rid}/simulate", json={"actor": "ops.bob"}).status_code == 409
    n = db.execute("select count(*) from public.operations_log where recommendation_id = %s", (rec,)).fetchone()[0]
    assert n == 1                                                                   # exactly one log row per action


def test_blocked_or_empty_runs_are_stored_but_cannot_be_simulated(client, db, cleanup):
    plan = _create(client, cleanup, event_id=12)                                  # small show: no action needed
    assert plan["status"] == "no_action_needed"
    assert db.execute("select count(*) from public.recommendations where run_id = %s", (plan["run_id"],)).fetchone()[0] == 0
    assert client.post(f"/optimization/runs/{plan['run_id']}/simulate", json={"actor": "ops"}).status_code == 409


def test_unknown_run_and_recommendation_are_404(client):
    assert client.get("/optimization/runs/999999").status_code == 404
    assert client.get("/optimization/runs/999999/log").status_code == 404
    assert client.post("/optimization/runs/999999/simulate", json={"actor": "x"}).status_code == 404
    assert client.post("/optimization/recommendations/999999/approve", json={"actor": "x"}).status_code == 404


def test_walking_paths_table_matches_the_stored_json(db):
    n, reach = db.execute("select count(*), count(*) filter (where reachable) from public.walking_paths").fetchone()
    import json
    doc = json.loads(C.WALKS_PATH.read_text())
    assert n == len(doc["paths"]) and reach == sum(p["reachable"] for p in doc["paths"])


def test_data_layer_reload_also_clears_optimization_runs_but_keeps_walking_paths():
    from atox_data.load.db import DOWNSTREAM
    assert "optimization_runs" in DOWNSTREAM and "walking_paths" not in DOWNSTREAM
    assert DOWNSTREAM.index("optimization_runs") > DOWNSTREAM.index("recommendations")
