"""Unit tests for the synthetic generators (no network, no database)."""

from datetime import date

import numpy as np
import pytest

from atox_data import config
from atox_data.extract.context import build_calendar
from atox_data.transform import demand, synth
from atox_data.transform.network import CrosswalkError, od_to_gtfs_candidates
from atox_data.transform.profiles import _hourly_to_slots, pair_profiles


def test_window_is_eight_weeks_ending_nov_30():
    assert config.WINDOW_END == date(2026, 11, 30)
    assert len(config.window_dates()) == 56
    assert config.WINDOW_START == date(2026, 10, 6)


def test_scope_matches_prd_3_2():
    assert set(config.IN_SCOPE_OD_PREFIXES) == {"AG", "SP", "KJ", "KG", "PYL", "BRT"}
    assert "MR" in config.EXCLUDED_OD_PREFIXES and "SA" in config.EXCLUDED_OD_PREFIXES
    modes = {config.RAIL_ROUTES[r][0] for r in config.IN_SCOPE_ROUTES}
    assert modes == {"lrt", "mrt", "brt"}
    assert "MR" not in config.IN_SCOPE_ROUTES and "SA" not in config.IN_SCOPE_ROUTES


@pytest.mark.parametrize("code,expected", [
    ("AG01", ["AG1", "SP1"]), ("AG12", ["AG12"]), ("KJ10", ["KJ10"]), ("KG18", ["KG18", "KG18A"]),
    ("PYL03", ["PY03"]), ("BRT01", ["BRT1"]), ("SP17", ["SP17"]),
])
def test_od_to_gtfs_crosswalk_rules(code, expected):
    assert od_to_gtfs_candidates(code) == expected


def test_crosswalk_rejects_unknown_prefix():
    with pytest.raises(CrosswalkError):
        od_to_gtfs_candidates("XX01")


def test_allocate_is_exact_integer_and_non_negative():
    rng = np.random.default_rng(1)
    totals = np.array([0, 1, 7, 1234, 30379])
    p = rng.random((5, 96))
    out = synth.allocate(rng, totals, p)
    assert out.dtype == np.int16
    assert (out >= 0).all()
    assert (out.sum(axis=1) == totals).all()


def test_allocate_respects_zero_probability_slots():
    rng = np.random.default_rng(2)
    p = np.zeros((1, 96)); p[0, 24:96] = 1.0  # service 06:00-24:00
    out = synth.allocate(rng, np.array([5000]), p)
    assert out[0, :24].sum() == 0 and out.sum() == 5000


def test_allocate_is_deterministic_for_seed():
    p = np.ones((3, 96))
    a = synth.allocate(np.random.default_rng(7), np.array([10, 20, 30]), p)
    b = synth.allocate(np.random.default_rng(7), np.array([10, 20, 30]), p)
    assert (a == b).all()


def test_hourly_to_slots_normalised():
    s = _hourly_to_slots(np.r_[np.zeros(6), np.ones(18)] / 18)
    assert s.shape == (96,) and abs(s.sum() - 1) < 1e-9 and (s >= 0).all()


def test_weekday_profile_direction_tidal():
    morning = np.zeros(96); morning[28:36] = 1; morning /= morning.sum()
    evening = np.zeros(96); evening[72:80] = 1; evening /= evening.sum()
    flat = np.ones(96) / 96
    profiles = dict(weekday_all=flat, weekday_to_centre=morning, weekday_from_centre=evening,
                    saturday=flat, sunday_holiday=flat)
    p = pair_profiles("weekday", np.array([0.0, 1.0]), np.array([1.0, 0.0]), profiles)
    assert p[0, 28:36].sum() > 0.99  # suburb -> centre: morning
    assert p[1, 72:80].sum() > 0.99  # centre -> suburb: evening


def test_event_shapes_timing():
    sh = synth.event_shapes(20 * 60 + 30, 23 * 60, "national_stadium")
    assert abs(sh.arrival.sum() - 1) < 1e-9 and abs(sh.departure.sum() - 1) < 1e-9
    S = config.slot_of_minute
    assert np.argmax(sh.arrival) in range(S(19 * 60), S(20 * 60))   # peak ~19:00-19:59
    assert sh.departure[:S(22 * 60)].sum() < 0.1                     # almost nobody leaves before 22:00
    assert np.argmax(sh.departure) in (S(23 * 60), S(23 * 60 + 15))  # 23:00-23:30


def test_event_shapes_continue_after_midnight():
    sh = synth.event_shapes(20 * 60 + 30, 23 * 60 + 30, "national_stadium")
    after = sh.departure[config.slot_of_minute(0):].sum()
    assert 0.3 < after < 0.9 and abs(sh.departure.sum() - 1) < 1e-9


def test_service_day_slots():
    assert config.slot_of_minute(4 * 60) == 0
    assert config.slot_of_minute(6 * 60) == 8
    assert config.slot_of_minute(0) == 80          # midnight belongs to the previous service day
    assert config.slot_of_minute(3 * 60 + 59) == 95


def test_queue_zero_when_under_capacity_and_clears_after_surge():
    cap = np.full(96, 1000)
    entries = np.zeros(96, int); entries[80] = 3000
    q, occ = demand.simulate_queue(entries, np.zeros(96, int), cap, np.full(96, 5.0))
    assert q[:80].sum() == 0
    assert q[80] == 2000 and q[81] == 1000 and q[82] == 0
    assert (q >= 0).all() and (occ >= q).all()


def test_shift_later_preserves_totals():
    m = np.arange(2 * 96).reshape(2, 96)
    out = demand._shift_later(m, np.array([0, 3]))
    assert (out.sum(axis=1) == m.sum(axis=1)).all()
    assert out[1, 3] == m[1, 0]


def test_calendar_holidays_match_hka_2026():
    cal = build_calendar(date(2026, 1, 1), date(2026, 12, 31))
    hol = set(cal.filter(cal["is_holiday"])["cal_date"].to_list())
    for d in [date(2026, 8, 31), date(2026, 9, 16), date(2026, 11, 8), date(2026, 3, 21), date(2026, 3, 22),
              date(2026, 2, 17), date(2026, 12, 25)]:
        assert d in hol
    assert date(2026, 11, 9) in hol  # Deepavali observed (Sunday rule)
    nov8 = cal.filter(cal["cal_date"] == date(2026, 11, 8)).row(0, named=True)
    assert nov8["day_type"] == "sunday_holiday"
