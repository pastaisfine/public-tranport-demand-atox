"""Pipeline configuration. Every value traces to prd.md or to a documented assumption."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[2]
CSV_DIR = ROOT / "csv data"
RAW_DIR = ROOT / "data" / "raw"
OUT_DIR = ROOT / "data" / "out"
MIGRATIONS_DIR = ROOT / "db" / "migrations"

RAIL_OD_CSV = CSV_DIR / "rapidrail_2026_daily.csv"
BRT_OD_CSV = CSV_DIR / "brt_2026_daily.csv"

TZ = ZoneInfo("Asia/Kuala_Lumpur")  # PRD 6: consistent timezone
SEED = 20261130  # fixed seed so every run produces identical synthetic data

# PRD 4.1: real history for the full year; synthetic 15-min data for an 8-week window.
HISTORY_START = date(2026, 1, 1)
HISTORY_END = date(2026, 11, 30)
WINDOW_END = date(2026, 11, 30)
WINDOW_START = WINDOW_END - timedelta(weeks=8) + timedelta(days=1)  # 2026-10-06

SLOT_MINUTES = 15
SLOTS_PER_DAY = 96
# Service day runs 04:00 to 04:00 next morning, like the operator's operating day: trips after
# midnight belong to the previous date. Evidence: after the 2026-10-17 concert (ends 23:30), SP17 had
# 22,105 extra tap-ins on the event date and only ~1,240 on the next date, which is only possible if
# post-midnight taps are counted on the event date. Slot k covers [04:00 + 15k min, +15 min).
DAY_START_MIN = 4 * 60


def slot_of_minute(minute_of_day: int) -> int:
    """Slot index for a local clock minute (0-1439); minutes before DAY_START_MIN belong to the
    end of the previous service day."""
    m = minute_of_day if minute_of_day >= DAY_START_MIN else minute_of_day + 24 * 60
    return (m - DAY_START_MIN) // SLOT_MINUTES


# Synthetic time-of-day profile calibration (scripts/calibrate_profiles.py).
# TIDAL_GAIN scales the direction score s = gain x (centrality(dest) - centrality(origin)) so that
# city-centre and suburban stations reproduce the morning/evening split of real KTM Komuter hourly data.
# Calibrated 2026-12-02: weekday 06-10 / 17-20 tap-in shares, city-centre stations 16.8% / 41.8%
# (Komuter 7.6% / 46.6%), suburban stations 42.6% / 24.7% (Komuter 47.8% / 19.0%). Gain 1 gave
# 27.9% / 34.4% and 41.7% / 25.3%. The remaining gap comes from trips between two central stations,
# which stay direction-neutral.
TIDAL_GAIN = 8.0

# Event-night service extension (assumption, not in GTFS): on stadium concert nights the lines
# serving LRT Bukit Jalil keep running until 01:00 at their late-evening (22:00-24:00) peak frequency.
EVENT_EXTENSION_ROUTES = ("PH", "AG")
EVENT_EXTENSION_UNTIL_MIN = 25 * 60  # 01:00 next morning, as minutes after the service date's midnight

# PRD 3.2 supported networks. OD-code prefixes for rail/BRT; Monorail (MR) and
# Shah Alam (SA) are outside the PRD scope and are excluded.
IN_SCOPE_OD_PREFIXES = ("AG", "SP", "KJ", "KG", "PYL", "BRT")
EXCLUDED_OD_PREFIXES = ("MR", "SA")
A0_CODE = "A0"

# GTFS rail routes (rapid-rail-kl routes.txt route_id) in scope, with mode and PRD line name.
RAIL_ROUTES = {
    "AG": ("lrt", "LRT Ampang Line"),
    "PH": ("lrt", "LRT Sri Petaling Line"),
    "KJ": ("lrt", "LRT Kelana Jaya Line"),
    "KGL": ("mrt", "MRT Kajang Line"),
    "PYL": ("mrt", "MRT Putrajaya Line"),
    "BRT": ("brt", "BRT Sunway Line"),
    # Out of PRD 3.2 scope: kept only so trips between in-scope and out-of-scope stations are
    # counted at the in-scope end (station totals must reconcile with the actual A0 totals).
    "MR": ("monorail", "KL Monorail Line"),
    "SA": ("lrt", "LRT Shah Alam Line"),
}
IN_SCOPE_ROUTES = ("AG", "PH", "KJ", "KGL", "PYL", "BRT")
# stop_times.txt / trips use short names; map them back to routes.txt route_id.
RAIL_SHORT_TO_ROUTE = {"AGL": "AG", "SPL": "PH", "KJL": "KJ", "KGL": "KGL", "PYL": "PYL", "BRT": "BRT",
                       "MRL": "MR", "SAL": "SA"}
BUS_EXCLUDED_ROUTES = {"B1000"}  # Sunway BRT duplicated in the bus feed; covered by the rail feed

GTFS_CATEGORIES = ("rapid-rail-kl", "rapid-bus-kl")
GTFS_URL = "https://api.data.gov.my/gtfs-static/prasarana?category={category}"
HEADLINE_URL = "https://storage.data.gov.my/transportation/ridership_headline.parquet"
OPEN_METEO_ARCHIVE = "https://archive-api.open-meteo.com/v1/archive"

# Day types used by schedules, capacity and demand profiles.
# Public holidays use the Sunday timetable (assumption: Prasarana runs Sunday service on holidays).
DAY_TYPES = ("weekday", "saturday", "sunday_holiday")
GTFS_SERVICE_TO_DAY_TYPES = {
    "MonFri": ("weekday",),
    "Sat": ("saturday",),
    "Sun": ("sunday_holiday",),
    "weekday": ("weekday",),
    "weekend": ("saturday", "sunday_holiday"),
}

# Vehicle capacity per line (passengers per train/bus at operator nominal loading).
# GTFS has no capacity field, so figures come from published sources (researched 2026-12-01).
VEHICLE_CAPACITY = {
    "AG": dict(vehicle="CRRC Zhuzhou AMY 6-car", cars=6, capacity=1000, confidence="approximate",
               note="Published range 1,000-1,308; lower bound used for conservative operations planning.",
               sources=["https://www.railway-technology.com/projects/lrt-line-extension-project/",
                        "https://en.wikipedia.org/wiki/Ampang_and_Sri_Petaling_lines"]),
    "PH": dict(vehicle="CRRC Zhuzhou AMY 6-car", cars=6, capacity=1000, confidence="approximate",
               note="Same fleet as Ampang Line; published range 1,000-1,308.",
               sources=["https://www.railway-technology.com/projects/lrt-line-extension-project/",
                        "https://en.wikipedia.org/wiki/Ampang_and_Sri_Petaling_lines"]),
    "KJ": dict(vehicle="Bombardier Innovia ART200/Metro300 mixed fleet", cars=4, capacity=834,
               confidence="approximate",
               note="Prasarana 220 pax/car; fleet 76 four-car (880) + 10 two-car (440) sets, weighted mean.",
               sources=["https://theedgemalaysia.com/node/254605",
                        "https://en.wikipedia.org/wiki/Kelana_Jaya_line"]),
    "KGL": dict(vehicle="Siemens Inspiro 4-car", cars=4, capacity=1200, confidence="verified",
                note="MRT Corp nominal 1,200 (1,554 at 8 pax/m2 crush load).",
                sources=["https://theedgemalaysia.com/article/mrt-corp-unveils-siemens-inspiro-train",
                         "https://www.railjournal.com/passenger/metros/malaysian-pm-inaugurates-klang-valley-mrt/"]),
    "PYL": dict(vehicle="Hyundai Rotem 4-car", cars=4, capacity=1200, confidence="verified",
                note="Nominal 1,200 per train.",
                sources=["https://en.wikipedia.org/wiki/Putrajaya_line"]),
    "BRT": dict(vehicle="12 m electric bus", cars=1, capacity=67, confidence="approximate",
                note="BYD K9 up to 67; fleet replaced by Foton AUV C12 in Nov 2026 (capacity unpublished).",
                sources=["https://www.malaysia-traveller.com/BRT-Sunway.html"]),
    "BUS": dict(vehicle="12 m single-deck city bus", cars=1, capacity=70, confidence="assumed",
                note="No Rapid KL figure published; manufacturer 12 m city-bus layouts are 65-91.",
                sources=["https://en.wikipedia.org/wiki/Rapid_Bus"]),
}
# Share of an arriving vehicle's capacity available to boarders at a station (assumed).
FREE_SPACE_FACTOR_TERMINAL = 0.9
FREE_SPACE_FACTOR_REGULAR = 0.6

# Station role for synthetic time-of-day profiles: centrality from distance to KL city centre.
CITY_CENTRE = (3.1478, 101.6953)  # Masjid Jamek / KLCC midpoint
CENTRALITY_RADIUS_KM = 15.0
INTERCHANGE_RADIUS_M = 300

# Weather points (Open-Meteo hourly archive). Stations use the nearest point.
WEATHER_LOCATIONS = {
    "KL_CITY": ("Kuala Lumpur city centre", 3.1478, 101.6953),
    "BUKIT_JALIL": ("Bukit Jalil", 3.0548, 101.6916),
    "SUBANG": ("Subang Jaya / Petaling Jaya", 3.0738, 101.5900),
    "SG_BULOH": ("Sungai Buloh / Kota Damansara", 3.2050, 101.5800),
    "PUTRAJAYA": ("Putrajaya / Cyberjaya", 2.9264, 101.6964),
    "KAJANG": ("Kajang / Cheras", 2.9930, 101.7880),
}

# Venue for the PRD 5.1 post-concert scenario.
VENUES = {
    "national_stadium": dict(name="Bukit Jalil National Stadium", lat=3.05475, lon=101.69155, capacity=85000),
    "axiata_arena": dict(name="Axiata Arena, Bukit Jalil", lat=3.05250, lon=101.68790, capacity=16000),
}
BUS_DEMAND_RADIUS_KM = 1.5

# Size guard for the local database (validation fails above this).
DB_SIZE_BUDGET_MB = 2048


def window_dates() -> list[date]:
    return [WINDOW_START + timedelta(days=i) for i in range((WINDOW_END - WINDOW_START).days + 1)]
