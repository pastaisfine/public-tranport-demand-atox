"""Event catalogue for Bukit Jalil (PRD 4.1 event information, PRD 5.1 post-concert scenario).

Past events are real: they were found by detecting daily ridership spikes at LRT Bukit Jalil (SP17)
in the actual OD data and confirming the event in news coverage (source_url). Times or attendance
that were not published are marked `time_basis='assumed'` / `attendance_basis='assumed'`.
The demo event is a synthetic scenario (provenance 'synthetic') and is never mixed into historical rows.
"""

from __future__ import annotations

from datetime import date, datetime

import polars as pl

from atox_data import config

STADIUM = "national_stadium"
ARENA = "axiata_arena"
HOCKEY = "hockey_stadium"
VENUE_INFO = {
    STADIUM: ("TM Stadium Nasional (Bukit Jalil National Stadium)", 3.05475, 101.69155, 85000),
    ARENA: ("Unifi Arena (formerly Axiata Arena), Bukit Jalil", 3.05250, 101.68790, 16000),
    HOCKEY: ("National Hockey Stadium, Bukit Jalil", 3.05620, 101.68870, 20000),
}
VENUE_STATION = "SP17"  # LRT Bukit Jalil
DEMO_EVENT_ID = 100

# event_id, date, name, type, venue, start, end, time_basis, attendance, attendance_basis,
# role ('window' = demand attributed in the 15-min window, 'history', 'upcoming', 'demo'), source
_EVENTS = [
    (1, date(2026, 1, 10), "Siti Nurhaliza - Legacy 30", "concert", STADIUM, "20:30", "23:30", "assumed",
     65000, "reported", "history", "https://malaysia.news.yahoo.com/auddra-zulkifly-joins-siti-nurhalizas-094000469.html"),
    (2, date(2026, 1, 31), "Mayday - #5525 Live Tour Malaysia", "concert", STADIUM, "20:00", "23:00", "reported_start",
     None, "unknown", "history", "https://thebeat.asia/kuala-lumpur/the-list/events/mayday-5525-live-tour-in-malaysia"),
    (3, date(2026, 1, 31), "DAY6 - The DECADE", "concert", ARENA, "19:00", "22:00", "assumed",
     None, "unknown", "history", "https://malaysia.news.yahoo.com/south-korean-pop-rock-kings-034004246.html"),
    (4, date(2026, 2, 14), "Ella - Majlis Tertinggi Rockqueen", "concert", STADIUM, "20:30", "23:30", "assumed",
     55000, "reported", "history", "https://www.straitstimes.com/life/entertainment/staying-power-malaysian-rock-queen-ella-59-on-why-there-is-no-gen-z-heir-to-her-crown"),
    (5, date(2026, 2, 14), "TOMORROW X TOGETHER - ACT: TOMORROW", "concert", ARENA, "18:00", "21:00", "reported_start",
     None, "unknown", "history", "https://thebeat.asia/kuala-lumpur/the-list/events/tomorrow-x-together-world-tour-act-tomorrow-in-kuala-lumpur"),
    (6, date(2026, 6, 6), "G.E.M. - I Am Gloria World Tour 2.0", "concert", STADIUM, "20:00", "23:00", "reported_start",
     None, "unknown", "history", "https://thebeat.asia/kuala-lumpur/the-list/events/g-e-m-i-am-gloria-world-tour-2-0-in-kuala-lumpur"),
    (11, date(2026, 10, 17), "Siti Nurhaliza - Konsert Tradisional Gema Bumantara", "concert", STADIUM, "20:30", "23:30",
     "reported_start", 63000, "reported", "window", "https://newswav.com/article/anwar-joins-63-000-fans-in-rain-soaked-night-at-siti-nurhaliza-concert-A2610_CqyXpf"),
    (12, date(2026, 11, 1), "LANY - Soft World Tour", "concert", ARENA, "20:00", "22:30", "assumed",
     None, "unknown", "window", "https://www.malaysia.travel/events/lany-soft-world-tour"),
    (13, date(2026, 11, 4), "The Weeknd - After Hours Til Dawn (night 1)", "concert", STADIUM, "20:30", "23:00",
     "reported_start", 65000, "reported", "window", "https://malaysia.news.yahoo.com/weeknd-vows-never-skip-malaysia-112953061.html"),
    (14, date(2026, 11, 5), "The Weeknd - After Hours Til Dawn (night 2)", "concert", STADIUM, "20:30", "23:00",
     "reported_start", 65000, "reported", "window", "https://malaysia.news.yahoo.com/kl-gets-final-weeknd-130-081507120.html"),
    (15, date(2026, 11, 19), "My Chemical Romance - The Black Parade 2026 (night 1)", "concert", STADIUM, "20:30", "22:45",
     "reported_start", 62000, "reported", "window", "https://www.malaymail.com/news/malaysia/2026/11/20/fahmi-highlights-economic-benefits-of-mcr-concerts-with-foreigners-making-up-40pc-of-attendees/243999"),
    (16, date(2026, 11, 20), "My Chemical Romance - The Black Parade 2026 (night 2)", "concert", STADIUM, "20:30", "22:45",
     "reported_start", 68000, "derived", "window", "https://malaysia.news.yahoo.com/chemical-romance-kl-return-drew-103100319.html"),
    (17, date(2026, 11, 28), "Evanescence - Kuala Lumpur", "concert", HOCKEY, "20:30", "22:30", "assumed",
     17000, "reported", "window", "https://www.malaymail.com/news/showbiz/2026/11/29/tonight-is-ours-evanescence-brings-17000-fans-to-life-with-heartfelt-kl-comeback/245222"),
    (18, date(2026, 11, 28), "Alan Tam - Kuala Lumpur (night 1)", "concert", ARENA, "20:00", "22:30", "reported_start",
     None, "unknown", "concurrent", "https://www.stubhub.com/co/510-kuala-lumpur-tickets-11-28-2026/event/161465910/"),
    (19, date(2026, 11, 29), "Alan Tam - Kuala Lumpur", "concert", ARENA, "20:00", "22:30", "reported_start",
     None, "unknown", "window", "https://thesun.my/spotlight/alan-tam-kuala-lumpur-concerts-screened-live-tgv-cinemas/"),
    (21, date(2026, 12, 12), "BTS - Kuala Lumpur (night 1)", "concert", STADIUM, "19:30", "22:30", "reported_start",
     None, "unknown", "upcoming", "https://cj.my/162740/bts-in-kuala-lumpur-set-for-bukit-jalil-on-12-and-13-december/"),
    (22, date(2026, 12, 13), "BTS - Kuala Lumpur (night 2)", "concert", STADIUM, "19:30", "22:30", "reported_start",
     None, "unknown", "upcoming", "https://cj.my/162740/bts-in-kuala-lumpur-set-for-bukit-jalil-on-12-and-13-december/"),
    (DEMO_EVENT_ID, date(2026, 11, 30), "DEMO SCENARIO - sold-out stadium concert (synthetic)", "concert", STADIUM,
     "20:00", "22:30", "synthetic", 85000, "synthetic", "demo", None),
]


def _ts(d: date, hhmm: str) -> datetime:
    h, m = map(int, hhmm.split(":"))
    return datetime(d.year, d.month, d.day, h, m, tzinfo=config.TZ)


def catalogue() -> pl.DataFrame:
    rows = []
    for (eid, d, name, etype, venue, start, end, tb, att, ab, role, src) in _EVENTS:
        vname, lat, lon, cap = VENUE_INFO[venue]
        rows.append(dict(
            event_id=eid, name=name, event_type=etype, venue=vname, venue_key=venue, lat=lat, lon=lon,
            venue_capacity=cap, nearest_station_id=VENUE_STATION, event_date=d,
            start_ts=_ts(d, start), end_ts=_ts(d, end), time_basis=tb, attendance=att,
            attendance_basis=ab, role=role,
            provenance="synthetic" if role == "demo" else "actual",
            source_url=src,
        ))
    return pl.DataFrame(rows)


def window_event_days(cat: pl.DataFrame) -> dict[date, dict]:
    """Primary event per date whose real demand excess is attributed in the 15-min window."""
    w = cat.filter(pl.col("role") == "window",
                   pl.col("event_date").is_between(config.WINDOW_START, config.WINDOW_END))
    return {r["event_date"]: r for r in w.iter_rows(named=True)}


def minutes(ts: datetime) -> int:
    return ts.hour * 60 + ts.minute
