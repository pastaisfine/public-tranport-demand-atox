"""Build every table of the 4.1 data engineering layer into data/out/*.parquet (no database needed)."""

from __future__ import annotations

import json
import logging
import time
from datetime import date, timedelta

import numpy as np
import polars as pl

from atox_data import config
from atox_data.extract import context, gtfs, od
from atox_data.transform import capacity, demand, network
from atox_data.transform import events as ev
from atox_data.transform import profiles as prof
from atox_data.transform import synth
from atox_data.transform.geo import haversine_km

log = logging.getLogger("atox.build")


def _write(name: str, df: pl.DataFrame) -> None:
    config.OUT_DIR.mkdir(parents=True, exist_ok=True)
    df.write_parquet(config.OUT_DIR / f"{name}.parquet")
    log.info("wrote %-24s %9d rows", name, df.height)


def build(force_download: bool = False) -> dict:
    t0 = time.time()
    # --- Network (GTFS + OD crosswalk) -------------------------------------------------------
    rail = gtfs.load_feed("rapid-rail-kl", force=force_download)
    bus = gtfs.load_feed("rapid-bus-kl", force=force_download)
    rail_st, rail_map = network.build_rail_stations(od.station_codes(), rail)
    s2s = dict(zip(rail_map["gtfs_stop_id"], rail_map["station_id"]))
    rail_rs = network.route_stops(rail, s2s, set(config.RAIL_ROUTES))

    daily = od.station_daily(config.HISTORY_START, config.HISTORY_END)
    have_exits = set(daily.filter(pl.col("exits").is_not_null())["station_id"])
    in_scope_rail = set(rail_st.filter(pl.col("in_scope"))["station_id"])
    no_exit_data = in_scope_rail - have_exits
    rail_st = network.add_station_attributes(rail_st, rail_rs, no_exit_data)
    tt = network.travel_times(rail_st, rail_rs)

    bus_st, bus_map, bus_routes, bus_rs = network.bus_network(bus)
    v = ev.VENUE_INFO[ev.STADIUM]
    dist = haversine_km(v[1], v[2], bus_st["lat"].to_numpy(), bus_st["lon"].to_numpy())
    near_stops = set(bus_st["station_id"].to_numpy()[dist <= config.BUS_DEMAND_RADIUS_KM])
    served = set(bus_rs["station_id"])
    near_stops &= served
    wl = list(config.WEATHER_LOCATIONS.items())
    wlat = np.array([x[1][1] for x in wl]); wlon = np.array([x[1][2] for x in wl])
    nearest = np.argmin(haversine_km(bus_st["lat"].to_numpy()[:, None], bus_st["lon"].to_numpy()[:, None],
                                     wlat[None, :], wlon[None, :]), axis=1)
    bus_st = bus_st.with_columns(
        pl.lit(False).alias("is_interchange"), pl.lit(False).alias("is_terminal"),
        pl.Series("centrality", np.round(np.clip(1 - haversine_km(
            bus_st["lat"].to_numpy(), bus_st["lon"].to_numpy(), *config.CITY_CENTRE) / config.CENTRALITY_RADIUS_KM,
            0, 1), 3)),
        pl.Series("weather_location_id", [wl[i][0] for i in nearest]),
        pl.lit(False).alias("od_exits_available"))
    stations = pl.concat([rail_st.with_columns(pl.lit("rapid-rail-kl").alias("feed")),
                          bus_st.with_columns(pl.lit("rapid-bus-kl").alias("feed"))], how="diagonal_relaxed")
    stations = stations.with_columns(
        (pl.col("station_id").is_in(list(near_stops)) | (pl.col("mode").ne("bus") & pl.col("in_scope")))
        .alias("in_demand_scope"))
    routes = pl.concat([network.rail_routes(rail), bus_routes])
    route_stops = pl.concat([rail_rs, bus_rs])

    # --- Schedules & capacity ------------------------------------------------------------------
    rail_sched = network.schedules(rail).with_columns(
        pl.col("route_id").replace(config.RAIL_SHORT_TO_ROUTE))
    rail_sched = rail_sched.filter(pl.col("route_id").is_in(list(config.IN_SCOPE_ROUTES)))
    bus_sched = network.schedules(bus).filter(pl.col("route_id").is_in(bus_routes["route_id"].to_list()))
    sched = pl.concat([rail_sched, bus_sched])
    deps = network.departures(sched)
    passings = capacity.stop_passings(deps, route_stops)
    route_cap = capacity.route_capacity(deps, routes)
    rail_ids = rail_st.filter(pl.col("in_scope"))["station_id"].to_list()
    demand_ids = rail_ids + sorted(near_stops)
    station_cap = capacity.station_capacity(passings, stations, routes, set(demand_ids))

    # --- Calendar, weather, line totals -----------------------------------------------------------
    cal = context.build_calendar(date(2026, 1, 1), date(2026, 12, 31))
    # One extra day so post-midnight slots of the last service day have weather.
    weather = context.fetch_weather(config.HISTORY_START, config.HISTORY_END + timedelta(days=1),
                                    force=force_download)
    headline = context.fetch_headline(force=force_download)

    # --- Actual demand ---------------------------------------------------------------------------
    od_window = od.od_daily(config.WINDOW_START, config.WINDOW_END, drop_zero=True)
    daily = daily.filter(pl.col("station_id").is_in(rail_ids))

    # --- Synthetic 15-min OD ---------------------------------------------------------------------
    holiday_dates = set(cal.filter(pl.col("is_holiday"))["cal_date"])
    profiles = prof.komuter_profiles(holiday_dates, force=force_download)
    masks = prof.service_masks(demand_ids, passings)
    cat = ev.catalogue()
    event_days = ev.window_event_days(cat)
    od15, excess_log = synth.generate_historical(od_window, cal, rail_st, profiles, masks, tt, event_days)
    calib = synth.calibrate_rail_share(excess_log)
    demo_event = cat.filter(pl.col("event_id") == ev.DEMO_EVENT_ID).row(0, named=True)
    demo15 = synth.generate_demo(od15, excess_log, calib, demo_event, tt)
    od15 = pl.concat([od15, demo15])
    cat = cat.with_columns(
        pl.when(pl.col("event_id") == ev.DEMO_EVENT_ID).then(pl.lit(round(calib["departures_per_attendee"], 4)))
        .otherwise(None).alias("rail_share"),
        pl.when(pl.col("event_id") == ev.DEMO_EVENT_ID).then(pl.lit(json.dumps(dict(
            arrivals_per_attendee=calib["arrivals_per_attendee"],
            departures_per_attendee=calib["departures_per_attendee"],
            calibrated_from_event_ids=[e["event_id"] for e in calib["events"]],
            note="Surge size and OD distribution copied from real stadium events at SP17.")))).otherwise(None)
        .alias("assumptions"))
    excess_by_event = excess_log.group_by("event_id").agg(
        pl.col("excess").filter(pl.col("dest_id") == ev.VENUE_STATION).sum().alias("observed_excess_arrivals"),
        pl.col("excess").filter(pl.col("origin_id") == ev.VENUE_STATION).sum().alias("observed_excess_departures"))
    cat = cat.join(excess_by_event, on="event_id", how="left")

    # --- Station 15-min demand, bus stops, queues ------------------------------------------------
    rail_arr = demand.station_arrays(od15, tt, rail_ids)
    bus_tot = demand.bus_daily_totals(headline, cal)
    bus_daily, bus_arr = demand.bus_stop_demand(bus_tot, passings, sorted(near_stops), profiles, masks)
    # Demo bus stops reuse the historical bus day (no bus surge is modelled).
    merged = demand.merge_arrays(rail_arr, bus_arr, len(rail_ids), len(near_stops))
    day_types = dict(zip(cal["cal_date"], cal["day_type"]))
    nights = [dict(service_date=d, scenario="historical", event_id=e["event_id"], day_type=day_types[d])
              for d, e in event_days.items() if e["venue_key"] == ev.STADIUM]
    nights.append(dict(service_date=demo_event["event_date"], scenario="demo", event_id=ev.DEMO_EVENT_ID,
                       day_type=day_types[demo_event["event_date"]]))
    cap_override = capacity.event_night_overrides(station_cap, route_stops, nights)
    st15 = demand.build_station_15min(merged, demand_ids, station_cap, cal, no_exit_data, cap_override)

    # --- Station daily (actual rail full year + synthetic bus window) ---------------------------
    sdaily = pl.concat([
        daily.with_columns(pl.lit("actual").alias("provenance"),
                           pl.lit("data.gov.my ridership_od_rapidrail_daily / ridership_od_brt_daily (A0 rows)")
                           .alias("source")),
        bus_daily.with_columns(pl.lit("synthetic").alias("provenance"),
                               pl.when(pl.col("filled")).then(pl.lit(
                                   "apportioned from same-day-type mean of ridership_headline.bus_rkl (series ends 2026-10-31)"))
                               .otherwise(pl.lit("apportioned from ridership_headline.bus_rkl by stop service share"))
                               .alias("source")).drop("filled"),
    ], how="diagonal_relaxed")

    outputs = dict(
        stations=stations, station_gtfs_map=pl.concat([rail_map, bus_map]), routes=routes,
        route_stops=route_stops, schedules=sched, station_capacity=station_cap, station_capacity_override=cap_override, route_capacity=route_cap,
        calendar=cal, weather=weather, line_ridership_daily=headline, events=cat,
        station_demand_daily=sdaily, od_flows=od_window, od_flows_15min=od15, station_demand_15min=st15,
    )
    for name, df in outputs.items():
        _write(name, df)
    meta = dict(
        built_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"), seconds=round(time.time() - t0, 1),
        window=[str(config.WINDOW_START), str(config.WINDOW_END)], seed=config.SEED,
        stations_without_exit_data=sorted(no_exit_data), bus_demand_stops=sorted(near_stops),
        rail_share_calibration=calib, profiles={k: [round(x, 6) for x in v.tolist()] for k, v in profiles.items()},
    )
    (config.OUT_DIR / "build_meta.json").write_text(json.dumps(meta, indent=2, default=str))
    log.info("build finished in %.1fs", time.time() - t0)
    return meta
