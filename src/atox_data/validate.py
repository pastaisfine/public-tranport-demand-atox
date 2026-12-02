"""Validation report: PRD 6 data integrity checks plus PRD 4.1 / 5.1 acceptance checks.

Each check is a SQL query returning one row with `ok` (bool) and `detail` (text).
"""

from __future__ import annotations

from atox_data import config

# 1-based array positions of the 06:00-10:00 and 17:00-20:00 slots (service day starts 04:00).
AM_LO, AM_HI = config.slot_of_minute(6 * 60) + 1, config.slot_of_minute(10 * 60)
PM_LO, PM_HI = config.slot_of_minute(17 * 60) + 1, config.slot_of_minute(20 * 60)

CHECKS: list[tuple[str, str, str]] = [
    ("PRD 6", "Every station has a unique identifier",
     "select count(*) = count(distinct station_id) as ok, count(*)||' stations' as detail from public.stations"),
    ("PRD 6", "Every route references valid stations",
     """select count(*) = 0 as ok, count(*)||' route_stops rows with unknown station or route' as detail
        from public.route_stops rs left join public.stations s using (station_id) left join public.routes r using (route_id)
        where s.station_id is null or r.route_id is null"""),
    ("PRD 6", "Every demand record has a timestamp",
     """select count(*) filter (where ts is null) = 0 as ok,
               count(*)||' demand_observations rows, '||count(*) filter (where ts is null)||' without ts' as detail
        from public.demand_observations"""),
    ("PRD 6", "All timestamps use a consistent timezone (Asia/Kuala_Lumpur, 15-min aligned)",
     """select bool_and(extract(minute from ts at time zone 'Asia/Kuala_Lumpur') in (0,15,30,45))
               and bool_and(slot <> 0 or to_char(ts at time zone 'Asia/Kuala_Lumpur', 'HH24:MI') = '04:00') as ok,
               'tz=Asia/Kuala_Lumpur; service day 04:00-04:00 (slot 0 = 04:00)' as detail
        from public.demand_observations where granularity = '15min'"""),
    ("PRD 6", "Actual and synthetic observations are distinguishable (provenance on every row)",
     """select (select count(*) from public.od_flows where provenance is null)
             + (select count(*) from public.od_flows_15min where provenance <> 'synthetic')
             + (select count(*) from public.station_demand_daily where provenance is null)
             + (select count(*) from public.station_demand_15min where provenance <> 'synthetic')
             + (select count(*) from public.events where (role = 'demo') <> (provenance = 'synthetic')) = 0 as ok,
               'od_flows=actual, od_flows_15min/station_demand_15min=synthetic, demo event=synthetic' as detail"""),
    ("PRD 6", "Passenger counts are non-negative integers",
     """select (select count(*) from public.od_flows where ridership < 0)
             + (select count(*) from public.station_demand_daily where entries < 0 or exits < 0)
             + (select count(*) from public.od_flows_15min where not util.int_array_nonneg(slots))
             + (select count(*) from public.station_demand_15min where not util.int_array_nonneg(entries)) = 0 as ok,
               'integer/smallint columns; CHECK constraints enforce >= 0' as detail"""),
    ("PRD 6", "Daily reconciliation: 15-min OD sums equal actual daily OD (historical)",
     """with s as (select origin_id, dest_id, service_date, sum(total) t from public.od_flows_15min
                   where scenario = 'historical' group by 1,2,3)
        select count(*) = 0 as ok, count(*)||' mismatching (pair, day) rows out of '
               ||(select count(*) from public.od_flows) as detail
        from public.od_flows f full join s using (origin_id, dest_id, service_date)
        where f.ridership is distinct from s.t"""),
    ("PRD 6", "Daily reconciliation: 15-min station entries equal actual daily station entries",
     """with s as (select station_id, service_date, util.int_array_sum(entries) e from public.station_demand_15min
                   where scenario = 'historical')
        select count(*) filter (where s.e is distinct from d.entries) = 0 as ok,
               count(*)||' rail station-days compared, '||count(*) filter (where s.e is distinct from d.entries)||' mismatches' as detail
        from s join public.station_demand_daily d using (station_id, service_date) where d.provenance = 'actual'"""),
    ("PRD 4.1", "15-minute demand covers the 8-week window",
     """select count(distinct service_date) = 56 and min(service_date) = date '2026-10-06'
               and max(service_date) = date '2026-11-30' as ok,
               count(distinct service_date)||' days '||min(service_date)||'..'||max(service_date) as detail
        from public.station_demand_15min where scenario = 'historical'"""),
    ("PRD 4.1", "Event-related surges exist and are linked to events",
     """select count(distinct event_id) >= 5 as ok, count(distinct event_id)||' events with 15-min event demand, '
               ||sum(total)||' event trips' as detail from public.od_flows_15min where component = 'event'"""),
    ("PRD 4.1", "Weather and calendar integrated for every window day",
     """select (select count(*) from public.calendar where cal_date between '2026-10-06' and '2026-11-30') = 56
               and (select count(distinct location_id) from public.weather) = 6
               and (select count(*) from public.weather) = 6 * 335 * 24 as ok,
               (select count(*) from public.weather)||' hourly weather rows, '
               ||(select count(*) from public.calendar where is_holiday)||' holiday dates in 2026' as detail"""),
    ("PRD 4.3/8", "Capacity estimates carry assumptions",
     """select (select count(*) from public.station_capacity where assumption_id is null)
             + (select count(*) from public.route_capacity where assumption_id is null) = 0 as ok,
               (select count(*) from public.assumptions)||' assumption sets' as detail"""),
    ("PRD 5.1", "Demo night: Route A (LRT Bukit Jalil) exceeds capacity",
     """select max(entries) > max(boarding_capacity_15min) and max(est_queue) > 0 as ok,
               'peak entries '||max(entries)||' vs capacity '||max(boarding_capacity_15min)||', max queue '||max(est_queue) as detail
        from public.station_load_15min where station_id = 'SP17' and scenario = 'demo'"""),
    ("PRD 5.1", "Demo night: Route B (LRT Sri Petaling, next station) has spare capacity",
     """with a as (select slot from public.station_load_15min where station_id = 'SP17' and scenario = 'demo'
                   order by entries desc limit 1)
        select b.boarding_capacity_15min - b.entries > 1000 and b.est_queue = 0 as ok,
               'at '||to_char(b.ts at time zone 'Asia/Kuala_Lumpur','HH24:MI')||': entries '||b.entries||' / capacity '
               ||b.boarding_capacity_15min||', distance '||round(util.haversine_m(s1.lat, s1.lon, s2.lat, s2.lon)::numeric)||' m' as detail
        from public.station_load_15min b join a using (slot)
        join public.stations s1 on s1.station_id = 'SP17' join public.stations s2 on s2.station_id = 'SP18'
        where b.station_id = 'SP18' and b.scenario = 'demo'"""),
    ("PRD 4.2", "ML feature view exposes every PRD 4.2 input feature",
     """select count(*) = 14 as ok, string_agg(column_name, ', ' order by column_name) as detail
        from information_schema.columns where table_schema = 'public' and table_name = 'ml_features'
        and column_name in ('ts','hour','dow','is_weekend','is_holiday','event_indicator','event_type','transport_mode',
                            'origin_station','destination_station','entries_lag_96','weather','temperature','rainfall_mm')"""),
    # Realism of the synthetic 15-min data (see docs/prd_traceability.md, "Realism checks").
    ("Realism", "Weekday direction split matches real Komuter data (city centre vs suburbs)",
     f"""with w as (
          select case when st.centrality >= 0.8 then 'central' else 'suburban' end as grp, u.v, u.ord
          from public.station_demand_15min s
          join public.stations st using (station_id)
          join public.calendar c on c.cal_date = s.service_date
          cross join lateral unnest(s.entries) with ordinality u(v, ord)
          where s.scenario = 'historical' and c.day_type = 'weekday' and st.mode <> 'bus'
            and (st.centrality >= 0.8 or st.centrality <= 0.2)
            and s.service_date not in (select event_date from public.events where role in ('window', 'concurrent'))),
        g as (select grp, sum(v) filter (where ord between {AM_LO} and {AM_HI})::float / sum(v) am,
                          sum(v) filter (where ord between {PM_LO} and {PM_HI})::float / sum(v) pm
              from w group by grp)
        select bool_and(case grp when 'central' then am <= 0.20 and pm >= 0.40 else am >= 0.40 and pm <= 0.27 end) as ok,
               string_agg(grp||' 06-10 '||round(am::numeric * 100, 1)||'% / 17-20 '||round(pm::numeric * 100, 1)||'%', '; '
                          order by grp)||' (Komuter: central 7.6/46.6, suburban 47.8/19.0)' as detail
        from g"""),
    ("Realism", "Peak hour and peak-hour factor in the normal urban-rail range",
     """with e as (
          select s.station_id, s.service_date, u.v, u.ord
          from public.station_demand_15min s
          join public.stations st using (station_id)
          join public.calendar c on c.cal_date = s.service_date
          cross join lateral unnest(s.entries) with ordinality u(v, ord)
          where s.scenario = 'historical' and c.day_type = 'weekday' and st.mode in ('lrt', 'mrt')),
        h as (select station_id, service_date, v,
                     sum(v) over (partition by station_id, service_date order by ord rows between current row and 3 following) hr
              from e),
        d as (select sum(v) dy, max(v) pk, max(hr) pkhr from h group by station_id, service_date having sum(v) > 0),
        m as (select percentile_cont(0.5) within group (order by pkhr::float / dy) share,
                     percentile_cont(0.5) within group (order by pkhr::float / (4 * pk)) phf from d)
        select share between 0.10 and 0.20 and phf between 0.80 and 0.95 as ok,
               'median peak hour '||round(share::numeric * 100, 1)||'% of daily tap-ins, median peak-hour factor '
               ||round(phf::numeric, 2)||' (expected 10-20%, 0.80-0.95)' as detail
        from m"""),
    ("Realism", "No routine queues at rail stations on normal days",
     """with q as (
          select st.mode, (select max(x) from unnest(s.est_queue) x) as q
          from public.station_demand_15min s join public.stations st using (station_id)
          where s.scenario = 'historical'
            and s.service_date not in (select event_date from public.events where role in ('window', 'concurrent')))
        select count(*) filter (where mode in ('lrt', 'mrt') and q > 0) = 0 as ok,
               count(*) filter (where mode in ('lrt', 'mrt') and q > 0)||' rail station-days with a queue; BRT: '
               ||count(*) filter (where mode = 'brt' and q > 0)||' station-days, max '
               ||coalesce(max(q) filter (where mode = 'brt'), 0)||' (known: actual BRT demand exceeds timetable x 67-seat capacity)' as detail
        from q"""),
    ("Realism", "Every queue clears before the end of the service day",
     """select count(*) filter (where est_queue[96] > 0) = 0 as ok,
               count(*) filter (where est_queue[96] > 0)||' station-days end with a queue; max queue on event nights '
               ||coalesce(max((select max(x) from unnest(est_queue) x)) filter (where event_id is not null), 0) as detail
        from public.station_demand_15min"""),
    ("Storage", "Database size within the configured budget",
     f"""select pg_database_size(current_database()) < {config.DB_SIZE_BUDGET_MB}::bigint * 1048576 as ok,
               pg_size_pretty(pg_database_size(current_database()))||' (budget {config.DB_SIZE_BUDGET_MB} MB)' as detail"""),
]

ROW_COUNTS_SQL = """
select relname as table, n_live_tup as rows, pg_size_pretty(pg_total_relation_size(relid)) as size
from pg_stat_user_tables where schemaname = 'public' order by pg_total_relation_size(relid) desc"""

SAMPLE_SQL = f"""
select to_char(ts at time zone 'Asia/Kuala_Lumpur', 'YYYY-MM-DD HH24:MI') as ts_local, station_id, scenario,
       hour, dow, is_holiday, event_indicator, event_type, transport_mode, entries_lag_1, entries_lag_96,
       weather, temperature, rainfall_mm, target_entries
from public.ml_features
where station_id = 'SP17' and service_date = date '2026-11-30' and scenario = 'demo' and slot between {config.slot_of_minute(22 * 60)} and {config.slot_of_minute(23 * 60 + 15)}
order by ts"""

NOTE = ("All 15-minute, event, occupancy and queue values are synthetic reconstructions anchored to actual "
        "daily totals. Results built on them are simulation-based, not measured operational outcomes (PRD 4.2, 10).")


def run(conn) -> bool:
    print("\n== Row counts ==")
    for t, n, s in conn.execute(ROW_COUNTS_SQL).fetchall():
        print(f"  {t:<24} {n:>9}  {s}")
    print("\n== Checks ==")
    all_ok = True
    for ref, name, sql in CHECKS:
        ok, detail = conn.execute(sql).fetchone()
        all_ok &= bool(ok)
        print(f"  [{'PASS' if ok else 'FAIL'}] {ref:<9} {name}\n           {detail}")
    print("\n== Sample ml_features (demo night, LRT Bukit Jalil) ==")
    cur = conn.execute(SAMPLE_SQL)
    cols = [d.name for d in cur.description]
    print("  " + " | ".join(cols))
    for r in cur.fetchall():
        print("  " + " | ".join("" if v is None else str(v) for v in r))
    print(f"\nNote: {NOTE}")
    print(f"\nRESULT: {'ALL CHECKS PASSED' if all_ok else 'SOME CHECKS FAILED'}")
    return all_ok
