-- Service day 04:00-04:00 and event-night capacity.
-- Slot k of a service date now starts at 04:00 + 15k minutes local time, so trips after midnight
-- stay on the operating day they belong to (matches how the source OD data dates late-night trips).

create function util.slot_ts(d date, slot integer) returns timestamptz
  language sql immutable parallel safe
  as $$ select (d + interval '4 hours' + slot * interval '15 minutes') at time zone 'Asia/Kuala_Lumpur' $$;
comment on function util.slot_ts is 'Start time of a 15-min slot on a service day (service day starts 04:00 Asia/Kuala_Lumpur).';

-- Date-specific capacity on stadium concert nights (assumed service extension; not in GTFS).
create table public.station_capacity_override (
  station_id              text not null references public.stations,
  service_date            date not null,
  scenario                public.scenario_t not null,
  slot                    smallint not null check (slot between 0 and 95),
  services_15min          smallint not null check (services_15min >= 0),
  boarding_capacity_15min integer not null check (boarding_capacity_15min >= 0),
  event_id                integer not null references public.events,
  assumption_id           text not null references public.assumptions,
  provenance              public.provenance_t not null default 'derived',
  primary key (station_id, service_date, scenario, slot)
);
create index station_capacity_override_event_idx on public.station_capacity_override (event_id);
create index station_capacity_override_assumption_idx on public.station_capacity_override (assumption_id);
comment on table public.station_capacity_override is 'Boarding capacity that replaces station_capacity for one date and scenario (event-night service extension, assumed).';

create or replace view public.od_flows_15min_long as
select f.origin_id, f.dest_id, f.service_date, f.scenario, f.component, f.event_id,
       (u.ord - 1)::smallint as slot,
       util.slot_ts(f.service_date, (u.ord - 1)::int) as ts,
       u.passengers::integer as passengers,
       f.provenance
from public.od_flows_15min f
cross join lateral unnest(f.slots) with ordinality as u(passengers, ord);
comment on view public.od_flows_15min_long is 'One row per OD pair per 15-min slot (synthetic). ts = slot start; service day runs 04:00-04:00.';

create or replace view public.demand_observations as
select d.station_id, d.service_date,
       (d.service_date::timestamp at time zone 'Asia/Kuala_Lumpur') as ts,
       null::smallint as slot, '1d'::text as granularity, 'historical'::public.scenario_t as scenario,
       d.entries, d.exits, null::integer as event_entries, null::integer as event_exits,
       null::integer as est_queue, null::integer as est_occupancy, null::integer as event_id,
       d.provenance, d.source
from public.station_demand_daily d
union all
select s.station_id, s.service_date,
       util.slot_ts(s.service_date, (u.ord - 1)::int) as ts,
       (u.ord - 1)::smallint, '15min', s.scenario,
       u.entries, u.exits, u.event_entries, u.event_exits, u.est_queue, u.est_occupancy,
       case when coalesce(u.event_entries, 0) + coalesce(u.event_exits, 0) > 0 then s.event_id end,
       s.provenance, 'synthetic: 15-min reconstruction from actual daily OD (see od_flows_15min)'
from public.station_demand_15min s
cross join lateral unnest(s.entries, s.exits, s.event_entries, s.event_exits, s.est_queue, s.est_occupancy)
  with ordinality as u(entries, exits, event_entries, event_exits, est_queue, est_occupancy, ord);

create or replace view public.station_load_15min as
select o.station_id, o.service_date, o.scenario, o.slot, o.ts, o.entries, o.exits, o.est_queue, o.est_occupancy,
       coalesce(x.boarding_capacity_15min, c.boarding_capacity_15min) as boarding_capacity_15min, c.max_occupancy,
       round(o.entries::numeric / nullif(coalesce(x.boarding_capacity_15min, c.boarding_capacity_15min), 0), 3)
         as boarding_utilization,
       round(o.est_occupancy::numeric / nullif(c.max_occupancy, 0), 3) as occupancy_utilization,
       o.event_id
from public.demand_observations o
join public.calendar cal on cal.cal_date = o.service_date
join public.station_capacity c on c.station_id = o.station_id and c.day_type = cal.day_type and c.slot = o.slot
left join public.station_capacity_override x
  on x.station_id = o.station_id and x.service_date = o.service_date and x.scenario = o.scenario and x.slot = o.slot
where o.granularity = '15min';
comment on view public.station_load_15min is 'Demand vs estimated capacity per station per slot (input to congestion detection, PRD 4.3). Event-night overrides replace the timetable capacity where present.';

create or replace view public.ml_features as
with x as (
  select s.station_id, s.service_date, s.scenario, s.event_id as day_event_id,
         (u.ord - 1)::int as slot, u.entries, u.exits, u.ord::int as ord,
         s.entries as arr_entries
  from public.station_demand_15min s
  cross join lateral unnest(s.entries, s.exits) with ordinality as u(entries, exits, ord)
)
select x.station_id,
       util.slot_ts(x.service_date, x.slot) as ts,
       x.service_date, x.scenario, x.slot,
       extract(hour from util.slot_ts(x.service_date, x.slot) at time zone 'Asia/Kuala_Lumpur')::smallint as hour,
       cal.dow, cal.is_weekend, cal.is_holiday, cal.holiday_name, cal.day_type,
       (ev.event_id is not null) as event_indicator, ev.event_type, ev.event_id, ev.attendance as event_attendance,
       round((util.haversine_m(st.lat, st.lon, ev.lat, ev.lon) / 1000)::numeric, 2) as km_to_event,
       st.mode as transport_mode, st.line_id, x.station_id as origin_station, null::text as destination_station,
       case when x.ord > 1 then x.arr_entries[x.ord - 1] else d1.entries[96] end as entries_lag_1,
       d1.entries[x.ord] as entries_lag_96,
       d7.entries[x.ord] as entries_lag_672,
       w.weather_condition as weather, w.temperature_c as temperature, w.precipitation_mm as rainfall_mm,
       x.entries as target_entries, x.exits as target_exits,
       (x.scenario = 'historical') as training_eligible,
       'synthetic'::public.provenance_t as provenance
from x
join public.stations st on st.station_id = x.station_id
join public.calendar cal on cal.cal_date = x.service_date
left join public.station_demand_15min d1
  on d1.station_id = x.station_id and d1.service_date = x.service_date - 1 and d1.scenario = 'historical'
left join public.station_demand_15min d7
  on d7.station_id = x.station_id and d7.service_date = x.service_date - 7 and d7.scenario = 'historical'
left join public.weather w
  on w.location_id = st.weather_location_id
 and w.ts = date_trunc('hour', util.slot_ts(x.service_date, x.slot), 'Asia/Kuala_Lumpur')
left join lateral (
  select e.* from public.events e
  where e.event_date = x.service_date
    and (e.role <> 'demo' or x.scenario = 'demo')
    and util.slot_ts(x.service_date, x.slot) between e.start_ts - interval '4 hours' and e.end_ts + interval '90 minutes'
  order by e.attendance desc nulls last limit 1
) ev on true;
comment on view public.ml_features is 'PRD 4.2 features per station per 15-min slot (service day 04:00-04:00; day_type and lags follow service_date). Lags before 2026-10-06 are null (window start). training_eligible=false for the synthetic demo scenario. All demand values are synthetic reconstructions; evaluate as simulation-based (PRD 4.2).';

create or replace view public.ml_features_od as
with p as (
  select f.origin_id, f.dest_id, f.service_date, f.scenario,
         l.ord::int as ord, sum(l.passengers)::int as passengers, max(f.event_id) as event_id
  from public.od_flows_15min f
  cross join lateral unnest(f.slots) with ordinality as l(passengers, ord)
  group by f.origin_id, f.dest_id, f.service_date, f.scenario, l.ord
)
select p.origin_id as origin_station, p.dest_id as destination_station,
       util.slot_ts(p.service_date, p.ord - 1) as ts,
       p.service_date, p.scenario, (p.ord - 1)::smallint as slot,
       extract(hour from util.slot_ts(p.service_date, p.ord - 1) at time zone 'Asia/Kuala_Lumpur')::smallint as hour,
       cal.dow, cal.is_weekend, cal.is_holiday, cal.day_type,
       (p.event_id is not null) as event_indicator, e.event_type, p.event_id,
       so.mode as transport_mode,
       (select sum(b.slots[p.ord]) from public.od_flows_15min b
         where b.origin_id = p.origin_id and b.dest_id = p.dest_id
           and b.service_date = p.service_date - 1 and b.scenario = 'historical')::int as passengers_lag_96,
       (select sum(b.slots[p.ord]) from public.od_flows_15min b
         where b.origin_id = p.origin_id and b.dest_id = p.dest_id
           and b.service_date = p.service_date - 7 and b.scenario = 'historical')::int as passengers_lag_672,
       w.weather_condition as weather, w.temperature_c as temperature, w.precipitation_mm as rainfall_mm,
       p.passengers as target_passengers,
       (p.scenario = 'historical') as training_eligible,
       'synthetic'::public.provenance_t as provenance
from p
join public.stations so on so.station_id = p.origin_id
join public.calendar cal on cal.cal_date = p.service_date
left join public.events e on e.event_id = p.event_id
left join public.weather w
  on w.location_id = so.weather_location_id
 and w.ts = date_trunc('hour', util.slot_ts(p.service_date, p.ord - 1), 'Asia/Kuala_Lumpur');
