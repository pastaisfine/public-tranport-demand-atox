-- PRD 4.1 Data Engineering Layer / PRD 6 Data Requirements and Database Design.
-- All timestamps are timestamptz, rendered in Asia/Kuala_Lumpur (PRD 6 consistent timezone).
-- Every data table has a `provenance` column; synthetic rows are never labelled actual (PRD 4.1).
-- Target: plain PostgreSQL 17+ (local Docker). No extensions required.

create schema if not exists util;

create type public.provenance_t as enum ('actual', 'actual_reanalysis', 'derived', 'synthetic');
create type public.scenario_t as enum ('historical', 'demo');
create type public.component_t as enum ('baseline', 'event');
create type public.day_type_t as enum ('weekday', 'saturday', 'sunday_holiday');
create type public.transport_mode_t as enum ('lrt', 'mrt', 'brt', 'monorail', 'bus');

-- Integrity helpers used by CHECK constraints and views.
create function util.int_array_sum(a anyarray) returns bigint
  language sql immutable parallel safe set search_path = '' as $$ select coalesce(sum(x::bigint), 0) from unnest(a) x $$;
create function util.int_array_nonneg(a anyarray) returns boolean
  language sql immutable parallel safe set search_path = '' as $$ select coalesce(bool_and(x >= 0), true) from unnest(a) x $$;
-- Great-circle distance in metres (haversine, Earth radius 6,371 km).
create function util.haversine_m(lat1 double precision, lon1 double precision,
                                 lat2 double precision, lon2 double precision) returns double precision
  language sql immutable parallel safe strict set search_path = '' as $$
  select 2 * 6371000 * asin(sqrt(
    power(sin(radians(lat2 - lat1) / 2), 2)
    + cos(radians(lat1)) * cos(radians(lat2)) * power(sin(radians(lon2 - lon1) / 2), 2))) $$;

-- ---------------------------------------------------------------- reference data
create table public.weather_locations (
  location_id text primary key,
  name        text not null,
  lat         double precision not null,
  lon         double precision not null
);

create table public.stations (
  station_id          text primary key check (station_id ~ '^[A-Z0-9]+$'),
  name                text not null,
  mode                public.transport_mode_t not null,
  line_id             text,
  lat                 double precision not null check (lat between 2.5 and 3.6),
  lon                 double precision not null check (lon between 101.2 and 102.0),
  in_scope            boolean not null,
  in_demand_scope     boolean not null,
  is_interchange      boolean not null default false,
  is_terminal         boolean not null default false,
  centrality          real check (centrality between 0 and 1),
  weather_location_id text references public.weather_locations,
  od_exits_available  boolean not null default true,
  feed                text not null,
  provenance          public.provenance_t not null default 'actual',
  source              text not null default 'data.gov.my GTFS Static (Prasarana) + ridership OD station codes'
);
comment on table public.stations is 'PRD 6 stations. station_id = data.gov.my OD code (e.g. KJ10) for rail/BRT, B<stop_id> for Rapid KL bus stops. in_scope=false marks Monorail/Shah Alam reference stations (outside PRD 3.2) kept only so cross-line trips reconcile.';
comment on column public.stations.od_exits_available is 'false for Putrajaya Line PYL05-PYL41: the source OD data never records them as destinations, so their exits are unknown.';
create index stations_line_idx on public.stations (line_id);

create table public.station_gtfs_map (
  feed           text not null,
  gtfs_stop_id   text not null,
  station_id     text not null references public.stations,
  gtfs_stop_name text,
  match_rule     text not null check (match_rule in ('code', 'name_within_300m')),
  primary key (feed, gtfs_stop_id)
);
create index station_gtfs_map_station_idx on public.station_gtfs_map (station_id);

create table public.routes (
  route_id   text primary key,
  mode       public.transport_mode_t not null,
  short_name text,
  long_name  text,
  color      text,
  feed       text not null,
  in_scope   boolean not null,
  provenance public.provenance_t not null default 'actual',
  source     text not null default 'data.gov.my GTFS Static (Prasarana) routes.txt'
);

create table public.route_stops (
  route_id      text not null references public.routes,
  direction_id  smallint not null check (direction_id in (0, 1)),
  stop_sequence smallint not null check (stop_sequence > 0),
  station_id    text not null references public.stations,
  travel_s      integer not null check (travel_s >= 0),
  primary key (route_id, direction_id, stop_sequence)
);
create index route_stops_station_idx on public.route_stops (station_id);

create table public.schedules (
  route_id     text not null references public.routes,
  direction_id smallint not null,
  day_type     public.day_type_t not null,
  trip_id      text not null,
  start_s      integer not null check (start_s >= 0),
  end_s        integer not null,
  headway_s    integer not null check (headway_s > 0),
  provenance   public.provenance_t not null default 'actual',
  primary key (route_id, direction_id, day_type, trip_id, start_s),
  check (end_s > start_s)
);
comment on table public.schedules is 'PRD 6 schedules: GTFS frequencies.txt headway windows. start_s/end_s are seconds after local midnight (may exceed 86400).';

create table public.calendar (
  cal_date         date primary key,
  dow              smallint not null check (dow between 1 and 7),
  is_weekend       boolean not null,
  is_holiday       boolean not null,
  holiday_name     text,
  holiday_kl       boolean not null,
  holiday_selangor boolean not null,
  day_type         public.day_type_t not null,
  source           text not null default 'python-holidays Malaysia subdiv KUL+SGR (matches JPM HKA-2026)'
);

create table public.weather (
  location_id           text not null references public.weather_locations,
  ts                    timestamptz not null,
  temperature_c         real,
  precipitation_mm      real check (precipitation_mm >= 0),
  rain_mm               real check (rain_mm >= 0),
  weather_code          smallint,
  weather_condition     text,
  relative_humidity_pct smallint,
  provenance            public.provenance_t not null default 'actual_reanalysis',
  source                text not null default 'Open-Meteo Historical Weather API (CC BY 4.0)',
  primary key (location_id, ts)
);

create table public.line_ridership_daily (
  line_id      text not null,
  service_date date not null,
  ridership    integer not null check (ridership >= 0),
  provenance   public.provenance_t not null default 'actual',
  source       text not null default 'data.gov.my ridership_headline',
  primary key (line_id, service_date)
);
comment on table public.line_ridership_daily is 'Audited daily line totals. AG_PH = LRT Ampang+Sri Petaling. Per data.gov.my, do not derive these from OD data.';

create table public.events (
  event_id                   integer primary key,
  name                       text not null,
  event_type                 text not null,
  venue                      text not null,
  venue_key                  text not null,
  lat                        double precision not null,
  lon                        double precision not null,
  venue_capacity             integer,
  nearest_station_id         text references public.stations,
  event_date                 date not null,
  start_ts                   timestamptz not null,
  end_ts                     timestamptz not null,
  time_basis                 text not null check (time_basis in ('reported', 'reported_start', 'assumed', 'synthetic')),
  attendance                 integer check (attendance >= 0),
  attendance_basis           text not null,
  role                       text not null check (role in ('history', 'window', 'concurrent', 'upcoming', 'demo')),
  rail_share                 real,
  observed_excess_arrivals   integer,
  observed_excess_departures integer,
  assumptions                jsonb,
  provenance                 public.provenance_t not null,
  source_url                 text,
  check (end_ts > start_ts),
  check ((role = 'demo') = (provenance = 'synthetic'))
);
comment on table public.events is 'Real events at Bukit Jalil detected from ridership spikes and confirmed in news (source_url), plus one synthetic demo scenario (role=demo).';
create index events_date_idx on public.events (event_date);

-- ---------------------------------------------------------------- capacity (PRD 4.3 constraints)
create table public.assumptions (
  assumption_id text primary key,
  scope         text not null,
  details       jsonb not null
);
comment on table public.assumptions is 'PRD 8: underlying assumptions referenced by capacity estimates.';

create table public.station_capacity (
  station_id              text not null references public.stations,
  day_type                public.day_type_t not null,
  slot                    smallint not null check (slot between 0 and 95),
  services_15min          smallint not null check (services_15min >= 0),
  boarding_capacity_15min integer not null check (boarding_capacity_15min >= 0),
  max_occupancy           integer not null check (max_occupancy >= 0),
  routes                  text[] not null default '{}',
  assumption_id           text not null references public.assumptions,
  provenance              public.provenance_t not null default 'derived',
  primary key (station_id, day_type, slot)
);

create table public.route_capacity (
  route_id         text not null references public.routes,
  direction_id     smallint not null,
  day_type         public.day_type_t not null,
  slot             smallint not null check (slot between 0 and 95),
  services_15min   smallint not null check (services_15min >= 0),
  vehicle_capacity integer not null check (vehicle_capacity > 0),
  capacity_15min   integer not null check (capacity_15min >= 0),
  assumption_id    text not null references public.assumptions,
  provenance       public.provenance_t not null default 'derived',
  primary key (route_id, direction_id, day_type, slot)
);

-- ---------------------------------------------------------------- demand
create table public.station_demand_daily (
  station_id   text not null references public.stations,
  service_date date not null,
  entries      integer check (entries >= 0),
  exits        integer check (exits >= 0),
  provenance   public.provenance_t not null,
  source       text not null,
  primary key (station_id, service_date)
);
comment on table public.station_demand_daily is 'Daily station entries/exits. Rail/BRT = actual (A0 rows of the data.gov.my OD files, full 2026). Bus stops = synthetic apportionment of the actual network total.';

create table public.od_flows (
  origin_id    text not null references public.stations,
  dest_id      text not null references public.stations,
  service_date date not null,
  ridership    integer not null check (ridership >= 0),
  provenance   public.provenance_t not null default 'actual',
  primary key (origin_id, dest_id, service_date)
);
comment on table public.od_flows is 'Actual daily OD ridership (data.gov.my ridership_od_rapidrail_daily + ridership_od_brt_daily), 8-week window, non-zero pairs with at least one in-scope end.';
create index od_flows_dest_idx on public.od_flows (dest_id, service_date);

create table public.od_flows_15min (
  origin_id    text not null references public.stations,
  dest_id      text not null references public.stations,
  service_date date not null,
  scenario     public.scenario_t not null,
  component    public.component_t not null,
  event_id     integer references public.events,
  slots        smallint[] not null,
  total        integer not null,
  provenance   public.provenance_t not null default 'synthetic' check (provenance = 'synthetic'),
  primary key (origin_id, dest_id, service_date, scenario, component),
  check (cardinality(slots) = 96),
  check (util.int_array_nonneg(slots)),
  check (total = util.int_array_sum(slots)),
  check ((component = 'event') = (event_id is not null))
);
comment on table public.od_flows_15min is 'Synthetic 15-min OD tap-ins. slots[k] covers local time (k-1)*15 min. scenario=historical rows sum exactly to od_flows.ridership (baseline + real-event excess). scenario=demo is the synthetic PRD 5.1 day.';
create index od_flows_15min_event_idx on public.od_flows_15min (event_id) where event_id is not null;

create table public.station_demand_15min (
  station_id    text not null references public.stations,
  service_date  date not null,
  scenario      public.scenario_t not null,
  entries       integer[] not null,
  exits         integer[],
  event_entries integer[],
  event_exits   integer[],
  est_queue     integer[] not null,
  est_occupancy integer[] not null,
  event_id      integer references public.events,
  provenance    public.provenance_t not null default 'synthetic' check (provenance = 'synthetic'),
  primary key (station_id, service_date, scenario),
  check (cardinality(entries) = 96 and util.int_array_nonneg(entries)),
  check (exits is null or (cardinality(exits) = 96 and util.int_array_nonneg(exits))),
  check (cardinality(est_queue) = 96 and util.int_array_nonneg(est_queue)),
  check (cardinality(est_occupancy) = 96 and util.int_array_nonneg(est_occupancy))
);
comment on table public.station_demand_15min is 'Synthetic 15-min station arrivals (entries), exits, simulated queue and occupancy. Rail entries reconcile to station_demand_daily. exits is null where the source has no exit data.';

-- ---------------------------------------------------------------- downstream layers (created empty)
create table public.predictions (
  prediction_id     bigint generated always as identity primary key,
  created_at        timestamptz not null default now(),
  model_name        text not null,
  model_version     text not null,
  station_id        text not null references public.stations,
  dest_id           text references public.stations,
  target_ts         timestamptz not null,
  horizon_min       integer not null check (horizon_min >= 0),
  predicted_entries integer check (predicted_entries >= 0),
  predicted_exits   integer check (predicted_exits >= 0),
  lower_bound       integer,
  upper_bound       integer,
  scenario          public.scenario_t not null default 'historical',
  is_failed         boolean not null default false,
  evaluation_basis  text not null default 'simulation' check (evaluation_basis in ('simulation', 'actual')),
  provenance        public.provenance_t not null default 'derived'
);
create index predictions_station_ts_idx on public.predictions (station_id, target_ts);

create table public.recommendations (
  recommendation_id      bigint generated always as identity primary key,
  created_at             timestamptz not null default now(),
  event_id               integer references public.events,
  congested_station_id   text not null references public.stations,
  alternative_station_id text references public.stations,
  route_id               text references public.routes,
  window_start           timestamptz not null,
  window_end             timestamptz not null,
  suggested_passengers   integer check (suggested_passengers >= 0),
  expected_congestion_reduction_pct real,
  est_wait_min           real check (est_wait_min >= 0),
  est_walk_m             real check (est_walk_m >= 0),
  capacity_utilization   real check (capacity_utilization >= 0),
  reason                 text not null,
  assumptions            jsonb not null default '{}',
  source_layer           text not null check (source_layer in ('optimization', 'ai')),
  status                 text not null default 'proposed' check (status in ('proposed', 'approved', 'rejected', 'expired')),
  check (window_end > window_start)
);

create table public.allocations (
  allocation_id     bigint generated always as identity primary key,
  recommendation_id bigint not null references public.recommendations,
  from_station_id   text not null references public.stations,
  to_station_id     text not null references public.stations,
  route_id          text references public.routes,
  slot_ts           timestamptz not null,
  passengers        integer not null check (passengers >= 0),
  status            text not null default 'planned' check (status in ('planned', 'simulated', 'cancelled')),
  created_at        timestamptz not null default now()
);
create index allocations_rec_idx on public.allocations (recommendation_id);

create table public.operations_log (
  log_id            bigint generated always as identity primary key,
  ts                timestamptz not null default now(),
  actor             text not null,
  action            text not null check (action in ('approve', 'reject', 'initiate_diversion', 'cancel', 'comment')),
  recommendation_id bigint references public.recommendations,
  allocation_id     bigint references public.allocations,
  details           jsonb not null default '{}'
);
create index operations_log_rec_idx on public.operations_log (recommendation_id);
comment on table public.operations_log is 'PRD 8 safety: human approval history; no real passengers are redirected automatically.';
