# Database overview (PRD 4.1 data layer), handover for the ML layer (PRD 4.2)

State as of 2026-12-02. This file describes what is in the database and how it was made, so the
next session can start building the ML layer without rediscovering it. Requirements are in
`prd.md`; requirement-to-code mapping is in `docs/prd_traceability.md`.

## 1. Connection and commands

- PostgreSQL 17 in Docker container `postgres-db` (`postgres:17-alpine`), `127.0.0.1:5432`,
  database `atox`, user `postgres` / password `postgres`. No extensions (no PostGIS).
- `.env`: `DATABASE_URL=postgresql://postgres:postgres@127.0.0.1:5432/atox`.
- Size: about 402 MB.
- Same data as parquet files in `data/out/*.parquet`, one file per table. Reading these is faster
  than the SQL views for training.
- Pipeline (Python 3.13, uv): `uv run atox-data build | migrate | load [--force] | validate | run-all`.
  Tests: `uv run pytest` (38 pass). Validation: `uv run atox-data validate` (20 checks pass).
- Code: `src/atox_data/` (extract, transform, build, load, validate). Migrations: `db/migrations/001..007` (005 predictions index, 006 walking paths, 007 optimization runs).
- `atox-data load` truncates and reloads this layer's tables **and** the downstream tables
  `predictions`, `recommendations`, `allocations`, `operations_log`, `optimization_runs`. It refuses if those have data
  unless `--force` is given. Rebuilding the data layer will wipe stored predictions.

## 2. Ground rules

1. **Provenance on every row.** `provenance` values: `actual` (published data), `actual_reanalysis`
   (weather), `derived` (computed from actual data, for example capacity), `synthetic` (generated here).
2. **All 15-minute data is synthetic.** data.gov.my publishes only daily totals. The 15-minute
   values are a reconstruction whose daily sums equal the actual daily totals exactly.
   ML results on it must be described as **simulation-based**, not real-world accuracy (PRD 4.2, 10).
3. **Scenario.** `scenario = 'historical'` covers the real days. `scenario = 'demo'` is one synthetic
   day (2026-11-30, event 100) for the PRD 5.1 demonstration. **Never train or evaluate on `demo`.**
   It is flagged `training_eligible = false` in the ML views.
4. **Timezone.** All timestamps are `timestamptz`, Asia/Kuala_Lumpur (UTC+8).
5. **Service day and slots (important).** A service day runs **04:00 to 04:00** the next morning.
   There are 96 fifteen-minute slots; slot `k` starts at `service_date + 04:00 + 15k min`.
   - slot 0 = 04:00, slot 8 = 06:00, slot 72 = 22:00, slot 80 = 00:00 (next calendar day), slot 95 = 03:45.
   - Trips after midnight belong to the previous `service_date`, as in the source data.
   - `slot / 4` is **not** the clock hour. Use the `hour` / `ts` columns, `util.slot_ts(service_date, slot)`
     in SQL, or `config.slot_of_minute()` in Python.
   - No trains run about 01:00 to 06:00, so those slots are always 0.
6. **Array storage.** The two 15-minute tables store one row per station-day or OD-day, with
   arrays of 96 values (`[1]` = slot 0 in SQL arrays). Views unnest them to one row per slot.

## 3. Scope (PRD 3.2)

| Network | `line_id` / mode | Stations | Demand data |
|---|---|---|---|
| LRT Ampang | AG / lrt | 18 | 15-min station + OD |
| LRT Sri Petaling | PH / lrt (station codes SPxx) | 18 | 15-min station + OD |
| LRT Kelana Jaya | KJ / lrt | 36 | 15-min station + OD |
| MRT Kajang | KGL / mrt (codes KGxx) | 29 | 15-min station + OD |
| MRT Putrajaya | PYL / mrt | 34 | 15-min station + OD (exits missing, see section 7) |
| BRT Sunway | BRT / brt | 7 | 15-min station + OD (BRT-to-BRT only) |
| Rapid KL bus | mode bus | 4,109 stops | 15-min entries/exits for **30 stops within 1.5 km of the stadium only**, no OD |
| Monorail (MR), LRT Shah Alam (SA) | out of scope | 31 | Kept as `in_scope = false` reference stations so cross-line trips reconcile. No station demand. |

Filters: `stations.in_demand_scope = true` gives the 172 stations with 15-minute demand
(142 rail/BRT + 30 bus). `in_scope` is the PRD network membership.

## 4. Time coverage

| Data | Period | Granularity | Provenance |
|---|---|---|---|
| Station daily entries/exits (rail, BRT) | 2026-01-01 to 2026-11-30 (334 days) | daily | actual |
| OD daily flows | 2026-10-06 to 2026-11-30 (56 days, "the window") | daily | actual |
| 15-minute station and OD demand | the window, 56 days | 15 min | synthetic |
| Line totals | 2019-01-01 to 2026-10-31 | daily | actual |
| Weather | 2026-01-01 to 2026-12-01, 6 points | hourly | actual_reanalysis |
| Calendar | 2026-01-01 to 2026-12-31 | daily | actual |

## 5. Tables

### Network
| Table | Rows | Contents |
|---|---|---|
| `stations` | 4,282 | Station/stop ID (OD codes for rail, `B<stop_id>` for bus), name, mode, line, lat/lon, `in_scope`, `in_demand_scope`, `is_interchange`, `is_terminal`, `centrality` (0 suburbs to 1 city centre), `weather_location_id`, `od_exits_available` |
| `station_gtfs_map` | 4,296 | GTFS stop_id to station_id crosswalk |
| `routes` | 146 | 8 rail/BRT routes + 138 bus routes |
| `route_stops` | 6,913 | Stop order and travel seconds from the first stop, per route and direction |
| `schedules` | 3,116 | GTFS headway windows per route, direction and day type |

### Capacity (derived, with assumptions)
| Table | Rows | Contents |
|---|---|---|
| `station_capacity` | 49,536 | Per station, day type and slot: trains/buses passing (`services_15min`), `boarding_capacity_15min`, `max_occupancy` |
| `station_capacity_override` | 1,100 | Higher capacity on stadium concert nights (lines PH and AG run until 01:00, assumed). Replaces `station_capacity` for that date and scenario. |
| `route_capacity` | 51,552 | Per route, direction, day type and slot: services x vehicle capacity |
| `assumptions` | 146 | JSON describing every capacity assumption (sources, confidence). Referenced by `assumption_id`. |

Capacity = GTFS services per slot x vehicle capacity (AG/PH 1,000, KJ 834, KGL/PYL 1,200,
BRT 67, bus 70 assumed) x free-space factor (0.9 at the first stop, 0.6 elsewhere).
`max_occupancy` = 1.5 x the day type's peak 15-minute boarding capacity.

### Context
| Table | Rows | Contents |
|---|---|---|
| `calendar` | 365 | `dow` (1 = Monday), `is_weekend`, `is_holiday` (KL + Selangor), `holiday_name`, `day_type` (`weekday`, `saturday`, `sunday_holiday`). Holidays use the Sunday timetable. |
| `weather_locations` | 6 | KL city, Bukit Jalil, Subang, Sungai Buloh, Putrajaya, Kajang |
| `weather` | 48,240 | Hourly temperature, precipitation, rain, WMO code, `weather_condition` label, humidity (Open-Meteo archive) |
| `events` | 18 | Concerts at Bukit Jalil (see section 6.3) |
| `line_ridership_daily` | 11,947 | data.gov.my daily line totals (AG_PH, KJ, KGL, PYL, BUS) |

### Demand
| Table | Rows | Contents | Provenance |
|---|---|---|---|
| `station_demand_daily` | 49,108 | Daily entries/exits. 47,428 actual rail/BRT rows (full year) + 1,680 synthetic bus-stop rows (window) | actual / synthetic |
| `od_flows` | 780,818 | Daily origin-destination trips in the window | actual |
| `od_flows_15min` | 797,230 | One row per (origin, dest, date, scenario, component). `slots smallint[96]`, `total`. `component = 'baseline'` (normal travel) or `'event'` (extra concert trips, with `event_id`). | synthetic |
| `station_demand_15min` | 9,804 | One row per (station, date, scenario): arrays `entries`, `exits`, `event_entries`, `event_exits`, `est_queue`, `est_occupancy` (96 each), plus `event_id`. 9,632 historical + 172 demo. | synthetic |

`od_flows_15min` by part:
| scenario | component | rows | trips | days |
|---|---|---|---|---|
| historical | baseline | 780,818 | 33,506,905 | 56 |
| historical | event | 1,944 | 250,060 | 8 |
| demo | baseline | 14,210 | 636,625 | 1 |
| demo | event | 258 | 57,983 | 1 |

An OD pair has no row on a day with zero real trips (treat as zero in all slots).

### Empty tables for later layers
| Table | For | Key columns |
|---|---|---|
| `predictions` | ML layer (PRD 4.2) | `model_name`, `model_version`, `station_id`, `dest_id` (null for station-level), `target_ts`, `horizon_min`, `predicted_entries`, `predicted_exits`, `lower_bound`, `upper_bound`, `scenario`, `is_failed`, `evaluation_basis` (`simulation` default, or `actual`), `provenance` (`derived`) |
| `recommendations` | Optimization / AI layers | congested and alternative station, route, window, suggested passengers, expected reduction, wait, walk, utilisation, reason, assumptions, status |
| `allocations` | Optimization layer | from/to station, route, slot time, passengers, status |
| `operations_log` | Dashboard approvals | actor, action, links to recommendation/allocation |
| `optimization_runs` | Optimization layer (PRD 4.3) | mode, event, parameters, status, full plan as jsonb; `recommendations.run_id` links to it |
| `walking_paths` | Optimization layer | OpenStreetMap walking distance and path per venue-station and station-station pair; no foreign keys, survives a data-layer reload |

## 6. How the synthetic data was made

### 6.1 15-minute OD (`od_flows_15min`)
- Each actual daily OD total is split into 96 slots by a seeded multinomial draw (seed 20261130),
  so counts are integers and sum exactly to the actual total.
- Time-of-day shape comes from real **KTM Komuter hourly OD** (data.gov.my), smoothed to 15 minutes,
  with separate weekday, Saturday and Sunday/holiday profiles.
- Weekdays are tidal: trips towards the city centre are morning-heavy, trips away from it
  evening-heavy. Strength `config.TIDAL_GAIN = 8`, calibrated by `scripts/calibrate_profiles.py`
  against Komuter. Result: city-centre stations 16.8% of weekday tap-ins in 06-10 and 41.8% in 17-20
  (Komuter 7.6% / 46.6%); suburban stations 42.7% / 24.6% (Komuter 47.8% / 19.0%).
- Per-origin day-to-day noise (lognormal, sigma 0.15). Slots without GTFS service get zero.

### 6.2 Station 15-minute demand (`station_demand_15min`)
- `entries` = sum of OD tap-ins at the origin. Reconciles exactly with actual daily station entries.
- `exits` = OD trips shifted by network travel time to the destination.
- `est_queue` / `est_occupancy`: slot-by-slot queue simulation against boarding capacity
  (people who cannot board wait for the next slot). These are model outputs, not observations.
- Bus stops: the network daily total (`bus_rkl`) is apportioned to stops by share of scheduled
  services, then to slots. November uses same-day-type means (the series ends 2026-10-31).

### 6.3 Events
| event_id | Date | Concert | Venue | Show | Attendance | role |
|---|---|---|---|---|---|---|
| 1-6 | Jan-Jun 2026 | Siti Nurhaliza, Mayday, DAY6, Ella, TXT, G.E.M. | stadium / arena | | some reported | `history` (before the window; no 15-min data) |
| 11 | Sat 10-17 | Siti Nurhaliza, Gema Bumantara | National Stadium | 20:30-23:30 | 63,000 | `window` |
| 12 | Sun 11-01 | LANY | Axiata Arena | 20:00-22:30 | unknown | `window` |
| 13, 14 | Wed 11-04, Thu 11-05 | The Weeknd, After Hours Til Dawn | National Stadium | 20:30-23:00 | 65,000 each | `window` |
| 15, 16 | Thu 11-19, Fri 11-20 | My Chemical Romance | National Stadium | 20:30-22:45 | 62,000 / 68,000 | `window` |
| 17 | Sat 11-28 | Evanescence | Hockey Stadium | 20:30-22:30 | 17,000 | `window` |
| 18 | Sat 11-28 | Alan Tam night 1 | Axiata Arena | 20:00-22:30 | unknown | `concurrent` (same night as 17) |
| 19 | Sun 11-29 | Alan Tam | Axiata Arena | 20:00-22:30 | unknown | `window` |
| 21, 22 | 12-12, 12-13 | BTS | National Stadium | 19:30-22:30 | unknown | `upcoming` (after the data ends) |
| 100 | Mon 11-30 | DEMO, sold-out stadium concert | National Stadium | 20:00-22:30 | 85,000 | `demo`, provenance synthetic |

- Real events were found as ridership spikes at LRT Bukit Jalil (SP17) and confirmed in the news
  (`source_url`). Unpublished times are marked `time_basis = 'assumed'`.
- On real event days, trips touching SP17 above the pair's normal level (median of non-event days
  of the same day type) become `component = 'event'`, timed as pre-show arrivals and post-show
  departures. Baseline + event still equal the actual daily total.
- Demo surge: 85,000 x 0.366 arrivals and 0.271 departures per attendee, calibrated from the five
  real stadium nights. The demo day = the real 2026-11-30 rows + this surge.
- Effect: on The Weeknd night 1, SP17 had 49,160 concert passengers, a peak of 5,617 tap-ins at
  23:15 against 3,600 capacity, and a queue of up to 2,941 that clears by 00:15.

## 7. Known limitations

- **Putrajaya Line exits.** The source never records PYL05-PYL41 as destinations (their trips are
  filed under Kajang Line codes). 32 stations have `od_exits_available = false` and `exits = null`.
  Entries are complete. Exclude these from exit models.
- **BRT capacity.** Actual BRT demand (USJ 7 about 7,000 tap-ins per weekday) exceeds the
  timetable x 67-passenger buses, so BRT stations queue on 134 normal station-days. BRT congestion
  is low-confidence. Open decision: keep, or assume a larger bus (for example 90).
- **Midday share** (about 2-2.6% of daily tap-ins per hour, 12:00-16:00) is inherited from Komuter
  and may be too low for LRT/MRT. No hourly Rapid Rail data exists to check.
- **Concert-night service until 01:00** on lines PH and AG is assumed (not in GTFS).
- **Bus** has no stop-level or OD ridership source. All bus demand is synthetic and covers only
  30 stops. The demo copies the real day's bus demand (no bus surge modelled).
- **Only 8 real event nights** in the 15-minute window (5 stadium, 3 arena/hockey).

## 8. Views

| View | Grain | Use |
|---|---|---|
| `od_flows_15min_long` | OD pair x slot | Readable 15-min OD. Always filter by `service_date` and `origin_id`. |
| `demand_observations` | station x slot (`granularity = '15min'`) and station x day (`'1d'`) | PRD 6 demand entity, actual and synthetic together |
| `demand_hourly` | station x hour | Hourly rollup of 15-min demand |
| `station_load_15min` | station x slot | Demand vs capacity (uses the override on concert nights), utilisation |
| `ml_features` | station x slot | PRD 4.2 station-level features (below) |
| `ml_features_od` | OD pair x slot | PRD 4.2 OD-level features. Heavy: always filter by station and date. |

Helper functions: `util.slot_ts(date, slot)` (slot start time), `util.haversine_m(lat1, lon1, lat2, lon2)` (metres).

### `ml_features` columns
`station_id`, `ts`, `service_date`, `scenario`, `slot`, `hour` (clock hour), `dow`, `is_weekend`,
`is_holiday`, `holiday_name`, `day_type`, `event_indicator`, `event_type`, `event_id`,
`event_attendance`, `km_to_event`, `transport_mode`, `line_id`, `origin_station`,
`destination_station` (null), `entries_lag_1` (previous slot), `entries_lag_96` (same slot
yesterday), `entries_lag_672` (same slot last week), `weather`, `temperature`, `rainfall_mm`,
**targets** `target_entries`, `target_exits`, and `training_eligible`, `provenance`.

- `event_indicator` is true from 4 hours before the show start to 90 minutes after its end.
- Lags are null where the earlier day is before 2026-10-06 (first day / first week of the window).
- `ml_features_od` has the same calendar, event and weather features with `passengers_lag_96`,
  `passengers_lag_672` and target `target_passengers`.

## 9. Notes for the ML layer

Requirements (PRD 4.2): forecast each 15-minute interval; station-level and OD-level where data
allows; use calendar, event and weather features; report MAE, RMSE and WAPE against a simple
baseline; label results as simulation-based.

Data rules that follow from how the data was made:
- Train only on `scenario = 'historical'` (or `training_eligible = true`). Use the demo day only to
  run the PRD 5.1 demonstration forecast.
- Filter to `in_demand_scope = true` stations. Leave out `exits` for the 32 PYL stations without exit data.
- **Leakage:** `event_entries`, `event_exits`, `est_queue`, `est_occupancy` and `od_flows_15min.component`
  are derived from the target. Do not use them as input features. Use `event_indicator`,
  `event_type`, `event_attendance` and `km_to_event` instead.
- **Leakage across scales:** the 15-minute values sum to the actual daily total. Do not feed the
  same day's actual daily total (`station_demand_daily`, `od_flows`) as a feature.
- Split by time, not at random (consecutive 15-minute values are strongly correlated).
- Event nights are few (8). Report errors separately for event and non-event slots.
- Bus stop demand and the queue/occupancy fields are synthetic outputs, not good training targets.
- `station_demand_daily` has the real full-year daily history (from 2026-01-01). It is the only
  real data source for longer-term daily patterns, including the six earlier concerts (events 1-6).

Reading the data:
- For training, the parquet files are faster than the views:
  `data/out/station_demand_15min.parquet` (arrays per station-day), `od_flows_15min.parquet`,
  `stations`, `calendar`, `weather`, `events`. Remember the 04:00 slot origin when building timestamps.
- In SQL, `ml_features` filtered by `service_date` and/or `station_id` is fine. The full view is
  about 941k rows (9,804 station-days x 96 slots).

Writing results:
- Store forecasts in `predictions`. Keep `evaluation_basis = 'simulation'` (no real 15-minute ground
  truth exists) and set `is_failed = true` for failed forecasts (PRD 8: failed predictions must not
  trigger diversions).
- Running `atox-data load` again empties `predictions`.

## 10. Example queries

```sql
-- One station, one day, every 15 minutes
select to_char(ts at time zone 'Asia/Kuala_Lumpur', 'HH24:MI') as time, entries, exits, est_queue
from demand_observations
where station_id = 'KJ10' and service_date = '2026-11-25' and granularity = '15min'
order by slot;

-- Training rows for one week
select * from ml_features
where training_eligible and service_date between '2026-11-09' and '2026-11-15';

-- Extra concert trips for The Weeknd night 1
select * from od_flows_15min_long where event_id = 13 and passengers > 0;

-- Demo night at LRT Bukit Jalil vs capacity
select to_char(ts at time zone 'Asia/Kuala_Lumpur', 'MM-DD HH24:MI') as time,
       entries, boarding_capacity_15min, est_queue
from station_load_15min
where station_id = 'SP17' and service_date = '2026-11-30' and scenario = 'demo'
  and slot between 64 and 84
order by slot;
```
