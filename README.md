# atox: data (PRD 4.1), ML forecast (PRD 4.2) and optimization (PRD 4.3) layers

This repository is the data layer for a Klang Valley public transport demand system. It brings together actual Malaysian transport data with synthetic 15-minute demand and stores the combined dataset in a local PostgreSQL database (Docker). See `prd.md` §4.1 for the requirements and `docs/prd_traceability.md` for how each one is met.

## Data sources

| Dataset | Source | Provenance |
|---|---|---|
| Daily OD, Rapid Rail and BRT Sunway | data.gov.my `ridership_od_rapidrail_daily`, `ridership_od_brt_daily`, read from local copies in `csv data/` | actual |
| Daily line totals | data.gov.my `ridership_headline` | actual |
| Stations, routes, headways | data.gov.my GTFS Static, Prasarana `rapid-rail-kl` and `rapid-bus-kl` | actual |
| Hourly time-of-day shape | data.gov.my `ridership_od_komuter`, hourly KTM Komuter OD for Klang Valley | actual (used as the profile) |
| Weather, hourly | Open-Meteo Historical Weather API, CC BY 4.0 | actual_reanalysis |
| Public holidays | `holidays` package, Malaysia KUL + SGR; matches JPM HKA-2026 | actual |
| Events | Real Bukit Jalil concerts, detected as ridership spikes and confirmed in the news, plus one synthetic demo | actual / synthetic |
| 15-min OD, station demand, queues, occupancy | Generated here | synthetic |

## How the synthetic data is built

1. **Daily totals.** Each actual daily OD total from 2026-10-06 to 2026-11-30 is split into 96 fifteen-minute slots. A service day runs from 04:00 to 04:00 the next morning (slot 0 = 04:00), so trips after midnight stay on the operating day they belong to, as in the source data. The split uses a multinomial draw with a fixed seed, so every count is an integer and the slots add up exactly to the actual total.
2. **Time-of-day shape.** The shape comes from real KTM Komuter hourly ridership. On weekdays, trips heading towards central KL are weighted to the morning and trips leaving it to the evening. The strength of that weighting (`config.TIDAL_GAIN`) is calibrated by `scripts/calibrate_profiles.py` so that city-centre and suburban stations come close to Komuter's real morning/evening split. Slots outside each station's GTFS service hours get no demand.
3. **Real event days.** On days with a real concert, demand above a pair's normal level for that day type is separated out for trips into and out of LRT Bukit Jalil. That excess is timed as pre-show arrivals and post-show departures, which can run past midnight. On stadium concert nights the Sri Petaling and Ampang lines are assumed to keep their late-evening frequency until 01:00 (`station_capacity_override`), because the real data shows the crowd leaving after normal closing time. The baseline and event parts together still add up to the actual total.
4. **Demo scenario.** The demo (scenario `demo`, event 100, 2026-11-30) is a sold-out 85,000-seat stadium concert added on top of that real Monday. Its size and OD mix are calibrated from the five real stadium concerts in the window.
5. **Station counts and queues.** Station entries are the sum of OD tap-ins at each origin. Exits are the same trips shifted by network travel time. Queues are simulated slot by slot against capacity, computed as GTFS services × vehicle capacity.

## ML layer (PRD 4.2): live 15-minute demand forecast

`src/atox_ml/` trains a scikit-learn demand model (baseline + concert part, per station) with an origin-destination split, and serves it through FastAPI with an APScheduler refresh every quarter hour.

```bash
uv run atox-data migrate   # once: adds the unique index on predictions
uv run atox-ml train       # ~40 s, writes data/models/model.joblib + metrics.json
uv run atox-ml serve       # http://127.0.0.1:8000/docs -> GET /live-demand -> Try it out -> Execute
```

All figures are simulation-based forecasts (the 15-minute ground truth is synthetic). Design, metrics and limitations: `docs/ml_overview.md`.

## Optimization layer (PRD 4.3): redistribute passengers to alternative stations

`src/atox_opt/` takes the ML forecast and the station and line capacities, finds overloaded stations, and uses Google OR-Tools to decide how many people to send to which alternative station in each 15-minute slot, within the walking limit (real OpenStreetMap distances), station and shared-train capacity, operating hours and a cap on how many people crowd control can redirect. It is mounted on the same FastAPI app under `/optimization`.

```bash
uv run atox-data migrate   # once: adds walking_paths and optimization_runs
uv run atox-opt load-walks # once: copies the stored OpenStreetMap walking paths into Postgres
uv run atox-opt serve      # http://127.0.0.1:8000/docs -> optimization -> POST /optimization/runs -> Try it out -> Execute
uv run atox-opt run --event 100   # the PRD 5.1 story on the console
```

Swagger flow: `GET /optimization/congestion?scenario=demo` (scan, nothing stored), `POST /optimization/runs` with `{}` (plans the demo concert and stores it), approve Route B, `POST /optimization/runs/{id}/simulate`, read the log. All results are simulation-based. Details, assumptions and validation steps: `docs/optimization_layer.md`.

## Usage

Requires a PostgreSQL 17+ server. No extensions are needed. Locally this is the `postgres-db` Docker container on `127.0.0.1:5432`, using a dedicated `atox` database.

```bash
uv sync
cp .env.example .env              # DATABASE_URL=postgresql://postgres:postgres@127.0.0.1:5432/atox
uv run atox-data build            # extract + transform, ~40 s, writes data/out/*.parquet
uv run pytest                     # unit + output tests
uv run atox-data migrate          # apply db/migrations/*.sql (tracked in util.schema_migrations)
uv run atox-data load             # COPY into Postgres (truncates and reloads this layer's tables), ~2 min
uv run atox-data validate         # PRD 6 integrity, PRD 5.1 scenario and realism checks
uv run python scripts/calibrate_profiles.py   # re-derive TIDAL_GAIN after changing the profiles
uv run atox-data run-all          # build + migrate + load + validate
```

The ML layer can read the `ml_features` / `ml_features_od` views from Postgres, or read `data/out/*.parquet` directly (`station_demand_15min`, `od_flows_15min`, `calendar`, `weather`, `events`), which is faster for training.

## Main tables and views

- **Network:** `stations`, `station_gtfs_map`, `routes`, `route_stops`, `schedules`
- **Capacity:** `station_capacity` (per day type), `station_capacity_override` (concert nights), `route_capacity`, `assumptions`
- **Context:** `calendar`, `weather`, `weather_locations`, `events`, `line_ridership_daily`
- **Demand tables:** `station_demand_daily` (actual), `od_flows` (actual), `od_flows_15min` (synthetic, `slots smallint[96]`), `station_demand_15min` (synthetic arrays)
- **Demand views:** `demand_observations`, `od_flows_15min_long`, `demand_hourly`, `station_load_15min`
- **ML features (PRD 4.2):** views `ml_features` (per station) and `ml_features_od` (per OD pair)
- **Later layers:** `predictions` (ML), `recommendations`, `allocations`, `operations_log`, `optimization_runs` and `walking_paths` (optimization layer)

The 15-minute data is stored as one array row per station-day or OD-day (about 400 MB in total, against about 2 GB for one row per slot). When querying the views, filter on `service_date` and the station columns. Distances use `util.haversine_m(lat1, lon1, lat2, lon2)`. Slot start times use `util.slot_ts(service_date, slot)`.

All 15-minute, event, queue and occupancy values are simulation-based. Do not report them as measured operational results (PRD §10).
