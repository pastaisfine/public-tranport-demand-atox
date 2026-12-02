# Optimization layer (PRD 4.3): handover and validation guide

State as of 2026-12-02. This is the mathematical optimization layer: it takes the ML demand forecast and the
station and line capacities, finds overloaded stations, and works out how many people to send to which alternative
station in every 15-minute slot. Requirements are in `prd.md` (4.3, 5.1 to 5.3, 8); requirement-to-code mapping is in
`docs/prd_traceability.md`; the layers below it are described in `docs/database_overview.md` and `docs/ml_overview.md`.

**Everything here is simulation-based.** The forecast comes from a model trained on a synthetic 15-minute
reconstruction, capacities are assumptions, and no real passenger is ever redirected (PRD 8, 10).

## 1. Commands

```bash
uv sync
uv run atox-data migrate        # applies 006_walking_paths.sql and 007_optimization_runs.sql (once)
uv run atox-opt load-walks      # copies the stored OpenStreetMap walking paths into public.walking_paths (once)
uv run atox-opt serve           # API on http://127.0.0.1:8000, Swagger at /docs (same app as /live-demand)

uv run atox-opt walks --from national_stadium   # walking table from a venue or station
uv run atox-opt inputs --event 100              # candidates, walking, capacity, pooled train capacity
uv run atox-opt forecast --event 100 --attendance 60000
uv run atox-opt run --event 100                 # the PRD 5.1 story on the console (add --store, --json)
uv run atox-opt run --station SP17 --scenario demo
uv run atox-opt scan --scenario demo            # congestion status of all 142 stations
uv run atox-opt fetch-walks                     # only to refresh the OpenStreetMap data (about 7 minutes, 1 request/s)
uv run pytest                                   # 134 tests (68 for this layer)
```

`atox-opt serve` and `atox-ml serve` start the same app. Run a single worker (the ML scheduler starts once per worker).
CORS allows `http://localhost:3000` and `:5173` by default; set `CORS_ORIGINS` (comma separated) for other origins.

## 2. Decisions agreed with the user

| Topic | Decision |
|---|---|
| Solver | Google OR-Tools **GLOP** (linear program). Solved to proven optimality in about 5 ms. Whole passengers come from rounding afterwards. |
| Two modes, one optimizer | **Event mode**: a crowd leaves a venue (any venue in `events`; tested on Bukit Jalil). **Station mode**: any of the 142 rail and BRT stations whose forecast exceeds capacity. |
| Congestion scan | On demand (`GET /optimization/congestion`). Nothing is stored until someone creates a run. |
| Walking | Real OpenStreetMap distances, fetched once and stored. Limit 1,500 m (adjustable up to 2,000 m). Speed 1.25 m/s (adjustable). |
| Diversion cap | At most 50% of each slot's crowd can be redirected (adjustable). |
| Crowd | The ML forecast (`atox_ml.window.forecast_window`), not hand-typed numbers. Only the **concert part** of the forecast can be redirected in event mode. |
| Human approval | Runs are stored as `proposed`; a person approves or rejects each recommendation; only approved ones are simulated. |
| Frontend | Not built now. The responses are shaped for a map plus charts (section 6). |

## 3. How to see it in Swagger (what to expect)

Start `uv run atox-opt serve`, open `http://127.0.0.1:8000/docs`, section **optimization**.

### 3.1 `GET /optimization/congestion` with `scenario = demo`

Click **Try it out**, set `scenario` to `demo`, **Execute**. You get the status of all 142 stations for the five slots
starting 22:45 on 2026-11-30 (15 minutes after the demo show ends).

- `summary`: `{"ok": 141, "warning": 0, "overloaded": 1, "forecast_failed": 0}`
- `stations[0]`: **SP17 Bukit Jalil**, `status = overloaded`, `peak_load_ratio = 2.88`, `peak_queue` about 6,760,
  `entries = [7315, 5894, 4353, 2439, 903]`, `capacity = [3600, 3600, 3600, 3600, 3600]`.
- `proposals[0]`: a full plan for SP17 (Route A = SP17, Route B = SP18). `run_id` is null: **nothing is stored**.
- With `scenario = historical` and no `at` you get "now". On a normal weekday no rail station is overloaded; only Sunway
  BRT stations can be flagged, always with `capacity_confidence = low`.

### 3.2 `POST /optimization/runs` with `{}`

The default body plans event 100 (the demo concert). Expect, in about half a second:

| Field | Value on the demo night |
|---|---|
| `status` | `optimal` |
| `event` | event 100, 85,000 attendees, show ends 22:30, `overrides_applied` empty |
| `window` | 21:00 to 00:45, 16 slots (`window.slots` is the shared time axis for every array) |
| `sources[0].crowd_total` | 26,105 people leave the stadium towards the station (forecast concert part at SP17) |
| Route A | SP17 Bukit Jalil, 628 m / 8.4 min walk, 21,320 people |
| Route B | SP18 Sri Petaling, 1,381 m / 18.4 min walk, **4,785 people** (18%), starting 22:45, same line (shares trains with A) |
| `considered` | SP16 and SP19 too far (2.9 km, 3.2 km), PYL29, PYL31, SP15, PYL32 "no practical pedestrian path in OpenStreetMap" |
| `kpis.before` to `kpis.after` | peak queue at one station **6,761 to 2,833** (-58%), people waiting at once 6,761 to 3,169 (-53%), average wait of the crowd **16.8 to 7.1 min** (-58%), average total delay including the extra walk **16.8 to 8.9 min** (-47%), busiest load ratio 2.88 to 1.78, queue clears 00:00 to 23:45 |
| `sensitivity` | see section 5 |
| `run_id`, `persisted` | `1` (or the next number), `true`. `Route B.recommendation_id` is set and its `status` is `proposed` |

Set `{"persist": false}` to try it without writing to the database.

### 3.3 The approval flow (PRD 5.2 steps 6 to 9)

1. `POST /optimization/runs/{run_id}/simulate` with `{"actor": "ops.alice"}` before approving: **409** "no approved recommendation".
2. `POST /optimization/recommendations/{id}/approve` with `{"actor": "ops.alice", "comment": "gate staffed"}`: `status = approved`, one `operations_log` row.
   Approving or rejecting the same recommendation again: **409**.
3. `POST /optimization/runs/{run_id}/simulate` with `{"actor": "ops.alice"}`: the evaluator applies **only approved** recommendations and returns
   `kpis.before / after / reduction` and per-station `queue_after`, `load_ratio_after`, `utilisation_after`. Allocations become `simulated`.
   Approving the only recommendation reproduces the plan's after state exactly. A second simulate: **409** "already simulated".
4. `GET /optimization/runs/{run_id}/log`: `approve` then `initiate_diversion`, with actor, time and details (FR-15).
5. `GET /optimization/runs/{run_id}`: the stored plan, with the current `status` of each recommendation (`approved`).

Creating a new run for the same event marks the older `proposed` recommendations `expired`.

### 3.4 What-ifs, in memory only

- `{"event_id": 100, "attendance": 60000}`: the concert part scales with attendance (doubling doubles it); the stored event is untouched.
- `{"event_id": 100, "end_time": "2026-11-30T23:15:00+08:00"}`: the crowd peak moves 45 minutes later.
- `{"event_id": 21}`: BTS night 1 (2026-12-12). Crowd 29,993, queue peak 9,535 at SP17 before and 5,209 after, Route B receives 6,144.
  The concert-night service extension is computed at run time (`capacity_basis = runtime_extension`).
- `{"closed_stations": ["SP18"]}`: `status = no_candidates`; everyone stays at SP17 and `considered` says SP18 was closed.
- `{"line_pool_share": 0.6}`: `status = no_action_needed` with a note that a same-line station adds no capacity (see section 5).
- `{"mode": "station", "scenario": "demo"}`: station mode; plans for SP17 as an overloaded station at 22:45.
- `{"event_id": 12}`: a small arena show: `no_action_needed`, "No queue is forecast".
- Bad input: `max_walk_m` above 2,000, `max_divert_share` above 1, unknown fields: **422**. Unknown event or station: **404**. Model not loaded: **503**.

## 4. The model

One linear program handles both modes and several sources at once, so two overloaded stations never count the same spare room twice.

Sources `s` (a venue crowd, or an overloaded station) have a crowd `D[s,t]` per slot and a home station `h(s)`
(event mode: the nearest station by walking distance; station mode: the station itself).

```
Decision      x[s,j,t] >= 0   people of source s sent to station j in slot t (the slot they would have used the home station)
State         board[j,t], q[j,t], over[j,t] >= 0   boarding, waiting at the end of the slot, waiting above the safe occupancy

Assigned      sum_j x[s,j,t] = D[s,t]
Diversion cap sum_{j != h(s)} x[s,j,t] <= share * D[s,t]                       (default 50%)
Queue         q[j,t] = q[j,t-1] + base[j,t] + arrivals[j,t] - board[j,t]       (q[j,-1] = people already waiting)
              arrivals[j,t] = sum_s x[s,j,.] delayed by the extra walk; a fraction of a slot is split over two slots
Station       board[j,t] <= boarding capacity[j,t]                              (0 when the station has no service)
Line pool     sum_{j in line group} board[j,t] <= line_pool_share x services x vehicle capacity   (stations sharing trains)
Safety (soft) q[j,t] - over[j,t] <= max_occupancy[j]

Minimise      15 x sum q                                  person-minutes waiting
            + sum x x (extra walk + extra ride + 0.5)     what redirecting costs the passengers
            + 1000 x sum over + 500 x sum q[j,H-1]        safety and "still stuck at the end"
            + 0.25 x mean crowd x sum |change of share|   steadier plans (tie-break only)
```

- **Candidates** are stations within the walking limit that are reachable on foot in OpenStreetMap, open, and in service on that day.
  Each excluded station is returned in `considered` with the reason. This is the PRD rule "feasible routes, not just the nearest station".
- **Extra ride time** = the mean over the crowd's destinations (ML destination shares) of `network time from the alternative - from the home station`
  (the data layer's `travel_times`, including transfers). A shorter ride is not credited.
- **Base demand**: event mode keeps every station's baseline forecast where it is (only the concert part moves); station mode moves all of the
  overloaded station's forecast entries.
- **Queue evaluator** (`evaluate.py`) is the referee for every before/after number. With no line pool it reproduces the data layer's
  `simulate_queue` exactly (tested on SP17's demo night). Waiting time is first-in-first-out from the cumulative arrival and boarding curves plus
  half a headway for the next train. When the pool binds, each station's boarding is scaled down in proportion.
- **Rounding**: largest-remainder per source and slot, so every slot adds up to the whole crowd and the diversion cap is never exceeded.

### Detection (station mode, `detect.py`)
The forecast of the whole service day goes through the queue evaluator (queues carry over). Load ratio = (waiting + arriving) / boarding capacity.
`ok` below the threshold (0.9), `warning` from the threshold to 1.0, `overloaded` above 1.0, `forecast_failed` if the forecast is not usable (never proposed).
Overloaded stations whose walking neighbourhoods overlap are planned together.

## 5. The one assumption the result depends on: shared trains

SP17 and SP18 are on the same line, so they board the same trains. The data layer limits each station to 60% of a train (its free-space factor), which
is the right bound for one station but would let two neighbours board 2 x 60%. The line pool therefore limits the two **together** to
`line_pool_share` x trains x full vehicle capacity. There are no train-load data, so the share is an assumption. The default 0.8 assumes late-evening trains
arrive 20% full. Every plan reports how the answer moves:

| `line_pool_share` | Meaning | Demo night: redirected | Peak queue after | Average total delay |
|---|---|---|---|---|
| 0.6 | trains already 40% full (the data layer's own factor) | 0 | 6,773 (no change) | 0% lower |
| **0.8 (default)** | trains 20% full | **4,785** | **2,833** | **47% lower** |
| 1.0 | empty trains | 5,999 | 1,197 | 64% lower |

So the claim "Route B has available capacity" is true only to the extent that the trains passing SP18 and SP17 have room. If you can get a real
load figure for the Sri Petaling Line at 23:00, set `line_pool_share` to it. Alternatives on a **different line** (for example the Putrajaya MRT at
SP16/PYL29) would not share trains, but they are 2.9 km away and OpenStreetMap has no pedestrian path to PYL29, so they are outside the default limit.

## 6. Walking data (OpenStreetMap)

`atox-opt fetch-walks` queried the OSRM foot router once for every venue to station pair within 3.5 km and every station pair within 2.0 km (359 paths, 331
reachable) and stored them in `src/atox_opt/data/walking_paths.json` (committed) and in `public.walking_paths`. The API never calls the router.

| From the National Stadium | Straight line | OSM walk | Ratio |
|---|---|---|---|
| SP17 Bukit Jalil | 388 m | 628 m (8.4 min) | 1.62 |
| SP18 Sri Petaling | 895 m | 1,381 m (18.4 min) | 1.54 |
| SP16 Sungai Besi | 2,094 m | 2,907 m | 1.39 |
| SP19 Awan Besar | 2,471 m | 3,152 m | 1.28 |
| PYL29 Sungai Besi, PYL31 Serdang Raya Utara | about 2.1 km | 25.6 km, 14.3 km | none |

- A fixed 1.3x factor would be wrong by 130 to 220 m here; measured ratios run from 1.1 to 1.6.
- **Unreachable** = the path is more than 3x the straight line (and more than 600 m longer). Such stations are never candidates and are listed as
  "no practical pedestrian path in OpenStreetMap, unverified on the ground". OSM has gaps: SP16 and PYL29 are 39 m apart (a real interchange) but route 27.6 km, so
  interchange pairs (under 300 m) fall back to the data layer's assumed 300 s transfer walk (`walk_basis = interchange_assumption`). Pairs with no stored path use straight line x 1.3
  (`walk_basis = estimate`).
- The route to SP18 shares its first 700 m with the route to SP17, so redirected people must be split off near SP17. Crowding on that shared stretch is **not** modelled.
- Start and end points are accurate to about 100 m (the router snapped the stadium centre 107 m to a path). Real gate positions would improve this.
- Credit: (c) OpenStreetMap contributors (ODbL), routed with OSRM. The credit is in every response (`osm_credit`, `map.attribution`).

## 7. API field guide for the dashboard

- `window.slots[i]` is the time axis (`ts`, `label` like `23:15`). Every `*_per_slot`, `queue_*`, `load_ratio_*`, `utilisation_*`, `capacity`, `arrivals_*`, `wait_*` array has one value per slot.
- `sources[k].routes[]`: `label` (Route A, B, ...), `role` (`home` / `alternative`), `station` (id, name, line, `line_color`, lat, lon, `capacity_confidence`),
  `walk_m`, `walk_min`, `walk_path` (GeoJSON LineString), `total_passengers`, `passengers_per_slot`, `queue_before/after`, `load_ratio_after`, `est_wait_min`,
  `peak_utilisation`, `connections` (destinations and travel time from that station), `reason`, `recommendation_id`, `status`.
- `stations[]`: one series block per station in the plan (capacity, own demand, arrivals and queue before/after, spare capacity, waits).
- `load_ratio` is (waiting + arriving) / boarding capacity. A value of **99** is a sentinel: people are waiting at a station that has no capacity in that slot (for example after closing).
- `kpis.before / after / reduction`: peak queue, people waiting at once, queue person-minutes, average wait, average total delay (wait + extra walk + ride), busiest load ratio,
  `peak_occupancy_ratio` (queue / safe occupancy, above 1 breaches the safety limit), `clears_at`.
- `map`: GeoJSON FeatureCollection (source, stations, walking links) for Leaflet or Mapbox. `assumptions[]`, `notes[]`, `sensitivity[]`, `considered[]` explain the result (PRD 8).
- Statuses: `optimal` (a diversion is recommended), `no_action_needed`, `no_candidates`, `blocked_failed_forecast`, `infeasible`. Blocked and no-action plans have no routes to approve.

## 8. How to validate that the numbers are realistic

| Check | How |
|---|---|
| Walking distances | `uv run atox-opt walks --from national_stadium`; compare with a map. Walk the SP18 route if possible. |
| Capacity per station | `inputs` prints capacity per 15 min and its basis (`override` = stored concert-night rule, `runtime_extension` = same rule applied at run time). SP17 3,600 = 6 trains x 1,000 x 0.6. |
| Crowd size | `forecast --event 100` prints the concert part per slot (26,126 in total at SP17, peak 7,303 at 22:45). The data layer's own demo night has about 23,000 departures and a peak of 6,741 at 23:00, so the ML forecast is about 13% higher. |
| Before queue | Reproduce the data layer: the evaluator equals `simulate_queue` on the data layer's own demo entries (test `test_evaluator_equals_the_data_layer_queue_without_a_line_pool`). Differences from `est_queue` (5,681 peak) come from the ML forecast being higher. |
| Shared trains | Change `line_pool_share` and watch `sensitivity`; this is the assumption that matters most. |
| Safety | `kpis.*.peak_occupancy_ratio` below 1 means queues stay under the assumed safe occupancy (1.5 x the station's peak 15-minute boarding capacity). On BTS night it is 1.77 before and 0.96 after. |
| Failed forecasts | Tests `test_failed_forecast_never_produces_a_recommendation` and `test_failed_forecast_station_is_reported_and_gets_no_proposal`. |

## 9. Known limitations

- **Simulation-based**: the 15-minute data and the forecast are synthetic reconstructions. The 85,000-person forecast is above anything in the training nights (62,000 to 68,000).
- **Shared trains** are an assumption (section 5). Boarders are assumed to split evenly between the two directions (as in the data layer); a crowd heading mostly one way would have less capacity.
- **Station capacity** (60% of a train) and vehicle capacities are approximate; BRT capacity is low confidence.
- **Operating hours**: the alternative's own hours are enforced. Whether the **destination** line is still running is not checked.
- **Walking**: OSM paths are unverified on the ground; the shared walkway near the venue and compliance with instructions are not modelled; speed is a single value.
- The model uses the trained model directly for any window; it does not read the `predictions` table (that only holds the live "now + 1 hour" forecast).
- `route_capacity` is not read directly: line capacity is derived from the stations' train counts x vehicle capacity, which is the same GTFS data.
- Station mode considers only the five slots from `at` for status; the plan itself runs until the queue clears.
- `atox-data load --force` empties `optimization_runs`, `recommendations`, `allocations` and `operations_log` along with `predictions`. `walking_paths` has no foreign keys and survives.

## 10. Files

```
src/atox_opt/config.py     defaults and penalties (every assumption is a named constant)
src/atox_opt/walks.py      OSM fetch, JSON store, lookup with the fallback rules
src/atox_opt/network.py    stations, lines, ride times, capacity per slot (with the concert-night extension)
src/atox_opt/problem.py    forecast + network -> arrays (candidates, window, queues carried in, line pools)
src/atox_opt/evaluate.py   queue evaluator (before/after referee), FIFO waits, KPIs
src/atox_opt/model.py      OR-Tools GLOP linear program
src/atox_opt/plan.py       rounding, evaluation, routes A/B/C, reasons, assumptions, sensitivity, GeoJSON
src/atox_opt/detect.py     congestion scan and clustering of overloaded stations
src/atox_opt/service.py    orchestration shared by the API and the CLI
src/atox_opt/store.py      runs, recommendations, allocations, approval workflow, operations_log
src/atox_opt/schemas.py    pydantic request and response models (the dashboard contract)
src/atox_opt/api.py        FastAPI router mounted under /optimization
src/atox_opt/cli.py        atox-opt command
src/atox_opt/data/walking_paths.json   OpenStreetMap walking paths (committed)
src/atox_ml/window.py      forecast_window: any date and slots, baseline and concert part, what-if overrides
db/migrations/006_walking_paths.sql, 007_optimization_runs.sql
tests/test_opt.py
```
