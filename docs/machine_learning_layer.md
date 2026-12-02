# Machine learning layer (PRD 4.2): session summary, and the plan for the optimization layer (PRD 4.3)

Session date: 2026-12-02. Start the next session by reading this file. Also read these:

- `prd.md`: requirements (4.2 ML, 4.3 optimization, 4.4 AI, 5 demo scenario).
- `docs/database_overview.md`: what is in the database and how the synthetic data was made.
- `docs/ml_overview.md`: technical detail of the ML layer (design, metrics, limitations, files).
- `docs/prd_traceability.md`: PRD requirement, then code, then test.

---

## Part A. What this session did (PRD 4.2)

### A1. Decisions agreed with the user (interview)

| Topic | Decision |
|---|---|
| ML library | **scikit-learn only.** No LightGBM, no XGBoost. |
| API libraries | FastAPI, uvicorn, APScheduler |
| Model | `HistGradientBoostingRegressor` for station demand, then an OD split using historical destination shares |
| What "live" means | **Real wall clock** (Asia/Kuala_Lumpur), today's timestamp. This also applies outside service hours, when the forecast is 0 entries. |
| What one call returns | The **current 15-minute slot plus the next 4** (one hour ahead) |
| OD output | **Top N destinations per origin station** (default 5, maximum 10). The rest are grouped as "other passengers". |
| Lag features ("15 minutes ago", "yesterday") | **Not used.** They don't exist for live dates because the data ends on 2026-11-30. The model works for any future time. |
| Weather | Open-Meteo **forecast** API. If it fails, or the date is beyond 2 days, typical values from the 2026 archive are used, and the response labels this. |
| Events | From the `events` table. BTS on 2026-12-12 and 12-13 appears automatically. |
| Stations | **142 rail and BRT stations.** The 30 bus stops are excluded because their data is entirely synthetic. |
| Storage | Every refresh is saved to the `predictions` table |

### A2. What was built

- **Package** `src/atox_ml/` and the CLI command `atox-ml`.
- **Model**: forecast = **baseline** (normal travel) + **concert part** (extra passengers per attendee × attendance). Both parts are scikit-learn gradient-boosted trees with a Poisson loss, built for entries and for exits.
- **OD split**: each station's forecast entries × the share of each destination. The shares are taken per station, day type, time slot and event state.
- **Live API**: `GET /live-demand`, `GET /health`, `GET /model-info`. APScheduler refreshes the forecast at :00, :15, :30 and :45.
- **Database**: migration `db/migrations/005_predictions_unique.sql`, a unique index so a refresh updates rows instead of duplicating them. Each refresh writes about 4,260 rows.
- **Safety**: a failed forecast is stored with null numbers and `is_failed = true`. If a refresh fails, the API keeps serving the last good forecast and marks it `stale`.
- **Tests**: `tests/test_ml.py`, 28 tests. The whole suite is 66 tests, all passing. `uv run atox-data validate` also passes.

### A3. How to run it

```bash
uv run atox-data migrate      # once (adds migration 005)
uv run atox-ml train          # about 40 s, writes data/models/model.joblib + metrics.json
uv run atox-ml serve          # http://127.0.0.1:8000/docs
uv run pytest                 # 66 tests
```

In Swagger, open `GET /live-demand`, click **Try it out**, then **Execute**. Click Execute again after the next quarter hour to see new timestamps. This was verified live: the scheduler refreshed at 13:15:02 on 2026-12-02 by itself.

Parameters, explained simply (as explained to the user):
- `station_id`: one station, for example `SP17` (Bukit Jalil, next to the stadium). Leave it empty for all 142 stations.
- `line_id`: one line, one of `AG`, `PH`, `KJ`, `KGL`, `PYL` or `BRT`. Leave it empty for all lines.
- `top_n`: how many popular destinations to list for each station (0 to 10).
- `slots`: how many 15-minute windows to show, from 1 to 5. 1 is the current window only; 5 is now plus the next hour.
- In the answer, `slot` is the window's number in the service day, which starts at 04:00 (0 = 04:00, 80 = midnight). `target_ts` is the same time as a clock time.
- `share_of_origin` = people going to that destination ÷ all people leaving the station. It is a slice of the pie.

### A4. Results (simulation-based, last 14 days held out)

All 15-minute "truth" is synthetic, so these numbers are **simulation-based, not real-world accuracy**.

| Entries, WAPE (lower is better) | Model | Last week, same slot | Historical average |
|---|---|---|---|
| All slots | 0.135 | 0.189 | 0.143 |
| Within 3 km of the venue during concerts | 0.240 | 0.776 | 0.752 |

- On normal slots the model is only slightly better than the historical average. **The clear gain is on concert nights.**
- Bukit Jalil concert peaks, actual against forecast: 4,455 / 4,943 and 4,580 / 5,421. Replaying The Weeknd night gives 5,592 forecast against 5,617 actual.
- OD on the top 5 destinations: WAPE 0.354, against 0.463 for the baseline. The top 5 destinations cover only 39% of trips.
- The BTS night 1 forecast is about **8,200 entries at SP17 at 22:45**. It is **not validated**, because 85,000 attendance is above anything in the training data.

### A5. Two problems found and fixed (keep in mind)

1. **Weather made the model memorise concert nights.** Weather is now a single rain flag, and the error did not increase.
2. **A single model linked concert peaks to clock time**, so a show ending earlier was forecast far too low. Splitting the model into baseline + concert, with time measured from the show, fixed this.

### A6. Known limitations

- The ground truth is synthetic. Real-world accuracy is unknown.
- There are only 8 real concert nights, with 3 or 4 stadium nights in training.
- The live API does **not** forecast the demo day (2026-11-30, event 100). A small change would enable it: `include_demo=True` in `features.assemble`, and store with `scenario = 'demo'`.
- Run the API with a single worker, because each worker starts its own scheduler.
- `atox-data load --force` empties `predictions`.
- `predictions` currently holds about 8,500 test rows from model version `20261202-1311`.

---

## Part B. Shared understanding of the optimization layer (PRD 4.3). Now implemented: see `docs/optimization_layer.md`.

> Update 2026-12-02: built as planned below, with these changes found while building: walking distances come from OpenStreetMap (flat 1.3x was wrong), the 1.5 km limit leaves only SP17 and SP18 as candidates (both on the Sri Petaling Line), so shared train capacity became an explicit assumption with a sensitivity table, and the demo crowd is the ML forecast of event 100 (`forecast_window`) rather than the data layer's synthetic numbers.

### B1. What it is

It is a **calculator**, not hand-typed rules. Crowd, capacity and walking distances go in, and an allocation comes out ("send X people to station Y between these times"). Change the event and it recalculates. The `recommendations` and `allocations` tables just store its results, like receipts.

### B2. The event is already simulated

The demo concert already exists in the data layer: **2026-11-30, 85,000 people, National Stadium, event 100, `scenario = 'demo'`.**

| Time | People arriving at Bukit Jalil (SP17) | Trains can take |
|---|---|---|
| 22:45 | 2,907 | 3,600 |
| 23:00 | 6,741 | 3,600 |
| 23:15 | 5,685 | 3,600 |

PRD 5.1 story: **Route A** is SP17, the nearest station, which is overloaded. **Route B** is an alternative about 1 km away with spare room, for example SP18 Sri Petaling, 667 m in a straight line.

### B3. Inputs and outputs

**Inputs**
1. Crowd per station per 15 minutes: the ML forecast (`predictions`).
2. Where people are going: the ML top destinations (OD).
3. Capacity per station per 15 minutes: `station_capacity`, plus `station_capacity_override` on concert nights.
4. Station locations, for walking distance: `stations` and `util.haversine_m`.
5. Lines, ride times and opening hours: `routes`, `route_stops`, `schedules`.
6. Rules: maximum walking distance, never exceed capacity, open stations only.

**Outputs** (PRD 4.3 list)
- Recommended alternative stations and routes, and the number of passengers sent to each per time slot.
- Walking distance, estimated wait, how full each station gets (utilisation).
- The expected reduction in congestion and waiting time.
- The reason for each recommendation.
- These are written to `recommendations` and `allocations`, with status pending until a person approves (PRD 4.5, 8).

### B4. The maths in plain words

```
Choose:   x = people sent to station j in time slot t

Minimise: total of people × (walking time + waiting time + extra ride time)
          + a big penalty for every person above capacity

Rules:    1. Everyone leaving the venue is given a station.
          2. Per station: own normal passengers + people sent there ≤ capacity.
             Anyone who doesn't fit waits for the next 15 minutes (the queue carries over).
          3. Walking distance ≤ the limit.
          4. The station is open, and its line can reach the passenger's destination.

Waiting time ≈ queue ÷ trains' capacity × 15 minutes
Spare room at an alternative = its capacity − its own forecast demand
```

The PRD rule "feasible routes, not just the nearest station" follows from this. The nearest station has a short walk but a very long wait, so the calculator moves people elsewhere.

### B5. How the demo proves it

Run the same queue calculation twice. The data layer already has one (`demand.simulate_queue`).
- **Before**: everyone uses SP17, giving long queues and waits.
- **After**: the optimizer's split is applied, giving shorter queues and waits.

The difference is the KPI (PRD 5.3). It must be labeled **simulation-based**.

### B6. What the optimization layer uses from the ML layer

| ML output | Use in 4.3 |
|---|---|
| Forecast entries at the overloaded station | Size of the crowd |
| Forecast entries at the alternative stations | Their own normal load, which gives their spare room |
| Top destinations (OD) | Whether an alternative can take people where they are going |
| `event_window` flag | When to switch the optimizer on |
| `is_failed` | Skip failed forecasts. They must never trigger a diversion. |
| Concert model | **What-if events**: change the attendance or end time in `events` and get a new crowd forecast |

### B7. Decision: optimizer for the numbers, AI to explain them

The user asked whether the AI layer could do the allocation instead. The conclusion was **no; keep the mathematical optimizer**, for these reasons:
1. **PRD 4.4 requires it.** The AI must not invent stations or routes, must not assume capacity, and must base its recommendations on the routing and optimization outputs.
2. AI models are unreliable at arithmetic with capacity rules, and may answer differently each time. Crowd safety needs numbers that always obey the rules and can be checked.
3. An optimizer can explain *why* it chose 2,000 people; an AI cannot.

How the work is split:
- **The optimization layer decides the numbers.** It guarantees the rules are never broken and writes `recommendations` and `allocations`.
- **The AI layer (4.4) explains the numbers** in plain language. It does not create numbers.

### B8. Workload

The problem is small: 1 overloaded station, about 3 to 5 alternatives and about 8 time slots, which is about 40 unknowns. It solves in under a second.

| Task | Effort | Already exists |
|---|---|---|
| Find stations within walking distance | Small | Locations, haversine |
| Spare room = capacity − own forecast | Small | Capacity, forecasts |
| Route check: can station j reach destination d, and how long is the ride | Medium | `route_stops`, `schedules` |
| The optimizer | Medium (core) | PRD suggests Google OR-Tools, which is a new library |
| Before/after queue comparison | Small | Queue simulation in the data layer |
| Save results + API endpoint | Small | Empty tables already exist |
| Enable the ML forecast for the demo day | Small | See A6 |

There is a simpler fallback: fill the nearest station with spare room first, then the next, until the queue clears. It takes about a day and still obeys the capacity rules, but it does not show it is the best answer. **Recommended: the small OR-Tools optimizer**, because the PRD asks for "mathematical optimization" that minimises congestion and travel time.

### B9. Open questions to settle at the start of the next session

1. **Which alternatives count?** Rail and BRT only, or also Rapid KL buses near the stadium? Bus demand is entirely synthetic.
2. **Walking limit?** The PRD example is about 1 km; the suggested limit is 1.5 km. Real walking distance is longer than straight-line distance, so it needs an estimate (straight-line × about 1.3) or a walking-route service.
3. **What is the demo crowd?** The ML forecast of the demo night, which matches the PRD 5.2 story ("the model predicts demand"), or the simulated demo numbers directly, which is simpler.
4. **Optimizer or simple rule?** The recommendation is the optimizer (B8).
5. **Does the user approve adding Google OR-Tools** as a dependency?
