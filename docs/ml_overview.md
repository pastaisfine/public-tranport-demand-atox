# ML layer overview (PRD 4.2), handover for the optimization layer (PRD 4.3)

State as of 2026-12-02. Describes the demand forecasting model, the live API, how they were built
and what to trust. Data layer facts are in `docs/database_overview.md`; requirement mapping is in
`docs/prd_traceability.md`.

## 1. Commands

```bash
uv sync
uv run atox-data migrate        # applies 005_predictions_unique.sql (needed once)
uv run atox-ml features         # sanity checks on the training frame
uv run atox-ml evaluate         # fit on the early days, score the last 14 days, save nothing
uv run atox-ml train            # evaluate, refit on all history, save data/models/{model.joblib,metrics.json} (~40 s)
uv run atox-ml live-features --station SP17   # one forecast printed on the console
uv run atox-ml serve            # API on http://127.0.0.1:8000, Swagger at /docs
uv run pytest                   # 66 tests (28 for this layer)
```

Swagger: open `/docs`, expand `GET /live-demand`, click **Try it out**, then **Execute**. After the next
quarter hour (:00, :15, :30, :45) Execute again for the new timestamps and predictions. Run a single
worker: each worker would start its own scheduler.

Libraries: scikit-learn, FastAPI, uvicorn, APScheduler, joblib. No LightGBM or XGBoost.

## 2. What the API returns

`GET /live-demand?station_id=&line_id=&top_n=5&slots=5`

- The slot containing the **real wall clock** (Asia/Kuala_Lumpur) plus the next four (one hour ahead).
  Outside service hours entries are forecast as 0 and `in_service` is false. Exits can be non-zero
  shortly after the last trains.
- Per station: `predicted_entries`, `predicted_exits`, `top_destinations` (origin-destination, top N of
  10 stored, with `share_of_origin`), `other_passengers`, `event_window`, `in_service`, `is_failed`.
- Envelope: `generated_at`, `current_slot_start`, `next_refresh_at`, `weather_source`, `stale`,
  `last_error`, `persisted_to_database`, `model` (with `evaluation_basis = simulation`), `notes`.
- `GET /health` and `GET /model-info` (model metadata and holdout metrics).
- Filters: `station_id` (142 rail and BRT stations), `line_id` (AG, PH, KJ, KGL, PYL, BRT).
- `stale = true` means a refresh failed and an earlier slot is being served. If the cache does not belong
  to the current slot, the endpoint refreshes it before answering, so a late scheduler cannot return old data.

Every refresh upserts into `predictions`: station rows (`dest_id` null) and the top 5 OD rows per station
and slot, 4,260 rows per refresh, with `horizon_min` 0 to 60, `evaluation_basis = simulation`,
`provenance = derived`, `scenario = historical`. The unique index (migration 005) makes a re-run in the same
slot update instead of duplicate. Forecasts for one target made at different horizons are all kept.
**Failed forecasts** are stored with null numbers and `is_failed = true`. The optimization layer must skip
those rows (PRD 8).

## 3. Model

Scope: 142 rail and BRT stations. The 30 bus stops are excluded (all synthetic, apportioned from a
network total). Exits are modelled for the 110 stations with exit data; 32 Putrajaya Line stations get
null exits.

`demand(station, slot) = baseline + concert`, each a scikit-learn `HistGradientBoostingRegressor` with a
Poisson loss, for entries and for exits (four models).

| Part | Inputs | Target |
|---|---|---|
| Baseline | station, line, station scale, centrality, interchange/terminal, lat/lon, slot, hour, day of week, weekend, holiday, `rain_flag` | entries or exits minus the concert component |
| Concert | station descriptors, event type, km to venue, minutes from show start, minutes from show end | extra passengers per 1,000 attendees. Forecast = rate x attendance, only inside the event window |

- Station scale = log of the typical daily entries on non-event days of the same day type, from training days.
- Event window, attendance and venue come from the `events` table (BTS on 2026-12-12 and 12-13 included).
  Attendance falls back to the venue capacity when unpublished (BTS: 85,000).
- Entries are forced to 0 when the station has no service: timetable (`station_capacity`) plus the assumed
  concert-night extension to 01:00 on lines PH and AG. In the data, entries never occur outside it.
- **No lag features.** `entries_lag_1` and `entries_lag_96` do not exist for a live timestamp, so the model
  is lag-free and works for any future time. Leakage columns (`event_entries`, `est_queue`, daily totals,
  OD `component`) are never inputs. `event_entries` / `event_exits` are used only as training targets of the
  concert part.
- The demo scenario (event 100) is never used.

OD forecast = station entries forecast x destination share. Shares are estimated per origin, day type, slot
and event state (inside or outside the event window) from the training days' synthetic OD flows, smoothed
with 50 pseudo-trips of prior (`config.OD_PRIOR_TRIPS`). Top 10 destinations per cell are stored.

Live weather: Open-Meteo forecast API (2 days). Beyond that, or if the call fails, typical values from the
2026 archive are used and `weather_source` says `climatology-fallback` (or `mixed`).

## 4. Evaluation (simulation-based)

All 15-minute values are a synthetic reconstruction, so every number below is **simulation-based, not
real-world predictive accuracy** (PRD 4.2, 10). Split by time: fit on 2026-10-06 to 11-16, score
2026-11-17 to 11-30 (14 days, includes concert nights 11-19, 11-20, 11-28, 11-29). The saved model is then
refit on all days. Scored on slots where the station is in service. Full output: `data/models/metrics.json`.

Entries per 15-minute slot and station:

| Subset | Model WAPE | Last week, same slot | Historical profile | Model MAE | Last week MAE |
|---|---|---|---|---|---|
| All slots (145,950) | 0.135 | 0.189 | 0.143 | 7.8 | 11.0 |
| Non-event slots | 0.133 | 0.183 | 0.135 | 7.6 | 10.5 |
| Event window, all stations | 0.145 | 0.223 | 0.194 | 9.1 | 14.0 |
| Event window, within 3 km of venue (896) | 0.240 | 0.776 | 0.752 | 19.7 | 63.5 |

Exits (110 stations): WAPE 0.106 (last week 0.146, profile 0.115); near the venue during events 0.380
(baselines 0.81 and 0.78).

Per held-out concert night at LRT Bukit Jalil (SP17), actual peak entries against forecast peak:
11-19 4,455 / 4,943; 11-20 4,580 / 5,421; 11-29 1,604 / 1,339; 11-28 (two shows) 2,674 / 1,408.

Origin-destination, on the top 5 destinations of each origin and slot (954,240 cells): WAPE 0.354
(0.321 if the station total were known exactly; last week's same pair and slot 0.463). The top 5
destinations cover 39% of trips, so `other_passengers` is large; raise `top_n` up to 10 for more.

Reading these numbers:
- On normal slots the model is only slightly better than the historical profile (WAPE 0.133 against
  0.135), and its RMSE is similar. The clear gain is on concert nights.
- Only 8 real event nights exist. The concert part rests on 3 to 4 stadium nights in the training split.
  BTS (85,000, ending 22:30) lies outside what was seen: attendance is above the 62,000 to 68,000 range
  (the rate is multiplied linearly) and the show time differs. Treat the BTS forecast as plausible, not
  validated. The live forecast for it is about 8,200 entries at SP17 at 22:45.

## 5. Decisions and findings that matter

1. **Weather is one binary rain flag** (>= 1 mm per hour), not label, temperature and rainfall. With the
   continuous values the model memorised individual concert nights: scored with typical weather instead of
   the archive, the 2026-10-17 night fell to 59% of actual passengers. The synthetic data was generated
   without a weather effect, so there is no real signal to lose. With the flag, holdout error is unchanged.
2. **Concert effect is a separate model with show-relative time.** A single model tied concert peaks to the
   clock times of the few large shows (all ended 22:45 to 23:30) and forecast a show ending at 22:30 at
   about 2,000 entries instead of about 5,000+. Interaction constraints and a higher learning rate did not
   fix it; the baseline plus per-attendee concert split did.
3. **Event model weights are normalised** (mean 1) and the target scaled to per 1,000 attendees. With raw
   attendance weights (about 60,000) the Poisson boosting diverged on the full-data fit while the holdout fit
   looked fine. `tests/test_ml.py::test_concert_night_peaks_at_nearest_station` guards against a repeat.
4. **Lags dropped** (see section 3). The "last week, same slot" baseline still uses real lag 672 values.
5. Entries are masked outside service hours; exits are not, because 0.34% of exits occur after the last
   departures (travel-time shift).

## 6. Known limitations

- Ground truth is synthetic (see section 4). Real-world accuracy is unknown.
- Weather has no real effect in the training data, so the model cannot learn one. The rain flag is kept so
  that real data would be picked up if the layer is retrained on it.
- OD shares come from 56 days of synthetic OD. Event-state shares for stations far from a venue rest on few
  event slots and fall back to the normal-state mix through smoothing.
- Integer rounding of OD passengers is visible at quiet stations (for example 1 passenger per destination
  when the station total is 18). Use `other_passengers` and `share_of_origin` together.
- Same-night overlapping shows (11-28) are the weakest case: the venue selected for the event features is
  the one with the larger attendance.
- Bus stops, BRT capacity and midday shares: see `database_overview.md` section 7.
- `atox-data load --force` empties `predictions`. The service tolerates an empty table.
- The demo day (2026-11-30, event 100) is not forecast by the live service. The feature builder takes any
  timestamp, so a demo forecast for PRD 5.1 needs only a scenario flag (`include_demo=True` in
  `features.assemble`) and `scenario = 'demo'` when storing.

## 7. Files

```
src/atox_ml/config.py     constants (horizon, top N, holdout length, rain threshold)
src/atox_ml/features.py   one feature builder for training and live; service-hour rule; station scale
src/atox_ml/model.py      model definitions, bundle, station prediction
src/atox_ml/od.py         OD share table, evaluation, top-N lookup
src/atox_ml/train.py      holdout evaluation, baselines, final refit, metrics.json
src/atox_ml/weather.py    Open-Meteo forecast, climatology fallback
src/atox_ml/live.py       forecast for the current slot + 4, from the real clock
src/atox_ml/store.py      idempotent upsert into predictions
src/atox_ml/api.py        FastAPI app, APScheduler job, staleness handling
src/atox_ml/cli.py        atox-ml command
db/migrations/005_predictions_unique.sql
tests/test_ml.py
data/models/              model.joblib, metrics.json (git-ignored with the rest of data/)
```
