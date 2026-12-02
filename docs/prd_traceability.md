# PRD 4.1 Data Engineering Layer: traceability

Each PRD requirement, where it is implemented, and how it is verified. Checks marked `validate` run in
`uv run atox-data validate` against the local PostgreSQL database; checks marked `pytest` run on the built parquet files.

| PRD item | Implementation | Verification |
|---|---|---|
| 3.2 Supported networks (LRT AG/SP, KJ, MRT Kajang, Putrajaya, BRT Sunway, Rapid KL bus) | `config.IN_SCOPE_ROUTES`; Monorail and Shah Alam kept only as `in_scope=false` reference stations so cross-line trips reconcile | pytest `test_monorail_and_shah_alam_out_of_scope`, `test_scope_matches_prd_3_2` |
| 4.1 Extract public datasets / FR-01 | `extract/od.py` (local data.gov.my OD CSVs), `extract/gtfs.py` (GTFS Static rail + bus), `extract/context.py` (ridership_headline, Open-Meteo, holidays), `transform/profiles.py` (KTM Komuter hourly OD) | build log; rows in every table |
| 4.1 Integrate station and route info / FR-02 | `transform/network.py`: OD-code to GTFS crosswalk (`station_gtfs_map`), `routes`, `route_stops`, `schedules`, network travel times | pytest `test_every_in_scope_od_code_maps_to_one_station`, `test_routes_reference_valid_stations`; validate "Every route references valid stations" |
| 4.1 Process historical ridership | `station_demand_daily` (actual, all of 2026), `od_flows` (actual, 8-week window), `line_ridership_daily` | validate reconciliation checks |
| 4.1 Synthetic 15-min demand / FR-03 | `transform/synth.py` (multinomial split of each actual daily OD total using Komuter-derived profiles and GTFS service hours) into `od_flows_15min`; service day 04:00-04:00; direction strength calibrated by `scripts/calibrate_profiles.py` | pytest `test_daily_reconciliation_exact`, `test_no_demand_outside_operating_hours`, `test_weekday_has_am_and_pm_peaks`, `test_city_centre_stations_are_evening_heavy_on_weekdays`; validate realism checks |
| Realism of the 15-min data | morning/evening split against real Komuter data, peak-hour share and peak-hour factor, no routine rail queues, every queue clears before end of service | validate "Realism" checks (4) |
| 4.1 Hourly demand | view `demand_hourly` (rollup of 15-min) | n/a (derived view) |
| 4.1 Event-driven demand / FR-04 | `transform/events.py` (real Bukit Jalil events found from ridership spikes and confirmed in news, plus the synthetic demo); excess over normal level split out as `component='event'`; concert-night service extension in `station_capacity_override` | pytest `test_event_rows_only_on_event_dates`, `test_late_concert_departures_extend_past_midnight_and_queue_clears`; validate "Event-related surges exist", "Every queue clears" |
| 4.1 Station-level arrivals | `transform/demand.py` gives `station_demand_15min.entries/exits` (sum of OD arrays, exits shifted by network travel time) | pytest `test_station_entries_match_actual_daily`; validate station reconciliation |
| 4.1 OD flows where granular data is unavailable | `od_flows_15min` + view `od_flows_15min_long` | validate OD reconciliation |
| 4.1 Estimated occupancy and queues | `demand.simulate_queue` gives `est_queue`, `est_occupancy`; view `station_load_15min` | pytest `test_queue_zero_when_under_capacity_and_clears_after_surge`, `test_demo_route_a_overloaded_route_b_has_spare_capacity` |
| 4.1 Weather and calendar | `weather` (Open-Meteo hourly, 6 points), `calendar` (KL + Selangor holidays) | pytest `test_weather_hourly_complete`, `test_calendar_holidays_match_hka_2026`; validate weather/calendar check |
| 4.1 Store centrally / FR-05 | PostgreSQL migrations in `db/migrations/` (`atox-data migrate`); `load/db.py` COPY loader | validate row counts |
| 4.1 Provenance field; synthetic never presented as actual | `provenance` column on every data table (CHECK constraints force `synthetic` on 15-min tables); `scenario` separates the demo; `events.provenance` | validate "Actual and synthetic observations are distinguishable"; pytest `test_demo_rows_never_marked_historical` |
| 4.2 ML input features | views `ml_features` (station) and `ml_features_od` (OD): timestamp, hour, day of week, weekend, holiday, event indicator/type, mode, origin, destination, lagged demand, weather, temperature, rainfall | validate "ML feature view exposes every PRD 4.2 input feature" |
| 4.2 Synthetic training data distinguished from validation data | `training_eligible` (false for the demo), `provenance`, `predictions.evaluation_basis` defaults to `simulation` | schema |
| 4.3 Station / route capacity constraints | `station_capacity`, `route_capacity` from GTFS service counts x published vehicle capacity | pytest `test_capacity_has_assumptions_and_no_service_overnight`; validate capacity check |
| 5.1 Post-concert scenario (Route A vs Route B) | demo event 100 on 2026-11-30: LRT Bukit Jalil (SP17) overloads, LRT Sri Petaling (SP18, 667 m straight-line; walking distance is longer) keeps spare capacity | validate PRD 5.1 checks |
| 6 Unique station IDs, valid route stations, timestamps, timezone, non-negative integers | primary keys, foreign keys, CHECK constraints, timestamptz | validate PRD 6 checks |
| 6 Daily reconciliation | historical 15-min OD and station entries sum exactly to actual daily totals | validate (2 checks), pytest |
| 6 Tables predictions, recommendations, allocations, operations_log | created empty with foreign keys | schema |
| 8 Recommendations include assumptions | `assumptions` table referenced by every capacity row; `events.assumptions` for the demo surge | validate capacity check |
| 8 Safety (no automatic redirection) | `operations_log` approval history table; nothing in this layer acts on passengers | schema |
| 10 Avoid claiming actual operational improvements | validation report note; `evaluation_basis='simulation'` default | validate output |
| 11.1-11.5 Limitations | documented below | n/a |

## Known source limitations

- **Putrajaya Line exits.** The data.gov.my Rapid Rail OD file never records PYL05–PYL41 as destinations. Trips to those stations appear under other destination codes, mostly MRT Kajang. `stations.od_exits_available=false` and `station_demand_15min.exits` is null for those stations. Entries are complete.
- **A0 aggregate.** `A0: All Stations` rows equal the sum of all OD pairs exactly, so station totals and OD flows are consistent.
- **Rapid KL bus.** There is no stop-level ridership. Daily network totals (`bus_rkl`) end on 2026-10-31, so November uses same-day-type means. Stop demand is apportioned by each stop's share of scheduled services. All bus demand is labelled synthetic.
- **Capacity.** GTFS has no vehicle capacity. Figures are published operator or manufacturer values (`config.VEHICLE_CAPACITY`) with a confidence label. Free-space factors and holding capacity are assumptions.
- **Service day.** Slots run 04:00–04:00. After the 2026-10-17 concert (ends 23:30), LRT Bukit Jalil had 22,105 extra tap-ins on the event date and only about 1,240 on the next date, so the source counts post-midnight trips on the operating day. Concert-night service until 01:00 on the Sri Petaling and Ampang lines is an assumption (`assumptions.event_service_extension:v1`); Rapid KL announces extended hours per event and they are not in GTFS.
- **Morning/evening split.** City-centre stations reach 16.8% of weekday tap-ins in 06–10 and 41.8% in 17–20 (Komuter: 7.6% / 46.6%); suburban stations 42.7% / 24.6% (Komuter: 47.8% / 19.0%). The remaining gap comes from trips between two central stations, which stay direction-neutral.
- **Sunway BRT capacity.** Actual BRT ridership (USJ 7 about 7,000 tap-ins per weekday) exceeds the GTFS timetable (8-minute headway off-peak) times the published 67-passenger bus, so BRT stations show queues on normal days. The other likely cause is that the replacement Foton fleet carries more, but its capacity is unpublished. Treat BRT congestion figures as low-confidence. Weighting demand by timetable frequency was tested and did not remove the overload, because the shortfall is in total daily capacity.
- **Midday share.** The weekday midday dip (about 2–2.6% of daily tap-ins per hour, 12:00–16:00) is inherited from Komuter, a commuter line. LRT and MRT may carry more midday trips; no hourly Rapid Rail data exists to check this.

---

# PRD 4.2 Machine Learning Layer: traceability

Implemented in `src/atox_ml/`; see `docs/ml_overview.md` for design, metrics and limitations. Tests are in `tests/test_ml.py` (`uv run pytest`).

| PRD item | Implementation | Verification |
|---|---|---|
| 4.2 Forecast every 15-minute interval / FR-06 | `model.py` (baseline + concert `HistGradientBoostingRegressor`, Poisson loss), `live.py` (current slot + next 4 from the real clock) | pytest `test_forecast_has_current_plus_four_slots_for_every_station`; live run: refresh logged at :00/:15/:30/:45 |
| 4.2 Station-level prediction, entries and exits | `features.py` + `model.py`; 142 rail/BRT stations; exits for the 110 stations with exit data | `data/models/metrics.json` |
| 4.2 OD-level prediction where data exists | `od.py`: station forecast x destination share per origin, day type, slot and event state | pytest `test_od_shares_are_valid_probabilities`; OD metrics in `metrics.json` |
| 4.2 Input features (timestamp, hour, day, weekend, holiday, event indicator/type, mode, origin, destination, historical demand, weather, temperature, rainfall) | `features.py`. Mode/line/origin as categorical station descriptors; destination via the OD split; "historical demand" as station scale (no lags, see ml_overview 3); weather as `rain_flag` (ml_overview 5) | pytest `test_features_match_database_view` (hour, day, holiday, event window, distance, target equal `ml_features`) |
| 4.2 Calendar and event features | `calendar_columns` (same holiday logic as the data layer), `event_columns` (same event window as `ml_features`, plus minutes from show start/end) | pytest `test_concert_night_peaks_at_nearest_station`, `test_demo_event_is_never_used_for_live_forecasts` |
| 4.2 Predicted counts with timestamps and station identifiers | API response and `predictions` rows (`station_id`, `dest_id`, `target_ts`, `horizon_min`) | pytest `test_live_demand_schema_and_defaults`, `test_persist_is_idempotent_and_marks_failures` |
| 4.2 MAE, RMSE, WAPE against a simple baseline | `metrics.py`, `train.py`: baselines "same slot last week" and "historical profile"; split by all / non-event / event / near venue | `uv run atox-ml evaluate`; pytest `test_metrics_known_values` |
| 4.2 Synthetic training data distinguished from validation data; results described as simulation-based | time split (last 14 days held out), demo never used, `evaluation_basis = simulation` in `predictions`, API and `metrics.json` | pytest `test_training_frame_is_historical_rail_and_brt_only`, `test_live_demand_schema_and_defaults` |
| 6 Predictions stored centrally / FR-05 | `store.py` upsert into `predictions`; migration 005 unique index | pytest `test_persist_is_idempotent_and_marks_failures` |
| 8 Missing or invalid data handled | Open-Meteo failure falls back to climatology and says so (`weather_source`); model file missing gives 503 | pytest `test_weather_falls_back_to_climatology_when_api_fails`, `test_returns_503_when_model_missing` |
| 8 Failed predictions must not trigger diversions | failed forecasts stored with null numbers and `is_failed = true`; a failed refresh serves the last good forecast marked `stale` | pytest `test_serves_last_good_forecast_marked_stale_if_refresh_fails`, `test_persist_is_idempotent_and_marks_failures` |
| 8 Explainability, synthetic data identified | `notes`, `model.provenance`, `model.evaluation_basis` in every response | pytest `test_live_demand_schema_and_defaults` |
| 8 Prediction service independently maintainable | separate package `atox_ml`, own CLI and API; reads data layer outputs only | n/a |
| 13 "The ML model produces demand forecasts" | `uv run atox-ml serve`, Swagger `GET /live-demand` | manual: Execute before and after a quarter hour (done 13:12 and 13:15, 2026-12-02) |

---

# PRD 4.3 Mathematical Optimization Layer: traceability

Implemented in `src/atox_opt/`; see `docs/optimization_layer.md` for the model, the walking data, the API and how to validate the numbers. Tests are in `tests/test_opt.py` (`uv run pytest`).

| PRD item | Implementation | Verification |
|---|---|---|
| 4.3 Receive predicted passenger demand | `atox_ml/window.py` `forecast_window` (any date and slots, baseline and concert part, what-if overrides in memory); `problem.py` | pytest `test_demo_concert_part_peaks_within_45_minutes_after_the_show`, `test_doubling_attendance_doubles_the_concert_part_and_leaves_the_baseline`, `test_window_forecast_matches_the_live_forecast_for_the_same_slots` |
| 4.3 Receive station and route capacity estimates | `network.py` `capacity_day`: `station_capacity` by day type, `station_capacity_override` on concert nights, the same concert-night extension at run time for stadium events without stored rows; line capacity = trains x vehicle capacity (`problem._group_specs`) | pytest `test_demo_night_capacity_uses_the_stored_override`, `test_future_stadium_night_gets_the_service_extension_at_run_time` |
| 4.3 Identify overloaded or potentially congested stations / FR-07 | `detect.py`: statuses `ok` / `warning` / `overloaded` / `forecast_failed` from the load ratio through the queue evaluator; `GET /optimization/congestion` | pytest `test_scan_flags_sp17_on_the_demo_night_and_plans_for_it`, `test_normal_weekday_has_no_overloaded_rail_station_and_brt_is_flagged_low_confidence`, `test_scan_endpoint_returns_statuses_and_a_proposal_for_the_demo` |
| 4.3 Identify alternative stations within the permitted walking distance / FR-08 | `walks.py` (OpenStreetMap paths, stored), `problem._walk_candidates`; `max_walk_m` (default 1,500 m, max 2,000 m) | pytest `test_event_candidates_at_1500_m_are_sp17_and_sp18_only`, `test_stored_walks_match_the_researched_distances`, `test_walking_limit_is_enforced_and_validated` |
| 4.3 Calculate alternative transport routes / FR-09 | per route: line, walking path (GeoJSON), extra ride time and `connections` (travel time to the crowd's top destinations) from `network.tt_seconds` (the data layer's shortest paths with transfers) | pytest `test_plan_has_map_layer_with_walking_paths_and_credit`, `test_demo_plan_reduces_queue_and_wait_with_integer_allocations` |
| 4.3 Allocate passengers across alternatives / FR-10 | `model.py` OR-Tools GLOP linear program; `plan.round_allocation` (whole passengers, largest remainder) | pytest `test_everyone_is_assigned_and_limits_hold`, `test_largest_remainder_keeps_the_total_and_respects_the_mask`, `test_solve_time_is_well_under_a_second` |
| 4.3 Minimise congestion and excessive travel time | objective: person-minutes queuing + extra walk + extra ride, penalties for the safe occupancy and for people still stuck at the end | pytest `test_nobody_is_diverted_without_congestion`, `test_demo_plan_reduces_queue_and_wait_with_integer_allocations` (net of walking) |
| 4.3 Constraint: maximum station capacity | `board <= capacity` per station and slot | pytest `test_demo_plan_respects_walking_limit_cap_and_capacity` |
| 4.3 Constraint: maximum estimated route capacity | pooled train capacity for stations of one line (`line_pool_share`) | pytest `test_line_pool_caps_the_boardings_of_stations_sharing_trains`, `test_pooled_line_capacity_limits_stations_that_share_trains` |
| 4.3 Constraint: maximum walking distance | candidate filter; OSM distance at `walk_speed_mps` | pytest `test_demo_plan_respects_walking_limit_cap_and_capacity` |
| 4.3 Constraint: route availability, operating hours | zero capacity when a station has no service; `closed_stations`; unreachable stations excluded with a reason | pytest `test_a_station_with_no_service_receives_nobody`, `test_closed_station_is_never_a_candidate`, `test_mrt_stations_east_of_the_stadium_are_unreachable_on_foot` |
| 4.3 Constraint: passenger allocation, safety and operational restrictions | everyone assigned; at most `max_divert_share` of a slot's crowd redirected; soft safe-occupancy limit | pytest `test_everyone_is_assigned_and_limits_hold`, `test_diversion_never_exceeds_the_share_cap_even_when_the_alternative_is_empty` |
| 4.3 Output: recommended routes, allocation per route, walking distance, waiting time, utilisation, expected reduction, reason | `plan.build_plan`: Route A/B/C with `passengers_per_slot`, `walk_m`, `est_wait_min`, `utilisation_after`, `kpis.reduction`, `reason` | pytest `test_every_array_has_one_value_per_window_slot`, `test_reasons_use_numbers_from_the_plan_itself` |
| 4.3 Prioritise feasible routes over the nearest station | `considered[]` lists every excluded station with its reason; the optimizer moves people from the nearest station when its queue is long | pytest `test_demo_plan_reduces_queue_and_wait_with_integer_allocations`, `test_event_candidates_at_1500_m_are_sp17_and_sp18_only` |
| 5.1-5.3 Demonstration and KPIs | demo event 100: Route A = SP17, Route B = SP18; KPIs before/after (peak queue, wait, load ratio, utilisation, distribution, feasibility) | `uv run atox-opt run --event 100`; Swagger `POST /optimization/runs` |
| 6 Tables recommendations, allocations, operations_log | `store.py`; migration 007 adds `optimization_runs` and `recommendations.run_id`; migration 006 adds `walking_paths` | pytest `test_stored_run_is_reproduced_by_get_and_rows_are_proposed_and_planned` |
| 7 FR-13 approve diversions, FR-14 show simulated outcome, FR-15 history | `POST .../approve`, `.../reject`, `.../simulate`, `GET .../log` | pytest `test_approval_and_simulation_flow_writes_the_log`, `test_rejected_recommendation_cannot_be_simulated_and_everything_stays_at_the_nearest_station` |
| 8 Failed predictions must not trigger diversions | a failed forecast gives `blocked_failed_forecast` with no routes; scan status `forecast_failed` gets no proposal | pytest `test_failed_forecast_never_produces_a_recommendation`, `test_failed_forecast_station_is_reported_and_gets_no_proposal` |
| 8 Recommendations include their assumptions and reasoning | `assumptions[]`, `notes[]`, `reason`, `sensitivity[]`, stored in `recommendations.assumptions` | pytest `test_plan_documents_assumptions_and_flags_the_extrapolation`, `test_sensitivity_shows_that_the_gain_depends_on_the_train_sharing_assumption` |
| 8 No automatic redirection; human approval | status `proposed` until a person approves; only approved allocations are simulated; nothing controls real passengers | pytest `test_approval_and_simulation_flow_writes_the_log` (409 before approval) |
| 8 Synthetic data identified; 10 no claims of operational improvement | `simulation_based: true` in every payload, `notes`, `assumptions[0]` | pytest `test_post_runs_without_persisting_returns_the_demo_plan` |
| 8 Prediction and optimization independently maintainable | separate package `atox_opt`; router mounted on the existing app; reads data-layer outputs and the trained model only | n/a |
| 13 "The system identifies an overloaded station", "identifies feasible alternative routes", "personnel can approve a simulated diversion" | `GET /optimization/congestion`, `POST /optimization/runs`, approval endpoints | Swagger flow in `docs/optimization_layer.md` section 3 |

## Known limitations of the optimization layer

See `docs/optimization_layer.md` section 9. The most important: results depend on the assumed share of train capacity that stations on the same line can use together (sensitivity in every plan); walking paths are OpenStreetMap and unverified on the ground; the forecast for 85,000 attendees is above the training range.
