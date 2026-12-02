-- Idempotent forecast storage (PRD 4.2): one row per model version, station, destination,
-- target slot, horizon and scenario. Re-running a refresh within the same slot updates the row
-- instead of duplicating it; forecasts for the same target made at different horizons are kept.
create unique index if not exists predictions_forecast_uq on public.predictions
  (model_name, model_version, station_id, dest_id, target_ts, horizon_min, scenario) nulls not distinct;

comment on table public.predictions is 'ML forecasts (PRD 4.2). dest_id null = station-level forecast; dest_id set = origin-destination forecast for one of the top-N destinations (predicted_entries = passengers). evaluation_basis = simulation because no real 15-minute ground truth exists. is_failed rows carry no numbers and must never trigger a diversion (PRD 8).';
