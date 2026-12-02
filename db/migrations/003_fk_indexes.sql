-- Covering indexes for foreign keys.
-- od_flows_15min.dest_id is not indexed: stations are reference data and are never deleted while
-- demand rows exist, so the index would only cost space (~25 MB).
create index allocations_from_station_idx on public.allocations (from_station_id);
create index allocations_to_station_idx on public.allocations (to_station_id);
create index allocations_route_idx on public.allocations (route_id);
create index events_nearest_station_idx on public.events (nearest_station_id);
create index operations_log_allocation_idx on public.operations_log (allocation_id);
create index predictions_dest_idx on public.predictions (dest_id);
create index recommendations_alt_station_idx on public.recommendations (alternative_station_id);
create index recommendations_congested_station_idx on public.recommendations (congested_station_id);
create index recommendations_event_idx on public.recommendations (event_id);
create index recommendations_route_idx on public.recommendations (route_id);
create index route_capacity_assumption_idx on public.route_capacity (assumption_id);
create index station_capacity_assumption_idx on public.station_capacity (assumption_id);
create index station_demand_15min_event_idx on public.station_demand_15min (event_id);
create index stations_weather_location_idx on public.stations (weather_location_id);
