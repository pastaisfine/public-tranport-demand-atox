-- Real walking distances and paths (PRD 4.3: "alternative stations within the permitted walking distance").
-- Source: OpenStreetMap via the OSRM foot router, fetched once by `atox-opt fetch-walks` and copied here by
-- `atox-opt load-walks`. The optimizer itself reads the same data from src/atox_opt/data/walking_paths.json.
--
-- No foreign keys on purpose: `atox-data load` truncates stations and its dependents, and walking paths are
-- fetched data that should survive a data-layer rebuild (station ids are stable).
create table public.walking_paths (
  from_kind    text not null check (from_kind in ('venue', 'station')),
  from_id      text not null,            -- events.venue_key for a venue, stations.station_id for a station
  to_station_id text not null,
  straight_m   real not null check (straight_m >= 0),
  distance_m   real check (distance_m >= 0),   -- the router's walking distance (null when no route was found)
  duration_s   real check (duration_s >= 0),   -- the router's duration at its walking speed
  reachable    boolean not null,         -- false when the path is far longer than the straight line (no practical pedestrian path)
  geometry     jsonb,                    -- GeoJSON-style coordinate list [[lon, lat], ...], null when not reachable
  snap_from_m  real,
  snap_to_m    real,
  source       text not null,
  fetched_at   timestamptz not null,
  provenance   public.provenance_t not null default 'derived',
  primary key (from_kind, from_id, to_station_id)
);
comment on table public.walking_paths is 'OpenStreetMap walking paths (OSRM foot profile), derived. (c) OpenStreetMap contributors, ODbL. Unverified on the ground; OSM has gaps (for example the SP16-PYL29 interchange does not route). station -> station pairs are stored once with ids in sorted order.';
create index walking_paths_to_idx on public.walking_paths (to_station_id);
