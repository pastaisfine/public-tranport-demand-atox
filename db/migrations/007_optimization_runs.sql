-- Optimization runs (PRD 4.3, FR-10, FR-15). One run = one solved plan for an event or a set of overloaded
-- stations. `result` is the full plan returned by the API; `recommendations` and `allocations` hold the
-- same decisions in relational form for the dashboard and for the approval workflow (PRD 4.5E, PRD 8).
create table public.optimization_runs (
  run_id        bigint generated always as identity primary key,
  created_at    timestamptz not null default now(),
  mode          text not null check (mode in ('event', 'station')),
  event_id      integer references public.events,
  parameters    jsonb not null,
  status        text not null,
  model_version text,
  result        jsonb not null
);
comment on table public.optimization_runs is 'PRD 4.3 solved plans. status: optimal, no_action_needed, blocked_failed_forecast, no_candidates, infeasible. result holds the API payload plus the evaluator inputs needed to simulate approved recommendations. Simulation-based, never controls real passengers.';
create index optimization_runs_event_idx on public.optimization_runs (event_id);

alter table public.recommendations add column run_id bigint references public.optimization_runs;
create index recommendations_run_idx on public.recommendations (run_id);
