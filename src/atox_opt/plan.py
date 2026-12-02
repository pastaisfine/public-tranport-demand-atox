"""Solve a Problem, make the result whole passengers, referee it, and describe it (PRD 4.3 outputs).

Steps: LP (model.py) -> largest-remainder rounding per source and slot -> queue evaluator before/after
(evaluate.py) -> routes labelled A, B, C ... with reasons built only from computed numbers -> GeoJSON.
The JSON-safe `dict` returned by `build_plan` is the API payload and the stored run result.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from atox_opt import config as C
from atox_opt.evaluate import Kpis, Sim, arrivals_from_alloc, can_arrive, kpis, shift_add, simulate, station_wait
from atox_opt.model import LpProblem, LpResult, LpSource, solve
from atox_opt.network import Network
from atox_opt.problem import Problem, Source

LABELS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


# ----------------------------------------------------------------------------- rounding

def largest_remainder(vals: np.ndarray, total: int, allowed: np.ndarray | None = None) -> np.ndarray:
    """Whole numbers close to `vals` that add up to `total`. Entries where `allowed` is False stay 0."""
    v = np.where(allowed, vals, 0.0) if allowed is not None else vals.astype(float)
    out = np.floor(v + 1e-9).astype(np.int64)
    rem = int(total - out.sum())
    frac = v - out
    if rem > 0 and (allowed is None or allowed.any()):
        order = [i for i in np.argsort(-frac, kind="stable") if allowed is None or allowed[i]]
        k = 0
        while rem > 0 and order:
            out[order[k % len(order)]] += 1
            rem -= 1
            k += 1
    elif rem < 0:
        order = list(np.argsort(frac, kind="stable"))
        k = 0
        while rem < 0 and k < 10 * len(order):
            i = order[k % len(order)]
            if out[i] > 0:
                out[i] -= 1
                rem += 1
            k += 1
    return out


def to_lp(problem: Problem, pool_share: float | None = None) -> LpProblem:
    idx = {s: i for i, s in enumerate(problem.station_ids)}
    sources = []
    for s in problem.sources:
        home = idx[s.home]
        cand = [idx[c.station_id] for c in s.candidates]
        sources.append(LpSource(
            demand=s.demand.astype(float), home=home, cand=cand,
            lag_min={idx[c.station_id]: c.lag_min for c in s.candidates},
            cost={idx[c.station_id]: c.cost_min + (0.0 if c.is_home else C.DIVERSION_FRICTION_MIN) for c in s.candidates}))
    return LpProblem(base=problem.base, cap=problem.cap, q0=problem.q0, max_occ=problem.max_occ, sources=sources,
                     groups=problem.groups(pool_share), divert_share=problem.params.max_divert_share)


def round_allocation(problem: Problem, lp: LpResult) -> list[dict[int, np.ndarray]]:
    """Whole passengers per source, station and slot. The diversion cap is kept exactly (floor), everyone is assigned."""
    idx = {s: i for i, s in enumerate(problem.station_ids)}
    h = problem.h
    out: list[dict[int, np.ndarray]] = []
    for si, s in enumerate(problem.sources):
        home = idx[s.home]
        alts = [idx[c.station_id] for c in s.candidates if not c.is_home]
        per = {j: np.zeros(h, dtype=np.int64) for j in [home] + alts}
        for t in range(h):
            d = int(round(s.demand[t]))
            if d <= 0:
                continue
            xs = np.array([lp.x[si].get(j, np.zeros(h))[t] for j in alts]) if alts else np.zeros(0)
            allowed = np.array([can_arrive(t, h, s.cand(problem.station_ids[j]).lag_min) for j in alts], dtype=bool) \
                if alts else np.zeros(0, dtype=bool)
            cap_int = int(math.floor(problem.params.max_divert_share * d + 1e-9))
            away = int(min(round(float(xs.sum())), cap_int, d)) if alts else 0
            if alts and away > 0:
                take = largest_remainder(xs, away, allowed)
                for j, v in zip(alts, take):
                    per[j][t] = v
                away = int(take.sum())
            per[home][t] = d - away
        out.append(per)
    return out


def alloc_arrays(problem: Problem, alloc: list[dict[int, np.ndarray]]) -> tuple[list[dict[int, np.ndarray]], list[dict[int, float]]]:
    lags = [{problem.pos(c.station_id): c.lag_min for c in s.candidates} for s in problem.sources]
    return alloc, lags


# ----------------------------------------------------------------------------- evaluation

@dataclass
class Outcome:
    pool_share: float
    lp: LpResult
    alloc: list[dict[int, np.ndarray]]
    before: Sim
    after: Sim
    k_before: Kpis
    k_after: Kpis
    crowd_before: dict
    crowd_after: dict
    arrivals_sj: list[dict[int, np.ndarray]]


def crowd_metrics(problem: Problem, sim: Sim, alloc: list[dict[int, np.ndarray]]) -> tuple[dict, list[dict[int, np.ndarray]]]:
    """Averages over the redirected crowd: FIFO wait at the station it was sent to, plus extra walk and ride."""
    waits = {j: station_wait(sim, j, problem.headway[j])[0] for j in range(len(problem.station_ids))}
    tot_w = tot_n = tot_extra = people = stranded = 0.0
    per_sj: list[dict[int, np.ndarray]] = []
    for si, s in enumerate(problem.sources):
        d: dict[int, np.ndarray] = {}
        for c in s.candidates:
            j = problem.pos(c.station_id)
            x = alloc[si].get(j)
            if x is None:
                continue
            arr = np.zeros(problem.h)
            shift_add(arr, x.astype(float), 0.0 if c.is_home else c.lag_min)
            d[j] = arr
            w = waits[j]
            ok = ~np.isnan(w)
            tot_w += float(np.sum(arr[ok] * w[ok]))
            tot_n += float(np.sum(arr[ok]))
            stranded += float(np.sum(arr[~ok]))
            tot_extra += float(x.sum() * c.cost_min)
            people += float(x.sum())
        per_sj.append(d)
    avg_wait = tot_w / tot_n if tot_n > C.EPS else None
    avg_extra = tot_extra / people if people > C.EPS else 0.0
    return dict(people=people, avg_wait_min=avg_wait, avg_extra_travel_min=avg_extra,
                avg_total_delay_min=None if avg_wait is None else avg_wait + avg_extra, unserved=stranded), per_sj


def optimise(problem: Problem, pool_share: float | None = None) -> Outcome:
    share = problem.params.line_pool_share if pool_share is None else pool_share
    lp = solve(to_lp(problem, share))
    home_only = [{problem.pos(s.home): np.round(s.demand).astype(np.int64)} for s in problem.sources]
    if lp.status != "optimal":
        alloc = home_only
    else:
        alloc = round_allocation(problem, lp)
    groups = problem.groups(share)
    before = simulate(problem.before_arrivals(), problem.cap, problem.q0, groups)
    lags = [{problem.pos(c.station_id): c.lag_min for c in s.candidates} for s in problem.sources]
    after = simulate(arrivals_from_alloc(problem.base, alloc, lags), problem.cap, problem.q0, groups)
    cb, _ = crowd_metrics(problem, before, home_only)
    ca, sj = crowd_metrics(problem, after, alloc)
    return Outcome(share, lp, alloc, before, after, kpis(before, problem.headway, None, problem.max_occ),
                   kpis(after, problem.headway, None, problem.max_occ), cb, ca, sj)


def evaluate_allocation(problem: Problem, alloc: list[dict[int, np.ndarray]], pool_share: float | None = None
                        ) -> tuple[Sim, Kpis, dict]:
    """After-state of a given allocation (used when only the approved recommendations are simulated)."""
    share = problem.params.line_pool_share if pool_share is None else pool_share
    lags = [{problem.pos(c.station_id): c.lag_min for c in s.candidates} for s in problem.sources]
    sim = simulate(arrivals_from_alloc(problem.base, alloc, lags), problem.cap, problem.q0, problem.groups(share))
    crowd, _ = crowd_metrics(problem, sim, alloc)
    return sim, kpis(sim, problem.headway, None, problem.max_occ), crowd


# ----------------------------------------------------------------------------- JSON helpers

def _num(x, nd: int | None = None):
    if x is None:
        return None
    x = float(x)
    if math.isnan(x) or math.isinf(x):
        return None
    return round(x, nd) if nd is not None else x


def _arr(a, nd: int = 0) -> list:
    return [None if (v is None or (isinstance(v, float) and (math.isnan(v) or math.isinf(v)))) else
            (int(round(float(v))) if nd == 0 else round(float(v), nd)) for v in np.asarray(a, dtype=float).tolist()]


def _pct(before, after) -> float | None:
    if before is None or after is None or before <= C.EPS:
        return None
    return round(100.0 * (before - after) / before, 1)


def _hhmm(ts) -> str:
    return ts.strftime("%H:%M")


def _kpi_dict(k: Kpis, crowd: dict, ts: list) -> dict:
    return dict(
        peak_queue=_num(k.peak_queue, 0), peak_total_queue=_num(k.peak_total_queue, 0),
        queue_person_minutes=_num(k.queue_person_minutes, 0), avg_wait_min=_num(k.avg_wait_min, 1),
        crowd_avg_wait_min=_num(crowd["avg_wait_min"], 1), crowd_avg_extra_travel_min=_num(crowd["avg_extra_travel_min"], 1),
        crowd_avg_total_delay_min=_num(crowd["avg_total_delay_min"], 1),
        clears_at=(ts[k.clears_slot].isoformat() if k.clears_slot is not None and k.clears_slot < len(ts) and k.peak_queue > 0.5
                   else None),
        clears_at_label=(_hhmm(ts[k.clears_slot]) if k.clears_slot is not None and k.clears_slot < len(ts) and k.peak_queue > 0.5
                         else None),
        queue_free=k.peak_queue <= 0.5, max_load_ratio=_num(k.max_load_ratio, 2),
        peak_occupancy_ratio=_num(k.peak_occupancy_ratio, 2), unserved=_num(k.unserved, 0))


def _minutes_between(a_iso: str | None, b_iso: str | None) -> float | None:
    if a_iso is None or b_iso is None:
        return None
    from datetime import datetime
    return (datetime.fromisoformat(a_iso) - datetime.fromisoformat(b_iso)).total_seconds() / 60.0


# ----------------------------------------------------------------------------- plan

def build_plan(net: Network, problem: Problem, include_sensitivity: bool = True) -> dict:
    out = optimise(problem)
    ts = problem.ts
    h = problem.h
    j_n = len(problem.station_ids)
    kb, ka = _kpi_dict(out.k_before, out.crowd_before, ts), _kpi_dict(out.k_after, out.crowd_after, ts)
    diverted = int(sum(int(x.sum()) for si, per in enumerate(out.alloc) for j, x in per.items()
                       if j != problem.pos(problem.sources[si].home)))
    crowd = int(sum(int(round(s.demand.sum())) for s in problem.sources))
    clear_gain = _minutes_between(kb["clears_at"], ka["clears_at"])
    reduction = dict(
        peak_queue_pct=_pct(out.k_before.peak_queue, out.k_after.peak_queue),
        peak_total_queue_pct=_pct(out.k_before.peak_total_queue, out.k_after.peak_total_queue),
        queue_person_minutes_pct=_pct(out.k_before.queue_person_minutes, out.k_after.queue_person_minutes),
        crowd_avg_wait_pct=_pct(out.crowd_before["avg_wait_min"], out.crowd_after["avg_wait_min"]),
        crowd_avg_total_delay_pct=_pct(out.crowd_before["avg_total_delay_min"], out.crowd_after["avg_total_delay_min"]),
        max_load_ratio_pct=_pct(out.k_before.max_load_ratio, out.k_after.max_load_ratio),
        clears_minutes_earlier=_num(clear_gain, 0))

    # ---- per-station block (network totals)
    stations = []
    pool_binding = _pool_binding(problem, out)
    for j, sid in enumerate(problem.station_ids):
        wb, mb = station_wait(out.before, j, problem.headway[j])
        wa, ma = station_wait(out.after, j, problem.headway[j])
        spare_before = np.maximum(0.0, problem.cap[j] - (np.concatenate([[problem.q0[j]], out.before.queue[j][:-1]]) +
                                                         out.before.arrivals[j]))
        info = net.info(sid)
        stations.append(dict(
            **info, capacity_basis=problem.capacity_basis[sid],
            capacity=_arr(problem.cap[j]), own_demand=_arr(problem.base[j]),
            arrivals_before=_arr(out.before.arrivals[j]), arrivals_after=_arr(out.after.arrivals[j]),
            queue_before=_arr(out.before.queue[j]), queue_after=_arr(out.after.queue[j]),
            load_ratio_before=_arr(out.before.load_ratio[j], 2), load_ratio_after=_arr(out.after.load_ratio[j], 2),
            utilisation_after=_arr(out.after.utilisation[j], 2), spare_capacity_before=_arr(spare_before),
            wait_before_min=_arr(wb, 1), wait_after_min=_arr(wa, 1),
            est_wait_before_min=_num(mb, 1), est_wait_after_min=_num(ma, 1),
            peak_queue_before=_num(out.before.queue[j].max(), 0), peak_queue_after=_num(out.after.queue[j].max(), 0),
            peak_load_ratio_before=_num(out.before.load_ratio[j].max(), 2),
            peak_load_ratio_after=_num(out.after.load_ratio[j].max(), 2),
            max_occupancy=_num(problem.max_occ[j], 0), pool_limited_slots=int(pool_binding.get(j, 0))))
    by_id = {s["id"]: s for s in stations}

    # ---- sources and routes
    pool_caps = {j: float(g.cap.max()) for g in problem.groups() for j in g.members}
    sources_out = []
    for si, s in enumerate(problem.sources):
        home_j = problem.pos(s.home)
        per = out.alloc[si]
        totals = {c.station_id: int(per[problem.pos(c.station_id)].sum()) for c in s.candidates}
        alts = sorted([c for c in s.candidates if not c.is_home], key=lambda c: (-totals[c.station_id], c.walk_m))
        ordered = [s.cand(s.home)] + alts
        routes = []
        home_line = net.info(s.home)["line_id"]
        crowd_s = int(round(s.demand.sum()))
        for k, c in enumerate(ordered):
            j = problem.pos(c.station_id)
            st = by_id[c.station_id]
            x = per[j]
            n = totals[c.station_id]
            slots_used = np.nonzero(x > 0)[0]
            routes.append(dict(
                connections=_connections(net, s, c),
                label=f"Route {LABELS[k]}" if k < len(LABELS) else f"Route {k + 1}",
                role="home" if c.is_home else "alternative", recommendation_id=None, status=None,
                station=net.info(c.station_id), walk_m=_num(c.walk_m, 0), walk_min=_num(c.walk_min, 1),
                extra_walk_min=_num(c.lag_min, 1), extra_ride_min=_num(c.extra_ride_min, 1), walk_basis=c.walk.basis,
                walk_path=(dict(type="LineString", coordinates=c.walk.geometry) if c.walk.geometry else None),
                total_passengers=n, share_of_crowd=_num(n / crowd_s, 3) if crowd_s else None,
                first_slot_ts=ts[int(slots_used[0])].isoformat() if len(slots_used) else None,
                last_slot_ts=ts[int(slots_used[-1])].isoformat() if len(slots_used) else None,
                passengers_per_slot=[int(v) for v in x], arrivals_per_slot=_arr(out.arrivals_sj[si][j]),
                queue_before=st["queue_before"], queue_after=st["queue_after"],
                utilisation_after=st["utilisation_after"], load_ratio_after=st["load_ratio_after"],
                est_wait_before_min=st["est_wait_before_min"], est_wait_min=st["est_wait_after_min"],
                peak_utilisation=_num(max(st["utilisation_after"]), 2), peak_load_ratio_after=st["peak_load_ratio_after"],
                reason=_reason(problem, s, c, n, crowd_s, st, ts, x, home_line, pool_caps.get(j))))
        sources_out.append(dict(
            source=dict(kind=s.kind, id=s.id, name=s.name, lat=s.lat, lon=s.lon, home_station_id=s.home),
            crowd_total=crowd_s, diverted_total=int(sum(totals[c.station_id] for c in alts)),
            crowd_per_slot=[int(round(v)) for v in s.demand], routes=routes, considered=s.considered,
            destination_mix=[dict(dest_id=d, name=net.names.get(d), share=round(w, 4))
                             for d, w in sorted(s.dest_mix.items(), key=lambda kv: -kv[1])[:5]]))

    no_alt = all(len(src.candidates) <= 1 for src in problem.sources)
    status = ("no_candidates" if no_alt else "optimal" if out.lp.status == "optimal" and diverted > 0 else (
        "no_action_needed" if out.lp.status == "optimal" else out.lp.status))
    notes = []
    if status == "no_candidates":
        notes.append(f"No alternative station within {problem.params.max_walk_m:,.0f} m is open and reachable on foot, so everyone "
                     "stays at the nearest station. See `considered` for each excluded station and why.")
    elif status == "no_action_needed":
        shared = [s_["id"] for s_ in stations if s_["pool_limited_slots"] > 0 and s_["id"] != problem.sources[0].home]
        if out.k_before.peak_queue <= 0.5:
            notes.append("No queue is forecast: the crowd fits within the boarding capacity, so nobody needs to be redirected.")
        elif shared and pool_caps:
            notes.append(f"The alternative station shares trains with the nearest station. At the assumed pooled capacity "
                         f"({max(pool_caps.values()):,.0f} boardings per 15 min for both together, line_pool_share "
                         f"{problem.params.line_pool_share}) it adds no boarding capacity, so redirecting people would only move the "
                         "queue. See `sensitivity` for other values of the assumption.")
        else:
            notes.append("The optimizer found that redirecting people would not reduce waiting time enough to justify the "
                         "extra walking, so every route keeps its crowd at the nearest station.")
    plan = dict(
        mode=problem.mode, status=status, simulation_based=True, notes=notes, forecast=problem.forecast,
        event=problem.event,
        parameters=dict(max_walk_m=problem.params.max_walk_m, walk_speed_mps=problem.params.walk_speed_mps,
                        max_divert_share=problem.params.max_divert_share, closed_stations=list(problem.params.closed_stations),
                        line_pool_share=problem.params.line_pool_share, threshold=problem.params.threshold),
        window=dict(start=ts[0].isoformat(), end=(ts[-1]).isoformat(), slot_minutes=C.SLOT_MINUTES,
                    service_date=str(problem.service_date),
                    slots=[dict(index=i, slot=problem.slot0 + i, ts=t.isoformat(), label=_hhmm(t)) for i, t in enumerate(ts)]),
        sources=sources_out, stations=stations,
        kpis=dict(before=kb, after=ka, reduction=reduction, crowd=crowd, diverted=diverted,
                  diverted_share=_num(diverted / crowd, 3) if crowd else 0.0),
        solver=dict(name=C.SOLVER_NAME, status=out.lp.status, objective=_num(out.lp.objective, 1),
                    seconds=_num(out.lp.seconds, 3), variables_note="linear program; passengers rounded with the "
                                                                      "largest-remainder method"),
        assumptions=assumptions(net, problem), osm_credit=C.OSM_CREDIT)
    plan["map"] = _geojson(net, problem, plan)
    if include_sensitivity and status != "infeasible":
        plan["sensitivity"] = _sensitivity(problem, out)
    return plan


def _connections(net: Network, s: Source, c, top: int = 5) -> list[dict]:
    """Where the crowd is going and how long it takes from this station (PRD 4.5D "available transport connections")."""
    out = []
    for d, w in sorted(s.dest_mix.items(), key=lambda kv: -kv[1])[:top]:
        if d not in net.tt_index or c.station_id not in net.tt_index:
            continue
        here = net.network_minutes(c.station_id, d)
        out.append(dict(dest_id=d, name=net.names.get(d), share=round(w, 4), network_min=round(here, 1),
                        extra_vs_home_min=round(here - net.network_minutes(s.home, d), 1)))
    return out


def _pool_binding(problem: Problem, out: Outcome) -> dict[int, int]:
    res: dict[int, int] = {}
    for g in problem.groups(out.pool_share):
        tot = out.after.board[g.members].sum(axis=0)
        n = int(np.sum(tot >= g.cap - 1.0))
        for j in g.members:
            res[j] = n
    return res


def _sensitivity(problem: Problem, main: Outcome) -> list[dict]:
    """Re-solve with other shares of train capacity usable by boarders. 0.6 is the data layer's own free-space
    factor: trains already 40% full, so an adjacent station on the same line adds no train capacity."""
    rows = []
    for share in C.SENSITIVITY_POOL_SHARES:
        o = main if abs(share - main.pool_share) < 1e-9 else optimise(problem, share)
        div = int(sum(int(x.sum()) for si, per in enumerate(o.alloc) for j, x in per.items()
                      if j != problem.pos(problem.sources[si].home)))
        rows.append(dict(
            line_pool_share=share, assumed_through_load_share=round(1 - share, 2), is_default=abs(share - problem.params.line_pool_share) < 1e-9,
            diverted=div, peak_queue_after=_num(o.k_after.peak_queue, 0),
            peak_queue_reduction_pct=_pct(o.k_before.peak_queue, o.k_after.peak_queue),
            crowd_avg_wait_after_min=_num(o.crowd_after["avg_wait_min"], 1),
            crowd_avg_total_delay_after_min=_num(o.crowd_after["avg_total_delay_min"], 1),
            crowd_avg_total_delay_reduction_pct=_pct(o.crowd_before["avg_total_delay_min"], o.crowd_after["avg_total_delay_min"])))
    return rows


# ----------------------------------------------------------------------------- reasons, assumptions, map

def _m(v) -> str:
    return "n/a" if v is None else f"{v:.0f}"


def _reason(problem: Problem, s: Source, c, n: int, crowd_s: int, st: dict, ts: list, x: np.ndarray,
            home_line: str, pool_cap: float | None) -> str:
    """Plain-language reason. Every figure comes from the plan's own numbers (PRD 4.3, PRD 8 explainability)."""
    if c.is_home:
        peak_q = st["peak_queue_before"] or 0
        qb = np.array(st["queue_before"], dtype=float)
        txt = f"Nearest station: {c.walk_m:,.0f} m ({c.walk_min:.0f} min) walk. "
        if peak_q > 0.5:
            txt += (f"Without a plan the forecast queue here peaks at {peak_q:,.0f} people at {_hhmm(ts[int(qb.argmax())])} "
                    f"(boarding capacity {int(max(st['capacity'])):,} per 15 min) and the average wait is "
                    f"{_m(st['est_wait_before_min'])} min. ")
        else:
            txt += "No queue is forecast here without a plan. "
        share = f" ({100 * n / crowd_s:.0f}%)" if crowd_s else ""
        return txt + (f"With the plan {n:,} of {crowd_s:,} people{share} stay here, the peak queue is "
                      f"{st['peak_queue_after']:,.0f} and the average wait is {_m(st['est_wait_after_min'])} min.")
    line = st["line_name"] or st["line_id"]
    same_line = st["line_id"] == home_line
    if n > 0:
        first = ts[int(np.nonzero(x > 0)[0][0])]
        spare = max(st["spare_capacity_before"])
        return (f"Alternative on the {line}, {c.walk_m:,.0f} m ({c.walk_min:.0f} min) walk, {c.lag_min:.0f} min more than "
                f"Route A{', on the same line so it shares trains with Route A' if same_line else ''}. Receives {n:,} people "
                f"({100 * n / crowd_s:.0f}% of the crowd) from {_hhmm(first)}. Its own demand leaves up to {spare:,.0f} spare "
                f"boarding places per 15 min"
                + (f", but the two stations share trains and together board at most {pool_cap:,.0f} per 15 min" if same_line and pool_cap else "")
                + f". With the plan its peak load is {st['peak_load_ratio_after']:.2f} of capacity and "
                f"the average wait there is {_m(st['est_wait_after_min'])} min.")
    pooled = st["pool_limited_slots"]
    why = (f"the trains it shares with {s.home} reach the pooled train capacity in {pooled} slots" if pooled else
           f"the extra {c.lag_min:.0f} min walk and {c.extra_ride_min:.0f} min ride are not outweighed by a shorter wait")
    return f"Feasible alternative ({c.walk_m:,.0f} m, {c.walk_min:.0f} min walk) but the plan sends nobody here: {why}."


def assumptions(net: Network, problem: Problem) -> list[dict]:
    p = problem.params
    items = [
        dict(key="simulation_based", text="All figures are simulation-based. Demand is a forecast from a model trained on a synthetic "
                                         "15-minute reconstruction of daily ridership; nothing here is measured, and no real passenger "
                                         "is redirected."),
        dict(key="station_capacity", text="Boarding capacity per 15 minutes = trains x vehicle capacity x free-space factor (0.6 at "
                                          "intermediate stations, 0.9 at the first stop). Vehicle capacities are approximate published "
                                          "figures (data layer, station_capacity)."),
        dict(key="line_pool", text=f"Stations on the same line board the same trains, so together they can use at most "
                                   f"{p.line_pool_share:.0%} of the full train capacity (the rest is assumed already on board). "
                                   "There are no train-load data. The sensitivity block shows other values.",
             value=p.line_pool_share),
        dict(key="directions", text="Boarders are assumed to split evenly between the two directions, as in the data layer's queue model."),
        dict(key="walking", text=f"Walking distances are OpenStreetMap paths (OSRM foot profile) at {p.walk_speed_mps} m/s. Paths are "
                                 f"not verified on the ground and OSM has gaps. Limit {p.max_walk_m:,.0f} m.", value=p.walk_speed_mps),
        dict(key="divert_cap", text=f"At most {p.max_divert_share:.0%} of each slot's crowd can be redirected (crowd-control limit).",
             value=p.max_divert_share),
        dict(key="compliance", text="Redirected people are assumed to follow the instruction. The shared walkway near the venue is not "
                                    "modelled as a bottleneck."),
        dict(key="wait", text="Waiting time = first-in-first-out queueing delay plus half a headway for the next train."),
        dict(key="objective", text="The optimizer minimises person-minutes: time queuing, plus the extra walking and riding of redirected "
                                   f"people, plus {C.DIVERSION_FRICTION_MIN} min per redirected person so nobody is moved for no gain. "
                                   "Large penalties keep queues under the safe occupancy and clear by the end of service."),
        dict(key="operating_hours", text="A station's own operating hours are enforced (zero capacity when it has no service). Whether the "
                                         "destination line is still running is not checked."),
    ]
    basis = {b for b in problem.capacity_basis.values() if b != "base"}
    if basis:
        items.append(dict(key="service_extension", text="Concert-night service on lines PH and AG until 01:00 at late-evening frequency is "
                                                       "an assumption, not in GTFS" + (" (computed at run time for this night)."
                          if "runtime_extension" in basis else " (stored override)."), value=sorted(basis)))
    if any(net.info(s)["mode"] == "brt" for s in problem.station_ids):
        items.append(dict(key="brt_capacity", text="BRT capacity is low confidence: the timetable x bus capacity is below actual BRT ridership."))
    ev = problem.event
    if ev and ev.get("attendance") and ev["attendance"] > 70000:
        items.append(dict(key="extrapolation", text=f"The forecast for {ev['attendance']:,} attendees is above the 62,000 to 68,000 seen in "
                                                    "the training nights; treat it as plausible, not validated."))
    if any(c.walk.basis != "osm" for s in problem.sources for c in s.candidates if not c.is_home):
        items.append(dict(key="walk_fallback", text="At least one walking distance is an estimate or an interchange assumption (see walk_basis)."))
    return items


def _geojson(net: Network, problem: Problem, plan: dict) -> dict:
    feats = []
    for src in plan["sources"]:
        s = src["source"]
        feats.append(dict(type="Feature", geometry=dict(type="Point", coordinates=[s["lon"], s["lat"]]),
                          properties=dict(kind="source", source_kind=s["kind"], id=s["id"], name=s["name"],
                                          crowd_total=src["crowd_total"], diverted_total=src["diverted_total"])))
        for r in src["routes"]:
            st = r["station"]
            feats.append(dict(type="Feature", geometry=dict(type="Point", coordinates=[st["lon"], st["lat"]]),
                              properties=dict(kind="station", station_id=st["id"], name=st["name"], line_id=st["line_id"],
                                              line_color=st["line_color"], label=r["label"], role=r["role"],
                                              passengers=r["total_passengers"], peak_load_ratio_after=r["peak_load_ratio_after"],
                                              est_wait_min=r["est_wait_min"])))
            geom = r["walk_path"] or dict(type="LineString", coordinates=[[s["lon"], s["lat"]], [st["lon"], st["lat"]]])
            feats.append(dict(type="Feature", geometry=geom,
                              properties=dict(kind="walk", label=r["label"], from_id=s["id"], to_station_id=st["id"],
                                              walk_m=r["walk_m"], walk_min=r["walk_min"], walk_basis=r["walk_basis"],
                                              passengers=r["total_passengers"],
                                              geometry_basis="osm_path" if r["walk_path"] else "straight_line")))
    return dict(type="FeatureCollection", features=feats, attribution=C.OSM_CREDIT)
