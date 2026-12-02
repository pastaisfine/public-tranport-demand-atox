"""Deterministic queue evaluator: the referee for every before/after number (PRD 4.3, 5.3).

Slot by slot, a station boards at most its boarding capacity (people who cannot board wait for the next
slot, as in `atox_data.transform.demand.simulate_queue`). Stations that share trains on one line are
additionally limited together by a pooled capacity ("maximum estimated route capacity"); when the pool
binds, each station's boarding is scaled down in proportion.

With no pooled group the queue equals `simulate_queue` exactly (tested). Waiting time is first-in-first-out
from the cumulative arrival and boarding curves, plus half a headway for the next train.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from atox_opt import config as C

NO_CAPACITY = 99.0   # load ratio reported when people wait at a station with zero capacity (JSON-safe)


@dataclass
class Group:
    """Stations that board the same trains. `cap[t]` is the most they can board together in slot t."""
    key: str
    members: list[int]
    cap: np.ndarray


@dataclass
class Sim:
    arrivals: np.ndarray       # (J, H) people reaching each station per slot
    board: np.ndarray          # (J, H) people who boarded
    queue: np.ndarray          # (J, H) people still waiting at the end of the slot
    load_ratio: np.ndarray     # (J, H) (carried queue + arrivals) / capacity; > 1 means overloaded
    utilisation: np.ndarray    # (J, H) boarded / capacity (0 where there is no capacity)
    q0: np.ndarray


def simulate(arrivals: np.ndarray, cap: np.ndarray, q0: np.ndarray | None = None,
             groups: list[Group] | tuple = ()) -> Sim:
    j, h = arrivals.shape
    q = np.zeros(j) if q0 is None else np.asarray(q0, dtype=float).copy()
    q_start = q.copy()
    board = np.zeros((j, h)); queue = np.zeros((j, h)); ratio = np.zeros((j, h)); util = np.zeros((j, h))
    for t in range(h):
        waiting = q + arrivals[:, t]
        want = np.minimum(waiting, cap[:, t])
        for g in groups:
            tot = want[g.members].sum()
            if tot > g.cap[t] + C.EPS and tot > 0:
                want[g.members] *= max(g.cap[t], 0.0) / tot
        q = waiting - want
        board[:, t], queue[:, t] = want, q
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio[:, t] = np.where(cap[:, t] > 0, waiting / cap[:, t], np.where(waiting > C.EPS, NO_CAPACITY, 0.0))
            util[:, t] = np.where(cap[:, t] > 0, want / cap[:, t], 0.0)
    return Sim(np.asarray(arrivals, dtype=float), board, queue, ratio, util, q_start)


def fifo_wait_min(arr: np.ndarray, board: np.ndarray, q0: float, headway_min: np.ndarray) -> np.ndarray:
    """Mean wait in minutes of the passengers arriving in each slot (NaN where nobody arrives or nobody
    boards before the window ends). First-in-first-out; people already queueing at the start go first.

    A passenger arriving in slot t is taken as the median of that slot's arrivals, arriving at t + 0.5.
    Boarding is spread evenly across a slot. Wait = queueing delay + half a headway (the average wait for
    the next train).
    """
    h = len(arr)
    cum_b = np.cumsum(board)
    cum_b_prev = cum_b - board
    cum_a_prev = q0 + np.concatenate([[0.0], np.cumsum(arr)[:-1]])
    out = np.full(h, np.nan)
    for t in range(h):
        if arr[t] <= C.EPS:
            continue
        p = cum_a_prev[t] + arr[t] / 2.0
        s = int(np.searchsorted(cum_b, p - 1e-9, side="left"))
        if s >= h:
            continue                      # still queuing when the window ends
        frac = (p - cum_b_prev[s]) / board[s] if board[s] > 0 else 0.0
        delay_slots = max(0.0, (s + frac) - (t + 0.5))
        out[t] = delay_slots * C.SLOT_MIN + headway_min[t] / 2.0
    return out


def station_wait(sim: Sim, j: int, headway_min: np.ndarray) -> tuple[np.ndarray, float | None]:
    """(per-slot wait in minutes, arrival-weighted mean wait) for station j."""
    w = fifo_wait_min(sim.arrivals[j], sim.board[j], float(sim.q0[j]), headway_min)
    wt = np.where(np.isnan(w), 0.0, sim.arrivals[j])
    return w, (float(np.nansum(w * sim.arrivals[j]) / wt.sum()) if wt.sum() > C.EPS else None)


@dataclass
class Kpis:
    peak_queue: float                # largest queue at any single station
    peak_total_queue: float          # most people waiting across all stations at once
    queue_person_minutes: float      # 15 x sum of end-of-slot queues
    avg_wait_min: float | None       # arrival-weighted, first-in-first-out
    total_wait_person_min: float     # sum over served passengers of their wait
    clears_slot: int | None          # first slot from which no queue remains; None = never within the window
    max_load_ratio: float
    unserved: float                  # still waiting when the window ends
    arrivals: float
    peak_occupancy_ratio: float = 0.0  # largest queue / safe occupancy of its station; above 1 breaches the safety limit
    served_fraction_extra: dict = field(default_factory=dict)


def kpis(sim: Sim, headway_min: np.ndarray, stations: list[int] | None = None, max_occ: np.ndarray | None = None) -> Kpis:
    idx = list(range(sim.arrivals.shape[0])) if stations is None else stations
    tw, tp = 0.0, 0.0
    for j in idx:
        w, _ = station_wait(sim, j, headway_min[j])
        ok = ~np.isnan(w)
        tw += float(np.sum(w[ok] * sim.arrivals[j][ok]))
        tp += float(np.sum(sim.arrivals[j][ok]))
    q = sim.queue[idx]
    total_q = q.sum(axis=0)
    busy = np.nonzero(total_q > 0.5)[0]
    h = q.shape[1]
    clears = None if (len(busy) and busy[-1] >= h - 1) else (int(busy[-1]) + 1 if len(busy) else 0)
    return Kpis(
        peak_queue=float(q.max()) if q.size else 0.0, peak_total_queue=float(total_q.max()) if q.size else 0.0,
        queue_person_minutes=float(q.sum() * C.SLOT_MIN), avg_wait_min=(tw / tp if tp > C.EPS else None),
        total_wait_person_min=tw, clears_slot=clears, max_load_ratio=float(sim.load_ratio[idx].max()),
        unserved=float(q[:, -1].sum()), arrivals=float(sim.arrivals[idx].sum()),
        peak_occupancy_ratio=float((q / np.maximum(np.asarray(max_occ)[idx][:, None], 1.0)).max()) if (max_occ is not None and q.size) else 0.0)


def lag_parts(lag_min: float) -> tuple[int, float]:
    """Extra walking time as (whole slots, fraction of a slot). Passengers sent in slot t arrive in slot
    t + n with weight 1 - f and in slot t + n + 1 with weight f."""
    lag = max(0.0, lag_min) / C.SLOT_MIN
    n = int(np.floor(lag + 1e-12))
    return n, float(lag - n)


def shift_add(target: np.ndarray, x: np.ndarray, lag_min: float) -> None:
    """target[tau] += x[t] spread over slots t + lag. Mass that would fall after the window is dropped."""
    n, f = lag_parts(lag_min)
    h = len(x)
    if n < h:
        target[n:] += (1.0 - f) * x[: h - n]
    if f > 0 and n + 1 < h:
        target[n + 1:] += f * x[: h - n - 1]


def can_arrive(t: int, h: int, lag_min: float) -> bool:
    """A person sent in slot t must reach the station inside the window (conservative for the fraction)."""
    n, f = lag_parts(lag_min)
    return t + n + (1 if f > 1e-9 else 0) < h


def arrivals_from_alloc(base: np.ndarray, alloc: list[dict[int, np.ndarray]], lags: list[dict[int, float]]
                        ) -> np.ndarray:
    """Station arrivals = own non-divertible demand + every source's allocation, delayed by its extra walk."""
    arr = base.astype(float).copy()
    for s, per in enumerate(alloc):
        for j, x in per.items():
            shift_add(arr[j], np.asarray(x, dtype=float), lags[s].get(j, 0.0))
    return arr
