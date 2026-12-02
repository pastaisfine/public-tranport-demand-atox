"""Google OR-Tools allocation model (PRD 4.3): who goes to which station in which 15-minute slot.

A linear program (GLOP), so it is solved to proven optimality in well under a second. It is a pure
function on numpy arrays; `plan.py` turns its output into whole passengers and explains it.

Notation: sources s (a venue crowd, or an overloaded station), stations j, slots t = 0..H-1.

Decision        x[s,j,t] >= 0   people of source s, who would have used their home station in slot t, sent to j
State           board[j,t], q[j,t] >= 0   people boarding / still waiting at j at the end of slot t
                over[j,t] >= 0            waiting people above the station's safe occupancy

Assigned        sum_j x[s,j,t] = D[s,t]                                  everyone gets a station
Diversion cap   sum_{j != home(s)} x[s,j,t] <= share * D[s,t]            crowd control can move only part of a crowd
Queue           q[j,t] = q[j,t-1] + base[j,t] + arrivals[j,t] - board[j,t]
                arrivals[j,t] = sum_s x[s,j,.] delayed by the extra walk (fraction of a slot, split over two slots)
Station         board[j,t] <= boarding capacity[j,t]   (0 when the station has no service: operating hours)
Line pool       sum_{j in line group} board[j,t] <= pooled train capacity[g,t]   (stations sharing trains)
Safety (soft)   q[j,t] - over[j,t] <= max_occupancy[j]

Smoothing       u[s,j,t] >= |x[s,j,t]/D[s,t] - x[s,j,t-1]/D[s,t-1]|   steady shares instead of lumpy on/off plans
Minimise        15 x sum q                    person-minutes spent waiting
              + sum x x (extra walk + extra ride minutes)   what diverting costs the passengers
              + 1000 x sum over              breaching the safe occupancy
              + 500 x sum q[j,H-1]           people still stuck when the window ends
              + small x sum u                 tie-break towards steady shares (config.SMOOTHING_PENALTY)
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from ortools.linear_solver import pywraplp

from atox_opt import config as C
from atox_opt.evaluate import Group, can_arrive, lag_parts


@dataclass
class LpSource:
    demand: np.ndarray              # (H,) people per slot, whole numbers
    home: int                       # station index
    cand: list[int]                 # candidate station indices, home included
    lag_min: dict[int, float]       # station -> extra walking minutes versus home
    cost: dict[int, float]          # station -> objective cost per diverted person (minutes)


@dataclass
class LpProblem:
    base: np.ndarray                # (J, H) demand that cannot be redirected
    cap: np.ndarray                 # (J, H)
    q0: np.ndarray                  # (J,)
    max_occ: np.ndarray             # (J,)
    sources: list[LpSource]
    groups: list[Group]
    divert_share: float


@dataclass
class LpResult:
    status: str                     # optimal | infeasible | error
    objective: float | None
    x: list[dict[int, np.ndarray]]  # per source: station -> (H,) people (fractional)
    board: np.ndarray
    queue: np.ndarray
    seconds: float


def solve(p: LpProblem) -> LpResult:
    t0 = time.time()
    j_n, h = p.base.shape
    inf = pywraplp.Solver.infinity()
    sv = pywraplp.Solver.CreateSolver(C.SOLVER_NAME)
    if sv is None:
        raise RuntimeError("OR-Tools GLOP solver is not available")
    obj = sv.Objective()
    obj.SetMinimization()

    x: list[dict[int, list]] = []
    arr_terms: list[list[list[tuple]]] = [[[] for _ in range(h)] for _ in range(j_n)]   # (var, coefficient)
    for si, s in enumerate(p.sources):
        per: dict[int, list] = {}
        for j in s.cand:
            vars_t: list = [None] * h
            for t in range(h):
                if s.demand[t] <= 0:
                    continue
                lag = 0.0 if j == s.home else s.lag_min.get(j, 0.0)
                if j != s.home and not can_arrive(t, h, lag):
                    continue
                v = sv.NumVar(0.0, inf, f"x_{si}_{j}_{t}")
                vars_t[t] = v
                obj.SetCoefficient(v, 0.0 if j == s.home else float(s.cost.get(j, 0.0)))
                n, f = lag_parts(lag)
                arr_terms[j][t + n].append((v, 1.0 - f))
                if f > 0:
                    arr_terms[j][t + n + 1].append((v, f))
            per[j] = vars_t
        x.append(per)
        pos_d = s.demand[s.demand > 0]
        lam = C.SMOOTHING_PENALTY * float(pos_d.mean()) if len(pos_d) else 0.0
        for j, vars_t in per.items():
            if j == s.home or lam <= 0:
                continue
            for t in range(1, h):
                if vars_t[t] is None or vars_t[t - 1] is None:
                    continue
                u = sv.NumVar(0.0, inf, f"u_{si}_{j}_{t}")
                obj.SetCoefficient(u, lam)
                a, b = 1.0 / float(s.demand[t]), 1.0 / float(s.demand[t - 1])
                for sign in (1.0, -1.0):          # u >= +(share_t - share_t-1) and u >= -(share_t - share_t-1)
                    k = sv.Constraint(0.0, inf, f"smooth_{si}_{j}_{t}_{int(sign)}")
                    k.SetCoefficient(u, 1.0)
                    k.SetCoefficient(vars_t[t], -sign * a)
                    k.SetCoefficient(vars_t[t - 1], sign * b)
        for t in range(h):
            if s.demand[t] <= 0:
                continue
            c = sv.Constraint(float(s.demand[t]), float(s.demand[t]), f"assign_{si}_{t}")
            away = sv.Constraint(-inf, float(p.divert_share * s.demand[t]), f"cap_{si}_{t}")
            for j, vars_t in x[si].items():
                if vars_t[t] is not None:
                    c.SetCoefficient(vars_t[t], 1.0)
                    if j != s.home:
                        away.SetCoefficient(vars_t[t], 1.0)

    board = [[sv.NumVar(0.0, float(max(p.cap[j, t], 0.0)), f"b_{j}_{t}") for t in range(h)] for j in range(j_n)]
    queue = [[sv.NumVar(0.0, inf, f"q_{j}_{t}") for t in range(h)] for j in range(j_n)]
    over = [[sv.NumVar(0.0, inf, f"o_{j}_{t}") for t in range(h)] for j in range(j_n)]
    for j in range(j_n):
        for t in range(h):
            obj.SetCoefficient(queue[j][t], C.SLOT_MIN + (C.STRANDED_PENALTY if t == h - 1 else 0.0))
            obj.SetCoefficient(over[j][t], C.OVERFLOW_PENALTY)
            rhs = float(p.base[j, t]) + (float(p.q0[j]) if t == 0 else 0.0)
            # q[t] - q[t-1] + board[t] - sum(coef x) = base (+ q0)
            c = sv.Constraint(rhs, rhs, f"flow_{j}_{t}")
            c.SetCoefficient(queue[j][t], 1.0)
            if t > 0:
                c.SetCoefficient(queue[j][t - 1], -1.0)
            c.SetCoefficient(board[j][t], 1.0)
            for v, coef in arr_terms[j][t]:
                c.SetCoefficient(v, -coef)
            occ = sv.Constraint(-inf, float(p.max_occ[j]), f"occ_{j}_{t}")
            occ.SetCoefficient(queue[j][t], 1.0)
            occ.SetCoefficient(over[j][t], -1.0)
    for gi, g in enumerate(p.groups):
        for t in range(h):
            c = sv.Constraint(-inf, float(max(g.cap[t], 0.0)), f"pool_{gi}_{t}")
            for j in g.members:
                c.SetCoefficient(board[j][t], 1.0)

    status = sv.Solve()
    seconds = time.time() - t0
    if status != pywraplp.Solver.OPTIMAL:
        name = "infeasible" if status == pywraplp.Solver.INFEASIBLE else "error"
        z = np.zeros((j_n, h))
        return LpResult(name, None, [{} for _ in p.sources], z, z, seconds)

    def val(v) -> float:
        return 0.0 if v is None else max(0.0, v.solution_value())

    xs = [{j: np.array([val(v) for v in vars_t]) for j, vars_t in per.items()} for per in x]
    return LpResult("optimal", float(obj.Value()), xs,
                    np.array([[val(v) for v in r] for r in board]), np.array([[val(v) for v in r] for r in queue]),
                    seconds)
