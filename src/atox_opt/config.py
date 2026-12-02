"""Optimization layer configuration (PRD 4.3). Data-layer constants are reused from atox_data / atox_ml.

Every default here is an assumption or a PRD-derived limit and is returned with each plan
(`assumptions`, PRD 8 "Recommendations must include their underlying assumptions").
"""

from __future__ import annotations

from pathlib import Path

from atox_ml.config import (  # noqa: F401  (re-exported)
    DAY_START_MIN,
    EVENT_EXTENSION_ROUTES,
    EVENT_EXTENSION_UNTIL_MIN,
    OUT_DIR,
    ROOT,
    SLOT_MINUTES,
    SLOTS_PER_DAY,
    TZ,
    TZ_NAME,
)

PACKAGE_DIR = Path(__file__).resolve().parent
WALKS_PATH = PACKAGE_DIR / "data" / "walking_paths.json"

# ---------------------------------------------------------------- walking (OpenStreetMap)
OSRM_DEFAULT_URL = "https://routing.openstreetmap.de/routed-foot"
OSRM_USER_AGENT = "atox-public-transport-demo/0.1 (hackathon prototype; low volume, one-off fetch)"
OSRM_MIN_INTERVAL_S = 1.1            # public router policy: at most 1 request per second
OSM_CREDIT = "Walking routes: (c) OpenStreetMap contributors (ODbL), routed with OSRM (routing.openstreetmap.de)"
VENUE_RADIUS_M = 3500                # venue -> station pairs fetched within this straight-line radius
STATION_PAIR_RADIUS_M = 2000         # station -> station pairs fetched within this straight-line radius
MAX_WALK_LIMIT_M = 2000              # largest max_walk_m the stored walking data can serve
# A walking path longer than this multiple of the straight line is treated as "no practical pedestrian
# path". Observed ratios of real paths are 1.1 to 1.6; the two MRT stations east of the stadium route
# 12x around expressways. Such pairs are listed as excluded and flagged unverified, not silently used.
WALK_RATIO_MAX = 3.0
ESTIMATE_DETOUR = 1.3                # straight-line x this when a pair has no stored path (flagged `estimate`)
TRANSFER_WALK_S = 300                # data layer's assumed interchange walk (network.TRANSFER_WALK_S)
INTERCHANGE_M = 300                  # data layer's interchange radius (config.INTERCHANGE_RADIUS_M)

# ---------------------------------------------------------------- request defaults
MAX_WALK_M_DEFAULT = 1500            # PRD 5.1 example is about 1 km; agreed with the user
WALK_SPEED_MPS_DEFAULT = 1.25        # OSRM normal walking speed; agreed with the user
MAX_DIVERT_SHARE_DEFAULT = 0.5       # marshals can redirect at most half of each slot's crowd; agreed
CONGESTION_THRESHOLD_DEFAULT = 0.9   # load ratio at or above this is a `warning`
# Share of a train's FULL capacity that boarders at all candidate stations of one line can use together.
# 1 - this = assumed passengers already on board (through-load). The data layer limits each station to
# 60% of a train (free-space factor), so at 0.6 an adjacent station on the same line adds no capacity.
# 0.8 assumes late-evening trains arrive 20% full. There are no train load data, so this is an assumption
# and every plan reports the sensitivity (see plan.SENSITIVITY_POOL_SHARES).
LINE_POOL_SHARE_DEFAULT = 0.8
SENSITIVITY_POOL_SHARES = (0.6, 0.8, 1.0)

# ---------------------------------------------------------------- solver
# Objective: person-minutes. 15 per queued person per slot, plus each diverted person's extra walk and
# ride minutes, plus large penalties that keep the plan inside the safety limits.
SLOT_MIN = float(SLOT_MINUTES)
OVERFLOW_PENALTY = 1000.0            # per person above a station's max_occupancy (soft safety limit)
STRANDED_PENALTY = 500.0             # per person still queuing when the window ends
# Operational smoothing: a tiny cost on switching the share of the crowd that is redirected on and off from
# one slot to the next, so the instruction is steady ("about a third to Route B") instead of lumpy. It is
# 0.25 person-minutes per person of a typical slot's crowd for each unit change in share, a fraction of a
# percent of the objective, and only breaks ties between near-equal plans.
SMOOTHING_PENALTY = 0.25
# Each redirected person is charged this many extra minutes in the objective, so people are only moved when it
# helps by more than the nuisance of a changed instruction (and exact ties never move anyone). Not reported as
# travel time.
DIVERSION_FRICTION_MIN = 0.5
WINDOW_SLACK_SLOTS = 4               # slots kept after the last queue so the plan shows the queue clearing
MIN_WINDOW_SLOTS = 8
SOLVER_NAME = "GLOP"

# Rounding tolerance when comparing floats of the LP with integer plan values.
EPS = 1e-6
