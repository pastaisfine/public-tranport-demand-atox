"""atox-opt command line: fetch-walks | load-walks | walks | inputs | forecast | run | scan | serve."""

from __future__ import annotations

import argparse
import json
import logging
import sys


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="atox-opt", description="PRD 4.3 passenger redistribution optimization layer")
    sub = p.add_subparsers(dest="cmd", required=True)

    fw = sub.add_parser("fetch-walks", help="fetch OpenStreetMap walking paths once (resumable, 1 request/s)")
    fw.add_argument("--osrm-url", default=None, help="default: $OSRM_URL or the FOSSGIS foot router")
    fw.add_argument("--limit", type=int, default=None, help="fetch at most N missing pairs")
    fw.add_argument("--venues-only", action="store_true")
    sub.add_parser("load-walks", help="copy the stored walking paths JSON into the walking_paths table")
    w = sub.add_parser("walks", help="print walking distances from a venue or station")
    w.add_argument("--from", dest="origin", default="national_stadium", help="venue_key or station id")
    w.add_argument("--speed", type=float, default=None, help="walking speed m/s (default 1.25)")

    def common(sp, station_ok: bool = True):
        sp.add_argument("--max-walk-m", type=float, default=None)
        sp.add_argument("--speed", type=float, default=None, help="walking speed m/s")
        sp.add_argument("--max-divert-share", type=float, default=None)
        sp.add_argument("--closed", nargs="*", default=[], help="stations that must not be used")
        sp.add_argument("--pool-share", type=float, default=None, help="share of full train capacity usable together by stations of one line")

    inp = sub.add_parser("inputs", help="print what the optimizer is given: candidate stations, walking, capacity")
    inp.add_argument("--event", type=int, default=100)
    common(inp)
    fo = sub.add_parser("forecast", help="print the forecast crowd of an event night (baseline and concert part)")
    fo.add_argument("--event", type=int, default=100)
    fo.add_argument("--attendance", type=int, default=None, help="what-if attendance")
    fo.add_argument("--end-time", default=None, help="what-if show end, ISO 8601 with offset")
    rn = sub.add_parser("run", help="solve a plan and print it (Route A, B, C and before/after KPIs)")
    rn.add_argument("--event", type=int, default=None, help="event mode: event id (default 100 when no --station)")
    rn.add_argument("--station", nargs="*", default=None, help="station mode: overloaded stations to plan for")
    rn.add_argument("--at", default=None, help="station mode: ISO 8601 time; default now (demo: show end + 15 min)")
    rn.add_argument("--scenario", choices=["historical", "demo"], default="historical", help="station mode")
    rn.add_argument("--attendance", type=int, default=None)
    rn.add_argument("--end-time", default=None)
    rn.add_argument("--json", action="store_true", help="print the full JSON plan")
    rn.add_argument("--store", action="store_true", help="store the run in the database")
    common(rn)
    sc = sub.add_parser("scan", help="congestion status of all stations")
    sc.add_argument("--at", default=None)
    sc.add_argument("--scenario", choices=["historical", "demo"], default="historical")
    sc.add_argument("--threshold", type=float, default=None)
    common(sc)
    sv = sub.add_parser("serve", help="run the API (live demand + /optimization), Swagger at /docs")
    sv.add_argument("--host", default="127.0.0.1")
    sv.add_argument("--port", type=int, default=8000)

    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)

    if args.cmd == "fetch-walks":
        from atox_opt import walks
        doc = walks.fetch_walks(args.osrm_url, limit=args.limit, only_venue=args.venues_only)
        print(json.dumps(doc["meta"], indent=2))
    elif args.cmd == "load-walks":
        from atox_opt import store
        print(f"loaded {store.load_walks()} walking paths into public.walking_paths")
    elif args.cmd == "walks":
        from atox_opt import config as C
        from atox_opt import walks
        speed = args.speed or C.WALK_SPEED_MPS_DEFAULT
        t = walks.WalkTable.load()
        st, ve = walks.load_points()
        kind = "venue" if args.origin in set(ve["venue_key"]) else "station"
        names = dict(zip(st["station_id"], st["name"]))
        rows = []
        for sid in st["station_id"]:
            if sid == args.origin:
                continue
            wk = t.get(kind, args.origin, sid)
            if wk.straight_m <= (C.VENUE_RADIUS_M if kind == "venue" else C.STATION_PAIR_RADIUS_M):
                rows.append((wk.straight_m, sid, wk))
        print(f"Walking from {args.origin} at {speed} m/s. {C.OSM_CREDIT}")
        print(f"{'station':8} {'name':28} {'straight':>9} {'walk m':>8} {'min':>6}  basis")
        for _, sid, wk in sorted(rows):
            dist = "-" if wk.distance_m is None else f"{wk.distance_m:,.0f}"
            mins = "-" if wk.distance_m is None else f"{wk.minutes(speed):.1f}"
            print(f"{sid:8} {names[sid][:28]:28} {wk.straight_m:9,.0f} {dist:>8} {mins:>6}  {wk.basis}"
                  + (f"  ({wk.note})" if wk.basis == 'unreachable' else ""))
    elif args.cmd == "serve":
        import uvicorn
        uvicorn.run("atox_ml.api:app", host=args.host, port=args.port, workers=1)
    else:
        _cmd(args)
    return 0


def _params(args, **kw):
    from atox_opt import config as C
    from atox_opt.problem import Params
    return Params(max_walk_m=args.max_walk_m or C.MAX_WALK_M_DEFAULT, walk_speed_mps=args.speed or C.WALK_SPEED_MPS_DEFAULT,
                  max_divert_share=C.MAX_DIVERT_SHARE_DEFAULT if args.max_divert_share is None else args.max_divert_share,
                  closed_stations=tuple(args.closed), line_pool_share=args.pool_share or C.LINE_POOL_SHARE_DEFAULT, **kw)


def _cmd(args) -> None:
    from datetime import datetime
    import numpy as np
    from atox_ml import live
    from atox_opt import config as C
    from atox_opt import detect as D
    from atox_opt import problem as P
    from atox_opt import service as SV
    from atox_opt.network import load_network

    net = load_network()
    fc = live.Forecaster.from_disk()
    now = datetime.now(C.TZ)
    if args.cmd == "inputs":
        params = _params(args)
        ev = P.effective_event(net, args.event)
        scenario = "demo" if ev["role"] == "demo" else "historical"
        wf = fc.forecast_window(ev["event_date"], 0, 96, scenario)
        pr = P.build_event_problem(net, wf, ev, params)
        src = pr.sources[0]
        print(f"{ev['name']} at {ev['venue']} on {ev['event_date']} (scenario {scenario}); walking limit {params.max_walk_m:,.0f} m at "
              f"{params.walk_speed_mps} m/s. {C.OSM_CREDIT}")
        print(f"\nCandidate stations (home = {src.home}):")
        print(f"{'station':8} {'name':24} {'walk m':>7} {'walk min':>8} {'extra walk':>10} {'extra ride':>10}  basis      capacity/15min")
        for c in src.candidates:
            j = pr.pos(c.station_id)
            print(f"{c.station_id:8} {net.names[c.station_id][:24]:24} {c.walk_m:7,.0f} {c.walk_min:8.1f} {c.lag_min:10.1f} "
                  f"{c.extra_ride_min:10.1f}  {c.walk.basis:10} {pr.cap[j].max():,.0f} ({pr.capacity_basis[c.station_id]})")
        print("\nExcluded:")
        for x in src.considered:
            print(f"  {x['station_id']:7} {x['name'][:24]:24} {x['excluded_because']}")
        print("\nPooled line capacity (stations sharing trains):")
        for g in pr.groups():
            print(f"  line {g.key}: stations {[pr.station_ids[i] for i in g.members]}, up to {g.cap.max():,.0f} boardings per 15 min together")
    elif args.cmd == "forecast":
        from atox_ml.window import EventOverride
        ev = P.effective_event(net, args.event, args.attendance)
        scenario = "demo" if ev["role"] == "demo" else "historical"
        end = datetime.fromisoformat(args.end_time) if args.end_time else None
        ov = EventOverride(args.event, args.attendance, end) if (args.attendance or end) else None
        wf = fc.forecast_window(ev["event_date"], 0, 96, scenario, ov)
        home = ev["nearest_station_id"]
        i = wf.pos(home)
        print(f"{ev['name']} ({scenario}), attendance {ev['attendance_filled']:,}, ends {ev['end_ts'] if not end else end:%H:%M}; "
              f"weather {wf.weather_source}; model {wf.model_version}; overrides {wf.overrides_applied or 'none'}")
        print(f"Forecast entries at {home} {net.names[home]} (baseline = normal travel, concert = the crowd that can be redirected):")
        for k, t in enumerate(wf.ts):
            if wf.entries_event[i, k] >= 1:
                print(f"  {t:%H:%M}  baseline {wf.entries_base[i, k]:6.0f}  concert {wf.entries_event[i, k]:7.0f}")
        print(f"  total concert passengers at {home}: {wf.entries_event[i].sum():,.0f}")
    elif args.cmd == "run":
        params = _params(args)
        if args.station is not None:
            at = datetime.fromisoformat(args.at) if args.at else None
            plan, problem = SV.make_station_plan(fc, net, args.station or None, at, args.scenario, params, now)
        else:
            end = datetime.fromisoformat(args.end_time) if args.end_time else None
            plan, problem = SV.make_event_plan(fc, net, args.event or 100, args.attendance, end, params)
        if args.store:
            from atox_opt import store
            plan = store.save_run(plan, problem, dict(cli=True, mode=plan["mode"]))
        if args.json:
            print(json.dumps(plan, indent=2, default=str))
        else:
            _print_plan(plan)
    elif args.cmd == "scan":
        params = _params(args, **({"threshold": args.threshold} if args.threshold else {}))
        when = datetime.fromisoformat(args.at) if args.at else D.default_at(net, args.scenario, now)
        res = D.scan(fc, net, when, args.scenario, params)
        pl = res.payload
        print(f"Scan at {pl['at']} ({pl['scenario']}), window {pl['window']['slots'][0]['label']}-{pl['window']['slots'][-1]['label']}, "
              f"threshold {pl['threshold']}: {pl['summary']}")
        for s in pl["stations"]:
            if s["status"] != "ok":
                print(f"  {s['status']:16} {s['id']:7} {s['name'][:26]:26} peak load {s['peak_load_ratio']} peak queue {s['peak_queue']} "
                      f"(capacity confidence {s['capacity_confidence']})")
        for n in pl["proposal_notes"]:
            print("  proposal note:", n)
        for plan in pl["proposals"]:
            print()
            _print_plan(plan)


def _print_plan(plan: dict) -> None:
    print(f"\n=== {plan['mode']} mode: {plan['status']} (simulation-based) ===")
    for n in plan["notes"]:
        print("note:", n)
    if plan.get("event"):
        e = plan["event"]
        print(f"event {e['event_id']}: {e['name']} at {e['venue']}, attendance {e['attendance']:,}, ends {e['end_ts'][11:16]}")
    if not plan.get("sources"):
        return
    w = plan["window"]
    print(f"window {w['slots'][0]['label']} to {w['slots'][-1]['label']} ({len(w['slots'])} slots of {w['slot_minutes']} min)")
    for src in plan["sources"]:
        s = src["source"]
        print(f"\nSource {s['kind']} {s['id']} {s['name']}: crowd {src['crowd_total']:,}, redirected {src['diverted_total']:,}")
        print(f"  {'':9} {'station':8} {'line':5} {'people':>7} {'walk m':>7} {'walk min':>8} {'wait min':>8} {'peak load':>9}")
        for r in src["routes"]:
            print(f"  {r['label']:9} {r['station']['id']:8} {r['station']['line_id']:5} {r['total_passengers']:7,} {r['walk_m']:7,.0f} "
                  f"{r['walk_min']:8.1f} {r['est_wait_min'] if r['est_wait_min'] is not None else float('nan'):8.1f} "
                  f"{r['peak_load_ratio_after']:9.2f}")
        for r in src["routes"]:
            print(f"  {r['label']}: {r['reason']}")
        for c in src["considered"]:
            print(f"  not used: {c['station_id']} {c['name']}: {c['excluded_because']}")
    k = plan["kpis"]
    b, a, rd = k["before"], k["after"], k["reduction"]
    print("\nKPIs (before -> after, reduction):")
    for label, key in (("peak queue at one station", "peak_queue"), ("peak people waiting in total", "peak_total_queue"),
                       ("average wait of the crowd (min)", "crowd_avg_wait_min"),
                       ("average total delay incl. walk/ride (min)", "crowd_avg_total_delay_min"),
                       ("busiest load ratio", "max_load_ratio"), ("queue / safe occupancy (above 1 = unsafe)", "peak_occupancy_ratio"),
                       ("queue clears at", "clears_at_label")):
        red = {"peak_queue": "peak_queue_pct", "peak_total_queue": "peak_total_queue_pct", "crowd_avg_wait_min": "crowd_avg_wait_pct",
               "crowd_avg_total_delay_min": "crowd_avg_total_delay_pct", "max_load_ratio": "max_load_ratio_pct"}.get(key)
        print(f"  {label:44} {b[key]!s:>9} -> {a[key]!s:>9}" + (f"   ({rd[red]}% lower)" if red and rd.get(red) is not None else ""))
    if plan.get("sensitivity"):
        print("\nSensitivity to the train-sharing assumption (share of a train's capacity boarders can use):")
        for x in plan["sensitivity"]:
            print(f"  {x['line_pool_share']:.1f}{' (default)' if x['is_default'] else '          '} redirected {x['diverted']:6,}  "
                  f"peak queue after {x['peak_queue_after']}  total delay {x['crowd_avg_total_delay_reduction_pct']}% lower")
    print("\nAssumptions:")
    for a_ in plan["assumptions"]:
        print(" -", a_["text"])
    print(plan["osm_credit"])


if __name__ == "__main__":
    sys.exit(main())
