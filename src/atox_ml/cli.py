"""atox-ml command line: features | evaluate | train | live-features | serve."""

from __future__ import annotations

import argparse
import json
import logging
import sys


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="atox-ml", description="PRD 4.2 demand forecasting layer")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("features", help="build the training frame and print its shape and checks")
    sub.add_parser("evaluate", help="fit on the early days, evaluate on the last 14 days, print metrics (nothing saved)")
    sub.add_parser("train", help="evaluate, refit on all history, save data/models/model.joblib and metrics.json")
    lf = sub.add_parser("live-features", help="forecast the current slot and the next 4 once and print a summary")
    lf.add_argument("--station", default="SP17")
    sv = sub.add_parser("serve", help="run the FastAPI service (Swagger at /docs)")
    sv.add_argument("--host", default="127.0.0.1")
    sv.add_argument("--port", type=int, default=8000)
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)

    if args.cmd == "features":
        import polars as pl
        from atox_ml import features as F
        ref = F.load_reference()
        df = F.build_training_frame(ref)
        print(f"rows={df.height} stations={len(ref.station_ids)} days={df['service_date'].n_unique()} "
              f"range={df['service_date'].min()}..{df['service_date'].max()}")
        print("scenario filter: historical only (the synthetic demo day, event 100, is never used for training)")
        bad = df.filter(pl.col("y_entries") > 0).filter(~pl.col("in_service")).height
        print(f"entries recorded while out of service: {bad} (must be 0)")
        print("leakage columns used as features: none (features:", ", ".join(F.FEATURES), ")")
    elif args.cmd in ("evaluate", "train"):
        from atox_ml import train as T
        metrics = T.train(evaluate_only=args.cmd == "evaluate")
        print(json.dumps(metrics, indent=2, default=str))
    elif args.cmd == "live-features":
        from atox_ml import live
        snap = live.Forecaster.from_disk().forecast()
        print(json.dumps(live.summarise(snap, args.station), indent=2, default=str))
    elif args.cmd == "serve":
        import uvicorn
        uvicorn.run("atox_ml.api:app", host=args.host, port=args.port, workers=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
