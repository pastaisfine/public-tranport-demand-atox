"""atox-data command line: build | migrate | load | validate | run-all | db-size."""

from __future__ import annotations

import argparse
import json
import logging
import sys


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="atox-data", description="PRD 4.1 data engineering layer")
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="extract + transform into data/out/*.parquet")
    b.add_argument("--refresh", action="store_true", help="re-download source files")
    sub.add_parser("migrate", help="apply db/migrations/*.sql (needs DATABASE_URL in .env)")
    ld = sub.add_parser("load", help="COPY data/out into PostgreSQL (needs DATABASE_URL in .env)")
    ld.add_argument("--force", action="store_true", help="also truncate downstream-layer tables")
    sub.add_parser("validate", help="print the PRD validation report")
    ra = sub.add_parser("run-all", help="build, migrate, load and validate")
    ra.add_argument("--refresh", action="store_true")
    ra.add_argument("--force", action="store_true")
    sub.add_parser("db-size", help="print database size")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)

    if args.cmd in ("build", "run-all"):
        from atox_data.build import build
        meta = build(force_download=args.refresh)
        print(json.dumps({k: meta[k] for k in ("seconds", "window", "rail_share_calibration")}, indent=2, default=str))
    if args.cmd in ("migrate", "run-all"):
        from atox_data.load.db import migrate
        print("applied migrations:", migrate() or "none (up to date)")
    if args.cmd in ("load", "run-all"):
        from atox_data.load.db import load_all
        print(json.dumps(load_all(force=args.force), indent=2))
    if args.cmd in ("validate", "run-all"):
        from atox_data import validate
        from atox_data.load.db import connect
        with connect() as conn:
            return 0 if validate.run(conn) else 1
    if args.cmd == "db-size":
        from atox_data.load.db import connect, db_size_mb
        with connect() as conn:
            print(f"{db_size_mb(conn):.1f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
