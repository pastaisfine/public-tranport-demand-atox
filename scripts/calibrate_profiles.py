"""Calibrate config.TIDAL_GAIN against real KTM Komuter hourly data.

Run after `uv run atox-data build` (needs data/out/*.parquet and the cached Komuter file):
    uv run python scripts/calibrate_profiles.py

Targets (weekday, non-event days):
City-centre stations (centrality >= 0.8) and suburban stations (centrality <= 0.2) should reproduce
the 06:00-10:00 / 17:00-20:00 tap-in shares of real KTM Komuter hourly OD for central and
non-central origins (data.gov.my komuter_2026). The gain with the smallest error is chosen; gains
beyond the point where the error stops falling by more than MIN_GAIN_STEP are not taken.

Uses expected values (no sampling): station slot demand = sum over pairs of daily total x profile.
"""

from __future__ import annotations

import numpy as np
import polars as pl

from atox_data import config
from atox_data.transform import profiles as prof
from atox_data.transform.synth import DEFAULT_MASK

GAINS = (1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 20.0)
MIN_GAIN_STEP = 0.005
AM = slice(config.slot_of_minute(6 * 60), config.slot_of_minute(10 * 60))
PM = slice(config.slot_of_minute(17 * 60), config.slot_of_minute(20 * 60))


def shares(p: np.ndarray) -> tuple[float, float]:
    return float(p[AM].sum() / p.sum()), float(p[PM].sum() / p.sum())


def komuter_targets() -> dict[str, tuple[float, float]]:
    df = pl.read_parquet(config.RAW_DIR / "komuter_2026.parquet").with_columns(
        pl.col("date").cast(pl.Date), pl.col("time").str.slice(0, 2).cast(pl.Int8).alias("h"))
    wd = df.filter(pl.col("date").dt.weekday() <= 5)
    out = {}
    for name, f in (("central", pl.col("origin").is_in(prof.KOMUTER_CENTRAL)),
                    ("suburban", ~pl.col("origin").is_in(prof.KOMUTER_CENTRAL))):
        g = wd.filter(f).group_by("h").agg(pl.sum("ridership"))
        hourly = np.zeros(24); hourly[g["h"].to_numpy()] = g["ridership"].to_numpy()
        out[name] = shares(prof._hourly_to_slots(hourly / hourly.sum()))
    return out


def main() -> None:
    D = config.OUT_DIR
    st = pl.read_parquet(D / "stations.parquet")
    cal = pl.read_parquet(D / "calendar.parquet").select(pl.col("cal_date").alias("service_date"), "day_type")
    ev = pl.read_parquet(D / "od_flows_15min.parquet").filter(pl.col("component") == "event")
    event_dates = set(ev["service_date"].unique().to_list())
    od = pl.read_parquet(D / "od_flows.parquet").filter(~pl.col("service_date").is_in(list(event_dates)))
    od = od.join(cal, on="service_date")
    cap = pl.read_parquet(D / "station_capacity.parquet")
    passings = cap.filter(pl.col("services_15min") > 0).select("day_type", "station_id", "slot", "services_15min")
    dtype = "weekday"
    rail = st.filter(pl.col("in_demand_scope"), pl.col("mode") != "bus")
    ids = rail["station_id"].to_list()
    cent = dict(zip(st["station_id"], st["centrality"]))
    masks = prof.service_masks(ids, passings)
    holidays = set(pl.read_parquet(D / "calendar.parquet").filter(pl.col("is_holiday"))["cal_date"])
    profiles = prof.komuter_profiles(holidays)
    targets = komuter_targets()
    central = set(rail.filter(pl.col("centrality") >= 0.8)["station_id"])
    suburban = set(rail.filter(pl.col("centrality") <= 0.2)["station_id"])
    print("Komuter targets (06-10, 17-20):", {k: tuple(round(x * 100, 1) for x in v) for k, v in targets.items()})

    a = od.filter(pl.col("day_type") == dtype).group_by("origin_id", "dest_id").agg(
        pl.col("ridership").mean().alias("mean"))
    o, d = a["origin_id"].to_list(), a["dest_id"].to_list()
    mask = np.stack([masks[dtype].get(x, DEFAULT_MASK) for x in o])
    idx = {s: i for i, s in enumerate(ids)}
    oi = np.array([idx.get(x, len(ids)) for x in o])
    results = []
    for gain in GAINS:
        p = prof.pair_profiles(dtype, np.array([cent[x] for x in o]), np.array([cent[x] for x in d]),
                               profiles, gain) * mask
        p = p / np.maximum(p.sum(axis=1, keepdims=True), 1e-12)
        m = np.zeros((len(ids) + 1, 96))
        np.add.at(m, oi, p * a["mean"].to_numpy()[:, None])
        sc = shares(sum(m[idx[s]] for s in central))
        ss = shares(sum(m[idx[s]] for s in suburban))
        err = sum((x - y) ** 2 for x, y in zip(sc + ss, targets["central"] + targets["suburban"])) ** 0.5
        results.append(dict(gain=gain, central_am=sc[0], central_pm=sc[1], suburban_am=ss[0],
                            suburban_pm=ss[1], err=err))
    r = pl.DataFrame(results)
    with pl.Config(tbl_rows=60, tbl_width_chars=200, float_precision=3):
        print(r)
    best = results[0]
    for prev, cur in zip(results, results[1:]):
        if prev["err"] - cur["err"] < MIN_GAIN_STEP:
            break
        best = cur
    print(f"Chosen: TIDAL_GAIN = {best['gain']} (central {best['central_am']:.1%}/{best['central_pm']:.1%}, "
          f"suburban {best['suburban_am']:.1%}/{best['suburban_pm']:.1%})")


if __name__ == "__main__":
    main()
