"""Quick facts about the challenge data (reproduces the numbers in CLAUDE.md).

AUDIT 2026-11-07: all target statistics are restricted to the training period (targets usable
before 2026-10-04T21:00Z); no test-period target values are looked at.

Run from the starter package root:   python eda/00_quick_facts.py
Prints only aggregates: never rows of spot_nordpool.csv (Nord Pool licence).
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
TRAIN_END = pd.Timestamp("2026-10-04T21:00:00Z")   # first test origin = training cut-off


def read_long(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path, dtype={"dataset_id": str})
    for col in ("timestamp_utc", "first_usable_origin_utc"):
        df[col] = pd.to_datetime(df[col], utc=True)
    return df


try:
    inputs = read_long(DATA / "inputs.parquet")
except ImportError:                                  # no pyarrow -> use the CSV copy
    inputs = read_long(DATA / "inputs.csv")
spot = read_long(DATA / "spot_nordpool.csv")
print(f"inputs: {len(inputs)} rows, {inputs.series_id.nunique()} series")

# 1. Publication lag per series
lag = (inputs.first_usable_origin_utc - inputs.timestamp_utc).dt.total_seconds() / 60
lag_tbl = lag.groupby(inputs.series_id).agg(["min", "max"]).astype(int)
lag_tbl.columns = ["lag_min_minutes", "lag_max_minutes"]
print("\nPublication lag (first_usable_origin - timestamp), minutes:\n", lag_tbl.to_string())

# 2. Wide table for descriptive stats only, NOT for features. AUDIT 2026-11-07: target statistics
#    (imbalance price, direction, spikes) use ONLY quarters whose target was usable before the
#    training cut-off; the test period is described by input series only (no test-period targets).
wide = inputs.pivot(index="timestamp_utc", columns="series_id", values="value")
wide["spot"] = spot.set_index("timestamp_utc")["value"]
fu_imb = inputs[inputs.series_id == "fi_imbalance_price"].set_index("timestamp_utc").first_usable_origin_utc
train = wide[(fu_imb.reindex(wide.index) <= TRAIN_END).to_numpy()]
imb = train["fi_imbalance_price"]
print(f"\nImbalance price distribution, training quarters only ({imb.index.min()} .. {imb.index.max()}):")
print(imb.describe(percentiles=[.01, .05, .1, .5, .9, .95, .99]).round(1).to_string())

prem_t = train.fi_imbalance_price - train.spot
shares = train.fi_mfrr_direction.value_counts(normalize=True).round(3).to_dict()
print(f"\n[train] direction shares {shares} | spike high {(prem_t > 50).mean():.3f} "
      f"low {(prem_t < -50).mean():.3f} | mean imbalance {train.fi_imbalance_price.mean():.1f}")
test_in = wide[wide.index >= TRAIN_END]
print(f"[test period, INPUTS only] mean DA consumption fc {test_in.fi_consumption_fc_da.mean():.0f} MW | "
      f"mean DA wind fc {test_in.fi_wind_fc_da.mean():.0f} MW | mean spot {test_in.spot.mean():.1f}")

wide = train
prem = imb - wide.spot
print("\n(imbalance - spot) by direction:")
print(pd.DataFrame({"dir": wide.fi_mfrr_direction, "prem": prem})
      .groupby("dir")["prem"].describe(percentiles=[.1, .5, .9]).round(1).to_string())

# 3. Persistence
d = wide.fi_mfrr_direction
for k in (1, 4, 5, 8, 20, 40):
    print(f"k={k:>2}: P(same direction) {(d == d.shift(k)).mean():.3f} | imbalance autocorr {imb.autocorr(k):.3f}")

# 4. Is spot known for the whole horizon at every test origin?
origins = pd.to_datetime(pd.read_csv(ROOT / "forecast_origins.csv").forecast_origin_utc, utc=True)
fu = spot.set_index("timestamp_utc")["first_usable_origin_utc"]
offsets = pd.to_timedelta(np.arange(40) * 15, unit="min")
bad = sum((fu.reindex(o + offsets) > o).any() for o in origins)
print(f"\nTest origins where spot is NOT known for all 40 steps: {bad} of {len(origins)}")
