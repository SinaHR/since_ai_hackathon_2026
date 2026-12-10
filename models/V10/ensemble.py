"""V10 (SUBMITTED; 30-min Fingrid delay confirmed at the Q&A on 2026-11-07) — equal-weight
ensemble of V7 and V9.

No new model: V10 averages the already-built forecasts of V7 and V9 row by row
(EDA round 5, R5.1 / R5.7):
  * p10, p50, p90 : mean of the two (both inputs are ordered, so the mean stays ordered)
  * p_up / p_down / p_none : mean, renormalised to sum exactly 1
  * p_spike_high / p_spike_low : mean (sum <= 1 holds because it holds for both inputs)
  * data_cutoff_utc : the later of the two (V9 uses real-time data); top_drivers : union of both members' drivers (semicolon-separated)
The V9 member is selected by the delay rule: --lag 30 -> models/V9/outputs/, --lag 60 ->
models/V9/outputs_lag60/. The organisers confirmed lag 30 (Q&A, 2026-11-07).
Weights are fixed at 0.5 / 0.5 (not tuned).

Run: python models/V10/ensemble.py val|test [--lag 30|60]
Writes models/V10/outputs[_lag60]/ (validation_forecast.csv + score_val/ | forecast_backtest.csv).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MODELS = HERE.parent
NUM = ["p10", "p50", "p90", "p_up", "p_down", "p_none", "p_spike_high", "p_spike_low"]
KEY = ["forecast_origin_utc", "delivery_start_utc", "step"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["val", "test"])
    ap.add_argument("--lag", type=int, default=30, choices=[30, 60])
    a = ap.parse_args()
    out = HERE / ("outputs" if a.lag == 30 else f"outputs_lag{a.lag}")
    out.mkdir(parents=True, exist_ok=True)
    v9dir = MODELS / "V9" / ("outputs" if a.lag == 30 else f"outputs_lag{a.lag}")
    fname = "validation_forecast.csv" if a.mode == "val" else "forecast_backtest.csv"
    A = pd.read_csv(MODELS / "V7/outputs" / fname)
    B = pd.read_csv(v9dir / fname)
    assert len(A) == len(B) and (A[KEY].astype(str).to_numpy() == B[KEY].astype(str).to_numpy()).all(), \
        "V7 and V9 rows are not aligned"
    E = A[KEY].copy()
    for c in NUM:
        E[c] = (A[c].to_numpy() + B[c].to_numpy()) / 2
    s = E[["p_up", "p_down", "p_none"]].sum(axis=1)
    for c in ("p_up", "p_down", "p_none"):
        E[c] = E[c] / s
    # guard the format invariants explicitly
    E["p50"] = np.clip(E.p50, E.p10, E.p90)
    tot = E.p_spike_high + E.p_spike_low
    over = tot > 1
    E.loc[over, ["p_spike_high", "p_spike_low"]] = E.loc[over, ["p_spike_high", "p_spike_low"]].div(tot[over], axis=0)
    E["data_cutoff_utc"] = np.maximum(pd.to_datetime(A.data_cutoff_utc, utc=True),
                                      pd.to_datetime(B.data_cutoff_utc, utc=True)).dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    # README 5.1: "semicolon-separated names of the main drivers" -> union of both members' drivers,
    # V9 first, duplicates removed, order kept (no other separators)
    E["top_drivers"] = [";".join(dict.fromkeys([d for d in f"{b};{a}".split(";") if d and d != "nan"]))
                        for a, b in zip(A.top_drivers.astype(str), B.top_drivers.astype(str))]
    for c in ("p10", "p50", "p90"):
        E[c] = E[c].round(3)
    for c in ("p_up", "p_down", "p_none", "p_spike_high", "p_spike_low"):
        E[c] = E[c].round(6)
    # rounding can break sum == 1 by 1e-6: put the residual on the largest class
    r = 1 - E[["p_up", "p_down", "p_none"]].sum(axis=1)
    big = E[["p_up", "p_down", "p_none"]].idxmax(axis=1)
    for c in ("p_up", "p_down", "p_none"):
        E.loc[big == c, c] = (E.loc[big == c, c] + r[big == c]).round(6)
    path = out / fname
    # fixed-point text (README 2.2: decimal point; no scientific notation such as 1e-05)
    for c in ("p10", "p50", "p90"):
        E[c] = E[c].map(lambda x: f"{x:.3f}")
    for c in ("p_up", "p_down", "p_none", "p_spike_high", "p_spike_low"):
        E[c] = E[c].map(lambda x: f"{x:.6f}")
    E.to_csv(path, index=False, lineterminator="\n")
    print(f"wrote {path.relative_to(ROOT)} ({len(E):,} rows), members V7 + {v9dir.relative_to(ROOT)}")
    origins = ROOT / ("baseline_output/validation/forecast_origins.csv" if a.mode == "val" else "forecast_origins.csv")
    rc = subprocess.run([sys.executable, "validate_submission.py", "--backtest", str(path), "--origins", str(origins)],
                        cwd=ROOT).returncode
    if rc != 0:
        raise SystemExit(f"validator failed (rc={rc})")
    if a.mode == "val":
        subprocess.run([sys.executable, "score.py", "--submission", str(path), "--actuals", "data/actuals_validation.csv",
                        "--spike-margin", "50", "--output-dir", str(out / "score_val"),
                        "--baseline-summary", "baseline_output/validation/score/score_summary.csv"], cwd=ROOT, check=True)
        e7 = json.loads((MODELS / "V7/outputs/explain_summary.json").read_text())
        e9 = json.loads((v9dir / "explain_summary.json").read_text())
        ex = {"version": "V10", "status": ("FLAGSHIP, submitted (30-min delay and corrected data allowed by organisers 2026-11-07)" if a.lag == 30
                         else "sensitivity variant (not submitted)"),
              "model_family": f"equal-weight ensemble of V7 and V9 (lag {a.lag}); no new fit",
              "n_features": e9.get("n_features"), "n_models": (e7.get("n_models") or 0) + (e9.get("n_models") or 0),
              "explanation_note": "drivers = union of the two members' drivers (top_drivers column, semicolon-separated); "
                                  "the ensemble adds no new driver",
              "members": {"V7": {k: e7.get(k) for k in ("p50_shap_top10", "incoherence_mean")},
                          "V9": {k: e9.get(k) for k in ("p50_shap_top10", "incoherence_mean")}}}
        (out / "explain_summary.json").write_text(json.dumps(ex, indent=1))


if __name__ == "__main__":
    main()
