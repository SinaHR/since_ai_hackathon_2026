"""Compare model versions (models/V*/) on the company's figures of merit and on explainability.

Reads, per version:  models/V<n>/outputs/score_val/score_summary.csv   (from score.py)
                     models/V<n>/outputs/explain_summary.json          (written by the version)
plus the official baseline baseline_output/validation/score/score_summary.csv.

Points use the challenge formula with the best version standing in for "best team":
  points = weight * clip((B - T) / (B - best), 0, 1),  weights 30/20/20/10 (Level 1 = 80)
So points are RELATIVE to the versions compared, exactly as in the real ranking.
Writes models/comparison.md and models/comparison.csv.  Run: python models/compare.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
METRICS = {  # metric: (score_summary column, weight)
    "MAE p50": ("mae_p50", 30),
    "pinball p10/p90": ("calibration_pinball_mean", 20),
    "spike Brier": ("brier_spike_mean", 20),
    "direction Brier": ("brier_direction", 10),
}
INFO = {"coverage p10-p90": "coverage_p10_p90", "spike-high Brier": "brier_spike_high",
        "spike-low Brier": "brier_spike_low"}


def load() -> tuple[pd.DataFrame, dict]:
    rows, explain = {}, {}
    b = pd.read_csv(ROOT / "baseline_output/validation/score/score_summary.csv").iloc[0]
    rows["baseline"] = b
    for d in sorted(HERE.glob("V*")):
        s = d / "outputs/score_val/score_summary.csv"
        if s.exists():
            rows[d.name] = pd.read_csv(s).iloc[0]
        e = d / "outputs/explain_summary.json"
        if e.exists():
            explain[d.name] = json.loads(e.read_text())
    return pd.DataFrame(rows).T, explain


VAL_START = pd.Timestamp("2026-09-06T21:00:00Z")


def stress_table() -> tuple[pd.DataFrame, str]:
    """Metrics on 'shifted' validation rows: delivery quarters whose raw DA wind or consumption
    forecast exceeds the 95th percentile of the training period (deliveries before VAL_START, i.e.
    what a validation model was trained on). Mimics the test-period shift (EDA §5). Model-agnostic:
    uses only each version's validation_forecast.csv, the actuals and the read-only inputs."""
    inp = pd.read_parquet(ROOT / "data/inputs.parquet",
                          columns=["series_id", "timestamp_utc", "value"])
    inp = inp[inp.series_id.isin(["fi_wind_fc_da", "fi_consumption_fc_da"])]
    w = inp.pivot(index="timestamp_utc", columns="series_id", values="value")
    w.index = pd.to_datetime(w.index, utc=True)
    thr = w[w.index < VAL_START].quantile(0.95)
    act = pd.read_csv(ROOT / "data/actuals_validation.csv", usecols=["delivery_start_utc", "imbalance_price",
                                                                    "direction"])
    act["delivery_start_utc"] = pd.to_datetime(act.delivery_start_utc, utc=True)
    act = act.set_index("delivery_start_utc")
    spot = pd.read_csv(ROOT / "data/spot_nordpool.csv", usecols=["timestamp_utc", "value"])
    spot["timestamp_utc"] = pd.to_datetime(spot.timestamp_utc, utc=True)
    act["spot"] = spot.set_index("timestamp_utc")["value"].reindex(act.index)
    shifted = (w.fi_wind_fc_da > thr.fi_wind_fc_da) | (w.fi_consumption_fc_da > thr.fi_consumption_fc_da)
    files = {"baseline": ROOT / "baseline_output/validation/forecast_backtest.csv"}
    files.update({d.name: d / "outputs/validation_forecast.csv" for d in sorted(HERE.glob("V*"))
                  if (d / "outputs/validation_forecast.csv").exists()})
    rows = {}
    for name, f in files.items():
        s = pd.read_csv(f)
        s["delivery_start_utc"] = pd.to_datetime(s.delivery_start_utc, utc=True)
        s = s.join(act, on="delivery_start_utc").dropna(subset=["imbalance_price"])
        s = s[shifted.reindex(s.delivery_start_utc).fillna(False).to_numpy()]
        y, sp = s.imbalance_price, s.spot
        pin = lambda q, a: np.mean(np.maximum(a * (y - q), (a - 1) * (y - q)))  # noqa: E731
        hi, lo = (y > sp + 50).astype(float), (y < sp - 50).astype(float)
        rows[name] = {
            "rows": len(s), "MAE p50": np.abs(y - s.p50).mean(),
            "pinball p10/p90": (pin(s.p10, .1) + pin(s.p90, .9)) / 2,
            "spike Brier": (((s.p_spike_high - hi) ** 2).mean() + ((s.p_spike_low - lo) ** 2).mean()) / 2,
            "direction Brier": sum((s[f"p_{k}"] - (s.direction == k)) ** 2 for k in ("up", "down", "none")).mean(),
            "coverage p10-p90": ((y >= s.p10) & (y <= s.p90)).mean(),
        }
    note = (f"rows with DA wind > {thr.fi_wind_fc_da:,.0f} MW or DA consumption > "
            f"{thr.fi_consumption_fc_da:,.0f} MW (training-period p95)")
    return pd.DataFrame(rows).T, note


def paired_days(ref: str, n_boot: int = 4000, seed: int = 0) -> pd.DataFrame:
    """Day-level paired comparison of every version vs `ref` (EDA R2.2: errors come in episodes,
    so the effective sample is ~28 days, not 26,700 rows). Per local delivery day: mean metric
    difference (version - ref); reports the mean, a day-bootstrap 90 % CI and #days better."""
    act = pd.read_csv(ROOT / "data/actuals_validation.csv", usecols=["delivery_start_utc", "imbalance_price", "direction"])
    act["delivery_start_utc"] = pd.to_datetime(act.delivery_start_utc, utc=True)
    spot = pd.read_csv(ROOT / "data/spot_nordpool.csv", usecols=["timestamp_utc", "value"])
    spot["timestamp_utc"] = pd.to_datetime(spot.timestamp_utc, utc=True)
    act = act.set_index("delivery_start_utc")
    act["spot"] = spot.set_index("timestamp_utc")["value"].reindex(act.index)

    def per_row(f: Path) -> pd.DataFrame:
        s = pd.read_csv(f)
        s["delivery_start_utc"] = pd.to_datetime(s.delivery_start_utc, utc=True)
        s = s.join(act, on="delivery_start_utc").dropna(subset=["imbalance_price"])
        y, sp = s.imbalance_price, s.spot
        pin = lambda q, a: np.maximum(a * (y - q), (a - 1) * (y - q))  # noqa: E731
        hi, lo = (y > sp + 50).astype(float), (y < sp - 50).astype(float)
        return pd.DataFrame({
            "key": s.forecast_origin_utc + "|" + s.step.astype(str),
            "day": s.delivery_start_utc.dt.tz_convert("Europe/Helsinki").dt.date,
            "MAE p50": (y - s.p50).abs(), "pinball p10/p90": (pin(s.p10, .1) + pin(s.p90, .9)) / 2,
            "spike Brier": ((s.p_spike_high - hi) ** 2 + (s.p_spike_low - lo) ** 2) / 2,
            "direction Brier": sum((s[f"p_{k}"] - (s.direction == k)) ** 2 for k in ("up", "down", "none"))})

    vers = [d.name for d in sorted(HERE.glob("V*")) if (d / "outputs/validation_forecast.csv").exists()]
    if ref not in vers:
        return pd.DataFrame()
    R = per_row(HERE / ref / "outputs/validation_forecast.csv").set_index("key")
    rng = np.random.default_rng(seed)
    out = {}
    for v in vers:
        if v == ref:
            continue
        P = per_row(HERE / v / "outputs/validation_forecast.csv").set_index("key").reindex(R.index)
        row = {}
        for m in METRICS:
            d = (P[m] - R[m]).groupby(R.day).mean()
            boot = rng.choice(d.to_numpy(), (n_boot, len(d))).mean(1)
            lo, hi = np.quantile(boot, [0.05, 0.95])
            row[m] = f"{d.mean():+.4f} [{lo:+.4f}, {hi:+.4f}] {int((d < 0).sum())}/{len(d)}"
        out[v] = row
    return pd.DataFrame(out).T


def main() -> None:
    S, E = load()
    ST, st_note = stress_table()
    vers = [i for i in S.index if i != "baseline"]
    REF = "V7" if "V7" in vers else vers[-1]
    PD = paired_days(REF)
    T = pd.DataFrame(index=S.index)
    for name, (col, _) in {**METRICS, **{k: (v, 0) for k, v in INFO.items()}}.items():
        T[name] = S[col].astype(float)
    B = T.loc["baseline"]
    best = T.drop(index="baseline")[list(METRICS)].min()
    for name, (_, w) in METRICS.items():
        denom = B[name] - best[name]
        T[f"pts {name}"] = 0.0 if denom <= 1e-9 else w * np.clip((B[name] - T[name]) / denom, 0, 1)
        T[f"skill {name}"] = 1 - T[name] / B[name]
    T["Level-1 points (of 80)"] = T[[f"pts {m}" for m in METRICS]].sum(axis=1)
    X = pd.DataFrame({v: {
        "model family": e.get("model_family"),
        "n features": e.get("n_features"),
        "n models": e.get("n_models"),
        "p50 SHAP top-5 share": e.get("p50_shap_top5_share"),
        "weekday SHAP share (spurious)": e.get("p50_calendar_weekday_share"),
        "top-1 driver stability": e.get("top1_driver_stability_adjacent_steps"),
        "output incoherence (mean rate)": e.get("incoherence_mean"),
    } for v, e in E.items()}).T
    T.round(4).to_csv(HERE / "comparison.csv")
    fom = T[list(METRICS) + list(INFO) + ["Level-1 points (of 80)"]].round(4)
    skill = T[[f"skill {m}" for m in METRICS]].round(3)
    md = ["# Model version comparison (validation 7 Sep – 4 Oct 2026)", "",
          "Points are relative to the best version in this table (challenge formula, Level 1 only;",
          "jury criteria — reasoning chain 16 %, dashboard 20 % — are not scored here).", "",
          "## Figures of merit (lower is better, coverage target ≈ 0.80)", "", fom.to_markdown(), "",
          "## Skill vs baseline (1 − metric/baseline)", "", skill.to_markdown(), "",
          "## Shift stress test (validation rows outside the training range)", "",
          f"Same validation forecasts, restricted to {st_note}. The test period has ~50 % of its "
          "consumption and ~13 % of its wind above the training *maximum*, so this subset is the "
          "best available proxy for test-period robustness.", "",
          ST.round(4).to_markdown(), "",
          f"## Day-level paired comparison vs {REF} (is a difference real?)", "",
          "Mean of per-day differences (version − reference; negative = version better), day-bootstrap "
          "90 % CI in brackets, and number of days the version is better. Errors come in multi-hour "
          "episodes (EDA R2.2), so ~28 validation days — not 26,700 rows — is the effective sample. "
          "A CI that contains 0 means the difference is not established.", "",
          PD.to_markdown() if len(PD) else "(no reference)", "",
          "## Explainability indicators", "",
          "- *top-5 share*: concentration of p50 |SHAP| (higher = easier to explain)",
          "- *weekday share*: SHAP share on a feature shown to be spurious in EDA (lower = better)",
          "- *driver stability*: share of adjacent steps of one origin with the same top driver",
          "- *incoherence*: mean rate of mutually inconsistent outputs, e.g. p_up > 0.5 with p50 < spot "
          "(lower = better)", "",
          X.to_markdown() if len(X) else "(none yet)", ""]
    (HERE / "comparison.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
