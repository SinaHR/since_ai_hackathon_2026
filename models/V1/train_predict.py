"""V1 — raw features, no normalisation: one LightGBM model per output.

Idea
----
Use the leak-free origin x step dataset (features.py) exactly as built, raw MW / EUR levels,
no normalisation, no regime weighting, no structural decomposition. One global model per output
(step is a feature):
  p10 / p50 / p90  : LightGBM quantile regression of the imbalance price (alpha 0.1/0.5/0.9)
  p_up             : LightGBM binary up vs not-up; p_none = training share, p_down = rest
  p_spike_high/low : two LightGBM binary classifiers
Post-processing: quantiles sorted (no crossing), probabilities clipped, spike sum <= 1.
Fixed hyper-parameters (no tuning on validation), fixed seed.

Modes
-----
  python models/V1/train_predict.py val    # fit on data usable < 2026-09-06T21:00Z, forecast the
                                           # validation period, validate + score with score.py
  python models/V1/train_predict.py test   # fit on data usable < 2026-10-04T21:00Z, write
                                           # outputs/forecast_backtest.csv and validate it
Reads only (never writes) the starter package files; everything is written under models/V1/.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from features import FEATURES, GROUPS, HERE, ROOT, build_dataset, split  # noqa: E402

import lightgbm as lgb  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

VERSION = "V1"
OUT = HERE / "outputs"
PY = sys.executable
SEED = 0
FEATS = [f for f in FEATURES if f != "L_age_min"]          # constant 75 min -> no information
PARAMS = dict(learning_rate=0.03, num_leaves=31, min_data_in_leaf=200, feature_fraction=0.7,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=SEED,
              num_threads=8, deterministic=True, force_row_wise=True)
ROUNDS = 500
MODELS = {  # name: (target column, objective, extra params)
    "p10": ("y", "quantile", {"alpha": 0.10}),
    "p50": ("y", "quantile", {"alpha": 0.50}),
    "p90": ("y", "quantile", {"alpha": 0.90}),
    "up": ("y_up", "binary", {}),
    "spike_hi": ("y_hi", "binary", {}),
    "spike_lo": ("y_lo", "binary", {}),
}
COLS = ["forecast_origin_utc", "delivery_start_utc", "step", "p10", "p50", "p90", "p_up", "p_down",
        "p_none", "p_spike_high", "p_spike_low", "data_cutoff_utc", "top_drivers"]
FMT = "%Y-%m-%dT%H:%M:%SZ"


def fit_all(train: pd.DataFrame) -> tuple[dict, float]:
    train = train.assign(y_up=(train.y_dir == 1).astype(float).where(train.y_dir.notna()))
    models = {}
    for name, (target, obj, extra) in MODELS.items():
        d = train[train[target].notna()]
        models[name] = lgb.train(dict(PARAMS, objective=obj, **extra), lgb.Dataset(d[FEATS], d[target]), ROUNDS)
        print(f"  fitted {name:9s} on {len(d):,} rows", flush=True)
    p_none = float((train.y_dir == 0).mean())
    return models, p_none


def predict(models: dict, p_none: float, X: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=X.index)
    q = np.sort(np.column_stack([models[k].predict(X[FEATS]) for k in ("p10", "p50", "p90")]), axis=1)
    out["p10"], out["p50"], out["p90"] = q[:, 0], q[:, 1], q[:, 2]
    pu = np.clip(models["up"].predict(X[FEATS]), 0, 1)
    out["p_none"] = p_none
    out["p_up"] = pu * (1 - p_none)
    out["p_down"] = 1 - p_none - out.p_up
    hi = np.clip(models["spike_hi"].predict(X[FEATS]), 0, 1)
    lo = np.clip(models["spike_lo"].predict(X[FEATS]), 0, 1)
    s = hi + lo
    scale = np.where(s > 1, 1 / s, 1.0)
    out["p_spike_high"], out["p_spike_low"] = hi * scale, lo * scale
    # explanation: top-3 |SHAP| features of the p50 model per row
    contrib = models["p50"].predict(X[FEATS], pred_contrib=True)[:, :-1]
    top = np.argsort(-np.abs(contrib), axis=1)[:, :3]
    names = np.array(FEATS)
    out["top_drivers"] = [";".join(names[r]) for r in top]
    out.attrs["contrib"] = contrib
    # latest observation timestamp used (lagged sources); future-known DA data is excluded by design
    cut = X[["last_bal_ts", "last_meas_ts", "last_ent_ts"]].max(axis=1)
    out["data_cutoff_utc"] = pd.to_datetime(cut, utc=True).dt.strftime(FMT)
    return out


def to_submission(template: Path, ds: pd.DataFrame, pred: pd.DataFrame) -> pd.DataFrame:
    tpl = pd.read_csv(template, dtype=str)[["forecast_origin_utc", "delivery_start_utc", "step"]]
    key = ds[["origin", "step"]].assign(forecast_origin_utc=ds.origin.dt.strftime(FMT), step=ds.step.astype(str))
    p = pd.concat([key[["forecast_origin_utc", "step"]], pred.drop(columns=[], errors="ignore")], axis=1)
    sub = tpl.merge(p, on=["forecast_origin_utc", "step"], how="left", validate="one_to_one")
    assert sub[["p10", "p50", "p90", "p_up"]].notna().all().all(), "template rows without a forecast"
    for c in ("p10", "p50", "p90"):
        sub[c] = sub[c].map(lambda v: f"{v:.3f}")
    for c in ("p_up", "p_down", "p_none", "p_spike_high", "p_spike_low"):
        sub[c] = sub[c].map(lambda v: f"{v:.6f}")
    return sub[COLS]


def explain_summary(models: dict, X: pd.DataFrame, pred: pd.DataFrame, spot: np.ndarray) -> dict:
    """Explainability indicators used for the cross-version comparison (models/compare.py)."""
    contrib = pred.attrs["contrib"]
    shap = pd.Series(np.abs(contrib).mean(0), index=FEATS).sort_values(ascending=False)
    share = shap / shap.sum()
    gshare = {g: float(share[[f for f in fs if f in share.index]].sum()) for g, fs in GROUPS.items()}
    top1 = pd.Series(np.array(FEATS)[np.abs(contrib).argmax(1)], index=X.index)
    o = X.origin.to_numpy()
    same = (top1.to_numpy()[1:] == top1.to_numpy()[:-1]) & (o[1:] == o[:-1])
    stability = float(same.sum() / (o[1:] == o[:-1]).sum())
    # output coherence: do the 8 outputs tell one consistent story?
    pu, ph, pl = pred.p_up.to_numpy(), pred.p_spike_high.to_numpy(), pred.p_spike_low.to_numpy()
    p50, p10, p90 = pred.p50.to_numpy(), pred.p10.to_numpy(), pred.p90.to_numpy()
    incoh = {
        "p_up>0.5 but p50<spot": float(np.mean((pu > 0.5) & (p50 < spot))),
        "p_down>0.5 but p50>spot": float(np.mean((pred.p_down.to_numpy() > 0.5) & (p50 > spot))),
        "p_spike_high>0.5 but p90<spot+50": float(np.mean((ph > 0.5) & (p90 < spot + 50))),
        "p_spike_low>0.5 but p10>spot-50": float(np.mean((pl > 0.5) & (p10 > spot - 50))),
        "p_spike_high>p_up (spike needs up)": float(np.mean(ph > pu + 1e-9)),
        "p_spike_low>p_down (spike needs down)": float(np.mean(pl > pred.p_down.to_numpy() + 1e-9)),
    }
    return {
        "version": VERSION,
        "model_family": "LightGBM, 6 independent global models (3 quantile + 3 binary)",
        "n_features": len(FEATS),
        "n_models": len(models),
        "p50_shap_top5_share": round(float(share.head(5).sum()), 3),
        "p50_shap_top10": share.head(10).round(3).to_dict(),
        "p50_shap_group_share": {k: round(v, 3) for k, v in sorted(gshare.items(), key=lambda kv: -kv[1])},
        "p50_calendar_weekday_share": round(float(share.get("wd", 0.0)), 3),
        "top1_driver_stability_adjacent_steps": round(stability, 3),
        "incoherence_rates": {k: round(v, 4) for k, v in incoh.items()},
        "incoherence_mean": round(float(np.mean(list(incoh.values()))), 4),
        "structure_note": "black-box trees; outputs are not constrained to be mutually consistent",
    }


def plot_global(models: dict, X: pd.DataFrame, name: str) -> None:
    fig, axs = plt.subplots(1, 4, figsize=(20, 6.5))
    for ax, k in zip(axs, ("p50", "up", "spike_hi", "spike_lo")):
        c = models[k].predict(X[FEATS].sample(min(6000, len(X)), random_state=SEED), pred_contrib=True)[:, :-1]
        s = pd.Series(np.abs(c).mean(0), index=FEATS).sort_values().tail(15)
        ax.barh(s.index, s.values / s.sum())
        ax.set_title(f"{VERSION} {k}: mean |SHAP| share (top 15)")
        ax.tick_params(axis="y", labelsize=7)
    fig.savefig(OUT / name, bbox_inches="tight", dpi=110)
    plt.close(fig)


def run(cmd: list[str]) -> int:
    print("$", " ".join(cmd), flush=True)
    return subprocess.run(cmd, cwd=ROOT).returncode


def main(mode: str) -> None:
    OUT.mkdir(exist_ok=True)
    ds = build_dataset()
    if mode == "val":
        train = split(ds, "train_for_val")
        template = ROOT / "baseline_output/validation/sample_submission.csv"
        origins_file = ROOT / "baseline_output/validation/forecast_origins.csv"
        lo, hi = pd.Timestamp("2026-09-06T21:00:00Z"), pd.Timestamp("2026-10-04T21:00:00Z")
        sub_path = OUT / "validation_forecast.csv"
    else:
        train = split(ds, "train_full")
        template = ROOT / "sample_submission.csv"
        origins_file = ROOT / "forecast_origins.csv"
        lo, hi = pd.Timestamp("2026-10-04T21:00:00Z"), pd.Timestamp("2026-11-01T22:00:00Z")
        sub_path = OUT / "forecast_backtest.csv"
    X = ds[(ds.origin >= lo) & (ds.origin < hi)].reset_index(drop=True)
    assert train.origin.max() < lo and train.y_fu.max() <= lo, "training data leaks past the origin cut-off"
    print(f"[{VERSION} {mode}] train rows {len(train):,} (origins < {lo}), forecast rows {len(X):,}")
    models, p_none = fit_all(train)
    pred = predict(models, p_none, X)
    sub = to_submission(template, X, pred)
    sub.to_csv(sub_path, index=False, lineterminator="\n")
    print(f"wrote {sub_path.relative_to(ROOT)} ({len(sub):,} rows)")
    rc = run([PY, "validate_submission.py", "--backtest", str(sub_path), "--origins", str(origins_file)])
    if rc != 0:
        raise SystemExit(f"validator failed (rc={rc})")
    if mode == "val":
        rc = run([PY, "score.py", "--submission", str(sub_path), "--actuals", "data/actuals_validation.csv",
                  "--spike-margin", "50", "--output-dir", str(OUT / "score_val"),
                  "--baseline-summary", "baseline_output/validation/score/score_summary.csv"])
        ex = explain_summary(models, X, pred, X.F_spot.to_numpy())
        (OUT / "explain_summary.json").write_text(json.dumps(ex, indent=1))
        plot_global(models, X, "shap_global_val.png")
        print(json.dumps(ex, indent=1))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "val")
