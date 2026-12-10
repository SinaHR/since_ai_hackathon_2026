"""V9 — V7 + Fingrid real-time balance features (ver2: datasets 397 / 181 / 188 / 177).

Only change vs V7: the 21 features of group `realtime_v9` (features.V9_FEATS) are added to BOTH the
direction model and the price branches. Everything else (mixture, recalibration, outputs) as V7.
Delay rule: env V9_LAG (default 30 min, confirmed by the organisers at the Q&A on 2026-11-07). Outputs for a lag
other than 30 go to outputs_lag<LAG>/ (sensitivity run).
Run: python models/V9/train_predict.py val|test        V9_LAG=60 python models/V9/train_predict.py val

V7 docstring follows.
----------------------------------------------------------------------------------------------
V7 — V6 + solar-relative time and spot day-shape features (EDA round 2, R2.3 / R2.7).

Only change vs V6: 8 new leak-free features (features.V7_FEATS) added to BOTH the direction model
and the price branches: hours since sun-on / until sun-off and solar fraction of the day's max
(from the DA solar forecast of the delivery day), solar ramp, spot rank within the delivery day and
spot minus the day's max / min / mean. Recalibration, mixture and outputs identical to V6.

V6 docstring follows.
----------------------------------------------------------------------------------------------
V6 — V5 with REGIME-CONDITIONAL recalibration of the p10-p90 band.

Only change vs V5: the recalibrated levels tau'_10 / tau'_90 are learned per cell of
3 step buckets x 3 terciles of the model's own RAW band width (p90 - p10 before recalibration),
instead of per step bucket only. V5 widened calm and volatile hours alike, which over-widened calm
high-wind/high-load hours (shift stress subset: coverage 0.88, pinball worse than V4).
Width tercile edges are fixed in EUR from the calibration window (never from the forecast period,
which would use information from later origins).
Diagnostic only (not submitted): p50 read at tau'_50 = median(PIT) per cell -> MAE effect of a
median recalibration ("idea 2"), reported in side metrics.

V5 docstring follows.
----------------------------------------------------------------------------------------------
V5 — V4 + distribution recalibration of the p10-p90 band (PIT / quantile-level remapping).

Only change vs V4: after the usual fit, p10 and p90 are read from the mixture at recalibrated
levels tau' instead of 0.1 / 0.9. p50 and the spike probabilities are untouched (band effect only).
  1. calibration window = the last CAL_DAYS of origins before the training cut-off C
  2. fit all V4 components on data usable before C - CAL_DAYS, forecast the calibration window
     out-of-sample, compute PIT values u = F_mix(actual) per step bucket
  3. tau'_10 = quantile(u, 0.10), tau'_90 = quantile(u, 0.90) per bucket  (quantile recalibration;
     if the model were calibrated these would be 0.10 / 0.90)
  4. refit V4 on all data before C and forecast with tau'. Leak-free: the calibration window uses
     only origins < C and targets with fu <= C.

V4 docstring follows.
----------------------------------------------------------------------------------------------
V4 — V2 direction mixture with a hybrid feature set per component (V2 + V3 recommendation).

Changes vs V2 (mixture, components, hyper-parameters and outputs otherwise identical):
  * direction model P(up): the RAW V2 features (raw MW levels carry direction signal; V3 lost it)
  * price branches (up/down quantiles) + conditional spike classifiers: raw + normalised V3
    features together (robust to the heating-season shift, but still see absolute levels)
  * weekday 'wd' dropped everywhere (spurious in EDA §8 and V1-V3), replaced by 'weekend' flag
Not included: band calibration toward 0.80 coverage (planned as a separate version).

V2 docstring follows.
----------------------------------------------------------------------------------------------
V2 — structural direction mixture ("two-branch") model, same raw features as V1.

Idea (from EDA §1, §3, §7)
--------------------------
imbalance price  =  spot + premium,  and the premium is decided by the dominating mFRR direction:
  * up   : price = spot + premium_up, premium_up ~ +25 median, almost spot-independent
  * down : price collapses towards ~0.1 x spot (volume-weighted down prices), strongly spot-dependent
  * none : price == spot (0.2 % of quarters)
So the predictive distribution is a MIXTURE:
    F(x) = p_up * F_up(x) + p_down * F_down(x) + p_none * 1[x >= spot]

Components (LightGBM, raw V1 features, fixed hyper-parameters):
  direction : binary P(up)  (p_none = training share, p_down = rest)          -> same as V1
  up branch : quantile models of (price - spot) on rows whose TARGET direction is up
  down branch: quantile models of price on rows whose TARGET direction is down
  spikes    : p_spike_high = P(price > spot+50), p_spike_low = P(price < spot-50) under the SAME
              mixture CDF (SPIKE_SOURCE="mixture", default). Alternative/diagnostic route:
              p_up * P(high|up) + p_down * c_hd from conditional classifiers (SPIKE_SOURCE="classifier").
The conditional CDFs are piecewise linear through 11 quantile knots per branch; p10/p50/p90 are
the exact quantiles of the mixture (the p50 is the MAE-optimal median of the mixture).
All 8 outputs therefore come from one consistent probabilistic story, which is also how the
forecast is explained: "P(up)=..; if up price ≈ ..; if down price ≈ ..".

Modes: python models/V9/train_predict.py val | test   (as V1).  Writes only under models/V9/.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from features import FEATURES, GROUPS, GROUPS_RAW, V7_FEATS, V9_FEATS, LAG_MIN, HERE, ROOT, build_dataset, split  # noqa: E402

import lightgbm as lgb  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

VERSION = "V9"
N_WIDTH_BINS = 3
CAL_DAYS = 21
BUCKETS = [(1, 8), (9, 20), (21, 40)]           # step buckets for the recalibration map
OUT = HERE / ("outputs" if LAG_MIN == 30 else f"outputs_lag{LAG_MIN}")
PY = sys.executable
SEED = 0
_RAW = [f for g in GROUPS_RAW.values() for f in g]
_DROP = {"L_age_min", "wd"}
DIR_FEATS = [f for f in _RAW if f not in _DROP] + ["weekend"] + V7_FEATS + V9_FEATS   # direction model (+V7, +V9)
FEATS = DIR_FEATS + [f for f in FEATURES if f not in _DROP and f not in DIR_FEATS]  # price branches
DIR_IDX = [FEATS.index(f) for f in DIR_FEATS]
# explanation groups over the union feature space
GROUPS = {g: [f for f in dict.fromkeys(GROUPS_RAW.get(g, []) + GROUPS[g]) if f in FEATS] for g in GROUPS}
GROUPS["calendar_horizon"] = GROUPS["calendar_horizon"] + ["weekend"]
PARAMS = dict(learning_rate=0.03, num_leaves=31, min_data_in_leaf=200, feature_fraction=0.7,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=SEED,
              num_threads=8, deterministic=True, force_row_wise=True)
ROUNDS = 500
LEVELS = np.array([0.02, 0.05, 0.10, 0.20, 0.35, 0.50, 0.65, 0.80, 0.90, 0.95, 0.98])
I50 = int(np.where(LEVELS == 0.5)[0][0])
# "mixture": spike probs = P(price > spot+50) / P(price < spot-50) under the mixture CDF (default:
# one distribution behind all 8 outputs; it also scored better on validation, 0.0958 vs 0.0989).
# "classifier": p_up * P(high|up) etc. from dedicated conditional classifiers (kept as diagnostic).
SPIKE_SOURCE = "mixture"
ATTRS: dict = {}                               # SHAP arrays of the last prediction
COLS = ["forecast_origin_utc", "delivery_start_utc", "step", "p10", "p50", "p90", "p_up", "p_down",
        "p_none", "p_spike_high", "p_spike_low", "data_cutoff_utc", "top_drivers"]
FMT = "%Y-%m-%dT%H:%M:%SZ"


# ------------------------------------------------------------------------------------- fitting
def _fit(d: pd.DataFrame, target: str, obj: str, feats: list[str] | None = None, **extra) -> lgb.Booster:
    feats = feats or FEATS
    return lgb.train(dict(PARAMS, objective=obj, **extra), lgb.Dataset(d[feats], d[target]), ROUNDS)


def fit_all(train: pd.DataFrame) -> dict:
    t = train[train.y_dir.notna() & train.y.notna()].copy()
    t["y_up"] = (t.y_dir == 1).astype(float)
    up, dn = t[t.y_dir == 1], t[t.y_dir == -1]
    M = {"p_none": float((t.y_dir == 0).mean()),
         "c_hi_given_down": float(dn.y_hi.mean()), "c_lo_given_up": float(up.y_lo.mean())}
    M["dir"] = _fit(t, "y_up", "binary", feats=DIR_FEATS)
    print(f"  fitted direction on {len(t):,} rows", flush=True)
    M["up_q"] = [_fit(up, "y_prem", "quantile", alpha=a) for a in LEVELS]
    print(f"  fitted {len(LEVELS)} up-branch quantiles on {len(up):,} up rows", flush=True)
    M["dn_q"] = [_fit(dn, "y", "quantile", alpha=a) for a in LEVELS]
    print(f"  fitted {len(LEVELS)} down-branch quantiles on {len(dn):,} down rows", flush=True)
    M["hi_up"] = _fit(up, "y_hi", "binary")
    M["lo_dn"] = _fit(dn, "y_lo", "binary")
    print("  fitted conditional spike models", flush=True)
    return M


# ------------------------------------------------------------------------------------- mixture
def _knots(q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sorted quantile knots + linear tail extension -> (values (n,K+2), levels (K+2))."""
    q = np.sort(q, axis=1)
    lo = q[:, :1] - 2.0 * np.maximum(q[:, 1:2] - q[:, :1], 0.5)
    hi = q[:, -1:] + 2.0 * np.maximum(q[:, -1:] - q[:, -2:-1], 0.5)
    return np.hstack([lo, q, hi]), np.concatenate([[0.0], LEVELS, [1.0]])


def mixture(pu, pdn, pn, up_vals, dn_vals, spot, taus=None, y=None):
    """Exact quantiles of the piecewise-linear mixture CDF (row-wise).
    taus: (n, 3) per-row levels for p10/p50/p90 (default 0.1/0.5/0.9); y: optional actuals -> PIT."""
    uv, lv = _knots(up_vals)
    dv, _ = _knots(dn_vals)
    n = len(spot)
    taus = np.tile([0.1, 0.5, 0.9], (n, 1)) if taus is None else np.asarray(taus)
    out = np.empty((n, taus.shape[1]))
    pit = np.full(n, np.nan)
    cdf_hi = np.empty(n)
    cdf_lo = np.empty(n)
    for i in range(n):
        s = spot[i]
        g = np.sort(np.concatenate([uv[i], dv[i], [s - 0.01, s + 0.01, s - 50, s + 50]]))
        F = (pu[i] * np.interp(g, uv[i], lv) + pdn[i] * np.interp(g, dv[i], lv)
             + pn[i] * np.interp(g, [s - 0.01, s + 0.01], [0.0, 1.0]))
        F = np.maximum.accumulate(F)
        if y is not None and np.isfinite(y[i]):
            pit[i] = np.interp(y[i], g, F)
        for j, tau in enumerate(taus[i]):
            k = np.searchsorted(F, tau)                       # first grid point with F >= tau
            if k == 0:
                out[i, j] = g[0]
            elif k >= len(g):
                out[i, j] = g[-1]
            else:
                f0, f1 = F[k - 1], F[k]
                w = 0.0 if f1 <= f0 else (tau - f0) / (f1 - f0)
                out[i, j] = g[k - 1] + w * (g[k] - g[k - 1])
        cdf_hi[i] = 1 - np.interp(s + 50, g, F)                # P(price > spot + 50) from the mixture
        cdf_lo[i] = np.interp(s - 50, g, F)                    # P(price < spot - 50)
    return out, cdf_hi, cdf_lo, pit


def cells(steps: np.ndarray, width: np.ndarray, edges: dict) -> list[tuple]:
    """Cell id (bucket, width bin) per row; edges[bucket] = width tercile edges in EUR."""
    out = [None] * len(steps)
    for (a, b) in BUCKETS:
        m = np.where((steps >= a) & (steps <= b))[0]
        k = np.searchsorted(edges[(a, b)], width[m], side="right")
        for i, kk in zip(m, k):
            out[i] = ((a, b), int(kk))
    return out


def cell_taus(steps, width, tau_map) -> np.ndarray:
    """Per-row levels [tau10', 0.5, tau90', tau50'] (tau50' diagnostic only)."""
    cid = cells(steps, width, tau_map["edges"])
    return np.array([[tau_map["cells"][c][0], 0.5, tau_map["cells"][c][2], tau_map["cells"][c][1]] for c in cid])


def predict(M: dict, X: pd.DataFrame, tau_map: dict | None = None, with_pit: bool = False) -> pd.DataFrame:
    x = X[FEATS]
    spot = X.F_spot.to_numpy()
    pn = np.full(len(X), M["p_none"])
    pu = np.clip(M["dir"].predict(X[DIR_FEATS]), 0, 1) * (1 - pn)
    pdn = 1 - pn - pu
    up_prem = np.column_stack([m.predict(x) for m in M["up_q"]])
    up_vals = up_prem + spot[:, None]
    dn_vals = np.column_stack([m.predict(x) for m in M["dn_q"]])
    q, mix_hi, mix_lo, pit = mixture(pu, pdn, pn, up_vals, dn_vals, spot, None,
                                     X.y.to_numpy() if with_pit else None)
    out = pd.DataFrame(index=X.index)
    out["raw_width"] = q[:, 2] - q[:, 0]
    out["p10"], out["p50"], out["p90"] = q[:, 0], q[:, 1], q[:, 2]
    out["p50_medcal"] = q[:, 1]
    if tau_map:                                   # second pass at the regime-conditional levels
        taus = cell_taus(X.step.to_numpy(), out.raw_width.to_numpy(), tau_map)
        q2, _, _, _ = mixture(pu, pdn, pn, up_vals, dn_vals, spot, taus)
        out["p10"], out["p90"], out["p50_medcal"] = q2[:, 0], q2[:, 2], q2[:, 3]
        out["tau10"], out["tau90"] = taus[:, 0], taus[:, 2]
    out["p_up"], out["p_down"], out["p_none"] = pu, pdn, pn
    out["pit"] = pit
    hi_u = np.clip(M["hi_up"].predict(x), 0, 1)
    lo_d = np.clip(M["lo_dn"].predict(x), 0, 1)
    cls_hi = pu * hi_u + pdn * M["c_hi_given_down"]
    cls_lo = pdn * lo_d + pu * M["c_lo_given_up"]
    if SPIKE_SOURCE == "mixture":          # spikes read off the same mixture CDF as the quantiles
        out["p_spike_high"], out["p_spike_low"] = np.clip(mix_hi, 0, 1), np.clip(mix_lo, 0, 1)
    else:
        out["p_spike_high"], out["p_spike_low"] = cls_hi, cls_lo
    s = out.p_spike_high + out.p_spike_low
    out.loc[s > 1, ["p_spike_high", "p_spike_low"]] = out.loc[s > 1, ["p_spike_high", "p_spike_low"]].div(s[s > 1], axis=0)
    out["cls_p_spike_high"], out["cls_p_spike_low"] = cls_hi, cls_lo
    # branch detail (for the dashboard / reasoning chain) and the mixture-implied spike probs
    out["up_median"] = np.sort(up_vals, axis=1)[:, I50]
    out["down_median"] = np.sort(dn_vals, axis=1)[:, I50]
    out["p_hi_given_up"], out["p_lo_given_down"] = hi_u, lo_d
    out["mix_p_spike_high"], out["mix_p_spike_low"] = mix_hi, mix_lo
    # attribution: first-order decomposition of the mixture centre m = p*mu_up + (1-p)*mu_down
    #   dm = (mu_up - mu_down) * p(1-p) * dlogit  +  p * dmu_up  +  (1-p) * dmu_down
    c_dir = np.zeros((len(X), len(FEATS)))                 # direction SHAP mapped into union space
    c_dir[:, DIR_IDX] = M["dir"].predict(X[DIR_FEATS], pred_contrib=True)[:, :-1]
    c_up = M["up_q"][I50].predict(x, pred_contrib=True)[:, :-1]
    c_dn = M["dn_q"][I50].predict(x, pred_contrib=True)[:, :-1]
    gap = (out.up_median - out.down_median).to_numpy()[:, None]
    p = pu[:, None]
    att_dir = gap * p * (1 - p) * c_dir
    contrib = att_dir + p * c_up + (1 - p) * c_dn
    out.attrs.update(contrib=contrib, c_dir=c_dir, c_up=c_up, c_dn=c_dn)
    names = np.array(FEATS)
    td = []
    for i in range(len(X)):
        a = names[np.argsort(-np.abs(contrib[i]))[:2]]
        d = names[np.argmax(np.abs(c_dir[i]))]
        td.append(";".join([f"dir:{d}"] + [f"price:{f}" for f in a]))
    out["top_drivers"] = td
    cut = X[["last_bal_ts", "last_meas_ts", "last_ent_ts"]].max(axis=1)
    out["data_cutoff_utc"] = pd.to_datetime(cut, utc=True).dt.strftime(FMT)
    return out


# ------------------------------------------------------------------------------------- I/O
def to_submission(template: Path, X: pd.DataFrame, pred: pd.DataFrame) -> pd.DataFrame:
    tpl = pd.read_csv(template, dtype=str)[["forecast_origin_utc", "delivery_start_utc", "step"]]
    key = pd.DataFrame({"forecast_origin_utc": X.origin.dt.strftime(FMT), "step": X.step.astype(str)})
    p = pd.concat([key, pred[COLS[3:]]], axis=1)
    sub = tpl.merge(p, on=["forecast_origin_utc", "step"], how="left", validate="one_to_one")
    assert sub[["p10", "p50", "p90", "p_up"]].notna().all().all(), "template rows without a forecast"
    for c in ("p10", "p50", "p90"):
        sub[c] = sub[c].map(lambda v: f"{v:.3f}")
    for c in ("p_up", "p_down", "p_none", "p_spike_high", "p_spike_low"):
        sub[c] = sub[c].map(lambda v: f"{v:.6f}")
    return sub[COLS]


def explain_summary(M: dict, X: pd.DataFrame, pred: pd.DataFrame) -> dict:
    contrib = ATTRS["contrib"]
    shap = pd.Series(np.abs(contrib).mean(0), index=FEATS).sort_values(ascending=False)
    share = shap / shap.sum()
    gshare = {g: float(share[[f for f in fs if f in share.index]].sum()) for g, fs in GROUPS.items()}
    top1 = np.array(FEATS)[np.abs(contrib).argmax(1)]
    o = X.origin.to_numpy()
    same_o = o[1:] == o[:-1]
    stability = float(((top1[1:] == top1[:-1]) & same_o).sum() / same_o.sum())
    spot = X.F_spot.to_numpy()
    pu, pdn = pred.p_up.to_numpy(), pred.p_down.to_numpy()
    ph, pl = pred.p_spike_high.to_numpy(), pred.p_spike_low.to_numpy()
    p50, p10, p90 = pred.p50.to_numpy(), pred.p10.to_numpy(), pred.p90.to_numpy()
    incoh = {
        "p_up>0.5 but p50<spot": float(np.mean((pu > 0.5) & (p50 < spot))),
        "p_down>0.5 but p50>spot": float(np.mean((pdn > 0.5) & (p50 > spot))),
        "p_spike_high>0.5 but p90<spot+50": float(np.mean((ph > 0.5) & (p90 < spot + 50))),
        "p_spike_low>0.5 but p10>spot-50": float(np.mean((pl > 0.5) & (p10 > spot - 50))),
        "p_spike_high>p_up (spike needs up)": float(np.mean(ph > pu + 1e-9)),
        "p_spike_low>p_down (spike needs down)": float(np.mean(pl > pdn + 1e-9)),
    }
    def top(c):
        s = pd.Series(np.abs(c).mean(0), index=FEATS)
        return (s / s.sum()).sort_values(ascending=False).head(8).round(3).to_dict()
    return {
        "version": VERSION,
        "model_family": "V2 mixture; direction on raw features, price branches on raw + normalised; no weekday",
        "n_features": len(FEATS),
        "n_models": 1 + 2 * len(LEVELS) + 2,
        "p50_shap_top5_share": round(float(share.head(5).sum()), 3),
        "p50_shap_top10": share.head(10).round(3).to_dict(),
        "p50_shap_group_share": {k: round(v, 3) for k, v in sorted(gshare.items(), key=lambda kv: -kv[1])},
        "p50_calendar_weekday_share": round(float(share.get("wd", 0.0)), 3),
        "top1_driver_stability_adjacent_steps": round(stability, 3),
        "incoherence_rates": {k: round(v, 4) for k, v in incoh.items()},
        "incoherence_mean": round(float(np.mean(list(incoh.values()))), 4),
        "component_top_features": {"direction P(up)": top(ATTRS["c_dir"]),
                                   "up-branch median premium": top(ATTRS["c_up"]),
                                   "down-branch median price": top(ATTRS["c_dn"])},
        "attribution_note": "p50 attribution = first-order decomposition of the mixture centre "
                            "(direction SHAP x branch gap + branch-median SHAP weighted by P)",
        "structure_note": "outputs share one mixture distribution; spike probs bounded by direction probs",
    }


def side_metrics(X: pd.DataFrame, pred: pd.DataFrame) -> dict:
    """Own diagnostics on validation (component quality; score.py gives the official numbers)."""
    m = X.y.notna() & X.y_dir.notna()
    y, d, spot = X.y[m], X.y_dir[m], X.F_spot[m]
    P = pred[m]
    hi, lo = (y > spot + 50).astype(float), (y < spot - 50).astype(float)
    up_rows, dn_rows = d == 1, d == -1
    def pin(yv, q, a):
        e = yv - q
        return float(np.mean(np.maximum(a * e, (a - 1) * e)))
    return {
        f"spike source submitted": SPIKE_SOURCE,
        "spike Brier, conditional-classifier route": round(((P.cls_p_spike_high - hi) ** 2).mean() / 2
                                                           + ((P.cls_p_spike_low - lo) ** 2).mean() / 2, 4),
        "spike Brier, mixture-CDF route": round(((P.mix_p_spike_high - hi) ** 2).mean() / 2
                                                + ((P.mix_p_spike_low - lo) ** 2).mean() / 2, 4),
        "MAE if direction were known (oracle branch median)": round(float(np.abs(
            y - np.where(up_rows, P.up_median, P.down_median)).mean()), 2),
        "up-branch median MAE on up rows": round(float(np.abs(y[up_rows] - P.up_median[up_rows]).mean()), 2),
        "down-branch median MAE on down rows": round(float(np.abs(y[dn_rows] - P.down_median[dn_rows]).mean()), 2),
        "mean p_up vs observed up share": [round(float(P.p_up.mean()), 3), round(float(up_rows.mean()), 3)],
    }


def plot_explain(pred: pd.DataFrame, X: pd.DataFrame) -> None:
    fig, axs = plt.subplots(1, 3, figsize=(18, 6))
    for ax, (k, lab) in zip(axs, (("c_dir", "direction P(up) [log-odds]"),
                                  ("c_up", "up branch: median premium"),
                                  ("c_dn", "down branch: median price"))):
        c = ATTRS[k]
        s = pd.Series(np.abs(c).mean(0), index=FEATS).sort_values().tail(15)
        ax.barh(s.index, s.values / s.sum())
        ax.set_title(f"{VERSION} {lab}: |SHAP| share (top 15)")
        ax.tick_params(axis="y", labelsize=7)
    fig.savefig(OUT / "shap_components_val.png", bbox_inches="tight", dpi=110)
    plt.close(fig)
    # one example origin: fan chart with branch medians
    cand = X.origin[X.origin.dt.hour == 9].unique()
    o = cand[len(cand) // 3]
    sel = (X.origin == o).to_numpy()
    P, x = pred[sel], X[sel]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.fill_between(x.step, P.p10, P.p90, alpha=0.25, label="p10–p90 (mixture)")
    ax.plot(x.step, P.p50, "k-", label="p50 (mixture median)")
    ax.plot(x.step, P.up_median, "r--", lw=1, label="if up: median")
    ax.plot(x.step, P.down_median, "b--", lw=1, label="if down: median")
    if x.y.notna().any():
        ax.plot(x.step, x.y, "o", ms=3, c="grey", label="actual")
    ax2 = ax.twinx()
    ax2.plot(x.step, P.p_up, "m:", label="P(up)")
    ax2.set_ylim(0, 1)
    ax2.set_ylabel("P(up)")
    ax.set(xlabel="step", ylabel="EUR/MWh", title=f"{VERSION} example forecast, origin {o:%Y-%m-%d %H:%M} UTC")
    ax.legend(loc="upper left", fontsize=7)
    ax2.legend(loc="upper right", fontsize=7)
    fig.savefig(OUT / "example_origin_val.png", bbox_inches="tight", dpi=110)
    plt.close(fig)


def run(cmd: list[str]) -> int:
    print("$", " ".join(cmd), flush=True)
    return subprocess.run(cmd, cwd=ROOT).returncode


def main(mode: str) -> None:
    OUT.mkdir(exist_ok=True)
    ds = build_dataset()
    ds["weekend"] = (ds.wd >= 5).astype(float)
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
    # ---- 1-3: out-of-sample recalibration on the last CAL_DAYS before the cut-off --------------
    cs = lo - pd.Timedelta(days=CAL_DAYS)
    fit_cal = train[(train.origin < cs) & (train.y_fu <= cs)]
    Xcal = train[(train.origin >= cs) & train.y.notna()].reset_index(drop=True)
    print(f"  calibration: fit on {len(fit_cal):,} rows (origins < {cs}), PIT on {len(Xcal):,} rows")
    Mc = fit_all(fit_cal)
    pc = predict(Mc, Xcal, with_pit=True)
    u, st, wd_ = pc.pit.to_numpy(), Xcal.step.to_numpy(), pc.raw_width.to_numpy()
    tau_map = {"edges": {}, "cells": {}}
    cal = {"window": [str(cs), str(lo)], "rows": int(len(Xcal)), "cells": {}}
    for a, b in BUCKETS:
        mb = (st >= a) & (st <= b)
        tau_map["edges"][(a, b)] = np.quantile(wd_[mb], np.linspace(0, 1, N_WIDTH_BINS + 1)[1:-1])
    cid = cells(st, wd_, tau_map["edges"])
    cid_s = pd.Series([f"{c[0][0]}-{c[0][1]}|w{c[1]}" for c in cid])
    for c in sorted(set(cid)):
        key = f"{c[0][0]}-{c[0][1]}|w{c[1]}"
        m = (cid_s == key).to_numpy() & np.isfinite(u)
        t10, t50, t90 = (float(np.quantile(u[m], q)) for q in (0.10, 0.50, 0.90))
        tau_map["cells"][c] = (t10, t50, t90)
        cal["cells"][key] = {"n": int(m.sum()), "width_edges_eur": np.round(tau_map["edges"][c[0]], 1).tolist(),
                             "tau10": round(t10, 4), "tau90": round(t90, 4), "pit_median": round(t50, 4),
                             "raw_coverage_p10_p90": round(float(np.mean((u[m] >= 0.1) & (u[m] <= 0.9))), 4)}
    print("  recalibration map:", json.dumps({k: (v["tau10"], v["tau90"], v["raw_coverage_p10_p90"])
                                             for k, v in cal["cells"].items()}), flush=True)
    (OUT / f"calibration_{mode}.json").write_text(json.dumps(cal, indent=1))
    # ---- 4: final fit on everything before the cut-off, forecast with recalibrated levels ----
    del Mc, pc, Xcal, fit_cal                    # free memory (3 GB machine)
    import gc; gc.collect()
    M = fit_all(train)
    pred = predict(M, X, tau_map)
    global ATTRS
    ATTRS, pred.attrs = pred.attrs, {}           # keep SHAP arrays out of pandas (attrs are deep-copied)
    sub = to_submission(template, X, pred)
    sub.to_csv(sub_path, index=False, lineterminator="\n")
    detail = pd.concat([sub[["forecast_origin_utc", "step"]].reset_index(drop=True),
                        pred[["up_median", "down_median", "p_hi_given_up", "p_lo_given_down"]]
                        .reset_index(drop=True).round(4)], axis=1)
    detail.to_csv(OUT / f"branch_detail_{mode}.csv", index=False)   # for dashboard / reasoning chain
    print(f"wrote {sub_path.relative_to(ROOT)} ({len(sub):,} rows)")
    rc = run([PY, "validate_submission.py", "--backtest", str(sub_path), "--origins", str(origins_file)])
    if rc != 0:
        raise SystemExit(f"validator failed (rc={rc})")
    if mode == "val":
        run([PY, "score.py", "--submission", str(sub_path), "--actuals", "data/actuals_validation.csv",
             "--spike-margin", "50", "--output-dir", str(OUT / "score_val"),
             "--baseline-summary", "baseline_output/validation/score/score_summary.csv"])
        ex = explain_summary(M, X, pred)
        ex["model_family"] = f"V7 + Fingrid real-time balance (397/181/188/177), lag {LAG_MIN} min"
        ex["recalibration"] = cal
        mv = (X.delivery < hi).to_numpy()            # never touch targets beyond the validation period
        lean = pred.drop(columns=[]); lean.attrs = {}   # pandas deep-copies .attrs on every op
        ex["side_metrics"] = side_metrics(X[mv], lean[mv])
        m = (X.y.notna() & (X.delivery < hi)).to_numpy()
        ex["side_metrics"]["DIAG idea 2: MAE with p50 read at tau50'=median(PIT) (not submitted)"] = round(
            float(np.abs(X.y[m] - lean.p50_medcal[m]).mean()), 3)
        ex["side_metrics"]["MAE submitted p50"] = round(float(np.abs(X.y[m] - lean.p50[m]).mean()), 3)
        (OUT / "explain_summary.json").write_text(json.dumps(ex, indent=1))
        plot_explain(pred, X)
        print(json.dumps(ex, indent=1))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "val")
