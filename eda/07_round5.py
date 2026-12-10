"""EDA round 5 - everything we know so far: V7 vs V9 forecasts, real-time data, improvement options.

Uses only validation forecasts (deliveries < TRAIN_END), training-period targets, and INPUTS of the
test period (never test targets). Spot rows are never printed.
  A. combination options: V9 for steps <= k then V7 (k fixed a priori = 8), and the V7/V9 average
  B. reliability: Murphy decomposition of direction and spike-high Brier, calibration slope by step
  C. information decay: |Spearman| of real-time vs legacy features with the delivery direction by step
  D. test-period shift of the new real-time features (inputs only): KS train vs test
  E. spike fade discrimination (EDA 06 R4.3) for V9
  F. residual structure of V9: Spearman of errors with features (step 1-8 and 9-40)
Run: python eda/07_round5.py  -> eda/figures/07_*.png, 07_round5.json
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, spearmanr

from common import FIG, Q, ROOT, SPIKE, TRAIN_END, VAL_START, plt, savefig

sys.path.insert(0, str(ROOT / "models/V9"))
OUT: dict = {}
K_GATE = 8   # fixed a priori from the V9 step breakdown (gain ends after step 8) - not tuned


def load_val() -> pd.DataFrame:
    act = pd.read_csv(ROOT / "data/actuals_validation.csv", usecols=["delivery_start_utc", "imbalance_price", "direction"])
    sp = pd.read_csv(ROOT / "data/spot_nordpool.csv", usecols=["timestamp_utc", "value"]).rename(
        columns={"timestamp_utc": "delivery_start_utc", "value": "spot"})
    act = act.merge(sp, on="delivery_start_utc")
    fr = {}
    for v in ("V7", "V9"):
        s = pd.read_csv(ROOT / f"models/{v}/outputs/validation_forecast.csv").drop(columns=["data_cutoff_utc", "top_drivers"])
        fr[v] = s.set_index(["forecast_origin_utc", "step"])
    j = fr["V7"].join(fr["V9"].drop(columns="delivery_start_utc"), lsuffix="_7", rsuffix="_9").reset_index()
    j = j.merge(act, on="delivery_start_utc").dropna(subset=["imbalance_price"])
    j["day"] = pd.to_datetime(j.delivery_start_utc, utc=True).dt.tz_convert("Europe/Helsinki").dt.date
    return j


P_COLS = ["p10", "p50", "p90", "p_up", "p_down", "p_none", "p_spike_high", "p_spike_low"]


def losses(j: pd.DataFrame, suf: str) -> pd.DataFrame:
    y, sp = j.imbalance_price, j.spot
    pin = lambda q, a: np.maximum(a * (y - q), (a - 1) * (y - q))  # noqa: E731
    return pd.DataFrame({
        "MAE": (y - j[f"p50{suf}"]).abs(),
        "pinball": (pin(j[f"p10{suf}"], .1) + pin(j[f"p90{suf}"], .9)) / 2,
        "spike": ((j[f"p_spike_high{suf}"] - (y > sp + SPIKE)) ** 2 + (j[f"p_spike_low{suf}"] - (y < sp - SPIKE)) ** 2) / 2,
        "direction": sum((j[f"p_{k}{suf}"] - (j.direction == k)) ** 2 for k in ("up", "down", "none"))})


def paired(j, a: pd.DataFrame, b: pd.DataFrame, rng) -> dict:
    out = {}
    for m in a:
        d = (b[m] - a[m]).groupby(j.day).mean()
        bt = rng.choice(d.to_numpy(), (4000, len(d))).mean(1)
        out[m] = f"{d.mean():+.4f} [{np.quantile(bt, .05):+.4f}, {np.quantile(bt, .95):+.4f}] {(d < 0).sum()}/{len(d)}"
    return out


def murphy(p: np.ndarray, o: np.ndarray, bins: int = 10) -> dict:
    b = np.clip((p * bins).astype(int), 0, bins - 1)
    ob = o.mean()
    rel = res = 0.0
    for k in range(bins):
        m = b == k
        if m.any():
            rel += m.sum() * (p[m].mean() - o[m].mean()) ** 2
            res += m.sum() * (o[m].mean() - ob) ** 2
    n = len(p)
    return {"brier": round(float(((p - o) ** 2).mean()), 4), "reliability": round(rel / n, 4),
            "resolution": round(res / n, 4), "uncertainty": round(float(ob * (1 - ob)), 4)}


def main() -> None:
    rng = np.random.default_rng(0)
    j = load_val()
    L7, L9 = losses(j, "_7"), losses(j, "_9")
    # ---------------- A. combinations ----------------
    g = j.copy()
    early = g.step <= K_GATE
    for c in P_COLS:
        g[f"{c}_g"] = np.where(early, g[f"{c}_9"], g[f"{c}_7"])
        g[f"{c}_a"] = (g[f"{c}_7"] + g[f"{c}_9"]) / 2
    # averaged quantiles stay ordered (both inputs are), probabilities stay on the simplex
    LG, LA = losses(g, "_g"), losses(g, "_a")
    OUT["A_combinations_vs_V7"] = {"V9": paired(j, L7, L9, rng), f"gate V9 steps<= {K_GATE} else V7": paired(j, L7, LG, rng),
                                   "average V7+V9": paired(j, L7, LA, rng)}
    OUT["A_means"] = {n: L.mean().round(4).to_dict() for n, L in (("V7", L7), ("V9", L9), ("gate", LG), ("avg", LA))}

    # ---------------- B. reliability ----------------
    up = (j.direction == "up").to_numpy().astype(float)
    hi = (j.imbalance_price > j.spot + SPIKE).to_numpy().astype(float)
    B = {}
    for v in ("7", "9"):
        B[f"V{v} direction P(up)"] = murphy(j[f"p_up_{v}"].to_numpy(), up)
        B[f"V{v} spike-high"] = murphy(j[f"p_spike_high_{v}"].to_numpy(), hi)
    # calibration slope (logit of outcome on logit p) by step bucket
    from numpy.linalg import lstsq
    slopes = {}
    for v in ("7", "9"):
        for a, b_ in ((1, 8), (9, 40)):
            m = j.step.between(a, b_).to_numpy()
            p = np.clip(j[f"p_up_{v}"].to_numpy()[m], 1e-3, 1 - 1e-3)
            x = np.log(p / (1 - p))
            # binned slope: mean outcome logit vs mean forecast logit over deciles
            q = pd.qcut(x, 10, labels=False, duplicates="drop")
            xb = pd.Series(x).groupby(q).mean().to_numpy()
            ob = np.clip(pd.Series(up[m]).groupby(q).mean().to_numpy(), 1e-3, 1 - 1e-3)
            yb = np.log(ob / (1 - ob))
            coef = lstsq(np.c_[np.ones_like(xb), xb], yb, rcond=None)[0]
            slopes[f"V{v} steps {a}-{b_}"] = {"slope": round(float(coef[1]), 3), "mean_p": round(float(p.mean()), 3),
                                              "obs_rate": round(float(up[m].mean()), 3)}
    B["P(up) calibration slope (1 = calibrated, >1 = under-confident)"] = slopes
    OUT["B_reliability"] = B

    # ---------------- C. information decay (training-for-val period only) ----------------
    import features as f9
    ds = f9.build_dataset()
    tr = ds[(ds.origin < VAL_START) & (ds.y_fu <= VAL_START) & ds.y_dir.isin([1, -1])]
    feats = {"R_imb_m4 (397)": "R_imb_m4", "R_imb (397)": "R_imb", "R_wind_err_m4 (181)": "R_wind_err_m4",
             "R_freq_dev_m4 (177)": "R_freq_dev_m4", "L_dir (369, legacy)": "L_dir", "L_prem (319, legacy)": "L_prem",
             "M_cons_err_m4 (124, legacy)": "M_cons_err_m4", "F_spot_minus_daymin (DA)": "F_spot_minus_daymin"}
    C = {}
    steps = [1, 2, 4, 6, 8, 12, 16, 24, 32, 40]
    for lab, c in feats.items():
        C[lab] = {}
        for s in steps:
            t = tr[tr.step == s]
            C[lab][s] = round(abs(float(spearmanr(t[c], t.y_dir, nan_policy="omit")[0])), 3)
    OUT["C_abs_spearman_with_direction_by_step"] = C

    # ---------------- D. test-period shift of real-time inputs ----------------
    X9 = pd.read_parquet(ROOT / "models/V9/data/extra_inputs.parquet")
    X9["timestamp_utc"] = pd.to_datetime(X9.timestamp_utc, utc=True)
    W = X9.pivot(index="timestamp_utc", columns="series_id", values="value")
    wfc = pd.read_parquet(ROOT / "data/inputs.parquet", columns=["series_id", "timestamp_utc", "value"])
    wfc = wfc[wfc.series_id == "fi_wind_fc_da"].set_index("timestamp_utc").value
    W["wind_err"] = W.fi_wind_rt - wfc.reindex(W.index)
    trm, tem = W.index < TRAIN_END, W.index >= TRAIN_END
    D = {}
    for c in ("fi_calc_imbalance", "wind_err", "fi_nuclear_rt", "fi_frequency"):
        a, b = W.loc[trm, c].dropna(), W.loc[tem, c].dropna()
        D[c] = {"train_mean": round(float(a.mean()), 2), "test_mean": round(float(b.mean()), 2),
                "train_p5_p95": [round(float(a.quantile(.05)), 2), round(float(a.quantile(.95)), 2)],
                "test_p5_p95": [round(float(b.quantile(.05)), 2), round(float(b.quantile(.95)), 2)],
                "KS": round(float(ks_2samp(a, b).statistic), 3),
                "test_share_outside_train_p1_p99": round(float(((b < a.quantile(.01)) | (b > a.quantile(.99))).mean()), 3)}
    sep = W.loc[(W.index >= VAL_START) & trm, "fi_calc_imbalance"]
    D["fi_calc_imbalance"]["validation_mean"] = round(float(sep.mean()), 2)
    D["share_surplus(calc_imb>0)"] = {"train": round(float((W.loc[trm, "fi_calc_imbalance"] > 0).mean()), 3),
                                      "validation": round(float((sep > 0).mean()), 3),
                                      "test": round(float((W.loc[tem, "fi_calc_imbalance"] > 0).mean()), 3)}
    OUT["D_test_shift_realtime_inputs"] = D

    # ---------------- E. fade discrimination (EDA 06 definition) ----------------
    spec = __import__("importlib").util.spec_from_file_location("e06", ROOT / "eda/06_outage_spike_decay.py")
    e06 = __import__("importlib").util.module_from_spec(spec)
    spec.loader.exec_module(e06)
    from common import load_all
    data = load_all()
    imb, imb_fu = e06.series(data, "fi_imbalance_price")
    spot, _ = e06.series(data, "fi_spot_price")
    grid = imb.index[imb.index < TRAIN_END]
    prem = (imb - spot.reindex(imb.index)).reindex(grid)
    E = e06.episodes((prem > SPIKE).astype(int))
    E = E[E.quiet & (E.onset >= VAL_START - pd.Timedelta(hours=12))][["onset", "dur_q"]].sort_values("onset")
    E["onset_fu"] = imb_fu.reindex(E.onset).to_numpy()
    jj = j.copy()
    jj["dl"] = pd.to_datetime(jj.delivery_start_utc, utc=True)
    jj["org"] = pd.to_datetime(jj.forecast_origin_utc, utc=True)
    jj = pd.merge_asof(jj.sort_values("dl"), E, left_on="dl", right_on="onset", direction="backward")
    k = (jj.dl - jj.onset) / Q
    F = jj[k.between(9, 24) & (jj.onset_fu <= jj.org)]
    hi_f = (F.imbalance_price > F.spot + SPIKE)
    OUT["E_fade_k9-24"] = {
        "realised long(>=8q) / short": [round(float(hi_f[F.dur_q >= 8].mean()), 3), round(float(hi_f[F.dur_q < 8].mean()), 3)],
        "V7 forecast long / short": [round(float(F[F.dur_q >= 8].p_spike_high_7.mean()), 3), round(float(F[F.dur_q < 8].p_spike_high_7.mean()), 3)],
        "V9 forecast long / short": [round(float(F[F.dur_q >= 8].p_spike_high_9.mean()), 3), round(float(F[F.dur_q < 8].p_spike_high_9.mean()), 3)],
    }

    # ---------------- F. residual structure of V9 ----------------
    V = ds[(ds.origin >= VAL_START) & (ds.delivery < TRAIN_END)][["origin", "step"] + f9.V9_FEATS + [
        "F_spot_day_rank", "L_spk_lo_n96", "L_prem", "hour"]].copy()
    V["forecast_origin_utc"] = V.origin.dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    m = j.merge(V, on=["forecast_origin_utc", "step"])
    m["e_up"] = (m.direction == "up").astype(float) - m.p_up_9
    m["e_p50"] = m.imbalance_price - m.p50_9
    Fr = {}
    for lab, mask in (("steps 1-8", m.step <= 8), ("steps 9-40", m.step > 8)):
        x = m[mask]
        r = {c: (round(float(spearmanr(x[c], x.e_up, nan_policy="omit")[0]), 3),
                 round(float(spearmanr(x[c], x.e_p50, nan_policy="omit")[0]), 3))
             for c in f9.V9_FEATS + ["F_spot_day_rank", "L_spk_lo_n96", "L_prem"]}
        Fr[lab] = dict(sorted(r.items(), key=lambda kv: -abs(kv[1][0]))[:8])
    OUT["F_residual_spearman (e_up, e_p50)"] = Fr
    byh = m.assign(h=pd.to_datetime(m.delivery_start_utc, utc=True).dt.tz_convert("Europe/Helsinki").dt.hour).groupby("h").e_up.mean()
    OUT["F_mean_up_residual_by_local_hour_V9"] = byh.round(3).to_dict()

    # ---------------- figures ----------------
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.6))
    for lab, d in C.items():
        ax[0].plot(steps, [d[s] for s in steps], marker="o", ms=3, label=lab, ls="-" if "legacy" not in lab and "DA" not in lab else "--")
    ax[0].set(title="C. |Spearman| with delivery direction (training)", xlabel="step", ylabel="|rho|")
    ax[0].legend(fontsize=6)
    bs = j.assign(d7=L7.direction, d9=L9.direction).groupby("step")[["d7", "d9"]].mean()
    ax[1].plot(bs.index, bs.d9 - bs.d7, marker="o", ms=3)
    ax[1].axhline(0, c="grey", lw=1)
    ax[1].axvline(K_GATE + .5, c="red", ls=":", lw=1)
    ax[1].set(title="A. direction Brier, V9 - V7 by step (validation)", xlabel="step", ylabel="difference (neg = V9 better)")
    savefig(fig, "07_info_decay_and_gain")
    (FIG / "07_round5.json").write_text(json.dumps(OUT, indent=1, default=str))
    print(json.dumps(OUT, indent=1, default=str))


if __name__ == "__main__":
    main()
