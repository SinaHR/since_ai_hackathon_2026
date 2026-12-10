"""EDA 06 - spike episodes, their fade-out, and what plant-outage messages (UMM) could add.

UMM data is not in the starter package, so its value is estimated in four ways:
  A. Spike-episode anatomy: onset, duration, decay curve of the premium (imbalance - spot).
  B. A proxy for unplanned outages from data we have: a sudden drop in measured FI production
     that the DA wind+solar forecast does not explain. Does it precede and lengthen spikes?
  C. Where V7 loses its score: share of each validation loss inside spike-episode windows, split
     into "surprise" (onset not yet known at the origin) and "fade" (onset known at the origin).
  D. Does V7 get the fade right? Forecast P(spike high) against the realised rate by time since
     onset, for origins that already know the onset.
Only deliveries before TRAIN_END are used (rule 2). Spot rows are never printed, only aggregates.
Run: python eda/06_outage_spike_decay.py   ->  eda/figures/06_*.png, 06_outage_spike_decay.json
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from common import FIG, Q, ROOT, SPIKE, TRAIN_END, VAL_START, load_all, plt, savefig

GAP = 1          # a run of non-spike quarters this long or shorter does not end an episode
QUIET = 8        # an onset needs >= 8 non-spike quarters before it
K = 40           # horizon of the decay curves (quarters after onset)
DROP_MW = -500   # outage proxy: unexplained 1-h production drop below this


def series(data: pd.DataFrame, sid: str) -> tuple[pd.Series, pd.Series]:
    s = data[data.series_id == sid].set_index("timestamp_utc").sort_index()
    return s["value"], s["first_usable_origin_utc"]


def episodes(flag: pd.Series) -> pd.DataFrame:
    """Runs of flag==1 on the 15-min grid, merging gaps <= GAP; keep runs with a quiet lead-in."""
    f = flag.to_numpy().astype(bool)
    idx = flag.index
    out, i, n = [], 0, len(f)
    while i < n:
        if not f[i]:
            i += 1
            continue
        j, last = i, i
        while j + 1 < n and (f[j + 1] or (j + 1 + GAP < n and f[j + 1:j + 2 + GAP].any())):
            j += 1
            if f[j]:
                last = j
        quiet = i >= QUIET and not f[i - QUIET:i].any()
        out.append({"onset": idx[i], "end": idx[last], "dur_q": last - i + 1, "quiet": quiet})
        i = j + 1
    return pd.DataFrame(out)


def main() -> None:
    data = load_all()
    imb, imb_fu = series(data, "fi_imbalance_price")
    spot, _ = series(data, "fi_spot_price")
    prod, prod_fu = series(data, "fi_production")
    cons, _ = series(data, "fi_consumption")
    wind, _ = series(data, "fi_wind_fc_da")
    sol, _ = series(data, "fi_solar_fc_da")
    grid = imb.index[imb.index < TRAIN_END]
    prem = (imb - spot.reindex(imb.index)).reindex(grid)
    hi = (prem > SPIKE).astype(int)
    lo = (prem < -SPIKE).astype(int)
    res: dict = {}

    # ---------------- A. episode anatomy + decay ----------------
    E = episodes(hi)
    E = E[E.quiet].reset_index(drop=True)
    pos = {t: i for i, t in enumerate(grid)}
    pv, hv = prem.to_numpy(), hi.to_numpy()
    M = np.full((len(E), K + 1), np.nan)
    S = np.full((len(E), K + 1), np.nan)
    for e, t in enumerate(E.onset):
        i = pos[t]
        seg = slice(i, min(i + K + 1, len(grid)))
        M[e, :seg.stop - i] = pv[seg]
        S[e, :seg.stop - i] = hv[seg]
    E["peak4"] = np.nanmax(M[:, :4], axis=1)
    big = (E.peak4 > 200).to_numpy()
    base_hi = hi.mean()
    res["A_episodes"] = {
        "n_onsets_quiet": int(len(E)), "per_day": round(len(E) / ((grid[-1] - grid[0]).days), 2),
        "duration_q_quantiles(10,50,90)": [float(x) for x in E.dur_q.quantile([.1, .5, .9])],
        "share_lasting_1q": round(float((E.dur_q == 1).mean()), 3),
        "share_lasting_ge_8q(2h)": round(float((E.dur_q >= 8).mean()), 3),
        "big_onsets(peak4>200)": int(big.sum()),
        "P_spike_after_onset_k(1,2,4,8,16,40)": {k: round(float(np.nanmean(S[:, k])), 3) for k in (1, 2, 4, 8, 16, 40)},
        "P_spike_after_big_onset_k": {k: round(float(np.nanmean(S[big, k])), 3) for k in (1, 2, 4, 8, 16, 40)},
        "median_premium_k(0,1,2,4,8,16)": {k: round(float(np.nanmedian(M[:, k])), 1) for k in (0, 1, 2, 4, 8, 16)},
        "unconditional_P_spike_high": round(float(base_hi), 3),
        "half_life_q_excess_P": int(np.argmax(np.nanmean(S, 0) - base_hi < 0.5 * (1 - base_hi))),
        "decay_by_hour_onset_local": None,
    }
    loc_h = E.onset.dt.tz_convert("Europe/Helsinki").dt.hour
    res["A_episodes"]["decay_by_hour_onset_local"] = {
        b: round(float(np.nanmean(S[((loc_h >= a) & (loc_h < c)).to_numpy(), 4])), 3)
        for b, (a, c) in {"00-06": (0, 6), "06-12": (6, 12), "12-18": (12, 18), "18-24": (18, 24)}.items()}

    # ---------------- B. outage proxy ----------------
    g = pd.DataFrame({"prod": prod, "cons": cons, "ren": wind.add(sol, fill_value=0)}).reindex(grid)
    d_unexp = g["prod"].diff(4) - g["ren"].diff(4)
    ev_mask = d_unexp < DROP_MW
    evt, last = [], None
    for t in d_unexp.index[ev_mask.fillna(False).to_numpy()]:
        if last is None or t - last > pd.Timedelta(hours=6):
            evt.append(t)
        last = t
    evt = pd.DatetimeIndex(evt)
    win = pd.Timedelta(hours=1)
    on = pd.DatetimeIndex(E.onset)
    near = np.array([((on >= t - win) & (on <= t + 2 * win)).any() for t in evt])
    # random baseline: same count of random times
    rng = np.random.default_rng(0)
    rnd = pd.DatetimeIndex(rng.choice(grid[8:-8], size=4000))
    near_r = np.array([((on >= t - win) & (on <= t + 2 * win)).any() for t in rnd])
    # spike rate in the 10 h after an event vs unconditional
    post = np.full((len(evt), K + 1), np.nan)
    for e, t in enumerate(evt):
        i = pos[t]
        seg = slice(i, min(i + K + 1, len(grid)))
        post[e, :seg.stop - i] = hv[seg]
    # episodes that start near a proxy event: longer?
    E["outage_proxy"] = [((evt >= t - 2 * win) & (evt <= t + win)).any() for t in E.onset]
    lag_prod = (prod_fu - prod.index).median()
    lag_imb = (imb_fu - imb.index).median()
    res["B_outage_proxy"] = {
        "definition": f"1-h drop of measured production minus DA wind+solar change < {DROP_MW} MW, 6 h dedup",
        "n_events": int(len(evt)), "events_per_week": round(len(evt) / ((grid[-1] - grid[0]).days / 7), 2),
        "P_spike_onset_within(-1h,+2h)|event": round(float(near.mean()), 3),
        "P_same|random_time": round(float(near_r.mean()), 3),
        "P_spike_high_next_10h|event": round(float(np.nanmean(post)), 3),
        "P_spike_high_unconditional": round(float(base_hi), 3),
        "share_onsets_near_proxy": round(float(E.outage_proxy.mean()), 3),
        "median_dur_q_with_proxy": float(E[E.outage_proxy].dur_q.median()) if E.outage_proxy.any() else None,
        "median_dur_q_without_proxy": float(E[~E.outage_proxy].dur_q.median()),
        "P_spike_k8_with_proxy": round(float(np.nanmean(S[E.outage_proxy.to_numpy(), 8])), 3) if E.outage_proxy.any() else None,
        "P_spike_k8_without_proxy": round(float(np.nanmean(S[~E.outage_proxy.to_numpy(), 8])), 3),
        "median_lag_min_production": lag_prod.total_seconds() / 60,
        "median_lag_min_imbalance": lag_imb.total_seconds() / 60,
    }

    # ---------------- C + D. V7 validation loss concentration and fade calibration ----------------
    V = pd.read_csv(ROOT / "models/V7/outputs/validation_forecast.csv",
                    usecols=["forecast_origin_utc", "delivery_start_utc", "step", "p10", "p50", "p90",
                             "p_up", "p_down", "p_none", "p_spike_high", "p_spike_low"])
    for c in ("forecast_origin_utc", "delivery_start_utc"):
        V[c] = pd.to_datetime(V[c], utc=True)
    act = pd.read_csv(ROOT / "data/actuals_validation.csv", usecols=["delivery_start_utc", "imbalance_price", "direction"])
    act["delivery_start_utc"] = pd.to_datetime(act.delivery_start_utc, utc=True)
    V = V.merge(act, on="delivery_start_utc", how="inner")
    V = V[V.delivery_start_utc < TRAIN_END].copy()
    V["spot"] = spot.reindex(V.delivery_start_utc).to_numpy()
    y, sp = V.imbalance_price, V.spot
    pin = lambda q, a: np.maximum(a * (y - q), (a - 1) * (y - q))  # noqa: E731
    V["L_mae"] = (y - V.p50).abs()
    V["L_pin"] = (pin(V.p10, .1) + pin(V.p90, .9)) / 2
    V["is_hi"] = (y > sp + SPIKE).astype(float)
    V["L_spk"] = ((V.p_spike_high - V.is_hi) ** 2 + (V.p_spike_low - (y < sp - SPIKE)) ** 2) / 2
    V["L_dir"] = sum((V[f"p_{k}"] - (V.direction == k)) ** 2 for k in ("up", "down", "none"))
    # most recent quiet onset at or before each delivery, and when it became known
    Ev = E[E.onset >= VAL_START - pd.Timedelta(hours=12)][["onset", "dur_q"]].sort_values("onset")
    Ev["onset_fu"] = imb_fu.reindex(Ev.onset).to_numpy()
    V = V.sort_values("delivery_start_utc")
    V = pd.merge_asof(V, Ev, left_on="delivery_start_utc", right_on="onset", direction="backward")
    kq = (V.delivery_start_utc - V.onset) / Q
    in_win = kq.between(0, K)
    known = V.onset_fu <= V.forecast_origin_utc
    V["phase"] = np.select([in_win & ~known & (kq <= 8), in_win & known], ["surprise (onset unknown, first 2 h)",
                                                                             "fade (onset known)"], "other")
    tot = V[["L_mae", "L_pin", "L_spk", "L_dir"]].sum()
    C = {}
    for ph, grp in V.groupby("phase"):
        C[ph] = {"row_share": round(len(grp) / len(V), 3),
                 **{m: round(float(grp[m].sum() / tot[m]), 3) for m in tot.index}}
    res["C_V7_loss_share_by_phase"] = C
    F = V[V.phase == "fade (onset known)"].assign(k=kq[V.phase == "fade (onset known)"].round().astype(int))
    curve = F.groupby("k").agg(forecast=("p_spike_high", "mean"), realised=("is_hi", "mean"), n=("is_hi", "size"))
    # oracle ceiling: blend V7 with the realised rate of its (long/short episode x k-bin) cell,
    # i.e. what a feature that tells "this episode will last >= 2 h" could at most be worth
    F["long"] = F.dur_q >= 8
    F["kb"] = pd.cut(F.k, [-1, 8, 16, 24, 40])
    cell = F.groupby(["long", "kb"], observed=True).is_hi.transform("mean")
    v7_cell = F.groupby(["long", "kb"], observed=True).p_spike_high.transform("mean")
    p_or = (F.p_spike_high + (cell - v7_cell)).clip(0, 1)
    b_v7 = ((F.p_spike_high - F.is_hi) ** 2).sum()
    b_or = ((p_or - F.is_hi) ** 2).sum()
    tot_hi = ((V.p_spike_high - V.is_hi) ** 2).sum()
    res["D_oracle_duration_ceiling"] = {
        "fade_rows_brier_high_V7": round(float(b_v7 / len(F)), 4),
        "fade_rows_brier_high_oracle": round(float(b_or / len(F)), 4),
        "overall_val_brier_high_V7": round(float(tot_hi / len(V)), 4),
        "overall_val_brier_high_with_oracle": round(float((tot_hi - b_v7 + b_or) / len(V)), 4),
    }
    res["D_fade_calibration"] = {
        "rows": int(len(F)),
        "by_k_bins": {b: {"forecast": round(float(F[F.k.between(a, c)].p_spike_high.mean()), 3),
                          "realised": round(float(F[F.k.between(a, c)].is_hi.mean()), 3)}
                      for b, (a, c) in {"k5-8": (5, 8), "k9-16": (9, 16), "k17-24": (17, 24), "k25-40": (25, 40)}.items()},
        "brier_spike_high_fade": round(float(((F.p_spike_high - F.is_hi) ** 2).mean()), 4),
        "brier_spike_high_fade_if_perfectly_calibrated_by_k": round(float(
            ((F.groupby("k").is_hi.transform("mean") - F.is_hi) ** 2).mean()), 4),
        "realised_spike_rate_long_vs_short_episodes_k9-24": {
            "episode>=8q": round(float(F[(F.dur_q >= 8) & F.k.between(9, 24)].is_hi.mean()), 3),
            "episode<8q": round(float(F[(F.dur_q < 8) & F.k.between(9, 24)].is_hi.mean()), 3),
            "V7_forecast_episode>=8q": round(float(F[(F.dur_q >= 8) & F.k.between(9, 24)].p_spike_high.mean()), 3),
            "V7_forecast_episode<8q": round(float(F[(F.dur_q < 8) & F.k.between(9, 24)].p_spike_high.mean()), 3)},
    }

    # ---------------- figures ----------------
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.6))
    k = np.arange(K + 1)
    ax[0].plot(k, np.nanmean(S, 0), label=f"all onsets (n={len(E)})")
    ax[0].plot(k, np.nanmean(S[big], 0), label=f"peak > 200 in first hour (n={big.sum()})")
    if E.outage_proxy.any():
        ax[0].plot(k, np.nanmean(S[E.outage_proxy.to_numpy()], 0), label=f"near outage proxy (n={E.outage_proxy.sum()})")
    ax[0].axhline(base_hi, ls="--", c="grey", lw=1, label="unconditional")
    ax[0].set(title="A. P(spike high) after onset", xlabel="quarters after onset", ylim=(0, 1.02))
    ax[0].legend(fontsize=7)
    ax[1].plot(k, np.nanpercentile(M, 50, 0), label="median")
    ax[1].fill_between(k, np.nanpercentile(M, 25, 0), np.nanpercentile(M, 75, 0), alpha=.25, label="IQR")
    ax[1].axhline(SPIKE, ls="--", c="grey", lw=1)
    ax[1].set(title="A. premium (imbalance - spot) after onset", xlabel="quarters after onset", ylabel="EUR/MWh")
    ax[1].legend(fontsize=7)
    ax[2].plot(curve.index, curve.realised, label="realised")
    ax[2].plot(curve.index, curve.forecast, label="V7 forecast")
    ax[2].set(title="D. fade: origins that already know the onset", xlabel="quarters after onset (delivery)",
              ylabel="P(spike high)", ylim=(0, 1.02))
    ax[2].legend(fontsize=7)
    savefig(fig, "06_spike_decay")
    fig, ax = plt.subplots(figsize=(6, 3.4))
    ph = pd.DataFrame(C).T.drop(columns="row_share")
    ph.T.plot.bar(ax=ax, rot=0)
    ax.set(title="C. share of V7 validation loss by episode phase", ylabel="share of total loss")
    ax.legend(fontsize=7)
    savefig(fig, "06_loss_by_phase")
    (FIG / "06_outage_spike_decay.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
