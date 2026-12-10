"""EDA 3: distribution shift (train / validation / test inputs), SE1-SE3-EE lead/lag,
and the 1 Jun 2026 volume-weighted pricing rule.

Test-period data is only DESCRIBED (input distributions), never used to fit or tune anything.
Run: python eda/03_shift_neighbours_pricing.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import *  # noqa: E402,F403
from scipy.stats import ks_2samp, spearmanr  # noqa: E402

R = {}
data = load_all()
ds = build_dataset()

# ----------------------------------------------------------------- 1. distribution shift
periods = {"train(Jun-6Sep)": split(ds, "train_for_val"), "val(7Sep-4Oct)": split(ds, "val"),
           "test inputs(5Oct-1Nov)": split(ds, "test")}
shift_feats = ["F_spot", "F_wind", "F_solar", "F_cons_fc", "F_resload", "F_cap_fi_ee",
               "L_prem", "L_up_share96", "L_spk_hi_n96", "L_spk_lo_n96", "L_mfrr_net8",
               "M_cons_err", "M_netexport", "M_se1", "M_se3", "M_ee", "N_se1_prem", "N_ee_prem"]
rows = []
tr = periods["train(Jun-6Sep)"].query("step == 1")
for f in shift_feats:
    r = {"feature": f, "train_mean": tr[f].mean()}
    for name in ("val(7Sep-4Oct)", "test inputs(5Oct-1Nov)"):
        x = periods[name].query("step == 1")[f].dropna()
        r[f"{name[:4]}_mean"] = x.mean()
        r[f"KS_{name[:4]}"] = ks_2samp(tr[f].dropna(), x).statistic
    rows.append(r)
shift = pd.DataFrame(rows).set_index("feature").round(3).sort_values("KS_test", ascending=False)
shift.to_csv(FIG / "03_shift_table.csv")
R["shift_KS"] = shift.to_dict(orient="index")

# monthly regime table. AUDIT 2026-11-07: target-derived columns (direction, spikes, premium) use
# ONLY quarters whose target was usable before TRAIN_END. The test period is described by INPUT
# series only (spot, DA wind / consumption / solar), never by test-period targets.
w = descriptive_frame(data, until=TRAIN_END)
w["period"] = w.index.tz_convert("Europe/Helsinki").strftime("%Y-%m")
mon = w.groupby("period").agg(P_up=("dir", lambda d: (d == 1).mean()), P_down=("dir", lambda d: (d == -1).mean()),
                              spike_hi=("spike_high", "mean"), spike_lo=("spike_low", "mean"),
                              med_abs_prem=("prem", lambda p: p.abs().median()),
                              spot_mean=("spot", "mean"), wind_fc_mean=("fi_wind_fc_da", "mean"),
                              cons_fc_mean=("fi_consumption_fc_da", "mean"), solar_mean=("fi_solar_fc_da", "mean"))
_wi = wide_values(data)
_ti = _wi[_wi.index >= TRAIN_END]
mon.loc["test(Oct5+) inputs only"] = {"spot_mean": _ti.fi_spot_price.mean(), "wind_fc_mean": _ti.fi_wind_fc_da.mean(),
                                       "cons_fc_mean": _ti.fi_consumption_fc_da.mean(), "solar_mean": _ti.fi_solar_fc_da.mean()}
R["monthly_regimes"] = mon.round(3).to_dict(orient="index")

fig, axs = plt.subplots(2, 3, figsize=(15, 7))
for ax, f in zip(axs.flat, ["F_spot", "F_wind", "F_resload", "F_solar", "L_prem", "M_netexport"]):
    for name, p in periods.items():
        x = p.query("step == 1")[f].dropna()
        lo, hi = x.quantile([0.01, 0.99])
        ax.hist(x.clip(lo, hi), bins=50, density=True, histtype="step", lw=1.5, label=name)
    ax.set(title=f"{f}  KS(test)={shift.loc[f, 'KS_test']:.2f}")
axs[0, 0].legend(fontsize=7)
f1 = savefig(fig, "03_distribution_shift.png")
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
mon[["P_up", "spike_hi", "spike_lo"]].plot.bar(ax=ax[0])
ax[0].set(title="Regime by month (training targets only; test period: inputs only)", xlabel="")
mon[["spot_mean", "med_abs_prem"]].plot.bar(ax=ax[1])
ax2 = ax[1].twinx()
ax2.plot(range(len(mon)), mon.wind_fc_mean, "k--o", label="wind fc mean (MW)")
ax2.legend(loc="upper left")
ax[1].set(title="Spot, |premium|, wind by month")
f2 = savefig(fig, "03_monthly_regimes.png")

# ----------------------------------------------------------------- 2. neighbours lead/lag
wt = w[w.index < TRAIN_END]
fi = wt.prem
nb = {"SE1": wt.se1_imbalance_price_long - wt.spot, "SE3": wt.se3_imbalance_price_long - wt.spot,
      "EE": wt.ee_imbalance_price_long - wt.spot}
lags = range(-16, 17)
xc = {}
for k, s in nb.items():
    xc[k] = [spearmanr(fi, s.shift(L), nan_policy="omit").statistic for L in lags]   # L>0: neighbour leads
xc = pd.DataFrame(xc, index=list(lags))
R["xcorr_spearman_FI_vs_neighbour(lag>0 = neighbour earlier)"] = {
    k: {"lag0": round(xc.loc[0, k], 3), "best_lag": int(xc[k].idxmax()), "best": round(xc[k].max(), 3),
        "lag+8(2h)": round(xc.loc[8, k], 3), "lag+12(3h)": round(xc.loc[12, k], 3)} for k in xc}
# raw-price direction agreement: neighbour imbalance > FI spot vs FI direction up
agree = {k: round(float(((s > 0) == (wt.dir == 1))[s.notna() & wt.dir.isin([1, -1])].mean()), 3) for k, s in nb.items()}
R["sign_agreement_same_quarter"] = agree
# information actually usable at origin (neighbour is older): spearman vs target premium by step
trf = split(ds, "train_full")
inf = {}
for h in (1, 4, 8, 20, 40):
    s = trf[trf.step == h]
    inf[h] = {f: round(spearmanr(s[f], s.y_prem, nan_policy="omit").statistic, 3)
              for f in ("L_prem", "L_prem_m4", "N_se1_prem", "N_se3_prem", "N_ee_prem", "N_ee_m4")}
R["spearman_with_target_premium_at_origin"] = inf
# incremental: residual of target premium after L_prem (rank), correlated with neighbour
inc = {}
for h in (1, 8, 20):
    s = trf[trf.step == h].dropna(subset=["L_prem", "y_prem", "N_se1_prem", "N_ee_prem", "N_se3_prem"])
    rk = s[["y_prem", "L_prem", "N_se1_prem", "N_se3_prem", "N_ee_prem"]].rank()
    beta = np.polyfit(rk.L_prem, rk.y_prem, 1)
    res = rk.y_prem - np.polyval(beta, rk.L_prem)
    inc[h] = {f: round(float(np.corrcoef(res, rk[f])[0, 1]), 3) for f in ("N_se1_prem", "N_se3_prem", "N_ee_prem")}
R["partial_corr_neighbour_given_FI_last_premium"] = inc
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
xc.plot(ax=ax[0], marker=".")
ax[0].axvspan(9, 12, color="grey", alpha=0.2, label="neighbour publication delay vs FI (~+4..+5 q older)")
ax[0].set(xlabel="lag in quarters (>0: neighbour earlier)", ylabel="Spearman", title="FI premium vs neighbour premium (vs FI spot)")
ax[0].legend(fontsize=7)
pd.DataFrame(inf).T.plot(ax=ax[1], marker="o")
ax[1].set(xlabel="forecast step", ylabel="Spearman with target premium", title="Usable-at-origin information")
f3 = savefig(fig, "03_neighbours_leadlag.png")

# ----------------------------------------------------------------- 3. pricing rule (since 1 Jun)
pr = {}
tol = 0.05
afrr_up = wt.fi_afrr_up_price.notna()
afrr_dn = wt.fi_afrr_down_price.notna()
u = wt[wt.dir == 1]
dn = wt[wt.dir == -1]
pr["up: imb == mFRR up price (no aFRR up)"] = round(float((np.abs(u.fi_imbalance_price - u.fi_mfrr_up_price) < tol)[~afrr_up[u.index]].mean()), 3)
pr["up: imb == mFRR up price (aFRR up active)"] = round(float((np.abs(u.fi_imbalance_price - u.fi_mfrr_up_price) < tol)[afrr_up[u.index]].mean()), 3)
pr["down: imb == mFRR down price (no aFRR down)"] = round(float((np.abs(dn.fi_imbalance_price - dn.fi_mfrr_down_price) < tol)[~afrr_dn[dn.index]].mean()), 3)
pr["down: imb == mFRR down price (aFRR down active)"] = round(float((np.abs(dn.fi_imbalance_price - dn.fi_mfrr_down_price) < tol)[afrr_dn[dn.index]].mean()), 3)
# is imbalance between mFRR and aFRR price when both active (volume-weighted average)?
both = u[afrr_up[u.index]]
lo_ = np.minimum(both.fi_mfrr_up_price, both.fi_afrr_up_price) - tol
hi_ = np.maximum(both.fi_mfrr_up_price, both.fi_afrr_up_price) + tol
pr["up & aFRR up: imb within [min,max](mFRR,aFRR)"] = round(float(((both.fi_imbalance_price >= lo_) & (both.fi_imbalance_price <= hi_)).mean()), 3)
pr["share of up quarters with aFRR up active"] = round(float(afrr_up[u.index].mean()), 3)
pr["share of down quarters with aFRR down active"] = round(float(afrr_dn[dn.index].mean()), 3)
pr["up: imb < spot share"] = round(float((u.prem < 0).mean()), 3)
pr["down: imb > spot share"] = round(float((dn.prem > 0).mean()), 3)
pr["MAE(imb, mFRR price of dominating dir)"] = round(float(pd.concat([
    (u.fi_imbalance_price - u.fi_mfrr_up_price).abs(), (dn.fi_imbalance_price - dn.fi_mfrr_down_price).abs()]).mean()), 2)
# down premium proportional to spot?
pos = dn[dn.spot > 5]
pr["down & spot>5: median imb/spot"] = round(float((pos.fi_imbalance_price / pos.spot).median()), 3)
pr["down & spot>5: IQR imb/spot"] = pos.fi_imbalance_price.div(pos.spot).quantile([.25, .75]).round(3).tolist()
pr["down: spearman(prem, spot)"] = round(spearmanr(dn.prem, dn.spot).statistic, 3)
pr["up: spearman(prem, spot)"] = round(spearmanr(u.prem, u.spot).statistic, 3)
pr["note"] = "data starts 2026-06-01 local, so there is no pre-change sample: before/after cannot be compared"
pr["monthly_up_eq_mfrr"] = {str(m): round(float((np.abs(g.fi_imbalance_price - g.fi_mfrr_up_price) < tol).mean()), 3)
                            for m, g in u.groupby(u.month)}
R["pricing_rule"] = pr

fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
s = dn.sample(min(6000, len(dn)), random_state=0)
ax[0].scatter(s.spot.clip(-20, 300), s.fi_imbalance_price.clip(-60, 300), s=2, alpha=0.3, c="tab:blue", label="down")
s = u.sample(min(6000, len(u)), random_state=0)
ax[0].scatter(s.spot.clip(-20, 300), s.fi_imbalance_price.clip(-60, 300), s=2, alpha=0.3, c="tab:red", label="up")
ax[0].plot([-20, 300], [-20, 300], "k-", lw=0.8)
ax[0].set(xlabel="spot (clipped)", ylabel="imbalance (clipped)", title="Imbalance vs spot by direction (aggregate scatter)")
ax[0].legend()
dd = (dn.fi_imbalance_price / dn.spot)[dn.spot > 5].clip(-1, 1.5)
ax[1].hist(dd, bins=80)
ax[1].set(xlabel="imbalance / spot  (down, spot > 5)", title="Down-regulation price as a fraction of spot")
f4 = savefig(fig, "03_pricing_rule.png")
R["figures"] = [f1, f2, f3, f4]
(FIG / "03_results.json").write_text(json.dumps(R, indent=1, default=str))
print(json.dumps(R, indent=1, default=str))
