"""EDA 1: imbalance-spot premium patterns, direction switching, spike anatomy.

Data: quarters with target usable before TRAIN_END (2026-10-04T21:00Z) only. Aggregates only.
Run: python eda/01_premium_direction_spikes.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import *  # noqa: E402,F403
from sklearn.metrics import roc_auc_score  # noqa: E402

R = {}
w = descriptive_frame(load_all())
w = w[w.dir.notna() & w.prem.notna()]
up = (w.dir == 1).astype(float)
lo_c, hi_c = w.prem.quantile([0.01, 0.99])
premw = w.prem.clip(lo_c, hi_c)


def eta2(y: pd.Series, g: pd.Series) -> float:
    """Share of variance of y explained by group means of g (correlation ratio squared)."""
    m = y.groupby(g).transform("mean")
    return float(((m - y.mean()) ** 2).sum() / ((y - y.mean()) ** 2).sum())


# ------------------------------------------------------------------ 1. premium patterns
bins = {
    "hour": w.hour, "weekday": w.wd, "month": w.month,
    "spot_decile": pd.qcut(w.spot, 10, labels=False, duplicates="drop"),
    "wind_fc_decile": pd.qcut(w.fi_wind_fc_da, 10, labels=False, duplicates="drop"),
    "solar_fc_decile": pd.qcut(w.fi_solar_fc_da.rank(method="first"), 10, labels=False),
    "cons_fc_decile": pd.qcut(w.fi_consumption_fc_da, 10, labels=False, duplicates="drop"),
    "resload_fc_decile": pd.qcut(w.resload_fc, 10, labels=False, duplicates="drop"),
    "spot_ramp_decile": pd.qcut(w.spot.diff(4), 10, labels=False, duplicates="drop"),
}
eta = {}
for k, g in bins.items():
    ok = g.notna()
    eta[k] = {"eta2_P_up": round(eta2(up[ok], g[ok]), 4),
              "eta2_premium_w": round(eta2(premw[ok], g[ok]), 4),
              "eta2_spike_high": round(eta2(w.spike_high[ok], g[ok]), 4),
              "eta2_spike_low": round(eta2(w.spike_low[ok], g[ok]), 4)}
R["eta2_by_factor"] = eta

# hour x direction heatmap of median premium + P(up) by hour
piv = w.groupby(["hour", "dir"]).prem.median().unstack()
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
for d, lab, c in ((1, "up", "tab:red"), (-1, "down", "tab:blue")):
    ax[0].plot(piv.index, piv[d], "o-", c=c, label=f"median premium | {lab}")
    q = w[w.dir == d].groupby("hour").prem.quantile([0.1, 0.9]).unstack()
    ax[0].fill_between(q.index, q[0.1], q[0.9], color=c, alpha=0.12)
ax[0].axhline(0, c="k", lw=0.8)
ax[0].set(xlabel="hour (Finnish local)", ylabel="imbalance - spot (EUR/MWh)",
          title="Premium by hour and direction (band = p10-p90)")
ax[0].legend()
hr = pd.DataFrame({"P(up)": up.groupby(w.hour).mean(), "P(spike high)": w.spike_high.groupby(w.hour).mean(),
                   "P(spike low)": w.spike_low.groupby(w.hour).mean()})
hr.plot(ax=ax[1], marker="o")
ax[1].set(xlabel="hour (local)", ylabel="share", title="Direction & spike rates by hour")
wd = pd.DataFrame({"P(up)": up.groupby(w.wd).mean(), "P(spike high)": w.spike_high.groupby(w.wd).mean(),
                   "P(spike low)": w.spike_low.groupby(w.wd).mean()})
wd.plot(ax=ax[2], marker="o")
ax[2].set(xlabel="weekday (0=Mon)", title="... by weekday")
f1 = savefig(fig, "01_premium_by_hour_weekday.png")
R["by_hour"] = hr.round(3).to_dict()
R["median_prem_hour_dir"] = piv.round(1).to_dict()

# fundamentals deciles
fig, axs = plt.subplots(2, 3, figsize=(15, 7.5))
for ax, k in zip(axs.flat, ["spot_decile", "wind_fc_decile", "solar_fc_decile", "cons_fc_decile",
                            "resload_fc_decile", "spot_ramp_decile"]):
    g = bins[k]
    t = pd.DataFrame({"P(up)": up.groupby(g).mean(), "P(spike hi)": w.spike_high.groupby(g).mean(),
                      "P(spike lo)": w.spike_low.groupby(g).mean()})
    t.plot(ax=ax, marker="o")
    ax2 = ax.twinx()
    ax2.plot(t.index, w[w.dir == 1].prem.groupby(g).median(), "r--", lw=1, label="med prem|up")
    ax2.plot(t.index, w[w.dir == -1].prem.groupby(g).median(), "b--", lw=1, label="med prem|down")
    ax2.set_ylabel("EUR/MWh")
    ax.set(title=f"{k}  (eta² P(up)={eta[k]['eta2_P_up']:.3f})", xlabel="decile (0=lowest)")
    if k == "spot_decile":
        ax2.legend(loc="upper center", fontsize=7)
f2 = savefig(fig, "01_premium_vs_fundamentals.png")

# premium conditional on spot level (key: down-premium is bounded by spot going negative?)
R["prem_by_spot_decile"] = {
    "median_up": w[w.dir == 1].prem.groupby(bins["spot_decile"]).median().round(1).to_dict(),
    "median_down": w[w.dir == -1].prem.groupby(bins["spot_decile"]).median().round(1).to_dict(),
    "spot_decile_edges": w.spot.quantile(np.linspace(0, 1, 11)).round(1).tolist(),
}

# ------------------------------------------------------------------ 2. direction switching
d = w.dir
run_id = (d != d.shift()).cumsum()
runs = w.groupby(run_id).agg(dir=("dir", "first"), n=("dir", "size"))
R["run_length_quarters"] = {
    lab: runs[runs.dir == v].n.describe(percentiles=[.5, .9]).round(2)[["count", "mean", "50%", "90%", "max"]].to_dict()
    for v, lab in ((1, "up"), (-1, "down"))}
rl = _rl = d.groupby(run_id).cumcount() + 1
sw_next = (d.shift(-1) != d).astype(float)[:-1]
haz = pd.DataFrame({"rl": rl[:-1].clip(upper=24), "sw": sw_next, "dir": d[:-1]})
hz = haz.groupby(["dir", "rl"]).sw.mean().unstack(0)
sw_hour = (d != d.shift()).astype(float).groupby(w.hour).mean()
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
for v, lab, c in ((1, "up", "tab:red"), (-1, "down", "tab:blue")):
    ax[0].hist(runs[runs.dir == v].n.clip(upper=60), bins=60, alpha=0.5, color=c, label=lab, density=True)
    ax[1].plot(hz.index, hz[v], "o-", c=c, label=lab)
ax[0].set(xlabel="run length (quarters, clipped 60)", title="Direction run-length distribution")
ax[0].legend()
ax[1].set(xlabel="current run length k (quarters)", ylabel="P(switch next quarter)",
          title="Switch hazard vs run length")
ax[1].legend()
ax[2].bar(sw_hour.index, sw_hour.values)
ax[2].set(xlabel="hour (local)", ylabel="switch rate per quarter", title="Switch rate by hour")
f3 = savefig(fig, "01_direction_switching.png")
R["switch_rate_by_hour"] = sw_hour.round(3).to_dict()
R["switch_rate_overall"] = round(float((d != d.shift()).mean()), 4)
R["hazard_rl1_vs_rl12"] = {lab: [round(float(hz[v].iloc[0]), 3), round(float(hz[v].loc[12]), 3)]
                           for v, lab in ((1, "up"), (-1, "down"))}

# what predicts a switch relative to the last known direction? univariate AUC (origin features)
ds = split(build_dataset(), "train_full")
ds = ds[ds.y_dir.isin([1, -1]) & ds.L_dir.isin([1, -1])]
auc = {}
for h in (1, 8, 20, 40):
    s = ds[ds.step == h]
    sw = (s.y_dir != s.L_dir).astype(int)
    upy = (s.y_dir == 1).astype(int)
    for f in FEATURES:
        if f in ("step",):
            continue
        x = s[f]
        ok = x.notna()
        if x[ok].nunique() < 2:
            continue
        a_sw = roc_auc_score(sw[ok], x[ok])
        a_up = roc_auc_score(upy[ok], x[ok])
        auc.setdefault(f, {})[f"switch_h{h}"] = round(abs(a_sw - 0.5) + 0.5, 3)
        auc.setdefault(f, {})[f"up_h{h}"] = round(abs(a_up - 0.5) + 0.5, 3)
auc_df = pd.DataFrame(auc).T.sort_values("up_h20", ascending=False)
auc_df.to_csv(FIG / "01_univariate_auc.csv")
R["top_auc_up_h20"] = auc_df.up_h20.head(12).to_dict()
R["top_auc_switch_h8"] = auc_df.switch_h8.sort_values(ascending=False).head(12).to_dict()
R["switch_rate_vs_step"] = {int(h): round(float((g.y_dir != g.L_dir).mean()), 3) for h, g in ds.groupby("step")
                            if h in (1, 4, 8, 20, 40)}

fig, ax = plt.subplots(1, 2, figsize=(13, 5))
top = auc_df.up_h20.head(15)[::-1]
ax[0].barh(top.index, top.values - 0.5, left=0.5)
ax[0].set(xlabel="|AUC| (0.5 = no signal)", title="Univariate AUC: direction UP at step 20")
tops = auc_df.switch_h8.sort_values(ascending=False).head(15)[::-1]
ax[1].barh(tops.index, tops.values - 0.5, left=0.5, color="tab:orange")
ax[1].set(xlabel="|AUC|", title="Univariate AUC: switch vs last-known direction at step 8")
f4 = savefig(fig, "01_direction_univariate_auc.png")

# ------------------------------------------------------------------ 3. spike anatomy
spk = {}
for col, lab in (("spike_high", "high"), ("spike_low", "low")):
    x = w[col]
    rid = (x != x.shift()).cumsum()
    r = x.groupby(rid).agg(["first", "size"])
    dur = r[r["first"] == 1]["size"]
    base = x.mean()
    lift = {k: round(float(x[x.shift(k) == 1].mean() / base), 2) for k in (1, 2, 4, 8, 16, 40, 96)}
    days = x.groupby(w.index.tz_convert("Europe/Helsinki").date).sum().sort_values(ascending=False)
    top10 = days.head(max(1, int(len(days) * 0.1))).sum() / days.sum()
    sub = w[w[col] == 1]
    spk[lab] = {
        "rate": round(float(base), 4),
        "episodes": int(len(dur)), "duration_quarters_mean": round(float(dur.mean()), 2),
        "duration_median": float(dur.median()), "duration_p90": float(dur.quantile(0.9)),
        "share_single_quarter": round(float((dur == 1).mean()), 3),
        "lift_P(spike|spike k quarters earlier)": lift,
        "share_of_spike_quarters_in_top10pct_days": round(float(top10), 3),
        "premium_quantiles_when_spike": sub.prem.quantile([.5, .9, .99]).round(1).to_dict(),
        "direction_mix": sub.dir.value_counts(normalize=True).round(3).to_dict(),
        "rate_by_month": x.groupby(w.month).mean().round(3).to_dict(),
    }
R["spikes"] = spk
# precursors (origin features): spike at step h given recent spike count at origin
pre = {}
for lab, yc, fc in (("high", "y_hi", "L_spk_hi_n16"), ("low", "y_lo", "L_spk_lo_n16")):
    tab = ds.assign(recent=(ds[fc] > 0)).groupby(["step", "recent"])[yc].mean().unstack()
    pre[lab] = tab
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
for lab, c in (("high", "tab:red"), ("low", "tab:blue")):
    lift = spk[lab]["lift_P(spike|spike k quarters earlier)"]
    ax[0].plot(list(lift), list(lift.values()), "o-", c=c, label=lab)
    t = pre[lab]
    ax[1].plot(t.index, t[True], "-", c=c, label=f"{lab}: spike in last 16 known q")
    ax[1].plot(t.index, t[False], "--", c=c, label=f"{lab}: none in last 16")
ax[0].set(xscale="log", xlabel="k (quarters)", ylabel="P(spike_t | spike_{t-k}) / P(spike)",
          title="Spike clustering lift")
ax[0].axhline(1, c="k", lw=0.8)
ax[0].legend()
ax[1].set(xlabel="forecast step", ylabel="P(spike at step)", title="Spike probability vs step, by recent history")
ax[1].legend(fontsize=7)
hh = pd.DataFrame({"high": w.spike_high.groupby(w.hour).mean(), "low": w.spike_low.groupby(w.hour).mean()})
hh.plot.bar(ax=ax[2], color=["tab:red", "tab:blue"])
ax[2].set(xlabel="hour (local)", title="Spike rate by hour")
f5 = savefig(fig, "01_spike_anatomy.png")
R["spike_rate_step_recent"] = {lab: {"step1": pre[lab].loc[1].round(3).to_dict(),
                                     "step40": pre[lab].loc[40].round(3).to_dict()} for lab in pre}

R["figures"] = [f1, f2, f3, f4, f5]
(FIG / "01_results.json").write_text(json.dumps(R, indent=1, default=str))
print(json.dumps(R, indent=1, default=str))
