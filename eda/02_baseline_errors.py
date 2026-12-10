"""EDA 2: where persistence fails, and how far simple leak-free alternatives get.

Fit on 'train_for_val' (origins & targets usable before 2026-09-06T21:00Z), evaluate on validation
origins (7 Sep - 4 Oct). Metrics mirror score.py.
Run: python eda/02_baseline_errors.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import *  # noqa: E402,F403

R = {}
ds = build_dataset()
tr, va = split(ds, "train_for_val"), split(ds, "val")
tr = tr[tr.y.notna()]
va = va[va.y.notna()]


def mae(y, p):
    return float(np.abs(y - p).mean())


def pinball(y, p, q):
    d = y - p
    return float(np.mean(np.maximum(q * d, (q - 1) * d)))


# ----------------------------------------------------------------- p50 candidates
# per-step shrinkage of the last known premium: p50 = spot + a_h * L_prem + b_h, fitted by L1 grid
alphas = np.linspace(0, 1, 21)
a_h = {}
for h, g in tr.groupby("step"):
    best = min(alphas, key=lambda a: np.abs(g.y_prem - a * g.L_prem - np.median(g.y_prem - a * g.L_prem)).mean())
    a_h[h] = (best, float(np.median(g.y_prem - best * g.L_prem)))
# climatology: median premium by (last known dir, delivery hour, step bucket)
tr = tr.assign(sb=pd.cut(tr.step, [0, 4, 8, 16, 40]))
va = va.assign(sb=pd.cut(va.step, [0, 4, 8, 16, 40]))
clim = tr.groupby(["L_dir", "hour", "sb"], observed=True).y_prem.median().rename("clim")
va = va.join(clim, on=["L_dir", "hour", "sb"])
va["clim"] = va.clim.fillna(tr.y_prem.median())

preds = {
    "persistence (baseline)": va.L_imb,
    "spot": va.F_spot,
    "spot + last premium": va.F_spot + va.L_prem,
    "spot + a_h*last premium + b_h": va.F_spot + va.step.map(lambda h: a_h[h][0]) * va.L_prem
    + va.step.map(lambda h: a_h[h][1]),
    "spot + clim(dir,hour,step)": va.F_spot + va.clim,
}
R["val_MAE_p50"] = {k: round(mae(va.y, p), 2) for k, p in preds.items()}
R["shrinkage_a_h"] = {int(h): round(a, 2) for h, (a, b) in a_h.items() if h in (1, 2, 4, 8, 12, 20, 30, 40)}
by_step = pd.DataFrame({k: (va.y - p).abs().groupby(va.step).mean() for k, p in preds.items()})
by_hour = pd.DataFrame({k: (va.y - p).abs().groupby(va.hour).mean() for k, p in preds.items()})

# where does persistence lose? share of absolute error from spike targets / large-premium origins
err = (va.y - va.L_imb).abs()
R["persistence_error_share"] = {
    "target is spike (high or low)": round(float(err[(va.y_hi == 1) | (va.y_lo == 1)].sum() / err.sum()), 3),
    "share of rows that are spikes": round(float(((va.y_hi == 1) | (va.y_lo == 1)).mean()), 3),
    "top 1% largest errors": round(float(err.nlargest(int(len(err) * 0.01)).sum() / err.sum()), 3),
    "direction switched vs last known": round(float(err[va.y_dir != va.L_dir].sum() / err.sum()), 3),
    "share of rows switched": round(float((va.y_dir != va.L_dir).mean()), 3),
}
R["persistence_MAE_by_target_dir"] = {str(k): round(float(v), 1) for k, v in err.groupby(va.y_dir).mean().items()}

# ----------------------------------------------------------------- quantiles: residual quantiles
best_name = "spot + a_h*last premium + b_h"
p50 = preds[best_name]
res_tr = tr.y - (tr.F_spot + tr.step.map(lambda h: a_h[h][0]) * tr.L_prem + tr.step.map(lambda h: a_h[h][1]))
q = tr.assign(r=res_tr).groupby(["step", "L_dir"]).r.quantile([0.1, 0.9]).unstack()
qq = va[["step", "L_dir"]].join(q, on=["step", "L_dir"])
p10, p90 = p50 + qq[0.1].fillna(0), p50 + qq[0.9].fillna(0)
base_q = tr.assign(e=tr.y - tr.L_imb).groupby("step").e.quantile([0.1, 0.9]).unstack()
bq = va[["step"]].join(base_q, on="step")
R["val_quantiles"] = {
    "baseline_pinball_mean": round((pinball(va.y, va.L_imb + bq[0.1], .1) + pinball(va.y, va.L_imb + bq[0.9], .9)) / 2, 2),
    "baseline_coverage": round(float(((va.y >= va.L_imb + bq[0.1]) & (va.y <= va.L_imb + bq[0.9])).mean()), 3),
    "spot+premium, residual q by (step,dir) pinball_mean": round((pinball(va.y, p10, .1) + pinball(va.y, p90, .9)) / 2, 2),
    "coverage": round(float(((va.y >= p10) & (va.y <= p90)).mean()), 3),
}

# ----------------------------------------------------------------- probabilities: Markov-style
cls = {"up": 1, "down": -1, "none": 0}
trd = tr[tr.y_dir.notna()]
vad = va[va.y_dir.notna()]


def brier_dir(P, y):
    return float(sum((P[k] - (y == v).astype(float)) ** 2 for k, v in cls.items()).mean())


const = {k: float((trd.y_dir == v).mean()) for k, v in cls.items()}
P_const = {k: pd.Series(p, index=vad.index) for k, p in const.items()}
tm = trd.groupby(["step", "L_dir"]).y_dir.value_counts(normalize=True).unstack().fillna(0)
J = vad[["step", "L_dir"]].join(tm, on=["step", "L_dir"])
P_markov = {k: J[v].fillna(const[k]) for k, v in cls.items()}
# Markov + hour of delivery
tm2 = trd.groupby(["step", "L_dir", "hour"]).y_dir.value_counts(normalize=True).unstack()
cnt = trd.groupby(["step", "L_dir", "hour"]).size().rename("n")
J2 = vad[["step", "L_dir", "hour"]].join(tm2, on=["step", "L_dir", "hour"]).join(cnt, on=["step", "L_dir", "hour"])
wgt = (J2.n / (J2.n + 30)).fillna(0)                       # shrink to Markov when few samples
P_mh = {k: wgt * J2[v].fillna(0) + (1 - wgt) * P_markov[k] for k, v in cls.items()}
R["val_brier_direction"] = {"constant (baseline)": round(brier_dir(P_const, vad.y_dir), 4),
                            "Markov P(dir_h | last dir, step)": round(brier_dir(P_markov, vad.y_dir), 4),
                            "Markov + hour (shrunk)": round(brier_dir(P_mh, vad.y_dir), 4)}

vas = va[va.y_hi.notna()]
trs = tr[tr.y_hi.notna()]


def bs(p, y):
    return float(((p - y) ** 2).mean())


spk = {}
for lab, yc, fc in (("high", "y_hi", "L_spk_hi_n16"), ("low", "y_lo", "L_spk_lo_n16")):
    c = trs[yc].mean()
    key = [trs.step, (trs[fc] > 0), trs.L_dir]
    tab = trs.groupby(key)[yc].mean().rename("p")
    tab.index.names = ["step", "rec", "L_dir"]
    j = vas.assign(rec=vas[fc] > 0)[["step", "rec", "L_dir"]].join(tab, on=["step", "rec", "L_dir"]).p.fillna(c)
    spk[lab] = {"constant": round(bs(c, vas[yc]), 4), "P(step, recent spike, last dir)": round(bs(j, vas[yc]), 4)}
R["val_brier_spike"] = spk
R["val_brier_spike_mean"] = {k: round((spk["high"][k] + spk["low"][k]) / 2, 4) for k in spk["high"]}

# ----------------------------------------------------------------- plots
fig, ax = plt.subplots(1, 3, figsize=(16, 4.3))
by_step.plot(ax=ax[0])
ax[0].set(xlabel="step (15 min)", ylabel="MAE EUR/MWh", title="Validation MAE by step")
by_hour.plot(ax=ax[1], legend=False)
ax[1].set(xlabel="delivery hour (local)", ylabel="MAE", title="Validation MAE by delivery hour")
hm = (va.y - va.L_imb).abs().groupby([va.hour, pd.cut(va.step, [0, 4, 8, 16, 24, 32, 40])], observed=True).mean().unstack()
im = ax[2].imshow(hm.values, aspect="auto", cmap="magma_r")
ax[2].set(yticks=range(24), yticklabels=hm.index, xticks=range(hm.shape[1]),
          xticklabels=[str(c) for c in hm.columns], xlabel="step bucket", ylabel="delivery hour",
          title="Persistence MAE: hour x step")
ax[2].tick_params(axis="y", labelsize=6)
plt.colorbar(im, ax=ax[2])
f1 = savefig(fig, "02_baseline_error_by_step_hour.png")

fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(list(a_h), [a for a, _ in a_h.values()], "o-")
ax.set(xlabel="step", ylabel="optimal weight on last known premium", title="Premium decay (L1-optimal shrinkage)")
f2 = savefig(fig, "02_premium_decay.png")
R["figures"] = [f1, f2]
(FIG / "02_results.json").write_text(json.dumps(R, indent=1, default=str))
print(json.dumps(R, indent=1, default=str))
