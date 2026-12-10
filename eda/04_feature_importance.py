"""EDA 4: feature importance with leak-free LightGBM probes (NOT the final model).

Four probe models on the origin x step dataset (eda/common.py):
  p50   : L1 regression of the imbalance price          -> MAE
  dir   : binary P(up) (p_none fixed at its train share) -> 3-class Brier
  hi/lo : binary spike high / spike low                 -> Brier
Fit on train_for_val (usable before 2026-09-06T21:00Z), fixed rounds (no early stopping on val),
evaluated on validation origins. Importance views: split gain, mean |SHAP| (TreeSHAP via
pred_contrib), grouped permutation on validation, and drop-group retraining (ablation).
Run: python eda/04_feature_importance.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import *  # noqa: E402,F403
import lightgbm as lgb  # noqa: E402

SEED = 0
R = {}
ds = build_dataset()
tr = split(ds, "train_for_val")
va = split(ds, "val")
FEATS = [f for f in FEATURES if f != "L_age_min"]           # constant (always 75 min) -> dropped
GR = {g: [f for f in fs if f in FEATS] for g, fs in GROUPS.items()}

p_none = float((tr.y_dir == 0).mean())
TASKS = {
    "p50": dict(y="y", obj="regression_l1", metric="mae"),
    "dir": dict(y="y_up", obj="binary", metric="brier_dir"),
    "spike_hi": dict(y="y_hi", obj="binary", metric="brier"),
    "spike_lo": dict(y="y_lo", obj="binary", metric="brier"),
}
for d in (tr, va):
    d["y_up"] = (d.y_dir == 1).astype(float).where(d.y_dir.notna())
PARAMS = dict(learning_rate=0.03, num_leaves=31, min_data_in_leaf=200, feature_fraction=0.7,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=SEED, num_threads=8)
ROUNDS = 500


def score(task, y, p, ydir=None):
    if task == "p50":
        return float(np.abs(y - p).mean())
    if task == "dir":
        pu = np.clip(p, 0, 1) * (1 - p_none)
        pdn = (1 - p_none) - pu
        return float(((pu - (ydir == 1)) ** 2 + (pdn - (ydir == -1)) ** 2 + (p_none - (ydir == 0)) ** 2).mean())
    return float(((p - y) ** 2).mean())


def fit(task, feats):
    t = TASKS[task]
    d = tr[tr[t["y"]].notna()]
    params = dict(PARAMS, objective=t["obj"])
    return lgb.train(params, lgb.Dataset(d[feats], d[t["y"]]), ROUNDS)


def evaluate(task, model, X):
    t = TASKS[task]
    m = va[t["y"]].notna()
    return score(task, va.loc[m, t["y"]].to_numpy(), model.predict(X[m.to_numpy()]), va.loc[m, "y_dir"].to_numpy())


baseline_scores = {"p50": 66.20, "dir": 0.4509, "spike_hi": None, "spike_lo": None}
const_hi, const_lo = tr.y_hi.mean(), tr.y_lo.mean()
vs = va[va.y_hi.notna()]
baseline_scores["spike_hi"] = round(float(((const_hi - vs.y_hi) ** 2).mean()), 4)
baseline_scores["spike_lo"] = round(float(((const_lo - vs.y_lo) ** 2).mean()), 4)

rng = np.random.default_rng(SEED)
imp, perf, ablation = {}, {}, {}
shap_step = {}
for task in TASKS:
    model = fit(task, FEATS)
    X = va[FEATS].to_numpy()
    s0 = evaluate(task, model, X)
    perf[task] = {"probe": round(s0, 4), "baseline": baseline_scores[task],
                  "skill_vs_baseline": round(1 - s0 / baseline_scores[task], 3)}
    gain = pd.Series(model.feature_importance("gain"), index=FEATS)
    sample = va.sample(min(8000, len(va)), random_state=SEED)
    contrib = model.predict(sample[FEATS], pred_contrib=True)[:, :-1]
    shap = pd.Series(np.abs(contrib).mean(0), index=FEATS)
    # per-step-bucket grouped SHAP
    sb = pd.cut(sample.step, [0, 4, 8, 16, 24, 40]).astype(str).to_numpy()
    cdf = pd.DataFrame(np.abs(contrib), columns=FEATS)
    gdf = pd.DataFrame({g: cdf[fs].sum(1) for g, fs in GR.items()})
    shap_step[task] = gdf.groupby(sb).mean()
    # grouped permutation (3 repeats), metric increase
    pg = {}
    for g, fs in GR.items():
        idx = [FEATS.index(f) for f in fs]
        deltas = []
        for _ in range(3):
            Xp = X.copy()
            perm = rng.permutation(len(Xp))
            Xp[:, idx] = Xp[perm][:, idx]                      # joint permutation keeps within-group structure
            deltas.append(evaluate(task, model, Xp) - s0)
        pg[g] = float(np.mean(deltas))
    # single-feature permutation for top-15 SHAP features
    pf = {}
    for f in shap.sort_values(ascending=False).index[:15]:
        i = FEATS.index(f)
        Xp = X.copy()
        Xp[:, i] = rng.permutation(Xp[:, i])
        pf[f] = evaluate(task, model, Xp) - s0
    # drop-group ablation (retrain without the group)
    ab = {}
    for g, fs in GR.items():
        keep = [f for f in FEATS if f not in fs]
        ab[g] = evaluate(task, fit(task, keep), va[keep].to_numpy()) - s0
    imp[task] = {"gain_share": (gain / gain.sum()), "shap": shap / shap.sum(),
                 "perm_group": pd.Series(pg), "perm_feature": pd.Series(pf), "drop_group": pd.Series(ab)}
    ablation[task] = ab
    print(task, perf[task], flush=True)

R["validation_performance_of_probes"] = perf
R["top_features_by_shap_share"] = {t: v["shap"].sort_values(ascending=False).head(12).round(3).to_dict()
                                   for t, v in imp.items()}
R["grouped_permutation_delta(metric increase)"] = {t: v["perm_group"].sort_values(ascending=False).round(4).to_dict()
                                                   for t, v in imp.items()}
R["drop_group_retrain_delta(metric increase; <0 = group hurts)"] = {
    t: v["drop_group"].sort_values(ascending=False).round(4).to_dict() for t, v in imp.items()}
R["single_feature_permutation_delta"] = {t: v["perm_feature"].sort_values(ascending=False).round(4).to_dict()
                                         for t, v in imp.items()}

# tables
tab = pd.concat({t: pd.DataFrame({k: v[k] for k in ("gain_share", "shap")}) for t, v in imp.items()}, axis=1)
tab.round(4).to_csv(FIG / "04_feature_importance_table.csv")
gtab = pd.concat({t: pd.DataFrame({k: v[k] for k in ("perm_group", "drop_group")}) for t, v in imp.items()}, axis=1)
gtab.round(5).to_csv(FIG / "04_group_importance_table.csv")

# plots
fig, axs = plt.subplots(1, 4, figsize=(20, 7))
for ax, (t, v) in zip(axs, imp.items()):
    s = v["shap"].sort_values().tail(20)
    ax.barh(s.index, s.values)
    ax.set(title=f"{t}: mean |SHAP| share (top 20)\nval {perf[t]['probe']} vs baseline {perf[t]['baseline']}")
    ax.tick_params(axis="y", labelsize=7)
f1 = savefig(fig, "04_shap_top_features.png")

fig, axs = plt.subplots(2, 4, figsize=(20, 8))
for j, (t, v) in enumerate(imp.items()):
    for i, k in enumerate(("perm_group", "drop_group")):
        s = v[k].sort_values()
        axs[i, j].barh(s.index, s.values, color=np.where(s.values >= 0, "tab:green", "tab:red"))
        axs[i, j].axvline(0, c="k", lw=0.8)
        axs[i, j].set(title=f"{t}: {'grouped permutation' if i == 0 else 'drop-group retrain'} Δmetric")
        axs[i, j].tick_params(axis="y", labelsize=7)
f2 = savefig(fig, "04_group_importance.png")

fig, axs = plt.subplots(1, 4, figsize=(20, 4.5))
for ax, (t, m) in zip(axs, shap_step.items()):
    m = m.reindex(sorted(m.index, key=lambda s: float(s.strip("(]").split(",")[0])))
    share = m.div(m.sum(1), axis=0)
    im = ax.imshow(share.T.values, aspect="auto", cmap="viridis")
    ax.set(xticks=range(len(share)), xticklabels=share.index, yticks=range(share.shape[1]),
           yticklabels=share.columns, title=f"{t}: SHAP share by step bucket")
    ax.tick_params(labelsize=7)
    plt.colorbar(im, ax=ax)
f3 = savefig(fig, "04_shap_by_step.png")
R["shap_group_share_by_step"] = {t: m.div(m.sum(1), axis=0).round(3).to_dict(orient="index") for t, m in shap_step.items()}
R["figures"] = [f1, f2, f3]
(FIG / "04_results.json").write_text(json.dumps(R, indent=1, default=str))
print(json.dumps(R, indent=1, default=str))
