"""EDA round 2: re-read the data through the models' validation outputs (V1-V6).

Uses only validation-period targets (deliveries before 2026-10-04T21:00Z = actuals_validation.csv
coverage), the models' validation forecasts and the leak-free origin x step dataset of V6.
Aggregates only (no spot rows printed).  Run: python eda/05_model_diagnostics.py [VERSION]  (default V6)
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import *  # noqa: E402,F403
from scipy.stats import spearmanr  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

VER = sys.argv[1] if len(sys.argv) > 1 else "V6"
TAG = "" if VER == "V6" else f"_{VER}"   # V6 keeps the round-2 file names
R = {"version": VER}
MOD = ROOT / "models"
ds = pd.read_parquet(MOD / VER / "data/origin_step_dataset.parquet")
ds = ds[(ds.origin >= VAL_START) & (ds.origin < VAL_END) & (ds.delivery < VAL_END) & ds.y.notna()].copy()
ds["key_o"] = ds.origin.dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def load_sub(path, tag):
    s = pd.read_csv(path)
    s = s.rename(columns={c: f"{tag}_{c}" for c in s.columns if c not in ("forecast_origin_utc", "step")})
    return s


v = ds.merge(load_sub(MOD / VER / "outputs/validation_forecast.csv", "m"), left_on=["key_o", "step"],
             right_on=["forecast_origin_utc", "step"], how="inner")
v = v.merge(load_sub(ROOT / "baseline_output/validation/forecast_backtest.csv", "b"),
            on=["forecast_origin_utc", "step"], how="inner")
v = v.merge(pd.read_csv(MOD / VER / "outputs/branch_detail_val.csv"), on=["forecast_origin_utc", "step"], how="left")
v["up"] = (v.y_dir == 1).astype(float)
v["err"] = (v.y - v.m_p50).abs()
v["err_b"] = (v.y - v.b_p50).abs()
v["r"] = v.y - v.m_p50                                   # signed price residual
v["e_dir"] = v.up - v.m_p_up                             # direction residual
v["call_up"] = v.m_p_up > 0.5
v["call_ok"] = v.call_up == (v.y_dir == 1)
v["spike"] = (v.y_hi == 1) | (v.y_lo == 1)
v["sb"] = pd.cut(v.step, [0, 4, 8, 16, 24, 40])
v["day"] = v.delivery.dt.tz_convert("Europe/Helsinki").dt.date
R["rows"] = len(v)
R["check_MAE"] = round(float(v.err.mean()), 3)

# ------------------------------------------------------------------ A. error anatomy
tot = v.err.sum()
A = {
    "MAE V6 / baseline": [round(v.err.mean(), 2), round(v.err_b.mean(), 2)],
    "MAE | realised up / down": [round(v.err[v.up == 1].mean(), 1), round(v.err[v.y_dir == -1].mean(), 1)],
    "share of V6 abs error from realised-up rows (share of rows)": [round(v.err[v.up == 1].sum() / tot, 3), round(v.up.mean(), 3)],
    "share of V6 abs error from spike rows (share of rows)": [round(v.err[v.spike].sum() / tot, 3), round(v.spike.mean(), 3)],
    "share of V6 abs error from top-1% rows": round(v.err.nlargest(len(v) // 100).sum() / tot, 3),
    "direction call correct (p_up>0.5 rule)": round(v.call_ok.mean(), 3),
    "MAE | call correct / wrong": [round(v.err[v.call_ok].mean(), 1), round(v.err[~v.call_ok].mean(), 1)],
    "MAE | realised up & p_up<0.3 (surprise up)": round(v.err[(v.up == 1) & (v.m_p_up < 0.3)].mean(), 1),
    "share of rows realised up with p_up<0.3": round(((v.up == 1) & (v.m_p_up < 0.3)).mean(), 3),
    "share of V6 error from 'surprise up' rows": round(v.err[(v.up == 1) & (v.m_p_up < 0.3)].sum() / tot, 3),
}
daily = v.groupby("day").agg(mae=("err", "mean"), mae_b=("err_b", "mean"), spike=("spike", "mean"),
                             up=("up", "mean"), spot=("F_spot", "mean"), abs_err=("err", "sum"))
daily["skill"] = 1 - daily.mae / daily.mae_b
A["days V6 worse than baseline"] = f"{int((daily.skill < 0).sum())} of {len(daily)}"
A["share of V6 error on the worst 10% days"] = round(daily.abs_err.nlargest(max(1, len(daily) // 10)).sum() / daily.abs_err.sum(), 3)
A["spearman(daily MAE, daily spike share)"] = round(spearmanr(daily.mae, daily.spike).statistic, 3)
A["spearman(daily skill, daily spike share)"] = round(spearmanr(daily.skill, daily.spike).statistic, 3)
A["MAE by step bucket V6 / baseline"] = {str(k): [round(g.err.mean(), 1), round(g.err_b.mean(), 1)] for k, g in v.groupby("sb", observed=True)}
R["A_error_anatomy"] = A

# ------------------------------------------------------------------ B. probability quality
def brier_decomp(p, y, bins=10):
    """Murphy decomposition: BS = reliability - resolution + uncertainty."""
    b = np.clip((p * bins).astype(int), 0, bins - 1)
    df = pd.DataFrame({"p": p, "y": y, "b": b})
    g = df.groupby("b").agg(n=("y", "size"), pm=("p", "mean"), om=("y", "mean"))
    ybar = y.mean()
    rel = float((g.n * (g.pm - g.om) ** 2).sum() / len(df))
    res = float((g.n * (g.om - ybar) ** 2).sum() / len(df))
    unc = float(ybar * (1 - ybar))
    return {"brier": round(float(((p - y) ** 2).mean()), 4), "reliability": round(rel, 4),
            "resolution": round(res, 4), "uncertainty": round(unc, 4)}, g


B = {}
rel_tables = {}
for name, p, y in (("P(up)", v.m_p_up, v.up), ("P(spike high)", v.m_p_spike_high, v.y_hi),
                   ("P(spike low)", v.m_p_spike_low, v.y_lo)):
    d, g = brier_decomp(p.to_numpy(), y.to_numpy())
    d["AUC"] = round(roc_auc_score(y, p), 3)
    d["mean p vs observed"] = [round(float(p.mean()), 3), round(float(y.mean()), 3)]
    B[name] = d
    rel_tables[name] = g
B["AUC P(up) by step bucket"] = {str(k): round(roc_auc_score(g.up, g.m_p_up), 3) for k, g in v.groupby("sb", observed=True)}
B["std of P(up) by step bucket (sharpness)"] = {str(k): round(float(g.m_p_up.std()), 3) for k, g in v.groupby("sb", observed=True)}
B["AUC P(up) of last-known direction alone, step 1 / 40"] = [
    round(roc_auc_score(v[v.step == 1].up, v[v.step == 1].L_dir), 3),
    round(roc_auc_score(v[v.step == 40].up, v[v.step == 40].L_dir), 3)]
R["B_probability_quality"] = B

# ------------------------------------------------------------------ C. band diagnostics
v["below"] = (v.y < v.m_p10).astype(float)
v["above"] = (v.y > v.m_p90).astype(float)
C = {}
for lab, g in (("realised up", v[v.up == 1]), ("realised down", v[v.y_dir == -1]),
               ("spike high", v[v.y_hi == 1]), ("spike low", v[v.y_lo == 1]), ("no spike", v[~v.spike])):
    C[lab] = {"below p10": round(g.below.mean(), 3), "above p90": round(g.above.mean(), 3), "n": len(g)}
pb = pd.cut(v.m_p_up, [0, .2, .4, .6, .8, 1.0])
C["by P(up) bin"] = {str(k): {"below p10": round(g.below.mean(), 3), "above p90": round(g.above.mean(), 3)}
                     for k, g in v.groupby(pb, observed=True)}
C["by hour (local): above p90"] = v.groupby("hour").above.mean().round(3).to_dict()
C["by hour (local): below p10"] = v.groupby("hour").below.mean().round(3).to_dict()
# a misses: magnitude of exceedances above p90 when realised up
ex = (v.y - v.m_p90)[v.above == 1]
C["exceedance above p90 (EUR) median / p90"] = [round(float(ex.median()), 1), round(float(ex.quantile(.9)), 1)]
R["C_band_diagnostics"] = C

# ------------------------------------------------------------------ D. residual structure
cand = [c for c in ds.columns if c.startswith(("L_", "M_", "N_", "F_"))] + ["hour", "qh", "step", "holiday", "wd"]
rows = []
for f in cand:
    x = v[f]
    if x.nunique() < 2:
        continue
    rows.append({"feature": f,
                 "rho(dir residual)": spearmanr(x, v.e_dir, nan_policy="omit").statistic,
                 "rho(price residual)": spearmanr(x, v.r, nan_policy="omit").statistic,
                 "rho(|price residual|)": spearmanr(x, v.err, nan_policy="omit").statistic})
res = pd.DataFrame(rows).set_index("feature")
res.round(4).to_csv(FIG / f"05_residual_correlations{TAG}.csv")
D = {k: res[k].abs().sort_values(ascending=False).head(8).index.map(lambda f: (f, round(res.loc[f, k], 3))).tolist()
     for k in res.columns}
# new candidate signals (not model features)
v["origin_hour"] = v.origin.dt.tz_convert("Europe/Helsinki").dt.hour
v["spot_day_rank"] = v.groupby(v.delivery.dt.tz_convert("Europe/Helsinki").dt.date).F_spot.rank(pct=True)
v["spot_step_change"] = (v.F_spot - v.groupby("origin").F_spot.shift(1)).fillna(0)          # within-window
v["hours_since_spike"] = None
new = {}
for f in ("origin_hour", "spot_day_rank", "spot_step_change", "qh"):
    new[f] = {"rho(dir residual)": round(spearmanr(v[f], v.e_dir, nan_policy="omit").statistic, 3),
              "rho(price residual)": round(spearmanr(v[f], v.r, nan_policy="omit").statistic, 3)}
D["candidate signals not in the model"] = new
D["direction residual by qh (mean)"] = v.groupby("qh").e_dir.mean().round(3).to_dict()
D["direction residual by hour (mean)"] = v.groupby("hour").e_dir.mean().round(3).to_dict()
D["price residual by hour (median)"] = v.groupby("hour").r.median().round(1).to_dict()
# persistence of errors across origins for the SAME delivery quarter (is there a missing state?)
same = v.pivot_table(index="delivery", columns="step", values="e_dir")
D["corr of direction residual for same delivery: step 5 vs step 9 (one hour later origin)"] = round(
    float(same[5].corr(same[9])), 3)
D["corr of direction residual for same delivery: step 5 vs step 37"] = round(float(same[5].corr(same[37])), 3)
# errors across consecutive steps of one origin
v_sorted = v.sort_values(["origin", "step"])
lag1 = v_sorted.groupby("origin").e_dir.shift(1)
D["corr of direction residual, consecutive steps of one origin"] = round(float(v_sorted.e_dir.corr(lag1)), 3)
R["D_residual_structure"] = D

# ------------------------------------------------------------------ E. revisit round-1 claims
E = {}
dn = v[v.y_dir == -1]
k = np.polyfit(v.F_spot, v.down_median, 1)
E["down-branch median ~ a*spot + b  (model-implied kappa)"] = [round(k[0], 3), round(k[1], 2)]
E["realised down: median imb/spot (spot>5)"] = round(float((dn.y / dn.F_spot)[dn.F_spot > 5].median()), 3)
E["up-branch median premium: median, spearman with spot"] = [
    round(float((v.up_median - v.F_spot).median()), 1), round(spearmanr(v.up_median - v.F_spot, v.F_spot).statistic, 3)]
E["realised up premium median"] = round(float(v.y_prem[v.up == 1].median()), 1)
E["share of persistence (baseline) error on direction switches vs V6 error on switches"] = [
    round(v.err_b[v.y_dir != v.L_dir].sum() / v.err_b.sum(), 3), round(v.err[v.y_dir != v.L_dir].sum() / tot, 3)]
E["P(spike low | spot<=30) predicted vs observed"] = [round(float(v.m_p_spike_low[v.F_spot <= 30].mean()), 4),
                                                      round(float(v.y_lo[v.F_spot <= 30].mean()), 4)]
E["P(spike low | spot>100) predicted vs observed"] = [round(float(v.m_p_spike_low[v.F_spot > 100].mean()), 3),
                                                      round(float(v.y_lo[v.F_spot > 100].mean()), 3)]
R["E_claims_revisited"] = E

# ------------------------------------------------------------------ F. version progression by component
prog = {}
for ver in sorted(d.name for d in MOD.glob("V*") if (d / "outputs/score_val/score_by_horizon.csv").exists()):
    s = pd.read_csv(MOD / f"{ver}/outputs/score_val/score_by_horizon.csv")
    prog[ver] = {"MAE h1": round(float(s.mae_p50.iloc[0]), 2), "MAE h10": round(float(s.mae_p50.iloc[-1]), 2),
                 "dirBrier h1": round(float(s.brier_direction.iloc[0]), 4),
                 "dirBrier h10": round(float(s.brier_direction.iloc[-1]), 4)}
R["F_version_progression_by_horizon"] = prog

# ------------------------------------------------------------------ plots
fig, axs = plt.subplots(1, 3, figsize=(16, 4.6))
for ax, (name, g) in zip(axs, rel_tables.items()):
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.scatter(g.pm, g.om, s=np.sqrt(g.n) * 3, alpha=0.7)
    ax.plot(g.pm, g.om, "-", alpha=0.5)
    d = B[name]
    ax.set(xlabel="predicted", ylabel="observed frequency",
           title=f"{VER} {name}\nBrier {d['brier']} = rel {d['reliability']} − res {d['resolution']} + unc {d['uncertainty']}")
f1 = savefig(fig, f"05_reliability{TAG}.png")

fig, axs = plt.subplots(1, 3, figsize=(17, 4.5))
axs[0].plot(range(len(daily)), daily.mae, "o-", label=VER)
axs[0].plot(range(len(daily)), daily.mae_b, "s--", alpha=0.6, label="baseline")
ax2 = axs[0].twinx()
ax2.bar(range(len(daily)), daily.spike, alpha=0.15, color="red", label="spike share")
ax2.set_ylabel("spike share")
axs[0].set(xlabel="validation day", ylabel="daily MAE", title="Daily MAE vs spike share")
axs[0].legend(loc="upper left")
cats = {"call ok": v.err[v.call_ok].sum() / tot, "call wrong": v.err[~v.call_ok].sum() / tot}
sub = pd.DataFrame({"share of rows": [v.call_ok.mean(), (~v.call_ok).mean(), v.spike.mean(), v.up.mean()],
                    "share of |error|": [cats["call ok"], cats["call wrong"], v.err[v.spike].sum() / tot,
                                         v.err[v.up == 1].sum() / tot]},
                   index=["direction call ok", "direction call wrong", "spike rows", "realised up"])
sub.plot.barh(ax=axs[1])
axs[1].set(title=f"Where {VER}'s absolute error comes from")
hb = pd.DataFrame({"below p10": v.groupby("hour").below.mean(), "above p90": v.groupby("hour").above.mean()})
hb.plot(ax=axs[2], marker="o")
axs[2].axhline(0.1, c="k", lw=0.8, ls="--")
axs[2].set(xlabel="delivery hour (local)", title=f"{VER} band misses by hour (target 0.10 each)")
f2 = savefig(fig, f"05_error_anatomy{TAG}.png")

fig, ax = plt.subplots(figsize=(8, 7))
top = res["rho(dir residual)"].abs().sort_values().tail(15).index
y_ = np.arange(len(top))
ax.barh(y_ - 0.2, res.loc[top, "rho(dir residual)"], 0.4, label="direction residual")
ax.barh(y_ + 0.2, res.loc[top, "rho(price residual)"], 0.4, label="price residual")
ax.set_yticks(y_, top, fontsize=7)
ax.axvline(0, c="k", lw=0.8)
ax.set(xlabel=f"Spearman ρ with {VER} residual", title=f"Signal left in {VER} residuals (top 15 by direction ρ)")
ax.legend()
f3 = savefig(fig, f"05_residual_signal{TAG}.png")
R["figures"] = [f1, f2, f3]
(FIG / f"05_results{TAG}.json").write_text(json.dumps(R, indent=1, default=str))
print(json.dumps(R, indent=1, default=str))
