# V2 — direction mixture ("two-branch") model, raw V1 features

**Idea.** The imbalance price is spot plus a premium whose sign and size are set by the dominating
mFRR direction (EDA §1, §3, §7):

| Direction | Price behaviour |
|---|---|
| up | price = spot + premium. The median premium is about +25 and almost independent of spot. |
| down | price falls towards about 0.1 × spot |
| none | price = spot (0.2 % of quarters) |

So V2 forecasts a **mixture distribution** and reads every output from it:

```
F(x) = p_up · F_up(x) + p_down · F_down(x) + p_none · 1[x ≥ spot]
p10/p50/p90   = quantiles of F                     (p50 = mixture median, MAE-optimal)
p_spike_high  = 1 − F(spot + 50),  p_spike_low = F(spot − 50)
```

**Components.** All are LightGBM, with the same 61 raw features and hyper-parameters as V1.

| Component | Model | Training rows |
|---|---|---|
| p_up | binary up vs not-up (identical to V1); p_none = training share | all |
| F_up | 11 quantile models (2 … 98 %) of **price − spot** | target direction = up |
| F_down | 11 quantile models of **price** | target direction = down |
| diagnostic only | conditional spike classifiers P(high \| up) and P(low \| down) | up / down rows |

The conditional CDFs are piecewise linear through the knots, with linear tail extensions. The
mixture is inverted exactly, row by row.

**Design choice made on validation.** Spike probabilities come from the mixture CDF
(`SPIKE_SOURCE="mixture"`) and not from the conditional classifiers. The mixture route scored better
(spike Brier 0.0958 vs 0.0989) and keeps all 8 outputs on one distribution.

**Explanation per row.**
- `top_drivers` = `dir:<top feature of P(up)>;price:<top 2 features of the mixture centre>`
- `outputs/branch_detail_<mode>.csv` gives, per row: "if up: median …", "if down: median …",
  P(high | up) and P(low | down). These are the building blocks for the dashboard and the reasoning
  chain (`outputs/example_origin_val.png` *(figure not included in the public repo: it plots individual Nord Pool spot prices, which are licensed)*).
- The p50 attribution is a first-order decomposition of the mixture centre:
  (direction SHAP × branch gap) + P-weighted branch-median SHAP.

## Run (from the starter package root)
```
python models/V2/train_predict.py val    # ~5 min
python models/V2/train_predict.py test   # ~5 min -> outputs/forecast_backtest.csv
python models/compare.py
```
