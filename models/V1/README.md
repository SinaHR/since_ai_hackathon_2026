# V1 — raw features, no normalisation (reference model)

**Idea.** Use the leak-free origin × step dataset exactly as built: raw MW and EUR levels, with no
normalisation, no regime or recency weighting and no structural decomposition. It is the reference
that later versions must beat.

**Model.** Six independent global LightGBM models, with step as a feature:

| Output | Model |
|---|---|
| p10, p50, p90 | quantile regression of the imbalance price (α = 0.1 / 0.5 / 0.9) |
| p_up | binary up vs not-up; p_none = its training share (0.2 %); p_down = 1 − p_up − p_none |
| p_spike_high, p_spike_low | two binary classifiers |

Post-processing:
- quantiles are sorted, so they never cross
- probabilities are clipped to [0, 1]
- the two spike probabilities are rescaled if their sum exceeds 1

Hyper-parameters are fixed and were never tuned on validation: lr 0.03, 31 leaves,
min_data_in_leaf 200, 500 rounds, seed 0. There are 61 features in 10 groups (see `features.py`).

`top_drivers` holds the three features with the largest |SHAP| in the p50 model for that row.
`data_cutoff_utc` is the latest observation timestamp used from the lagged sources.

**Leakage controls.**
- `features.py` takes lagged sources as-of the origin via `first_usable_origin_utc` (monotone,
  checked).
- Future-known inputs are asserted to be available at the origin.
- Training rows need origin < cut-off **and** target fu ≤ cut-off: 2026-09-06T21:00Z for
  validation, 2026-10-04T21:00Z for test.

## Run (from the starter package root)
```
python models/V1/train_predict.py val    # ~2 min: fit, forecast validation, validate, score
python models/V1/train_predict.py test   # ~2 min: fit on all training data -> outputs/forecast_backtest.csv
python models/compare.py                 # cross-version table -> models/comparison.md
```

## Layout
- `features.py`: frozen copy of the EDA dataset builder. The cache goes to `data/` and is never
  committed, because it contains spot values.
- `train_predict.py`: training, prediction, submission, scoring and explainability summary.
- `outputs/`:
  - `validation_forecast.csv` and `score_val/`
  - `forecast_backtest.csv`
  - `explain_summary.json` and `shap_global_val.png`
