# Score summary

- Scorer version: 0.1.1
- Schema version: 1.0
- Submission: validation_forecast.csv
- Actuals: actuals_validation.csv
- Spike margin: 50.00 EUR/MWh
- Rows in submission: 26880
- Rows scored (price metrics): 26700; skipped (no actual): 180
- Rows scored (exceptional prices): 26700
- Rows scored (direction): 26700

## Overall results

| Metric | Value | Use |
|---|---|---|
| MAE (p50) | 41.8929 | Level 1: accuracy |
| Pinball loss p10 | 6.1935 | |
| Pinball loss p90 | 16.8039 | |
| Mean pinball loss p10 and p90 | 11.4987 | Level 1: calibration |
| P10-P90 coverage | 0.8219 | supporting metric (target about 0.80) |
| Brier p_spike_high | 0.0997 | |
| Brier p_spike_low | 0.0839 | |
| Mean Brier, exceptional prices | 0.0918 | Level 1: exceptional prices |
| Three-class Brier, direction | 0.4072 | Level 1: direction |
| Pinball loss p50 | 20.9465 | for information |
| Observed share of high / low quarter-hours | 0.1213 / 0.1296 | for information |
| Baseline MAE (p50) | 66.2033 | for information |
| MAE difference vs baseline (team - baseline) | -24.3104 | for information |
| MAE ratio vs baseline (team / baseline) | 0.6328 | for information |

## Results by forecast horizon

| Hour | Steps | Rows | MAE | Pinball p10/p90 mean | Coverage | Brier spikes | Brier direction |
|---|---|---|---|---|---|---|---|
| 1 | 1-4 | 2688 | 39.1172 | 10.7640 | 0.8237 | 0.0852 | 0.3716 |
| 2 | 5-8 | 2684 | 40.5185 | 11.0062 | 0.8137 | 0.0887 | 0.3980 |
| 3 | 9-12 | 2680 | 41.8287 | 11.3083 | 0.8287 | 0.0898 | 0.4069 |
| 4 | 13-16 | 2676 | 41.8372 | 11.3572 | 0.8236 | 0.0904 | 0.4059 |
| 5 | 17-20 | 2672 | 41.7339 | 11.4182 | 0.8260 | 0.0915 | 0.4049 |
| 6 | 21-24 | 2668 | 42.2082 | 11.6325 | 0.8253 | 0.0927 | 0.4095 |
| 7 | 25-28 | 2664 | 42.6697 | 11.7367 | 0.8224 | 0.0941 | 0.4129 |
| 8 | 29-32 | 2660 | 42.9023 | 11.8559 | 0.8173 | 0.0947 | 0.4180 |
| 9 | 33-36 | 2656 | 42.8682 | 11.9030 | 0.8178 | 0.0950 | 0.4205 |
| 10 | 37-40 | 2652 | 43.2919 | 12.0216 | 0.8209 | 0.0958 | 0.4247 |

Lower is better for MAE, pinball loss and Brier scores. Points are calculated with `score.py --points` after all submissions have been scored.
