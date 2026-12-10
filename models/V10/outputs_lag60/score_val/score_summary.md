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
| MAE (p50) | 41.9358 | Level 1: accuracy |
| Pinball loss p10 | 6.2031 | |
| Pinball loss p90 | 16.7786 | |
| Mean pinball loss p10 and p90 | 11.4909 | Level 1: calibration |
| P10-P90 coverage | 0.8154 | supporting metric (target about 0.80) |
| Brier p_spike_high | 0.1001 | |
| Brier p_spike_low | 0.0847 | |
| Mean Brier, exceptional prices | 0.0924 | Level 1: exceptional prices |
| Three-class Brier, direction | 0.4069 | Level 1: direction |
| Pinball loss p50 | 20.9679 | for information |
| Observed share of high / low quarter-hours | 0.1213 / 0.1296 | for information |
| Baseline MAE (p50) | 66.2033 | for information |
| MAE difference vs baseline (team - baseline) | -24.2675 | for information |
| MAE ratio vs baseline (team / baseline) | 0.6334 | for information |

## Results by forecast horizon

| Hour | Steps | Rows | MAE | Pinball p10/p90 mean | Coverage | Brier spikes | Brier direction |
|---|---|---|---|---|---|---|---|
| 1 | 1-4 | 2688 | 40.4571 | 10.9439 | 0.8166 | 0.0882 | 0.3919 |
| 2 | 5-8 | 2684 | 41.1181 | 11.0928 | 0.8133 | 0.0898 | 0.4016 |
| 3 | 9-12 | 2680 | 41.4881 | 11.2886 | 0.8153 | 0.0905 | 0.4049 |
| 4 | 13-16 | 2676 | 41.4505 | 11.3453 | 0.8169 | 0.0907 | 0.4022 |
| 5 | 17-20 | 2672 | 41.3857 | 11.3913 | 0.8185 | 0.0920 | 0.4010 |
| 6 | 21-24 | 2668 | 42.0300 | 11.5922 | 0.8186 | 0.0933 | 0.4069 |
| 7 | 25-28 | 2664 | 42.3532 | 11.7033 | 0.8134 | 0.0940 | 0.4092 |
| 8 | 29-32 | 2660 | 42.7291 | 11.7896 | 0.8147 | 0.0944 | 0.4126 |
| 9 | 33-36 | 2656 | 42.9791 | 11.8528 | 0.8110 | 0.0950 | 0.4166 |
| 10 | 37-40 | 2652 | 43.4035 | 11.9223 | 0.8156 | 0.0963 | 0.4223 |

Lower is better for MAE, pinball loss and Brier scores. Points are calculated with `score.py --points` after all submissions have been scored.
