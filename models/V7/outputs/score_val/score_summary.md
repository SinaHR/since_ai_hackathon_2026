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
| MAE (p50) | 42.3007 | Level 1: accuracy |
| Pinball loss p10 | 6.2099 | |
| Pinball loss p90 | 16.8268 | |
| Mean pinball loss p10 and p90 | 11.5184 | Level 1: calibration |
| P10-P90 coverage | 0.8134 | supporting metric (target about 0.80) |
| Brier p_spike_high | 0.1006 | |
| Brier p_spike_low | 0.0857 | |
| Mean Brier, exceptional prices | 0.0932 | Level 1: exceptional prices |
| Three-class Brier, direction | 0.4090 | Level 1: direction |
| Pinball loss p50 | 21.1504 | for information |
| Observed share of high / low quarter-hours | 0.1213 / 0.1296 | for information |
| Baseline MAE (p50) | 66.2033 | for information |
| MAE difference vs baseline (team - baseline) | -23.9026 | for information |
| MAE ratio vs baseline (team / baseline) | 0.6390 | for information |

## Results by forecast horizon

| Hour | Steps | Rows | MAE | Pinball p10/p90 mean | Coverage | Brier spikes | Brier direction |
|---|---|---|---|---|---|---|---|
| 1 | 1-4 | 2688 | 40.8484 | 10.9890 | 0.8222 | 0.0887 | 0.3942 |
| 2 | 5-8 | 2684 | 41.4361 | 11.1266 | 0.8115 | 0.0905 | 0.4030 |
| 3 | 9-12 | 2680 | 41.8705 | 11.3231 | 0.8127 | 0.0912 | 0.4067 |
| 4 | 13-16 | 2676 | 41.7922 | 11.3555 | 0.8102 | 0.0914 | 0.4049 |
| 5 | 17-20 | 2672 | 41.9011 | 11.4191 | 0.8140 | 0.0928 | 0.4042 |
| 6 | 21-24 | 2668 | 42.4328 | 11.6293 | 0.8175 | 0.0941 | 0.4085 |
| 7 | 25-28 | 2664 | 42.6643 | 11.7428 | 0.8134 | 0.0946 | 0.4112 |
| 8 | 29-32 | 2660 | 43.0817 | 11.7988 | 0.8139 | 0.0952 | 0.4144 |
| 9 | 33-36 | 2656 | 43.2265 | 11.8649 | 0.8099 | 0.0961 | 0.4189 |
| 10 | 37-40 | 2652 | 43.7896 | 11.9478 | 0.8088 | 0.0973 | 0.4239 |

Lower is better for MAE, pinball loss and Brier scores. Points are calculated with `score.py --points` after all submissions have been scored.
