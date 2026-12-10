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
| MAE (p50) | 42.0944 | Level 1: accuracy |
| Pinball loss p10 | 6.2105 | |
| Pinball loss p90 | 16.8075 | |
| Mean pinball loss p10 and p90 | 11.5090 | Level 1: calibration |
| P10-P90 coverage | 0.8169 | supporting metric (target about 0.80) |
| Brier p_spike_high | 0.1005 | |
| Brier p_spike_low | 0.0847 | |
| Mean Brier, exceptional prices | 0.0926 | Level 1: exceptional prices |
| Three-class Brier, direction | 0.4101 | Level 1: direction |
| Pinball loss p50 | 21.0472 | for information |
| Observed share of high / low quarter-hours | 0.1213 / 0.1296 | for information |
| Baseline MAE (p50) | 66.2033 | for information |
| MAE difference vs baseline (team - baseline) | -24.1089 | for information |
| MAE ratio vs baseline (team / baseline) | 0.6358 | for information |

## Results by forecast horizon

| Hour | Steps | Rows | MAE | Pinball p10/p90 mean | Coverage | Brier spikes | Brier direction |
|---|---|---|---|---|---|---|---|
| 1 | 1-4 | 2688 | 40.4541 | 10.9464 | 0.8140 | 0.0885 | 0.3945 |
| 2 | 5-8 | 2684 | 41.2814 | 11.1018 | 0.8085 | 0.0900 | 0.4052 |
| 3 | 9-12 | 2680 | 41.6367 | 11.2955 | 0.8179 | 0.0908 | 0.4082 |
| 4 | 13-16 | 2676 | 41.6689 | 11.3770 | 0.8225 | 0.0910 | 0.4046 |
| 5 | 17-20 | 2672 | 41.5661 | 11.4019 | 0.8219 | 0.0922 | 0.4030 |
| 6 | 21-24 | 2668 | 42.2066 | 11.6072 | 0.8186 | 0.0934 | 0.4107 |
| 7 | 25-28 | 2664 | 42.5253 | 11.7035 | 0.8161 | 0.0943 | 0.4127 |
| 8 | 29-32 | 2660 | 42.8378 | 11.8305 | 0.8150 | 0.0946 | 0.4164 |
| 9 | 33-36 | 2656 | 43.1895 | 11.8909 | 0.8148 | 0.0948 | 0.4198 |
| 10 | 37-40 | 2652 | 43.6159 | 11.9493 | 0.8194 | 0.0962 | 0.4258 |

Lower is better for MAE, pinball loss and Brier scores. Points are calculated with `score.py --points` after all submissions have been scored.
