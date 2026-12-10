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
| MAE (p50) | 43.1813 | Level 1: accuracy |
| Pinball loss p10 | 7.2870 | |
| Pinball loss p90 | 19.9055 | |
| Mean pinball loss p10 and p90 | 13.5963 | Level 1: calibration |
| P10-P90 coverage | 0.5469 | supporting metric (target about 0.80) |
| Brier p_spike_high | 0.1030 | |
| Brier p_spike_low | 0.0992 | |
| Mean Brier, exceptional prices | 0.1011 | Level 1: exceptional prices |
| Three-class Brier, direction | 0.4193 | Level 1: direction |
| Pinball loss p50 | 21.5906 | for information |
| Observed share of high / low quarter-hours | 0.1213 / 0.1296 | for information |
| Baseline MAE (p50) | 66.2033 | for information |
| MAE difference vs baseline (team - baseline) | -23.0220 | for information |
| MAE ratio vs baseline (team / baseline) | 0.6523 | for information |

## Results by forecast horizon

| Hour | Steps | Rows | MAE | Pinball p10/p90 mean | Coverage | Brier spikes | Brier direction |
|---|---|---|---|---|---|---|---|
| 1 | 1-4 | 2688 | 42.3326 | 13.0463 | 0.5655 | 0.0955 | 0.4011 |
| 2 | 5-8 | 2684 | 43.0702 | 13.3036 | 0.5455 | 0.0973 | 0.4128 |
| 3 | 9-12 | 2680 | 43.3216 | 13.4366 | 0.5470 | 0.0992 | 0.4164 |
| 4 | 13-16 | 2676 | 43.1253 | 13.5079 | 0.5478 | 0.1004 | 0.4163 |
| 5 | 17-20 | 2672 | 43.0362 | 13.5999 | 0.5449 | 0.1014 | 0.4151 |
| 6 | 21-24 | 2668 | 43.1615 | 13.7292 | 0.5405 | 0.1025 | 0.4182 |
| 7 | 25-28 | 2664 | 43.3294 | 13.7767 | 0.5368 | 0.1028 | 0.4210 |
| 8 | 29-32 | 2660 | 43.4688 | 13.8225 | 0.5417 | 0.1035 | 0.4259 |
| 9 | 33-36 | 2656 | 43.5482 | 13.8586 | 0.5497 | 0.1039 | 0.4307 |
| 10 | 37-40 | 2652 | 43.4300 | 13.8921 | 0.5490 | 0.1046 | 0.4356 |

Lower is better for MAE, pinball loss and Brier scores. Points are calculated with `score.py --points` after all submissions have been scored.
