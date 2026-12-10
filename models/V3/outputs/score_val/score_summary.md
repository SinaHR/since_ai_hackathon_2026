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
| MAE (p50) | 44.1102 | Level 1: accuracy |
| Pinball loss p10 | 7.1719 | |
| Pinball loss p90 | 17.7601 | |
| Mean pinball loss p10 and p90 | 12.4660 | Level 1: calibration |
| P10-P90 coverage | 0.6472 | supporting metric (target about 0.80) |
| Brier p_spike_high | 0.1017 | |
| Brier p_spike_low | 0.0961 | |
| Mean Brier, exceptional prices | 0.0989 | Level 1: exceptional prices |
| Three-class Brier, direction | 0.4286 | Level 1: direction |
| Pinball loss p50 | 22.0551 | for information |
| Observed share of high / low quarter-hours | 0.1213 / 0.1296 | for information |
| Baseline MAE (p50) | 66.2033 | for information |
| MAE difference vs baseline (team - baseline) | -22.0931 | for information |
| MAE ratio vs baseline (team / baseline) | 0.6663 | for information |

## Results by forecast horizon

| Hour | Steps | Rows | MAE | Pinball p10/p90 mean | Coverage | Brier spikes | Brier direction |
|---|---|---|---|---|---|---|---|
| 1 | 1-4 | 2688 | 42.8889 | 11.8582 | 0.6585 | 0.0944 | 0.4124 |
| 2 | 5-8 | 2684 | 43.6286 | 12.0910 | 0.6483 | 0.0960 | 0.4238 |
| 3 | 9-12 | 2680 | 43.8876 | 12.2556 | 0.6425 | 0.0968 | 0.4287 |
| 4 | 13-16 | 2676 | 44.0921 | 12.3938 | 0.6465 | 0.0978 | 0.4294 |
| 5 | 17-20 | 2672 | 43.8671 | 12.4521 | 0.6497 | 0.0989 | 0.4251 |
| 6 | 21-24 | 2668 | 44.4121 | 12.5663 | 0.6462 | 0.0999 | 0.4267 |
| 7 | 25-28 | 2664 | 44.5652 | 12.6344 | 0.6494 | 0.1004 | 0.4268 |
| 8 | 29-32 | 2660 | 44.4672 | 12.7071 | 0.6429 | 0.1008 | 0.4332 |
| 9 | 33-36 | 2656 | 44.6729 | 12.7980 | 0.6434 | 0.1018 | 0.4387 |
| 10 | 37-40 | 2652 | 44.6417 | 12.9164 | 0.6444 | 0.1022 | 0.4410 |

Lower is better for MAE, pinball loss and Brier scores. Points are calculated with `score.py --points` after all submissions have been scored.
