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
| MAE (p50) | 42.8177 | Level 1: accuracy |
| Pinball loss p10 | 6.2778 | |
| Pinball loss p90 | 17.0031 | |
| Mean pinball loss p10 and p90 | 11.6405 | Level 1: calibration |
| P10-P90 coverage | 0.8125 | supporting metric (target about 0.80) |
| Brier p_spike_high | 0.1013 | |
| Brier p_spike_low | 0.0858 | |
| Mean Brier, exceptional prices | 0.0935 | Level 1: exceptional prices |
| Three-class Brier, direction | 0.4166 | Level 1: direction |
| Pinball loss p50 | 21.4088 | for information |
| Observed share of high / low quarter-hours | 0.1213 / 0.1296 | for information |
| Baseline MAE (p50) | 66.2033 | for information |
| MAE difference vs baseline (team - baseline) | -23.3857 | for information |
| MAE ratio vs baseline (team / baseline) | 0.6468 | for information |

## Results by forecast horizon

| Hour | Steps | Rows | MAE | Pinball p10/p90 mean | Coverage | Brier spikes | Brier direction |
|---|---|---|---|---|---|---|---|
| 1 | 1-4 | 2688 | 41.0485 | 11.0786 | 0.8121 | 0.0890 | 0.4047 |
| 2 | 5-8 | 2684 | 41.7814 | 11.2560 | 0.8059 | 0.0905 | 0.4124 |
| 3 | 9-12 | 2680 | 42.2592 | 11.4345 | 0.8142 | 0.0910 | 0.4142 |
| 4 | 13-16 | 2676 | 42.2232 | 11.5070 | 0.8102 | 0.0917 | 0.4120 |
| 5 | 17-20 | 2672 | 42.4164 | 11.5562 | 0.8076 | 0.0929 | 0.4108 |
| 6 | 21-24 | 2668 | 42.9455 | 11.7440 | 0.8182 | 0.0943 | 0.4150 |
| 7 | 25-28 | 2664 | 43.3162 | 11.8033 | 0.8183 | 0.0949 | 0.4178 |
| 8 | 29-32 | 2660 | 43.6074 | 11.9421 | 0.8124 | 0.0960 | 0.4209 |
| 9 | 33-36 | 2656 | 44.1035 | 12.0023 | 0.8106 | 0.0970 | 0.4266 |
| 10 | 37-40 | 2652 | 44.5186 | 12.0943 | 0.8152 | 0.0981 | 0.4319 |

Lower is better for MAE, pinball loss and Brier scores. Points are calculated with `score.py --points` after all submissions have been scored.
