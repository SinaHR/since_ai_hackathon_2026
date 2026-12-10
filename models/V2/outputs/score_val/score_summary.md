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
| MAE (p50) | 43.4349 | Level 1: accuracy |
| Pinball loss p10 | 6.9259 | |
| Pinball loss p90 | 17.2513 | |
| Mean pinball loss p10 and p90 | 12.0886 | Level 1: calibration |
| P10-P90 coverage | 0.6378 | supporting metric (target about 0.80) |
| Brier p_spike_high | 0.1008 | |
| Brier p_spike_low | 0.0915 | |
| Mean Brier, exceptional prices | 0.0962 | Level 1: exceptional prices |
| Three-class Brier, direction | 0.4193 | Level 1: direction |
| Pinball loss p50 | 21.7175 | for information |
| Observed share of high / low quarter-hours | 0.1213 / 0.1296 | for information |
| Baseline MAE (p50) | 66.2033 | for information |
| MAE difference vs baseline (team - baseline) | -22.7684 | for information |
| MAE ratio vs baseline (team / baseline) | 0.6561 | for information |

## Results by forecast horizon

| Hour | Steps | Rows | MAE | Pinball p10/p90 mean | Coverage | Brier spikes | Brier direction |
|---|---|---|---|---|---|---|---|
| 1 | 1-4 | 2688 | 41.6422 | 11.4077 | 0.6644 | 0.0904 | 0.4011 |
| 2 | 5-8 | 2684 | 42.3959 | 11.6427 | 0.6449 | 0.0924 | 0.4128 |
| 3 | 9-12 | 2680 | 43.0998 | 11.8399 | 0.6455 | 0.0935 | 0.4164 |
| 4 | 13-16 | 2676 | 43.0082 | 11.9767 | 0.6371 | 0.0945 | 0.4163 |
| 5 | 17-20 | 2672 | 43.1427 | 12.0653 | 0.6332 | 0.0958 | 0.4151 |
| 6 | 21-24 | 2668 | 43.6159 | 12.2011 | 0.6289 | 0.0975 | 0.4182 |
| 7 | 25-28 | 2664 | 44.0783 | 12.2488 | 0.6295 | 0.0984 | 0.4210 |
| 8 | 29-32 | 2660 | 44.1709 | 12.3583 | 0.6274 | 0.0989 | 0.4259 |
| 9 | 33-36 | 2656 | 44.5188 | 12.4998 | 0.6299 | 0.0997 | 0.4307 |
| 10 | 37-40 | 2652 | 44.7153 | 12.6612 | 0.6361 | 0.1007 | 0.4356 |

Lower is better for MAE, pinball loss and Brier scores. Points are calculated with `score.py --points` after all submissions have been scored.
