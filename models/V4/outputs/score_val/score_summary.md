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
| MAE (p50) | 42.9628 | Level 1: accuracy |
| Pinball loss p10 | 6.5782 | |
| Pinball loss p90 | 17.6043 | |
| Mean pinball loss p10 and p90 | 12.0913 | Level 1: calibration |
| P10-P90 coverage | 0.6574 | supporting metric (target about 0.80) |
| Brier p_spike_high | 0.1029 | |
| Brier p_spike_low | 0.0877 | |
| Mean Brier, exceptional prices | 0.0953 | Level 1: exceptional prices |
| Three-class Brier, direction | 0.4161 | Level 1: direction |
| Pinball loss p50 | 21.4814 | for information |
| Observed share of high / low quarter-hours | 0.1213 / 0.1296 | for information |
| Baseline MAE (p50) | 66.2033 | for information |
| MAE difference vs baseline (team - baseline) | -23.2405 | for information |
| MAE ratio vs baseline (team / baseline) | 0.6490 | for information |

## Results by forecast horizon

| Hour | Steps | Rows | MAE | Pinball p10/p90 mean | Coverage | Brier spikes | Brier direction |
|---|---|---|---|---|---|---|---|
| 1 | 1-4 | 2688 | 41.0163 | 11.5118 | 0.6778 | 0.0896 | 0.3966 |
| 2 | 5-8 | 2684 | 41.6812 | 11.7555 | 0.6598 | 0.0916 | 0.4097 |
| 3 | 9-12 | 2680 | 42.4587 | 11.8963 | 0.6567 | 0.0923 | 0.4125 |
| 4 | 13-16 | 2676 | 42.5695 | 11.9958 | 0.6599 | 0.0933 | 0.4131 |
| 5 | 17-20 | 2672 | 42.6576 | 12.0700 | 0.6568 | 0.0951 | 0.4123 |
| 6 | 21-24 | 2668 | 43.2416 | 12.1765 | 0.6600 | 0.0963 | 0.4149 |
| 7 | 25-28 | 2664 | 43.6842 | 12.2169 | 0.6588 | 0.0971 | 0.4189 |
| 8 | 29-32 | 2660 | 43.8561 | 12.3135 | 0.6466 | 0.0982 | 0.4223 |
| 9 | 33-36 | 2656 | 44.0851 | 12.4219 | 0.6495 | 0.0992 | 0.4276 |
| 10 | 37-40 | 2652 | 44.4215 | 12.5672 | 0.6474 | 0.1001 | 0.4332 |

Lower is better for MAE, pinball loss and Brier scores. Points are calculated with `score.py --points` after all submissions have been scored.
