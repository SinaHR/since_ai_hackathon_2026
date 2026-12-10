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
| MAE (p50) | 41.8584 | Level 1: accuracy |
| Pinball loss p10 | 6.1929 | |
| Pinball loss p90 | 16.7731 | |
| Mean pinball loss p10 and p90 | 11.4830 | Level 1: calibration |
| P10-P90 coverage | 0.8195 | supporting metric (target about 0.80) |
| Brier p_spike_high | 0.0997 | |
| Brier p_spike_low | 0.0843 | |
| Mean Brier, exceptional prices | 0.0920 | Level 1: exceptional prices |
| Three-class Brier, direction | 0.4055 | Level 1: direction |
| Pinball loss p50 | 20.9292 | for information |
| Observed share of high / low quarter-hours | 0.1213 / 0.1296 | for information |
| Baseline MAE (p50) | 66.2033 | for information |
| MAE difference vs baseline (team - baseline) | -24.3449 | for information |
| MAE ratio vs baseline (team / baseline) | 0.6323 | for information |

## Results by forecast horizon

| Hour | Steps | Rows | MAE | Pinball p10/p90 mean | Coverage | Brier spikes | Brier direction |
|---|---|---|---|---|---|---|---|
| 1 | 1-4 | 2688 | 39.7468 | 10.8490 | 0.8248 | 0.0865 | 0.3795 |
| 2 | 5-8 | 2684 | 40.8245 | 11.0437 | 0.8163 | 0.0891 | 0.3978 |
| 3 | 9-12 | 2680 | 41.5727 | 11.2899 | 0.8213 | 0.0901 | 0.4044 |
| 4 | 13-16 | 2676 | 41.5672 | 11.3316 | 0.8214 | 0.0904 | 0.4030 |
| 5 | 17-20 | 2672 | 41.5523 | 11.3987 | 0.8222 | 0.0917 | 0.4020 |
| 6 | 21-24 | 2668 | 42.0627 | 11.6028 | 0.8223 | 0.0929 | 0.4065 |
| 7 | 25-28 | 2664 | 42.4025 | 11.7130 | 0.8194 | 0.0939 | 0.4095 |
| 8 | 29-32 | 2660 | 42.7970 | 11.8065 | 0.8165 | 0.0945 | 0.4137 |
| 9 | 33-36 | 2656 | 42.8302 | 11.8557 | 0.8155 | 0.0951 | 0.4173 |
| 10 | 37-40 | 2652 | 43.2688 | 11.9535 | 0.8149 | 0.0961 | 0.4219 |

Lower is better for MAE, pinball loss and Brier scores. Points are calculated with `score.py --points` after all submissions have been scored.
