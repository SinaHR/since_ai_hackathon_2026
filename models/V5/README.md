# V5 — V4 + recalibration of the p10–p90 band

**Idea.** V4's band is too narrow: p10–p90 coverage is 0.66 against the 0.80 target. The mixture is
overconfident. V5 measures that overconfidence out of sample and corrects it by reading p10 and p90
from the mixture at adjusted probability levels (quantile/PIT recalibration, Kuleshov et al. 2018).

| Step | What happens |
|---|---|
| 1 | The calibration window is the last 21 days of origins before the training cut-off C. For validation, C = 2026-09-06T21:00Z; for test, C = 2026-10-04T21:00Z. |
| 2 | All V4 components are fitted on data usable before C − 21 d and forecast the window out of sample. For each row, PIT u = F_mix(actual). |
| 3 | For each step bucket (1–8, 9–20, 21–40): τ′₁₀ = 10 % quantile of u, τ′₉₀ = 90 % quantile of u. A calibrated model would give 0.10 / 0.90. |
| 4 | V4 is refitted on all data before C, and p10 / p90 are read from its mixture at τ′₁₀ / τ′₉₀. |

**Unchanged from V4:** p50, P(up/down/none), the spike probabilities and the features. Only the band
moves, so the score differences isolate the calibration effect.

**Coherence.** The band is still a quantile range of the same mixture distribution, just read at
different levels. The story stays: the model learned it was overconfident in recent weeks and widens
its distribution accordingly. The learned levels are saved in `outputs/calibration_<mode>.json`.

**Trade-off to watch.** The scored metric is pinball loss, not coverage. Recalibrating to the
nominal levels is pinball-optimal only if the calibration window resembles the forecast period.
Validation shows whether that holds.

## Run (from the starter package root)
```
python models/V5/train_predict.py val    # ~12 min (two fits: calibration + final)
python models/V5/train_predict.py test   # ~12 min -> outputs/forecast_backtest.csv
python models/compare.py
```
