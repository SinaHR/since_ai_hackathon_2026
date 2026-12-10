# V6 — V5 with regime-conditional band recalibration

**Idea.** V5 learned one correction per step bucket, from the PIT values of a held-out 3-week
window. That fixed overall coverage (0.66 → 0.80) and pinball (12.09 → 11.58), but it widened calm
and volatile hours alike. On the calm, windy, high-load hours, the shift stress subset, the band
became too wide: coverage 0.88, and pinball worse than V4 (3.08 vs 2.93). The test period has more
of those hours than validation.

**Change vs V5 (the only one).** The recalibrated levels τ′₁₀ / τ′₉₀ are learned per cell of
**3 step buckets × 3 terciles of the model's own raw band width** (p90 − p10 before recalibration):
- The raw width is the model's self-reported uncertainty, known at the origin. It separates calm
  regimes from volatile ones.
- The tercile edges are fixed in EUR from the calibration window. Taking them from the forecast
  period would use information from later origins.
- Each cell has about 2,000 calibration rows.

Unchanged from V5: features, mixture, p50, direction and spike probabilities.

**Diagnostic only (not submitted).** "Idea 2" is median recalibration: p50 read at τ′₅₀ =
median(PIT) per cell. Its MAE effect is reported in `explain_summary.json → side_metrics`, so we know
whether it is worth a version.

Learned levels per cell: `outputs/calibration_<mode>.json`.

## Run (from the starter package root)
```
python models/V6/train_predict.py val    # ~12 min
python models/V6/train_predict.py test   # ~12 min -> outputs/forecast_backtest.csv
python models/compare.py
```
