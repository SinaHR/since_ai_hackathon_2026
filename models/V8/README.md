# V8 — V7 without the sun-relative time features

**Idea.** V7 added eight day-level features. Its SHAP values show the gain came from the four
**spot day-shape** features:
- spot minus the day's minimum is the largest single driver (11 % of direction, 10 % of p50)
- spot minus the day's maximum and the day rank also appear among the top drivers

The four **sun-relative time** features hardly appear, and the build-time check showed they only
partly stabilise the seasonal hour profile. V8 drops them, aiming for the same accuracy with a
simpler, more stable explanation.

**Change vs V7 (the only one).**
- Kept: `F_spot_day_rank`, `F_spot_minus_daymax`, `F_spot_minus_daymin`, `F_spot_minus_daymean`.
- Dropped: `F_h_since_sunon`, `F_h_until_sunoff`, `F_solar_frac_daymax`, `F_solar_ramp1h`.
- The dataset columns are still built, so the builder and its delivery-day leak assertion are
  unchanged; they are just not used.

## Run (from the starter package root)
```
python models/V8/train_predict.py val    # ~12 min
python models/V8/train_predict.py test   # ~12 min
python models/compare.py
```
