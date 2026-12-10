# V7 — V6 + solar-relative time and spot day-shape features

**Idea (EDA round 2).**
- **R2.3:** the daily direction profile follows the sun, not the clock. P(up) at 08–09h was 0.55 in
  August and about 0.20 in September, as the solar ramp moved later. V6's largest hourly residuals
  sit exactly there. October brings shorter days and the DST change.
- **R2.7.2:** spot rank within the delivery day is the strongest residual signal not yet in the
  model: ρ = −0.16 with the direction residual.

**Change vs V6 (the only one).** Eight new leak-free features are added to **both** the direction
model and the price branches:

| Feature | Definition |
|---|---|
| `F_h_since_sunon`, `F_h_until_sunoff` | hours since or until the delivery day's solar forecast is above 10 % of that day's maximum. The threshold adapts to the season; days with a solar max < 20 MW give NaN. |
| `F_solar_frac_daymax` | solar forecast ÷ the day's solar maximum |
| `F_solar_ramp1h` | change in the solar forecast over the past hour |
| `F_spot_day_rank` | percentile of the quarter's spot within its local delivery day |
| `F_spot_minus_daymax / daymin / daymean` | spot minus the day's max / min / mean |

**Leakage.** These features use every quarter of the local delivery day. `features.py` asserts that
the latest `first_usable_origin_utc` of the day's spot and solar data is ≤ the origin, for every one
of the 146,920 rows. It holds because day D is published on D-1 at 13:00/14:00 local, and the
horizon is 10 h.

**Caveat seen at build time.** Sun-relative time stabilises the profile only partly. P(up) 0–2 h
after sun-on is 0.34–0.41 in Jun–Aug but 0.18–0.26 in September, so part of the seasonal change is
not about solar timing.

## Run (from the starter package root)
```
python models/V7/train_predict.py val    # ~12 min
python models/V7/train_predict.py test   # ~12 min
python models/compare.py
```
