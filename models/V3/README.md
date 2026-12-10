# V3 — V2 mixture model + shift-robust (normalised) fundamentals

**Idea.** The test period (5 Oct – 1 Nov) is the start of the heating season, and it is windy (EDA
§5):
- 49 % of test quarters forecast more consumption than the training **maximum** (KS 0.72).
- Wind doubles (KS 0.40).
- Solar disappears.

Tree models cannot extrapolate. They treat 10,500 MW like the largest value they saw, about
9,600 MW. V3 therefore replaces the MW-level inputs with versions that keep their meaning out of
range.

**The only change vs V2 is the feature set.** The mixture structure, components,
hyper-parameters and outputs are identical, so any difference comes from the features.

| Group | V2 (raw) | V3 (normalised) |
|---|---|---|
| DA fundamentals | wind, solar, consumption fc (MW); ramps in MW | wind / solar / residual-load **share of consumption**; **z-score and percentile vs a trailing 14-day window** for consumption, wind and residual load; ramps ÷ trailing 14-day std. Residual load (KS 0.15) and FI-EE capacities stay raw. |
| measured balance | consumption error (MW), net position, flows (MW) | consumption error **as a % of the forecast**; net position as a share of consumption; flows and net export as **trailing 14-day z-scores** |
| neighbours | EE load fc (MW) | EE load **z-score** |
| spot | spot, spot-relative-to-window, ramps | unchanged, plus **spot − trailing 7-day mean**. Spot stays raw: it is barely shifted (KS 0.07), and the down branch needs EUR levels (≈ 0.1 × spot). |
| price / direction / spike / mFRR / aFRR history, calendar | unchanged | unchanged |

**Test-period KS** at step 1, train vs test inputs:
- largest raw value: 0.72 for consumption
- largest V3 value: 0.38, for the solar share, which is seasonal and small in October
- z-scores and percentiles of consumption, wind and residual load: 0.07–0.27

**Leakage.**
- Trailing windows for DA series end at the delivery timestamp. Every value in the window is for a
  time ≤ delivery, and DA availability is monotone, so the whole window is known at the origin.
- Measured and neighbour z-scores are rolled over their own timestamps and taken as-of the origin,
  the same way as all lagged features.
- The future-known assertion in `features.py` still passes.

**How to judge it.** Validation (7 Sep – 4 Oct) has only a mild shift (consumption KS 0.12), so
plain validation numbers understate the benefit. `models/compare.py` therefore adds a **shift stress
table**: the metrics restricted to validation quarters whose raw DA wind or consumption exceeds the
training-period p95.

## Run (from the starter package root)
```
python models/V3/train_predict.py val    # ~5 min
python models/V3/train_predict.py test   # ~5 min -> outputs/forecast_backtest.csv
python models/compare.py
```
