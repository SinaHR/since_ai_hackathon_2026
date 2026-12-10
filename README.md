# Forecasting the Finnish imbalance electricity price: 10 hours ahead, probabilistic and explainable

**Team AtlantiX:** Eric Vidal Hernandez Quintana · Uribel Grisales · Sina Hamedani Raja

A portfolio write-up of our team's work for the **Turku Energia imbalance-price challenge (Since AI hackathon,
November 2026)**. This repository holds the exploratory analysis (with figures), the model code for
ten model versions, the aggregated validation results, and an account of how each version followed
from what the analysis showed.

> **This is not the submission package.** It contains no licensed or event-only data (no Nord Pool
> spot prices, no starter-package data, no data caches), none of the organisers' scripts, and no
> dashboard. The code therefore does not run on its own; see [Reproducing](#reproducing).

---

## The problem

At every full hour, forecast the Finnish **imbalance price** (the price at which deviations from a
balance plan are settled) for each of the next **40 quarter-hours (10 h)**. Each forecast row has
eight outputs:

| Output | Meaning |
|---|---|
| `p10`, `p50`, `p90` | price quantiles (EUR/MWh) |
| `p_up`, `p_down`, `p_none` | probability of the dominating mFRR regulation direction |
| `p_spike_high`, `p_spike_low` | probability that the price is more than 50 EUR/MWh above / below the day-ahead spot price |

They are scored by MAE of p50, pinball loss of p10/p90, the Brier score of the spike and direction
probabilities, and by a jury on explainability. The test was a backtest of 5 Oct – 1 Nov 2026: 673
hourly origins × 40 steps.

**The data availability rule made it hard.** Every input row carries a `first_usable_origin_utc`
stamp, and at origin *t* only rows with that stamp ≤ *t* may be used, for features, rolling
statistics, gap-filling and scaling alike. The newest imbalance price is 75–120 min old at every
origin, so step 1 is already five quarter-hours past the last known value. Models for validation
(7 Sep – 4 Oct) were fitted only on data usable before 6 Sep, and models for the test period only on
data before 4 Oct.

**A deliberate choice: no history before 1 June 2026.** Every input we used, starter-package and
our own Fingrid download alike, starts at 1 Jun 2026 00:00 Finnish time (`2026-05-31T21:00Z`).
Fingrid and ENTSO-E publish older history, but we chose not to add it, for two reasons:
- **The imbalance pricing rule changed on that date.** Since 1 June 2026, when activated mFRR and
  aFRR are both in the dominating direction, the imbalance price is the volume-weighted average of
  their energy prices. We judged that prices formed under the earlier rule would mislead the price
  model more than they would inform it. The data confirms the new rule:
  - In every training quarter without a same-direction aFRR activation, the imbalance price equals
    the mFRR price.
  - When aFRR is also active, it lies between the two energy prices in 100 % of quarters.
  - This is why about 10 % of up-regulated quarters settle *below* spot
    ([`docs/EDA_FINDINGS.md`](docs/EDA_FINDINGS.md) §7).
- We read the rulebook's training window ("1 Jun – 4 Oct 2026; train your model only on this data")
  conservatively, as a lower bound as well as an upper one.

**In hindsight this was too cautious.** The winning team did use data from before 1 June, so the
window evidently only meant "no test-period data". It cost us in two ways:
- The models had about four months of mostly summer data for an October test period.
- Our EDA found that the October consumption and wind forecasts lay largely outside that range.
  Autumn and winter 2025 would have covered those levels, at least for the direction model and the
  fundamentals, even if pre-June *prices* were down-weighted or modelled separately.

The lesson: when a rule is ambiguous, ask the organisers, as we did for the publication delay of the
real-time data.

A fuller explanation of the task is in [`docs/CHALLENGE.md`](docs/CHALLENGE.md).

---

## Result

| Model (validation 7 Sep – 4 Oct 2026) | MAE p50 | Pinball p10/p90 | Spike Brier | Direction Brier | P10–P90 coverage |
|---|---|---|---|---|---|
| Organisers' baseline (persistence) | 66.20 | 24.18 | 0.1132 | 0.4509 | 0.68 |
| V7 (starter data only) | 42.30 | 11.52 | 0.0932 | 0.4090 | 0.81 |
| **V10 (V7 + V9 ensemble, flagship)** | **41.86** | **11.48** | **0.0920** | **0.4055** | 0.82 |
| V10 skill vs baseline | −37 % | −53 % | −19 % | −10 % | |

All ten versions, the shift stress test, the day-level paired comparison and the explainability
indicators are in [`models/comparison.md`](models/comparison.md).

---

## The method: an EDA ⇄ model loop

The project ran as a repeating cycle:

```
EDA round  →  ranked ideas  →  one model version = one change  →  official validation metrics
    ↑                                                                        │
    └──── residual diagnostics of the new model  ←  day-level paired bootstrap ┘
```

Three habits held throughout:

1. **One change per version.** Each `models/V<n>/README.md` states its idea and the single
   difference from its parent, so a score difference can be attributed to that change.
2. **Judge changes per day, not per row.** Errors come in multi-hour episodes; the residual for the
   same delivery quarter correlates at 0.99 across successive origins. The effective validation
   sample is therefore about **28 days, not 26,700 rows**. Every change was checked with a
   day-level paired bootstrap (90 % CI, number of days better), and most apparent gains turned
   out to be noise.
3. **Each EDA round studies the latest model's errors**, not just the raw data. This is how later
   rounds found the next lever.

### Round 1: structure of the price → V1 to V6

Findings ([`docs/EDA_FINDINGS.md`](docs/EDA_FINDINGS.md) §1–9):

- **Price = day-ahead spot + a premium whose sign is set by the mFRR direction.** The up-regulation
  premium is about +25 EUR/MWh and independent of spot. The down-regulation price collapses towards
  a floor. The 1 Jun 2026 volume-weighted pricing rule (mFRR/aFRR) holds in 100 % of quarters.
- **Spot alone beats the baseline by 30 %** (MAE 46.6 vs 66.2). Spot is known for the whole horizon,
  while the last known premium decays fast (optimal weight 0.6 at step 1, 0.05 at step 40).
- **Low spikes are almost mechanical given spot**: 91 % happen when spot > 50.
- **Distribution shift:** the test period's consumption and wind forecasts lie largely outside the
  training range (KS 0.72 and 0.45), and tree models cannot extrapolate.
- **Weekday is a trap:** it ranks high in SHAP but has no permutation value.

<p align="center">
  <img src="eda/figures/01_premium_by_hour_weekday.png" width="48%">
  <img src="eda/figures/03_distribution_shift.png" width="48%">
</p>

Versions built from these findings:

| Version | Change | Outcome |
|---|---|---|
| [V1](models/V1) | LightGBM on 61 leak-free raw features; 6 independent models | reference: MAE 43.2, but band coverage only 0.55 and outputs inconsistent in 4.6 % of rows |
| [**V2**](models/V2) | **Direction mixture**: P(up) × up-premium quantile branch + down-price quantile branch. p10/p50/p90 and both spike probabilities are all read from one mixture distribution. | pinball 13.6 → 12.1; coherent outputs. **Structure kept.** |
| [V3](models/V3) | Shift-robust features (shares, 14-day z-scores and percentiles) instead of MW levels | better on out-of-range rows, worse direction; raw levels carry direction signal |
| [**V4**](models/V4) | Hybrid: raw features for direction, raw + normalised for the price branches; weekday dropped | best so far on every metric |
| [**V5**](models/V5) | PIT recalibration of the p10/p90 levels from a held-out 3-week window | coverage 0.66 → 0.80 **and** pinball 12.09 → 11.58 |
| [V6](models/V6) | Recalibration per band-width regime | tie with V5; more robust on calm, out-of-range hours |

### Round 2: reading the data through V6's errors → V7

Findings (`docs/EDA_FINDINGS.md`, Round 2):

- **Direction is the bottleneck.** With the direction known, MAE would be 27 instead of 42.
  Realised-up rows are 34 % of rows but carry 68 % of the error.
- **The daily direction profile follows the sun, not the clock.** P(up) at 08–09 h fell from 0.55 in
  August to about 0.20 in September as the solar ramp moved later. October also brings the DST
  change.
- **Spot rank within its delivery day** was the strongest residual signal not yet in the model.
- Correction of round 1: the down price is a *floor plus a slope* (≈ 0.40 · spot − 5), not 0.1 × spot.

<p align="center">
  <img src="eda/figures/05_error_anatomy_V6.png" width="48%">
  <img src="eda/figures/05_reliability_V6.png" width="48%">
</p>

[**V7**](models/V7) added the spot day-shape features (rank, distance to the day's low, high and
mean) and sun-relative time features. All are known at the origin, because the whole delivery day's
spot is published the day before. It was **best on all four scored metrics** and became the
starter-data-only reference.

### Round 3: an ablation that taught a lesson → V8

[V8](models/V8) removed the four sun-relative features, which had a small SHAP share. Direction and
pinball became **measurably worse** on the paired test. **A low SHAP share does not mean low
value:** features that refine the up/down boundary move the Brier score more than their average
|SHAP| suggests. Pruning must be judged by retraining. Round 3 also found that the model
**under-reacts** to regime features it already has, because it was fitted mostly on a calm summer.

### Round 4: spike anatomy → which data to add next

About 1.15 high-spike episodes start per day, with a median length of 30 min. **Onsets the model
has not yet seen carry 26 % of the spike loss**, and the starter data cannot recover the cause or
duration of an outage. This ranked the external data to add: Fingrid real-time balance data first,
then outage messages (UMM), then weather-model updates
([`docs/EDA_SUMMARY.md`](docs/EDA_SUMMARY.md) §5).

<p align="center"><img src="eda/figures/06_spike_decay.png" width="60%"></p>

### External data → V9

[**V9**](models/V9) added 21 features from four **Fingrid open-data real-time series** (CC BY 4.0):
calculated imbalance (397), wind production (181), nuclear production (188) and frequency (177).
They close the information gap from 75–120 min to **30 min**, a delay the organisers confirmed. Each
row gets its own `first_usable_origin_utc` = ceil to the full hour of (quarter end + 30 min).
[`models/V9/availability/`](models/V9/availability) documents the rule and data quality, and the
download script measured the real publication latency with a live probe.

V9 gained at steps 1–4 (direction Brier −0.0225, MAE −1.7). **With a 60-min lag the gain
disappeared**, so the value came from freshness.

### Round 5: why V9 helps only early → V10

- Real-time information decays within about **1.5 h**. Its correlation with the delivery direction
  is 0.43 at step 1, 0.13 at step 8 and about 0.08 afterwards. After step 8, V7's day-ahead picture
  is as good.
- **An equal-weight average of V7 and V9 beats either one.** It is the first change whose gain over
  V7 the day-level paired test establishes: MAE −0.44 [−0.88, −0.01], better on 20 of 28 days. The
  gain also held at lag 60, so part of it is generic ensemble variance reduction.

<p align="center"><img src="eda/figures/07_info_decay_and_gain.png" width="60%"></p>

[**V10**](models/V10) = ½ V7 + ½ V9 with fixed, untuned weights. It is post-processing only:
averaged quantiles stay ordered, direction probabilities still sum to 1 and spike probabilities
still sum to ≤ 1. V10 was the submitted flagship.

---

## Explainability

Because every output comes from one mixture distribution, each forecast row reads as a short
chain:

1. The spot price for the quarter, and its place in the day's price curve.
2. P(up), from day-ahead fundamentals, recent spikiness and real-time balance.
3. "If up, about X EUR; if down, about Y EUR" (the branch medians).
4. The band and spike probabilities, read from the same mixture and widened by the learned
   calibration.

Each row also lists its main SHAP drivers. Mean |SHAP| shares of the median forecast:

| Driver group | Share |
|---|---|
| spot shape within the day | ≈ 24 % |
| day-ahead fundamentals | ≈ 24 % |
| imbalance and spike history | ≈ 17 % |
| spot level | ≈ 15 % |
| Fingrid real-time (V9 only) | ≈ 8 % |

Per-version SHAP figures are in `models/V<n>/outputs/`.

---

## Leakage controls and lessons

- **As-of feature building.** Lagged sources are joined with `merge_asof` on
  `first_usable_origin_utc`, never on the measurement timestamp. Assertions check that availability
  is monotone and that every day-ahead value used (including whole-day spot shapes and delivery
  + 1 h) is usable at the origin, for every one of about 147k origin–step rows.
- **A truncation test** rebuilt the features for all test origins from only the rows published at
  each origin, and got identical values. Corrupting all future rows left earlier forecasts
  byte-identical.
- **Reproducibility.** A clean rebuild from raw inputs reproduced the submitted forecast byte for
  byte.
- **A disclosed slip.** Early descriptive EDA computed some statistics of the *targets* in the test
  period: the target series is also present as a lagged input. No model, feature or selection
  decision used them. They were withdrawn and are removed from this copy (see the "Audit
  correction" at the end of `docs/EDA_FINDINGS.md`). The lesson: describe a held-out period by its
  inputs only.
- **Model selection on one window.** All versions were compared on the same 28-day validation
  window, so validation scores are somewhat optimistic.
- **Data vintage caveat.** The Fingrid real-time series were downloaded after the event period. The
  Fingrid API serves only current values, so some values may include later corrections. Fingrid did
  correct 14–16 Sep 2026 production and consumption after first publication. The organisers allowed
  as-downloaded data on condition that this is disclosed. V7 uses starter data only and is
  unaffected.
- **A known risk, deliberately left.** The test forecasts include a heavy upper tail: p90 above
  500 EUR/MWh on some spike nights, learned from very few training quarters. It was not changed
  after seeing the test forecasts, because that would be tuning on the test period.

---

## Repository layout

| Path | Contents |
|---|---|
| [`docs/CHALLENGE.md`](docs/CHALLENGE.md) | the challenge explained: market background, task, availability rule, scoring |
| [`docs/EDA_FINDINGS.md`](docs/EDA_FINDINGS.md) | the full, dated EDA log, rounds 1–5 (append-only during the project) |
| [`docs/EDA_SUMMARY.md`](docs/EDA_SUMMARY.md) | condensed EDA summary on starter data and the ranked plan for external data |
| [`eda/`](eda) | EDA scripts. `common.py` is the leak-free origin × step dataset builder |
| [`eda/figures/`](eda/figures) | all EDA figures and aggregated results (JSON/CSV) |
| `models/V1` … `models/V10` | one folder per version: `README.md` (idea and change), `features.py`, `train_predict.py`, `outputs/` with validation scores, score by horizon, SHAP summaries, calibration levels and figures |
| [`models/comparison.md`](models/comparison.md) | cross-version table: metrics, skill, shift stress test, day-level paired bootstrap, explainability indicators |
| [`models/compare.py`](models/compare.py) | builds that comparison |
| [`requirements-models.txt`](requirements-models.txt) | pinned library versions |

**Not included, on purpose:**
- the starter-package data and the licensed Nord Pool spot prices
- every cache derived from them
- per-row forecast files
- run logs
- the organisers' scoring and validation scripts and baseline notebook
- the submission dashboard
- the pre-submission audit scripts
- **figures that plot individual spot prices**, because the Nord Pool spot data is licensed. These
  are the per-origin forecast examples (`models/V2`–`V9/outputs/example_origin_val.png`) and the
  imbalance-vs-spot scatter (`eda/figures/03_pricing_rule.png`). The scripts that draw them are
  kept, and the findings they support are described in `docs/EDA_FINDINGS.md`. The remaining figures
  show only aggregates (deciles, histograms, rates, correlations).

## Reproducing

The code was written to run inside the organisers' starter package:
- It reads `data/inputs.parquet` and the licensed spot file.
- It applies the same filter as their `rows_available_at()`, reimplemented as an as-of join.
- It calls their `validate_submission.py` and `score.py` for the official numbers.

None of these are distributed here. With access to the package, copy `eda/` and `models/` into its
root and run, for example:

```
python -m pip install -r requirements.txt -r requirements-models.txt
python models/V7/train_predict.py val     # fit before 6 Sep, forecast and score validation
python models/V9/fetch_fingrid.py         # Fingrid real-time data (needs a free Fingrid API key)
python models/V9/train_predict.py val
python models/V10/ensemble.py val
python models/compare.py
```

## Data sources and licences

| Source | Use | Licence |
|---|---|---|
| Fingrid Open Data: balancing, measured and day-ahead series (via the starter package) and real-time 397/181/188/177 (own download) | model inputs and targets | CC BY 4.0, © Fingrid |
| ENTSO-E Transparency Platform: neighbour imbalance prices, load forecasts, capacities (via the starter package) | model inputs | ENTSO-E terms (CC BY 4.0) |
| Nord Pool day-ahead spot price (via the starter package) | model input | licensed for the event only; **not redistributed**; only aggregate figures are published |

Libraries: LightGBM (MIT), pandas, NumPy, SciPy, scikit-learn (BSD-3), pyarrow, requests, tzdata
(Apache-2.0), matplotlib (matplotlib licence), tabulate (MIT).

## Licence

No open-source licence is granted. This repository is published as a portfolio piece for reading;
all rights to the code and text are reserved by the authors. Third-party data remains under the
terms of its sources listed above.
