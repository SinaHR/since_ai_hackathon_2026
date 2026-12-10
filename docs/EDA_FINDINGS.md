# EDA findings (append only)

---

## 2026-11-07 — Round 1: premium, direction, spikes, baseline errors, shift, neighbours, pricing rule, feature importance

**Reproduce** (from the starter package root, ~12 min total, mostly step 4):
```
python eda/01_premium_direction_spikes.py
python eda/02_baseline_errors.py
python eda/03_shift_neighbours_pricing.py
python eda/04_feature_importance.py
```
Figures and raw numbers: `eda/figures/*.png`, `eda/figures/0X_results.json`, `*.csv`.
The shared leak-free dataset builder is `eda/common.py` (cached at `eda/cache/`, git-ignored).

**Leak-free set-up (verified).**
- `first_usable_origin_utc` is monotone in `timestamp_utc` for all 32 series. A rolling stat at τ is
  therefore legal at `fu(τ)`.
- Lagged series are taken as-of the origin by `merge_asof` on fu, using the max fu per source group.
- Future-known series (spot, DA wind/solar/consumption, FI-EE capacity, calendar) are asserted
  `fu <= origin` for every one of the 146,880 (origin, step) rows. Note that `ee_load_fc_da` is NOT
  future-known: its lag is 135–180 min, so it is treated as lagged.
- Sanity check: persistence on this dataset gives val MAE **66.20**, val pinball **24.2**, direction
  Brier **0.4508** and spike Brier **0.1133**. These are exactly the official baseline numbers.
- Splits:
  - train_for_val = origins and targets usable before 2026-09-06T21:00Z
  - val = 7 Sep – 4 Oct origins, with deliveries before 2026-10-04T21:00Z
- The test period is only *described* (input distributions). It is never fitted or scored.

### 1. Imbalance–spot premium (fig `01_premium_by_hour_weekday.png`, `01_premium_vs_fundamentals.png`)
- **Premium is direction-driven, then spot-driven.** Median premium by local hour:
  - up: +12 (09–10 h) to +42 (00 h)
  - down: −12 (04 h) to −25 (19 h)
- **The down price collapses towards ~0, whatever the spot.** For down quarters with spot > 5, the
  median imbalance/spot is **0.11** (IQR −0.12 … 0.46). Spearman(premium, spot | down) = **−0.72**.
  By spot decile, the median down premium goes from −6 to −74 EUR/MWh.
- The up premium is roughly spot-independent: Spearman **0.03**, median +10 … +36 across spot deciles.
  So the right parametrisation is:
  - down: `imb ≈ κ·spot` (κ ≈ 0.1)
  - up: `imb ≈ spot + premium`
- Variance explained (η²) of P(up) by single factors:

  | Factor | η² |
  |---|---|
  | spot decile | 0.052 |
  | residual load fc | 0.044 |
  | wind fc | 0.032 |
  | weekday | 0.022 |
  | spot ramp | 0.021 |
  | hour | 0.014 |
  | solar | 0.007 |
  | consumption fc | 0.005 |

  All are individually weak. Direction is NOT a calendar effect.
- P(up) by factor:
  - spot: rises from 0.17 in the lowest decile to 0.55 in the highest
  - wind: falls from 0.43 at low wind to 0.17 at high wind
  - residual load: rises from 0.17 to 0.51
  - spot ramp: U-shaped. Large spot ramps in either direction mean more up and more spikes.
- By hour: P(up) peaks at 19–20 h (0.44–0.47) and is lowest at 15 h (0.23). P(spike low) peaks in the
  morning (07–09 h, ~0.12) and the evening (19–21 h, ~0.13).

### 2. Direction switching (fig `01_direction_switching.png`, `01_direction_univariate_auc.png`)
- Switch rate is **16.6 %** per quarter. It is highest at 19 h (26 %) and lowest at 00–07 h (~12 %).
- Run lengths:
  - up runs: mean 4.3 q, median 2, p90 11, max 62
  - down runs: mean 7.9 q, median 3, p90 23, max 114
  - Up episodes are short bursts.
- **Hazard falls with run length.** P(switch next quarter):
  - up: 0.41 at run length 1, 0.15 at run length 12
  - down: 0.32 at run length 1, 0.05 at run length 12
  - The run length of the last known direction is therefore informative, but the 5-quarter
    publication gap blurs it.
- At origin, the direction at step h differs from the last known direction in **30 %** of cases at
  h = 1, 36 % at h = 8 and 41 % at h = 40. Step 1 is already 5 quarters past the last known value.
- Univariate AUC, last-known features vs **switch at step 8**: mFRR down/up activated volume (0.65),
  last imbalance price (0.64), mFRR net volume over the last 4 quarters (0.63), last direction (0.63),
  run length (0.59).
  - Big mFRR volumes mean an entrenched state and fewer switches.
- Univariate AUC for **up at step 20**: spot at delivery (0.64), residual load fc (0.63), wind fc
  change between now and delivery (0.61), max imbalance over the last 8 quarters (0.61).
  - At long horizons, day-ahead fundamentals beat history.

### 3. Spike anatomy (fig `01_spike_anatomy.png`)

| | high (>spot+50) | low (<spot−50) |
|---|---|---|
| rate (train) | 8.97 % | 7.28 % |
| episodes | 334 | 333 |
| duration mean / median / p90 (q) | 3.25 / 1 / 8 | 2.64 / 1 / 6 |
| single-quarter episodes | 51 % | 54 % |
| clustering lift P(spike\|spike k earlier)/P: k=1 / 4 / 8 / 40 / 96 | 7.7 / 5.6 / 4.1 / 2.1 / 1.3 | 8.5 / 6.5 / 4.9 / 2.4 / 2.6 |
| share of spike quarters on the top-10 % days | 42 % | 46 % |
| premium p50 / p90 / p99 when spiking | +80 / +153 / +626 | −72 / −53 / −50 |
| direction when spiking | 99.4 % up | 98 % down |

- **Low spikes are almost mechanical given spot.** 91 % of low spikes happen when spot > 50, because
  down prices are near 0.
  - P(low spike | spot ≤ 30) = 0.3 %
  - P(low spike | spot > 100) = 33 %
  - P(low spike | down, spot > 100) = 68 %
  - So `p_spike_low ≈ P(down) · P(imb < spot−50 | down, spot)`, and the second factor is mostly a
    function of spot.
- High spikes are less tied to spot. P(high) is about 0.14–0.19 for spot > 30 and 0.05 below.
- Recent history matters strongly. P(spike at step) when a spike was seen in the last 16 known
  quarters vs when none was seen:
  - high: 0.24 vs 0.03 at step 1, 0.14 vs 0.06 at step 40
  - low: 0.24 vs 0.02 at step 1, 0.15 vs 0.05 at step 40
- Spikes are strongly regime-dependent. Spike-low rate by month: Jun 7.4 %, **Jul 0.5 %**, Aug 6.6 %,
  **Sep 14.9 %**. In validation, 25 % of rows are spikes, against 16 % in training.

### 4. Where persistence fails (fig `02_baseline_error_by_step_hour.png`, `02_premium_decay.png`)
- Validation MAE of p50 for simple leak-free alternatives:

  | Predictor | MAE |
  |---|---|
  | persistence (baseline) | **66.20** |
  | spot + last known premium | 61.91 |
  | **spot alone** | **46.61** |
  | spot + aₕ·last premium + bₕ | 44.60 |
  | spot + clim(last dir, hour, step) | **44.14** |

- **Spot already removes 30 % of the baseline MAE.** The last known premium decays fast. The
  L1-optimal weight aₕ is 0.60 at step 1, 0.40 at step 4, 0.25 at step 8, 0.10 at step 20 and 0.05 at
  step 40.
- Persistence error composition:
  - Rows that are spikes are 25 % of validation rows but carry **50 %** of the absolute error.
  - The top 1 % of errors carry 23 %.
  - Rows where the direction switched vs the last known carry **64 %** of the error (37 % of rows).
  - MAE when the target is up = 105 vs 46 when the target is down.
- Quantiles: residual p10/p90 by (step, last dir) around the spot+premium p50 gives pinball
  **15.1** vs **24.2** for the baseline. Coverage is 0.67, so it still needs widening or conformal
  calibration toward 0.80.
- Probabilities:
  - Markov P(dir at step h | last dir, step) gives direction Brier **0.4363**. The constant baseline
    is 0.4508. Adding hour makes it worse (0.442), because it overfits.
  - P(spike | step, recent spike, last dir) gives spike Brier **0.1065** vs 0.1133.

### 5. Distribution shift (fig `03_distribution_shift.png`, `03_monthly_regimes.png`, `03_shift_table.csv`)
- KS statistic of test inputs vs the training period (origin features):

  | Feature | KS | Training mean | Test mean |
  |---|---|---|---|
  | consumption fc | **0.72** | 8,434 | 9,629 MW |
  | wind fc | **0.45** | 1,943 | 3,938 MW (2×) |
  | solar | **0.41** | 379 | 78 MW |
  | SE3 flow | 0.33 | | |
  | EE flow | 0.24 | | |
  | consumption error | 0.22 | | |
  | residual load fc | 0.18 | | |
  | spot | **0.07** | | |

  Spot is barely shifted. Lagged price features have KS ≤ 0.08.
- **Trees cannot extrapolate.** In the test period, consumption fc and wind fc sit largely above the
  training range, so raw-level features will be clamped to the edge leaves. Use relative or
  normalised versions (see §9).
- *[Withdrawn: a test-period direction share stood here; see "Audit correction" at the end.]* The
  validation period had 33 % up, and early October (in training) had 25 % up.
- Month-to-month regimes differ a lot. July was a calm low-spot month (spot mean 15, 0.5 % low
  spikes). September was a high-spot, spike-rich month (spot 57, 15 % low spikes). *[A comparison
  with the test period was withdrawn; see "Audit correction".]*

### 6. Neighbours SE1 / SE3 / EE (fig `03_neighbours_leadlag.png`)
- Same-quarter Spearman of the FI premium with neighbour imbalance − FI spot: **SE1 0.72**, SE3 0.51,
  EE 0.18. Sign agreement with FI direction is SE1 88 %, SE3 77 %, EE 52%.
- **No neighbour leads FI.** The best lag is 0 for all three. With the extra ~1 h publication delay
  (135–180 min vs 75–120 min), the correlation at origin drops to 0.28 for SE1 vs 0.48 for the FI
  last premium (step 1).
- Partial correlation with the target after controlling for the FI last premium is small: SE1 0.08,
  SE3 0.05–0.07, EE ≤ 0.06.
  - SE1 adds a little, EE nearly nothing.
  - The drop-group retrain still shows the neighbour group worth **0.29 MAE**. Keep SE1, but don't
    expect much.

### 7. Pricing rule since 1 Jun 2026 (fig `03_pricing_rule.png` *(figure not included in the public repo: it plots individual Nord Pool spot prices, which are licensed)*)
- There is no pre-change data: the data starts on 1 Jun local, so before vs after cannot be compared.
- Rule verified:
  - Without a same-direction aFRR activation, the imbalance price equals the mFRR price of the
    dominating direction in **100 %** of quarters, both up and down.
  - When aFRR is also active (70 % of up quarters, 72 % of down quarters), the imbalance price lies
    between the mFRR and aFRR prices in **100 %** of cases, consistent with a volume-weighted average.
  - It equals the mFRR price exactly in only 4–6 % of those quarters.
- Consequence: with an up direction, the price can sit *below* spot (9.8 % of up quarters), and with
  a down direction *above* spot (3.1 %). This is because the aFRR prices pull the average.

### 8. Feature importance (LightGBM probes, fig `04_shap_top_features.png`, `04_group_importance.png`, `04_shap_by_step.png`)
- Set-up: 62 leak-free features in 10 groups. Fixed 500 rounds with no early stopping on validation.
  Trained on train_for_val and evaluated on validation.
- These are probes, not the final model.

| task | probe (val) | baseline | skill |
|---|---|---|---|
| p50 MAE | **43.18** | 66.20 | 34.8 % |
| direction 3-class Brier | **0.4193** | 0.4509 | 7.0 % |
| spike-high Brier | 0.1030 | 0.1084 | 5.0 % |
| spike-low Brier | **0.0992** | 0.1182 | 16.1 % |

Increase in the validation metric when a group is permuted (Δ perm) or removed and the model
retrained (Δ drop). Higher means more important; < 0 means the group hurts.

| group | p50 Δperm / Δdrop (MAE) | dir Δperm / Δdrop | spike-hi Δperm | spike-lo Δperm / Δdrop |
|---|---|---|---|---|
| spot at delivery | **16.2 / 2.36** | 0.024 / 0.005 | 0.004 | **0.064 / 0.015** |
| DA fundamentals (wind, solar, cons, residual load, ramps) | **2.45 / 0.83** | **0.035** / 0.005 | **0.006** | 0.007 / 0.002 |
| imbalance history | 1.60 / −0.01 | 0.009 / 0.004 | 0.005 | 0 |
| spike history | 0.74 / 0.57 | −0.006 / −0.003 | 0.001 | −0.002 |
| measured balance (consumption error, flows) | 0.27 / 0.27 | 0.003 / 0.003 | 0.001 | 0 |
| direction history | 0.22 / 0.08 | 0.004 / **0.009** | 0.001 | 0 |
| aFRR | 0.11 / 0.35 | 0.003 / 0.003 | 0.001 | 0 / 0.003 |
| mFRR volumes/prices | 0.06 / 0.03 | 0.002 / 0.000 | 0 | 0 |
| neighbours | −0.03 / 0.29 | −0.001 / 0.004 | 0 | 0 / 0.003 |
| calendar + step | 0.05 / 0.09 | −0.001 / 0.006 | 0.002 | −0.002 |

- Top single features (SHAP share):
  - **p50:** spot 33 %, residual load 7 %, last imbalance 5 %, weekday 4.5 %, solar 4 %
  - **direction:** spot 9 %, residual load 7 %, weekday, solar, wind fc change between now and
    delivery 5 % each
  - **spike-high:** wind 8.5 %, weekday 7 %, max imbalance over the last 8 quarters 7 %, solar, spot
  - **spike-low:** spot 39 %, then spike-low count over the last 96 quarters 5 %
- **Weekday is a trap.** It ranks high in SHAP and gain, but single-feature permutation on
  validation is ≈ 0 or negative (dir −0.003, spike-lo −0.002). With only ~14 training weeks the
  model memorises weeks. Replace it with weekend/holiday flags.
- Several features hurt on validation:
  - the 24 h mean of the last premium
  - the spike-history group, for direction and spike-low
  - All of them are regime memory, which does not transfer from Jun–Aug to September.
- **The SHAP mix shifts only mildly with step** (`04_shap_by_step.png`). The share of imbalance
  history falls a little from steps 1–4 to 25–40: p50 0.154 → 0.136, dir 0.145 → 0.124. The share of
  DA fundamentals rises: dir 0.257 → 0.308.
  - This is muted because one model shares trees across all steps, and step is only a feature.
  - The univariate signal decays much faster: Spearman of L_prem with the target premium is 0.48 at
    step 1, 0.31 at step 8 and 0.11 at step 40.
  - Step-bucketed models or step interactions may extract more from history at short steps.
- mFRR volumes are important in univariate AUC for switching, but not in the multivariate model,
  where they are redundant with the last imbalance/premium.

### 9. Modelling implications and NEW feature ideas (ranked by expected value)
1. **Structural mixture model.** Predict P(up) and model the conditional price distribution per
   direction:
   - down: `imb ≈ κ(·)·spot` with κ ~ 0.1
   - up: `spot + premium(·)`
   - Get p10/p50/p90 from the mixture quantiles.
   - Then `p_spike_low ≈ P(down)·P(κ·spot < spot−50)`, which is nearly deterministic in spot.
   - This gives consistency across all 8 outputs, and the reasoning chain is easy to explain to the
     jury.
2. **Shift-robust fundamentals** (wind and consumption in test are outside the training range):
   - wind share `wind_fc / cons_fc`
   - residual load as a % of consumption
   - percentile of wind/consumption/residual load inside a trailing 14-day window (as-of origin)
   - z-score vs a trailing window
   - `spot − trailing 7-day mean spot`
   - Avoid raw MW levels, or monotone-constrain them.
3. **Spot-threshold features:**
   - `spot − 50` and the indicator `spot > 50` (the low-spike feasibility condition)
   - `κ̂·spot − (spot − 50)`
   - spot rank within the 10 h window and within the local day
   - hour-boundary step changes of spot (switching peaks at 19 h)
4. **Forecast-revision proxies for the system imbalance** (the biggest missing signal):
   - **Open-Meteo Single Runs** wind speed at 100 m and temperature, using the latest run known at
     the origin, minus the run that fed the DA forecast. This gives an intraday wind-forecast
     revision. Temperature also covers October–November heating load.
   - Fingrid open data: the 15-min updated wind forecast (dataset 245), real-time wind production
     (181), nuclear production (188) and real-time consumption (193). All are CC BY 4.0.
   - They must be given their own conservative publication lags, documented in `availability.csv`
     style.
   - `measured − forecast` for wind, i.e. the realised DA forecast error, is the classic driver of
     the imbalance direction.
5. **Direction-history features with better memory:**
   - EWMA of the up-indicator with several half-lives (2, 8 and 32 q)
   - signed run length
   - time since the last up burst
   - mFRR volume intensity relative to its trailing 7-day median
6. **Neighbour premiums vs their own spot.** Use SE1/SE3/EE day-ahead prices from the ENTSO-E
   transparency platform; the current proxy uses the FI spot. SE1 is the only neighbour worth the
   effort.
7. **Regime/recency handling.** Weight recent weeks more, e.g. a half-life of 3–4 weeks, or add
   trailing 7-day regime descriptors as features: spike rate, P(up), spot level. These must use
   only rows usable at the origin.
8. **Drop or replace:** weekday becomes weekend/holiday flags. Remove `L_age_min` (it is a constant
   75 min). Prune the 24 h premium mean and the redundant spike counts. Re-check with drop-group
   retraining after each change.
9. **Quantile calibration.** Use conformal or quantile-regression residuals by (step bucket,
   predicted direction) to bring coverage from 0.67 to 0.80.

---

## 2026-11-07 — Round 2: the data re-read through the model outputs (V1–V6)

**Reproduce:** `python eda/05_model_diagnostics.py`. It reads the V6 validation forecast, the V6
branch detail, the official baseline and the V6 leak-free dataset. Outputs are in `eda/figures/05_*`.

**Scope:**
- Validation targets only: deliveries before 2026-10-04T21:00Z, 26,700 rows (V6 MAE re-check 42.96).
- No test-period target is used.
- **Disclosure:** the `side_metrics` diagnostics of V2–V6 had included 180 validation-origin rows
  with deliveries after 4 Oct 21:00Z (test period). Those were diagnostics only. The official
  `score.py` numbers were never affected, and the one decision they informed (V2 spike route) is
  confirmed by `score.py` (0.0993 vs 0.0962). Fixed in all versions (`mv = X.delivery < hi`).

### R2.1 Where the remaining error is (V6, fig `05_error_anatomy_V6.png`)
- **Realised-up rows: 34 % of rows, 68 % of the absolute error** (MAE 86 vs 21 on down rows).
- Spike rows: 25 % of rows, 67 % of the error. The top 1 % of rows carry 20 %.
- **The direction call is right in 68.5 % of rows** (p_up > 0.5 rule). MAE is 25 when right and 81
  when wrong.
- "Surprise ups" (realised up while p_up < 0.3) are 11 % of rows and 19 % of the error.
- **Daily MAE tracks the daily spike share almost perfectly** (Spearman 0.91). The worst 10 % of
  days carry 25 % of the error. V6 is worse than the baseline on only 2 of 28 days.
- **The V6 error is almost flat over the horizon:** 41.0 (steps 1–4) → 44.0 (steps 25–40). The
  baseline goes from 51.7 to 72.9.
  - So V6 mainly works as a day-ahead model: spot and DA fundamentals.
  - Intraday history adds only a few EUR at short steps.
- Compared with round 1, V6's error on direction switches has fallen to 43 % of its total. For
  persistence it was 64 %.

### R2.2 Direction: calibrated but weak; history under-used at short horizons (fig `05_reliability_V6.png`)

| | Brier | Reliability (lower = better) | Resolution (higher = better) | Uncertainty | AUC | Mean p vs observed |
|---|---|---|---|---|---|---|
| P(up) | 0.206 | 0.0045 | 0.0212 | 0.223 | 0.684 | 0.326 / 0.336 |
| P(spike high) | 0.103 | 0.0027 | 0.0054 | 0.107 | 0.694 | **0.081 / 0.121** |
| P(spike low) | 0.088 | 0.0064 | 0.0309 | 0.113 | **0.890** | 0.132 / 0.130 |

- **P(up) is well calibrated but explains only about 9.5 % of the direction uncertainty**
  (resolution / uncertainty). This is the main lever left, and it confirms the oracle result: MAE
  would be 27 if the direction were known.
- **At short horizons the model barely beats the last known direction.** AUC at steps 1–4 is
  0.713, against **0.686 for the last-known direction alone** at step 1. AUC decays only gently with
  step (0.71 → 0.67), and the sharpness of P(up) (std 0.21) does not change with step. The model
  does not get more confident at short horizons.
- **Residuals barely move as new data arrives.** The direction residual for the *same delivery
  quarter* is almost identical across successive origins: correlation 0.99 between steps 5 and 9 one
  hour later, and still 0.95 between steps 5 and 37. Consecutive steps of one origin correlate at
  0.63.
  - Errors come in episodes, not as noise.
  - **Caution for model selection:** the effective sample size is closer to 28 days than to 26,700
    rows. Differences such as V5 vs V6 (0.06 pinball) are within noise.

### R2.3 The daily profile shifts with the season (new, strong)
P(up) by local hour of the realised quarter:

| hour | 06 | 07 | 08 | 09 | 21 | 22 |
|---|---|---|---|---|---|---|
| Jun–Jul | 0.30 | 0.33 | 0.39 | 0.43 | 0.50 | 0.51 |
| Aug | 0.43 | 0.52 | **0.55** | **0.56** | 0.44 | 0.31 |
| Sep–4 Oct | 0.35 | 0.33 | **0.17** | **0.23** | **0.21** | **0.21** |

- Mean solar forecast at 08h: 532 MW (Jun–Jul), 402 MW (Aug), **169 MW (Sep)**. The morning
  pattern follows the solar ramp, which arrives later each week, not the clock.
- The V6 direction residual by hour shows this: −0.17 / −0.24 at 08–09h (over-predicts up), +0.18
  at 11h, −0.17 at 21h. The price residual follows (−8.7 EUR median at 09h, +10.8 at 11h).
- The test period is shorter-day October, plus the DST change on 25 Oct, which moves every local
  hour against the sun by 1 h. **Clock-hour patterns learned in summer will be misplaced.**
- The band misses follow the same hours: above p90 at 06h is 21 %, below p10 at 08–09h is 20 % /
  17 %, against a 10 % target.

### R2.4 Regime memory is under-weighted
- The strongest residual correlations come from 24-hour regime variables that the model already
  has. With the direction residual:
  - spike-low count over the last 96 quarters: **ρ = 0.21**
  - spike-high count over the last 96 quarters: 0.13
  - up share over the last 96 quarters: 0.11

  With the price residual, the same features give 0.18 / 0.18 / 0.17.
- After a spiky or up-heavy day, V6 under-predicts up and under-predicts the price.
- This also explains the apparent contradiction with round 1, where the spike-history group *hurt*
  on validation. The relation is non-stationary: it was weak in calm July and strong in spiky
  September, so a model fitted mostly on summer learns too small a weight.
- **Implication:** recency-weighted training, or regime × feature interactions. Simply adding or
  removing regime features does not address it.

### R2.5 Bands: misses are outcome-conditional
- Realised up: 30 % above p90 (0.1 % below p10). Realised down: 15 % below p10 (0.2 % above).
- Spike high: 68 % above p90. Spike low: 37 % below p10.
- Rows with no spike: only 6.8 % below and 2.8 % above, so **calm rows are over-covered.** The 0.80
  overall coverage is reached by mixing too-wide calm bands with too-narrow spike bands. This is
  why V6's width-regime calibration could not fix the calm stress subset.
- **When p_up > 0.8, 27 % of actuals exceed p90.** The up branch's upper tail is too thin. The
  median exceedance is 28 EUR, and the 90th percentile of exceedances is 165 EUR.
- P(spike high) is under-forecast in validation (mean 0.081 vs 0.121 observed), consistent with the
  thin up tail and the spikier September regime.

### R2.6 Round-1 claims revisited
- **Corrected: "down price ≈ 0.1 × spot."** The relation is a *floor plus a slope*. Median down
  price by spot level (training):

  | Spot | Median down price |
  |---|---|
  | ≤ 25 | about 0 (−5 … 0) |
  | 25–50 | 5 |
  | 50–100 | 0.35–0.4 × spot |
  | ≥ 100 | 0.45–0.5 × spot |

  The 0.11 median ratio of round 1 is dominated by the many low-spot quarters. The model learned
  the slope by itself: a linear fit of the down-branch median vs spot gives 0.40 · spot − 5.9. Low
  spikes still need spot > ~50 (confirmed by spike-low AUC 0.89, and predicted P = 0.0001 vs
  observed 0 at spot ≤ 30). At spot > 100, P(low) is slightly over-forecast (0.43 vs 0.36).
- **Confirmed:**
  - The up premium is spot-independent. The model's up-median premium is 28 (realised 30.5), with
    Spearman to spot of 0.01.
  - Weekday was spurious: removing it improved direction Brier from 0.4193 to 0.4161 (V4).
  - Neighbours add little: none appears among the top residual signals.
  - The quarter-of-hour effect is negligible: residual ρ is 0.02 and residual means by quarter lie
    within ±0.02.
- **New, from the version progression:**
  - The mixture (V2+) beats direct quantile regression (V1) at short horizons: MAE 41.0 vs 42.3 in
    hour 1.
  - But it loses at long horizons: 44.4 vs **43.4** in hour 10. When P(up) is uninformative, the
    mixture median falls between the two branches.

### R2.7 New feature and modelling ideas (no external data; ranked)
1. **Solar-relative time instead of clock hour.** All built from the DA solar forecast of the
   delivery day, which is leak-free:
   - hours since the solar forecast first exceeds X MW
   - hours until it drops below X MW
   - solar ramp at delivery

   This targets R2.3, with October days shortening and the DST change.
2. **Spot shape within the delivery day:**
   - rank of spot within its local delivery day
   - distance to the day's peak and trough

   The rank is the strongest residual signal not yet in the model (ρ = −0.16 with the direction
   residual, −0.10 with the price residual). It is **verified leak-free**: the whole delivery day's
   spot is known at the origin for all 146,800 origin–step pairs.
3. **Recency-weighted training or regime interactions** (R2.4). For example, sample weights with a
   3–4 week half-life, or regime-conditioned branches. Validate with care, because the effective
   sample is about 28 days.
4. **A short-horizon direction specialist** (steps 1–8) that uses run-length hazard, mFRR activation
   trend and aFRR activity (R2.2: it barely beats the last-known direction).
5. **Heavier up-branch tail:** add 0.99 knots or a parametric (e.g. GPD) tail above q98. This
   targets R2.5: thin tail at p_up > 0.8 and under-forecast high spikes.
6. **Horizon-dependent blend** of the mixture median with a direct median for long steps (R2.6
   progression).
7. Low priority:
   - an explicit down-price floor feature, `max(spot − 25, 0)`; the trees already approximate it
   - quarter-of-hour features (no signal)

---

## 2026-11-07 — Round 3: re-evaluation after V7 / V8

**Reproduce:**
- `python eda/05_model_diagnostics.py V7` → `eda/figures/05_*_V7.*`
- Round 2 (V6) files keep their names.
- Version comparison: `models/comparison.md`, including the day-level paired table.

### R3.1 What V7 (spot day-shape + sun-relative time) changed (V6 → V7, validation)
- **Direction:**
  - AUC 0.684 → **0.699**; resolution 0.0212 → 0.0244
  - call accuracy 68.5 % → 69.1 %
  - error share from "surprise ups" 18.7 % → **14.9 %**
  - The AUC gain is spread over all horizons (steps 25–40: 0.669 → 0.685).
- **Spike high:**
  - AUC 0.694 → **0.729**
  - still under-forecast (0.086 vs 0.121 observed)
  - upper-tail misses still large: 64 % of high spikes land above p90 (was 68 %)
- **Spike low:** essentially unchanged (AUC 0.89); its calibration improved (reliability 0.0064 → 0.0039).
- **Calm-row over-coverage persists:** 6.2 % below p10 and 2.4 % above p90.

### R3.2 What V8 taught (V7 minus the sun-relative features)
- The four sun-time features had a small SHAP share, but removing them made direction Brier
  **+0.0076 [CI +0.0014, +0.0141]** and pinball **+0.12 [+0.04, +0.21]** worse. Both are
  *established* on the day-level paired test.
- **A low SHAP share does not mean low value.** Features that refine the split between up and down
  near the decision boundary move the Brier score more than their average |SHAP| suggests. Feature
  pruning must be judged by retraining, as in round 1's drop-group method, never by SHAP rank.

### R3.3 The model under-reacts to features it already has (new, systematic)
- After V7, the strongest residual correlations are with **features the model contains**. With the
  direction residual:
  - `F_spot_day_rank` ρ = **−0.21** (was −0.16 while it was not a feature)
  - spike-low count over the last 96 quarters **+0.18**
  - spot minus day mean −0.18, spot minus day max −0.17
  - spike-high count over the last 96 quarters +0.14
  - up share over the last 96 quarters +0.13

  The price residual shows the same features (up share over the last 96 quarters +0.18,
  spike-high count over the last 96 quarters +0.18).
- **P(up) is calibrated on average** (reliability 0.004, mean 0.339 vs 0.336) **but too flat along
  these features.** The September validation regime reacts more strongly to spot shape and to
  recent spikiness than June–August did, and the model is fitted mostly on summer.
- Two levers follow:
  - **recency weighting** (R2.4, still untested)
  - **less regularisation**: the fixed hyper-parameters (min_data_in_leaf 200, 500 rounds at lr
    0.03) were never tuned and may under-fit the interactions
- Both must be validated with the day-level paired test (R2.2).

### R3.4 Still unexplained
- **The 08–09h direction bias survived the sun-relative features.** V7 residual is −0.18 / −0.24,
  about the same as V6. The model over-forecasts up in the September morning.
- Since solar-relative timing did not fix it, the cause is likely another seasonal morning process,
  for example heating load ramps, or a change in the morning merit order once solar is weak. It
  needs data we don't have yet (temperature, real-time production).
- **The model mostly works from the day-ahead picture** (same-delivery residual correlation across
  origins 0.99). Intraday information beyond the last known prices is not reaching it. The
  available lagged data (75–120 min) may simply be too old. This is the strongest argument for
  real-time external data (see `docs/EDA_SUMMARY.md`, recommendations).

### R3.5 Model-selection lessons (for the report)
- Validate every change on the **day-level paired test**. Of seven version-to-version steps, only a
  few differences are established:
  - V1 → mixture: pinball
  - V3: worse
  - V7 vs V8: direction and pinball
- **V7 is the final candidate.** It is best on all four scored metrics. Against V6 the gain is
  consistent in sign, and its CIs only just touch 0.


---

## Round 4 — spike fade-out and the value of UMM outage messages (`eda/06_outage_spike_decay.py`)

- **R4.1 Episodes.** 144 high-spike onsets (8-quarter quiet lead-in), 1.15 per day.
  - Duration: median 2 quarters; 40 % last 1 quarter, 17 % last 2 h or more.
  - P(spike) at onset +1, +8 and +40 quarters: 0.47, 0.24, 0.17 (unconditional 0.09).
  - Median premium: 62 → 29 after 1 h → 5 after 2 h.
- **R4.2 V7 loss by phase (validation).**

  | Phase | Rows | MAE | Pinball | Spike | Direction |
  |---|---|---|---|---|---|
  | Surprise (onset unknown, first 2 h) | 10 % | 24 % | 26 % | 26 % | 15 % |
  | Fade (onset known) | 15 % | 16 % | 15 % | 19 % | 14 % |
- **R4.3 Fade calibration.**
  - At 2–6 h after onset, the realised spike rate is 0.36 for long episodes and 0.15 for short ones;
    V7 forecasts 0.15 and 0.13. It under-persists and does not discriminate by duration.
  - Calibrating by time since onset alone would be worse (Brier 0.116 vs 0.105), so V7 already uses
    more than that.
  - An oracle that knew the duration: 0.105 → 0.095 on fade rows, overall spike-high Brier
    0.1006 → 0.0991.
- **R4.4 Outage proxy.** An unexplained 1-h production drop of more than 500 MW gives no lift in
  spike onsets (0.17 vs 0.16 at random times) and only a weak lift in persistence. Outage cause
  and duration are not recoverable from the starter data.
- **R4.5 Decision.** UMM (unplanned unavailability, as-published versions) enters the ver2 list
  at #3: after Fingrid 397 and the real-time series, ahead of Open-Meteo. Full reasoning in
  `docs/EDA_SUMMARY.md` §5.1.

---

## Round 5 — V7 vs V9, real-time data, improvement options (`eda/07_round5.py`)

Uses validation forecasts (deliveries before 4 Oct), training targets and test-period *inputs*
only. Paired-day CIs at 90 %, 4,000 day-bootstrap draws.

- **R5.1 Combining V7 and V9 beats either one, and the gain is established.**

  | vs V7 (per-day mean diff [CI], days better) | MAE | Pinball | Spike | Direction |
  |---|---|---|---|---|
  | V9 | −0.42 [−1.34, +0.55] 17/28 | −0.020 [−0.100, +0.058] | −0.0014 [−0.0037, +0.0008] | −0.0019 [−0.0109, +0.0082] |
  | Gate: V9 for steps ≤ 8, else V7 | −0.27 [−0.49, −0.06] 21/28 | −0.035 [−0.055, −0.015] 20/28 | −0.0005 [−0.0009, −0.0001] 21/28 | −0.0029 [−0.0051, −0.0004] 22/28 |
  | Average of V7 and V9 | −0.44 [−0.88, −0.01] 20/28 | −0.036 [−0.080, +0.006] | −0.0011 [−0.0024, −0.0000] 19/28 | −0.0036 [−0.0082, +0.0013] |

  - Level means:
    - average: MAE 41.86, pinball 11.483, spike 0.0920, direction 0.4055, coverage 0.82
    - gate: 42.03 / 11.484 / 0.0926 / 0.4062
  - The gate is the only option where every CI excludes 0. Caveat: K = 8 was read off the
    validation step breakdown, so it is a mild selection. R5.3 gives an independent reason for it.
  - The average has no tuned parameter and the best means.
- **R5.2 P(up) is slightly over-confident; the reliability term is small.**
  - Binned calibration slope: V7 0.71 (steps 1–8) / 0.59 (9–40); V9 0.79 / 0.59.
  - Murphy reliability is only 0.004 of a P(up) Brier of 0.20, and resolution (0.024) is unchanged
    by V9.
  - So recalibrating P(up) per step bucket, as in V5 for the band, is worth at most a few
    thousandths of direction Brier.
- **R5.3 Real-time information decays within about 1.5 h** (|Spearman| with the delivery
  direction, training period):
  - 397 imbalance: 0.43 at step 1 → 0.25 at step 4 → 0.13 at step 8 → about 0.08.
  - Legacy direction (369): 0.34 → 0.25 → 0.19.
  - Frequency: 0.23–0.25 at steps 1–2, falling to 0.08 by step 8.
  - Realised-minus-DA wind error is weak (0.14 at step 1, 0.03 by step 8).
  - The DA spot day shape is flat at 0.25 across all 40 steps.
  - Real time leads the legacy features up to step ~4, the two are level at about step 6, and
    legacy is ahead after step 8. This independently explains the V9 gain profile and supports
    K = 8.
- **R5.4 Test-period shift of the new inputs.**
  - Calculated imbalance: mean 73 MW (train) → 110 (validation) → 156 (test); surplus share
    0.63 → 0.67 → 0.72. This is consistent with V9's lower P(up) on test (0.27 vs V7 0.32): it
    reacts to an observed surplus, so not a bug.
  - Wind error: mean −143 → +9 MW; 11 % of test quarters lie outside the training p1–p99.
  - **Nuclear level: KS 0.80.** Output has been low since 10 Sep: monthly means 3,974 (Jul),
    2,365 (Sep), 2,044 (Oct). 28 of 29 test days are below 2,500 MW. Every low-nuclear training
    day lies in 10 Sep – 3 Oct, so the *test* model learns the level `R_nuc` (in V9's top-8 for
    the up premium) from that one episode. That makes it a regime/calendar proxy, not a cause.
    The validation model never saw low nuclear in training, so this risk cannot be measured on
    validation.
- **R5.5 Real-time data does not solve the fade.** At 2–6 h after onset, long and short episodes
  realise 0.36 and 0.15. V9 forecasts 0.14 / 0.12 (V7: 0.15 / 0.13), so outage cause and duration
  (UMM) remain the open lever.
- **R5.6 Residual structure is unchanged.**
  - V9's P(up) residual still correlates with `F_spot_day_rank` (−0.20 / −0.22 at steps 1–8 /
    9–40) and `L_spk_lo_n96` (+0.13 / +0.20).
  - At steps 1–8 it also correlates with the new frequency and imbalance features (−0.09 to
    −0.14), so V9 under-uses the new data as well.
  - The hour profile persists: over-prediction of up at 08–09 local (−0.16 / −0.22),
    under-prediction at 01–03 (+0.14 to +0.19).
  - A single global direction model over all 40 steps averages away horizon-specific
    interactions. A dedicated short-horizon direction model is the structural fix.
- **R5.7 Averaging also helps at lag 60.**
  - V7 + V9(lag 60) average vs V7: MAE −0.36 [−0.72, −0.01] 19/28; pinball −0.027; spike
    −0.0008; direction −0.0021. Means: 41.94 / 11.491 / 0.0924 / 0.4069.
  - So part of the gain is generic ensemble variance reduction, and it holds whatever the
    organisers answer about the delay.
- **R5.8 Improvement plan (deadline-aware, in order).**
  1. **Submit an ensemble average of V7 and V9** at the confirmed lag. Post-processing only;
     outputs stay coherent: averaged quantiles stay ordered, probabilities still sum to 1, and
     spike_high + spike_low ≤ 1.
  2. **V10 = V9 with**
     - a dedicated short-horizon direction model (steps 1–8), for R5.3 and R5.6
     - the nuclear *level* dropped (changes and trips kept), for R5.4
     - P(up) Platt recalibration per step bucket on the existing calibration window, for R5.2

     One training run per mode. Adopt only if paired-day better than the ensemble.
  3. Freeze and spend the rest on the deliverables (report, slides, demo, dashboard = 36 % jury).
  - Not pursued before the deadline: UMM (token lead time), Open-Meteo, recency weighting.
- **R5.9 Naming.** The V7 + V9 ensemble is **V10 (tentative)**, in `models/V10/`. The optional
  short-horizon direction model of plan step 2 becomes **V11** if it is built.

---

## Audit correction (2026-11-07): test-period target statistics

The pre-submission audit (not included in this repo) found that two descriptive EDA scripts computed statistics of
the *targets* in the test period. The target series (imbalance price, mFRR direction) are also in
`data/inputs.parquet` as lagged inputs.
- `eda/00_quick_facts.py` printed direction shares, spike rates and the mean imbalance price for
  "test inputs". The full-period price distribution in the project notes also included the test
  period.
- `eda/03_shift_neighbours_pricing.py` built the monthly regime table and figure with a test column
  (P_up, spike shares, |premium|). That is where §5's test-period direction share and a remark
  comparing validation with the test period came from.

**Impact.** No model, feature, hyperparameter, calibration or selection decision used these numbers:
- Model inputs are built only under the availability rule (verified by a truncation test).
- Training stops at the cut-offs (verified separately).
- Every version choice (V2 … V10) was made on validation metrics.

The numbers were descriptive context only.

**Remediation.**
- Both scripts now restrict target statistics to quarters usable before 2026-10-04T21:00Z and
  describe the test period by inputs only. Their outputs were regenerated.
- The project notes now quote training-only facts. They differ only marginally, e.g. median 11.5 vs 10.1
  and up-premium median +25.1 vs +24.6.
- §5's test-period direction share and the test-period comparison are **withdrawn**; their numbers
  have been removed from this public copy.
- The issue is disclosed in the evaluation report.
