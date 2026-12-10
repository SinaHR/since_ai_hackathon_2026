# EDA summary — ver1 (starter-package data only)

*Turku Energia imbalance-price challenge, Since AI 2026. Written 2026-11-07. `ver2` is reserved for
the analysis with additional external sources.*

> **Status note (added in the 2026-11-07 audit).** This ver1 snapshot covers starter-package data
> only, so "final" below means final *within ver1*. The submitted flagship is **V10**, the
> V7 + V9 ensemble with Fingrid real-time data; see `models/V10/README.md`. V7 remains
> the starter-data-only reference. Test-period target statistics quoted in early EDA were withdrawn
> (see the audit correction in `docs/EDA_FINDINGS.md`).

Detailed evidence, scripts and figures:
- `docs/EDA_FINDINGS.md`, rounds 1–3
- `eda/` and `eda/figures/`
- model versions in `models/V1` … `models/V8`
- the cross-version table in `models/comparison.md`

All numbers are aggregates. Validation means forecast origins 7 Sep – 4 Oct 2026, trained only on
data usable before 2026-09-06T21:00Z. No test-period target was used anywhere.

---

## 1. The problem in one picture

> **imbalance price = day-ahead spot + a premium whose sign and size are set by the dominating mFRR
> direction.**

The spot price is known for the whole 10-hour horizon at every origin. So the forecast reduces to
three questions:
1. **Up or down?** (direction)
2. **How far from spot in each case?** (conditional premium)
3. **How uncertain is it?** (bands and spikes)

Imbalance data itself arrives 75–120 min late, so step 1 is already 5 quarter-hours beyond the last
known value.

## 2. Main insights

### 2.1 Market structure (verified rules)
- **Up** (35 % of quarters): price = spot + premium. The median premium is +25 to +30 EUR/MWh, almost
  independent of spot (Spearman 0.01–0.03), with a heavy tail (p99 +626).
- **Down** (65 %): the price is a **floor plus a slope** of spot:
  - about 0 EUR when spot ≤ 25
  - 0.35–0.5 × spot when spot > 50
  - The models learned 0.40 · spot − 5.
  - (Round 1's "≈ 0.1 × spot" was an average dominated by low-spot hours and is corrected.)
- **None** (0.2 %): price = spot exactly.
- **The 1 Jun 2026 volume-weighted rule holds in 100 % of quarters:**
  - mFRR only → price = mFRR price
  - mFRR + aFRR → price between the two
  - The rule explains why 10 % of up quarters sit *below* spot.
- **Spikes** (> spot ± 50): 9 % high, 7 % low.
  - High spikes are 99 % up quarters; low spikes are 98 % down quarters.
  - **Low spikes are almost mechanical given spot:** 91 % happen at spot > 50. P(low) is 0.3 % at
    spot ≤ 30 and 68 % at spot > 100 when the direction is down.

### 2.2 What is predictable, and from what
- **Spot alone beats the official baseline by 30 %** (MAE 46.6 vs 66.2). The last known premium
  decays fast: its optimal weight is 0.6 at step 1 and 0.05 at step 40.
- **Direction is the bottleneck:**
  - With the direction known, MAE would be 27; the best model is at 42.3.
  - Even the best P(up) explains only about 11 % of the direction uncertainty (Brier resolution).
  - Realised-up quarters are 34 % of rows but carry 68 % of the error.
- **The model works as a day-ahead model.** The error is almost flat over the horizon (41 → 43),
  and residuals for the same quarter barely change as newer origins arrive (correlation 0.99). The
  lagged intraday data adds little beyond the first steps.
- **The strongest drivers:**
  - spot level
  - **where the quarter sits in its day's spot curve** (spot minus the day's minimum is the top
    single driver)
  - residual load, wind and solar
  - recent spikiness
- Weekday was a spurious driver; removing it improved direction. Neighbouring areas (SE1, SE3,
  EE) add little after their extra 1 h publication delay. The quarter-of-hour effect is negligible.

### 2.3 Regimes and shift
- **Strong month-to-month regimes.** Low-spike rate: July 0.5 %, September 14.9 %. Validation is
  spikier than training (25 % vs 16 % spike rows).
- **The test period is out of range on fundamentals:**
  - 49 % of test quarters forecast more consumption than the training *maximum* (KS 0.72)
  - wind doubles (KS 0.40), solar vanishes
  - spot itself barely shifts (KS 0.07)
- **The daily profile is seasonal.** P(up) at 08–09 h fell from 0.55 in August to about 0.20 in
  September. A September-morning bias remains in the best model.
- **The model under-reacts to regime and spot-shape features.** After a spiky day, or in an
  expensive part of the day, the outcome moves more strongly than the summer-trained model expects.
- **Errors come in multi-hour episodes.** The effective validation sample is about 28 days, not
  26,700 rows. Every model choice was therefore checked with a day-level paired bootstrap.

## 3. Why we built the models we did

| Version | Idea (EDA reason) | Result on validation | Kept? |
|---|---|---|---|
| V1 | LightGBM on 61 leak-free raw features: the reference | MAE 43.2 (−35 % vs baseline); band coverage only 0.55; outputs inconsistent in 4.6 % of rows | reference |
| **V2** | **Direction mixture.** P(up) × up-premium branch + down-price branch (§2.1). Every output is read from one distribution. | pinball 13.6 → 12.1; spike Brier 0.101 → 0.096; incoherence 4.6 % → 1.9 % | ✔ structure |
| V3 | Normalised fundamentals: shares and 14-day z / percentiles (§2.3 shift) | better on out-of-range rows, but direction Brier worse (0.419 → 0.429): raw levels carry direction signal | ✘ alone |
| **V4** | **Hybrid:** raw features for direction, raw + normalised for the price branches; weekday dropped | best on every metric so far; direction 0.416 | ✔ |
| **V5** | **PIT recalibration** of p10/p90 from a held-out 3-week window | coverage 0.66 → **0.80** *and* pinball 12.09 → 11.58 | ✔ |
| V6 | Recalibration conditional on band width | tie with V5 overall; more robust on out-of-range rows | ✔ (robustness) |
| **V7** | **Spot shape within the delivery day + sun-relative time** (round-2 residual EDA) | **MAE 42.30, pinball 11.52, spike 0.0932, direction 0.4090**: best on all four | ✔ **final** |
| V8 | V7 without the sun-time features (they had a low SHAP share) | direction and pinball worse, *established* on the paired test: low SHAP ≠ low value | ✘ |

A rejected idea: recalibrating the median from PIT made MAE about 1 EUR/MWh worse, so it was
dropped.

**Final model (V7), validation vs the official baseline:**

| Metric (share of total score) | Baseline | V7 | Skill |
|---|---|---|---|
| MAE p50 (24 %) | 66.20 | **42.30** | 36 % |
| Pinball p10/p90 (16 %) | 24.18 | **11.52** | 52 % |
| Spike Brier (16 %) | 0.1132 | **0.0932** | 18 % |
| Direction Brier (8 %) | 0.4509 | **0.4090** | 9 % |
| Coverage p10–p90 (target 0.80) | 0.68 | 0.81 | — |

**Reasoning chain per forecast** (also used for `top_drivers` and the dashboard):
1. Spot for the quarter, and its place in the day's price curve.
2. P(up), from fundamentals, recent spikiness and history.
3. "If up, about X EUR; if down, about Y EUR" (the branch medians).
4. Band and spike probabilities read from the same mixture, widened by the learned calibration.

## 4. Limitations to keep in mind
- Validation (September) shows almost none of the test-period fundamental shift. Robustness to
  October conditions is checked only on a proxy subset.
- Calm quarters get over-wide bands; high spikes are still under-forecast (0.086 vs 0.121), and
  64 % of them exceed p90.
- The September-morning direction bias and the under-reaction to regime features are unsolved with
  the current data. Recency weighting and hyper-parameter capacity are untested.

---

## 5. Recommendations for additional source data (for ver2)

**What should move the score most.** Direction is the bottleneck (MAE 27 vs 42 if it were known),
and the model is blind to what happens in the grid between the last published imbalance value
(75–120 min old) and delivery. The most valuable additions are therefore **near-real-time measures
of the system balance**, then **updated weather/wind forecasts** for the longer steps.

**Rules for every new source:**
1. Each row gets a conservative `first_usable_origin_utc` (publication time + safety margin). The
   same `rows_available_at()` filter then applies (hard rule 1). Lags are documented in an
   availability table like `availability.csv`.
2. Only sources whose **historical values equal what was known in real time**: measurements, or
   forecasts with recoverable issue times (vintages).
3. The licence goes into the source list. Data is never committed with derived spot values.
4. Training stays before the cut-offs (rules 2 and 3).
5. Sources that are real-time by nature should be **confirmed with the organisers in #turku-energia**
   before use.

Ranked by expected impact:

| # | Source | What it adds | Expected impact | Availability and rule handling | Licence |
|---|---|---|---|---|---|
| 1 | **Fingrid dataset 397, "Calculated imbalance"**: momentary net imbalance (ACE open loop, without activated reserves), 1-min, MW, valid from 25 Jun 2025 | a direct, near-real-time measure of the system surplus or deficit, i.e. the quantity behind the mFRR direction. Fills the 75–120 min blind spot. | **Highest:** direction at steps 1–12, and through the mixture on MAE, bands and spikes | Publication delay not documented, so assume a conservative lag (e.g. 15–30 min) and confirm with the organisers. Check that history is not revised. | CC BY 4.0 (free API key) |
| 2 | **Fingrid real-time measurements, 3-min:** wind production (181), nuclear production (188), and frequency (177) | wind and consumption **day-ahead forecast errors as they happen** (realised − DA forecast), nuclear trips (up-spike drivers), frequency deviation as a balance signal | **High:** direction and spikes at short and medium steps; also addresses the September-morning bias | Measured values, published within minutes; use a conservative lag (e.g. 15 min). | CC BY 4.0 |
| 3 | **Plant-outage messages (REMIT UMM):** ENTSO-E Transparency "Unavailability of production / generation units" (15.1 A–D, document types A77/A80), or the Nord Pool UMM platform | the **cause** of a spike (which unit, how many MW, planned vs unplanned) and its **announced end time**. That is the information V7 lacks to tell a 2-h spike from a 15-min one (§5.1). It also gives earlier warning of an onset when a message is published before our 75–120-min-old imbalance data shows it. | **Medium for score** (ceiling about −0.001 spike Brier from the fade alone, plus an unknown share of the surprise onsets). **High for the company's question and for the jury and dashboard:** "spike because unit X tripped, back at 14:00". Best combined with #2 (188 nuclear, 3-min), which detects the trip itself. | Each message has versions with publication timestamps. Use **the version as published at that time**, never the latest revision (later revisions move end times, which **leaks the future**). `first_usable` = ceil-to-hour(publication + 15 min). Planned outages are already in the spot price; the value is in **unplanned** ones. | ENTSO-E: free token, reuse under the ENTSO-E terms. Nord Pool UMM: free API for registered users; website terms allow download for analysis. Redistribution is not cleared, so raw messages are never committed. |
| 4 | **Open-Meteo Single Runs API** (explicitly allowed): newer NWP runs of wind speed at 100 m, temperature, radiation | wind-forecast *revisions* vs the run behind the DA forecast; temperature for October heating load (out-of-range consumption, morning bias) | **Medium–high:** steps 8–40, regime shift | `first_usable` = run time + availability delay (00 UTC run ≈ 04–06 UTC). ECMWF IFS archived since Mar 2024; for other models the docs conflict (Sep 2025 vs Apr 2026), so check per model. **Never use the Historical Forecast API** (rule 6). | CC BY 4.0 |
| 5 | **Fingrid dataset 245, wind forecast updated every 15 min** (72 h horizon) | the TSO's own intraday wind forecast update | High *if* past forecast vintages can be obtained; otherwise unusable | The dataset page does not say whether past versions are kept. If the API returns only the latest forecast per timestamp, it **leaks the future**. Use only with verified vintages. | CC BY 4.0 |
| 6 | **ENTSO-E day-ahead prices for SE1 / SE3 / EE** | neighbour imbalance premiums against their *own* spot, instead of the FI spot proxy | **Low–medium:** neighbours were weak (SE1 partial ρ 0.08) | Day-ahead, so known D-1; free API token; reuse terms should be checked on the ENTSO-E site. The starter package already uses ENTSO-E data. | ENTSO-E terms |
| 7 | **FMI open data observations** (wind, temperature) | observed weather vs forecast; heating proxy | Medium, overlaps with #2 and #4 | Observations with short delay; conservative lag | CC BY 4.0 |

**Not recommended:**
- **Nord Pool intraday prices:** licensed; we have no rights beyond the provided spot file.
- **Open-Meteo Historical Forecast API:** forbidden, because it leaks the future.
- **eSett settlement data:** published too late to help a 10-hour forecast.

**Suggested ver2 order:**
1. #1 Fingrid 397 and #2 Fingrid real-time, which use the same API and key: one build, the largest
   expected gain.
2. #3 UMM unplanned outages, paired with 188 nuclear from step 1: a spike-cause and fade model.
3. #4 Open-Meteo Single Runs (wind revision + temperature).
4. #5 only if vintages are verified.

Re-run the round-2 diagnostics after each addition, using the day-level paired test.

### 5.1 Why UMM is #3: spike fade-out analysis (`eda/06_outage_spike_decay.py`)

UMM is not in the starter package, so its importance can't be measured with SHAP. Instead, the
script measures what UMM would have to fix (validation 7 Sep – 4 Oct, deliveries before
4 Oct only):

- **Spikes come in short episodes with a long tail.** 1.15 high-spike onsets per day:
  - median duration 2 quarters; 40 % last a single quarter, 17 % last 2 h or more
  - after an onset, P(spike) is 0.47 at +15 min, 0.24 at +2 h and still 0.17 at +10 h, against
    0.09 unconditionally
  - the median premium falls from 62 at onset to 29 after 1 h and 5 after 2 h

  ![decay](../eda/figures/06_spike_decay.png)
- **Spike onsets are where the score is lost.** The first 2 h of episodes whose onset is not yet
  known at the origin are 10 % of rows but carry **24 % of MAE, 26 % of pinball and 26 % of spike
  loss**. Rows after a known onset (the fade) are 15 % of rows and 15–19 % of loss.

  ![loss](../eda/figures/06_loss_by_phase.png)
- **V7 knows a spike happened, but not how long it will last.**
  - Between 2 h and 6 h after onset, episodes that will last 2 h or more are still spiking 36 % of
    the time, short ones 15 %. V7 forecasts 0.15 against 0.13: it hardly separates them.
  - On average V7 under-predicts persistence in the first 6 h (forecast 0.15–0.19, realised 0.18–0.24).
  - An oracle that knew "long or short" would lower spike-high Brier on fade rows from 0.105 to
    0.095, and overall spike Brier by about 0.0008. That is the ceiling from the fade alone.
- **Our data cannot detect outages.** The proxy was a 1-h drop in measured production of more than
  500 MW not explained by the DA wind/solar change (5 per week). It is no more often followed by a
  spike than a random time (0.17 vs 0.16), and only weakly lengthens episodes (P(spike) after 2 h:
  0.31 vs 0.23). Production drops are mostly hydro dispatch, and the series is 75 min old anyway.
  So the cause and announced duration of an outage are **new information**, not a re-encoding of
  what we already have.
- **Conclusion.**
  - For the score, UMM ranks below the real-time balance data (#1, #2). Those address the larger
    surprise-onset loss and the direction bottleneck.
  - For the company's question (how spikes after an unplanned outage fade), UMM is the only source
    that names the cause and the expected return time. The decay curve above is the baseline it has
    to beat.
  - Planned maintenance is already in the spot price and DA flows, so only **unplanned** messages
    are expected to add value.

Sources consulted for availability and licences:
- [Fingrid 397](https://data.fingrid.fi/en/datasets/397)
- [Fingrid 245](https://data.fingrid.fi/en/datasets/245)
- [Fingrid 181](https://data.fingrid.fi/en/datasets/181)
- [Fingrid 188](https://data.fingrid.fi/en/datasets/188)
- [Fingrid 177](https://data.fingrid.fi/en/datasets/177)
- [Fingrid licence / API](https://data.fingrid.fi/en/about)
- [Open-Meteo Single Runs API](https://open-meteo.com/en/docs/single-runs-api)
- [Open-Meteo Historical Forecast API (the forbidden one)](https://open-meteo.com/en/docs/historical-forecast-api)
- [Nord Pool REMIT UMM](https://www.nordpoolgroup.com/en/services/compliance/umm/)
- [Nord Pool UMM general terms (Nov 2024)](https://www.nordpoolgroup.com/49aff4/globalassets/download-center/remit/remit-umm-services-general-terms-19.11.2024.pdf)
- [Nord Pool website terms](https://www.nordpoolgroup.com/en/About-us/terms-and-conditions-for-useofwebsite/)
- [entsoe-py (A77/A80 unavailability queries)](https://pypi.org/project/entsoe-py/)
- [ENTSO-E API token](https://transparencyplatform.zendesk.com/hc/en-us/articles/12845911031188-How-to-get-security-token)
