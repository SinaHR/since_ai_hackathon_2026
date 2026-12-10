# Challenge explained: Turku Energia imbalance price forecast

Written from the briefing PDF (27 slides), the starter package README, `baseline.ipynb`,
`score.py`, `validate_submission.py` and an analysis of the data files.

---

## 1. The challenge in one paragraph

Turku Energia wants a model that, **every hour**, predicts the **Finnish imbalance price** for each
of the **next 40 quarter-hours (10 hours)**. For each quarter-hour you give a best guess, an
uncertainty range, the probability of the grid being "up" or "down" regulated, and the probability of
an extreme price. Your model can't be tested on the real future during a weekend hackathon, so you
**pretend to be in the past** (5 Oct – 1 Nov 2026) and make every forecast using only the data that
existed at that moment. A script compares your forecasts with what actually happened. On top of that,
a jury grades how well you explain your reasoning and how useful your dashboard ("situational view")
is for an energy trader.

---

## 2. Background

### 2.1 Balance and imbalance
The grid needs **production = consumption at every moment**. Every market party plans ahead:

- **Day-ahead (spot) market:** the day before, they buy or sell for each quarter-hour of tomorrow.
  This sets the **spot price**.
- **Intraday:** they adjust the plan as forecasts change.
- **Reality:** what actually gets produced or consumed is never exactly the plan.

**Imbalance = planned − actual.** It is really just a forecast error. If you planned to consume
100 MWh and consumed 110, you are 10 MWh short. You "bought" those 10 MWh from the grid operator
(Fingrid) after the fact, at the **imbalance price**.

### 2.2 Who fixes the imbalance, and how the price is set
- **mFRR** (manually activated reserve): the big, deliberate corrections.
- **aFRR** (automatically activated reserve): fast, automatic fine-tuning.

For each quarter-hour, the **mFRR activations decide the "dominating direction"**:

| Direction | What's happening in the grid | Imbalance price |
|---|---|---|
| **Up** (+1) | The system is short of power, so more production or less consumption is needed | **Above** spot |
| **Down** (−1) | The system has too much power | **Below** spot |
| **None** (0) | No dominating mFRR direction | **Equal to** spot |

Since 1 June 2026, when mFRR and aFRR both point the same way, the price is the
**volume-weighted average** of their energy prices.

**What the data shows (1 Jun – 4 Oct):**
- down about 65 %, up about 35 %, none about 0.2 % of quarter-hours
- up: price typically about EUR 25 above spot (median), with a huge tail. One quarter-hour was
  EUR 3,800 above spot, and the maximum imbalance price was EUR 4,000/MWh.
- down: price typically about EUR 17 below spot
- none: price exactly equal to spot every time

Mental model: **imbalance price ≈ spot + a premium whose sign depends on the direction**. The spot
price is always known for the whole horizon, so the hard parts are predicting the **direction** and
the **size of the premium**.

### 2.3 Why Turku Energia cares
If traders can see that an expensive up-regulation period is likely in, say, 6 hours, they can
adjust trading or the production plan now, or offer flexible capacity to reserve markets.
The target user is a **shift supervisor or electricity trader** asking *"What should I check now?"*
and *"What's coming in the next 10 hours?"*

---

## 3. What you must forecast (Level 1)

### 3.1 Origins, steps and horizon
- A **forecast origin** is the moment you make a forecast. There is one **every full hour** (UTC).
- From each origin, forecast **40 steps** of 15 min. **Step 1 starts at the origin.**
  `delivery_start = origin + (step − 1) × 15 min`.
- Example: origin 2026-10-05 11:00 UTC → step 1 = 11:00–11:15, …, step 40 = 20:45–21:00.
  The next origin (12:00) covers 12:00–21:45. The windows overlap, which is normal.

### 3.2 The nine numbers per row

| Group | Columns | Meaning |
|---|---|---|
| Price | `p10`, `p50`, `p90` (EUR/MWh) | p50 = best guess (median); p10–p90 should contain the actual price about 80 % of the time; `p10 ≤ p50 ≤ p90` |
| Direction | `p_up`, `p_down`, `p_none` | probabilities of the dominating mFRR direction; **sum = 1** |
| Spikes | `p_spike_high`, `p_spike_low` | P(price > spot + 50) and P(price < spot − 50); sum ≤ 1 |
| Optional | `data_cutoff_utc`, `top_drivers` | newest data used, main drivers; **not scored** but useful for the reasoning story and dashboard |

### 3.3 P10 / P50 / P90 in plain words
- P50: the actual price is above it half the time and below it half the time.
- P90: the actual price is above it only about 10 % of the time.
- P10: the actual price is below it only about 10 % of the time.
- Too narrow means overconfident; too wide means useless. The baseline caught only **68 %** of
  actual prices (too narrow; the target is 80 %).

---

## 4. "Forecasting the past": backtest and periods

| Period | Dates | Purpose |
|---|---|---|
| Training | 1 Jun – 4 Oct 2026 | the only data you may **train** on |
| Validation | 7 Sep – 4 Oct (part of training) | score yourself vs the baseline; actuals in `actuals_validation.csv` |
| Test | 5 Oct – 1 Nov 2026 | **what you submit**: 673 origins, `2026-10-04T21:00Z` to `2026-11-01T21:00Z` |

- 673 × 40 = **26,920 rows**. The last forecast quarter is 2 Nov 06:45 UTC. Steps after the test
  period are scored too.
- **Everything is UTC.** Finland is UTC+3 in summer and UTC+2 in winter. DST ended 25 Oct, so local
  03:00–04:00 happened twice that night.
- Test-period input data is in the package. Use it only as model input at test origins (under the
  availability rule), **never to train or tune**.

---

## 5. The data availability rule (most important)

Every row has `first_usable_origin_utc`. **At origin t, use a row only if
`first_usable_origin_utc ≤ t`.** Breaking this gives an automatic score of 0. The validator can't
see it, but the top teams' code is reviewed (possibly with AI tools).

| Data | Usable from | Practical meaning |
|---|---|---|
| Imbalance price, mFRR/aFRR prices & volumes, direction | 60 min after the quarter ends, rounded up to a full hour | at origin 11:00 the newest known imbalance price is 09:45–10:00; step 1 is 5 quarters past the last known value, step 40 is 44 |
| Measured consumption, production, flows | 30 min after the quarter ends | a bit fresher |
| ENTSO-E neighbours (SE1/SE3/EE prices, load forecasts) | 120 min after the period ends | oldest of the "recent" data |
| Fingrid day-ahead consumption/wind/solar forecasts | D-1 13:00 Finnish time | known for the whole horizon |
| Spot price, FI–EE capacity | D-1 14:00 Finnish time | checked: **the spot price is known for all 40 steps at all 673 origins** |
| Calendar | always | known in advance |

`rows_available_at(data, origin)` in `baseline.ipynb` returns a wide table (timestamp × series)
containing only the usable rows.

**Common ways to leak by accident:**
- using `timestamp_utc` instead of `first_usable_origin_utc` to decide what's known
- rolling stats or lags computed on the full table without the filter
- gap interpolation that uses later values
- scaling with statistics from the test period
- tuning on test data
- the Open-Meteo Historical Forecast API (use Single Runs instead, adding the publication delay)

---

## 6. Package files and series

| File | What it is |
|---|---|
| `README.md` | the rulebook |
| `baseline.ipynb` | loads data, `rows_available_at()`, builds/validates/scores the baseline (validation period) |
| `data/inputs.parquet` / `.csv` | all inputs except spot, long format, 32 series, about 465k rows |
| `data/spot_nordpool.csv` | spot price (LICENSED) |
| `data/actuals_validation.csv` | validation actuals: imbalance price, spot, direction |
| `data/quality_report.*` | row counts and gaps |
| `sample_submission.csv` | template: 26,920 rows, identifiers filled in |
| `forecast_origins.csv` | the 673 test origins |
| `availability.csv` | publication delays per source |
| `validate_submission.py` | format check only |
| `score.py` | metrics (mode 1) and points (mode 2) |
| `make_templates.py` | origins and template for any period |
| `build_dataset.py` | how the organiser built the data (optional, needs API keys) |

Series and their role:
- target history: `fi_imbalance_price`
- direction drivers: `fi_mfrr_direction`, `fi_mfrr_up/down_activated`, `fi_mfrr_up/down_price`,
  `fi_afrr_up/down_price` (sparse: no row = no activation)
- expected system state (known ahead): `fi_consumption_fc_da`, `fi_wind_fc_da`, `fi_solar_fc_da`
  (the only "weather signal" in the package)
- actual system state (lagged): `fi_consumption`, `fi_production`, `fi_se1/se3/no4/ee_flow`
  (+ = export)
- neighbours: SE1/SE3/EE imbalance prices (`_long` = `_short` under single pricing), load forecasts
- interconnector: `fi_ee_capacity_da`, `ee_fi_capacity_da`
- calendar: local weekday, hour, holiday, DST
- spot: `fi_spot_price`, the anchor for both the price level and the spike definition

Missing source values are left missing (no row). There are few gaps; EE has the longest, up to
24 quarter-hours.

---

## 7. The submission file

Fill in `sample_submission.csv` and save it as `forecast_backtest.csv`. Keep the identifiers, row
order and the 13 columns in the same order. The validator checks:
- 673 × 40 rows, no extras, no duplicates
- `step` 1–40, and `delivery_start` = origin + (step−1)×15 min
- no empty required cells
- `p10 ≤ p50 ≤ p90`
- probabilities in [0, 1]
- direction sum = 1 ±0.001, spike sum ≤ 1
- timestamps exactly `2026-10-05T06:00:00Z` (Excel re-saving breaks this)
- UTF-8, comma separator, decimal point

```
python validate_submission.py --backtest forecast_backtest.csv --origins forecast_origins.csv
```
If it fails, the score is 0, and there are no corrections after the deadline.

---

## 8. Scoring

### 8.1 Weights
Total = 0.8 × Level 1 + 0.2 × Level 2.

| Part | L1 points | Share of total | Scored by |
|---|---|---|---|
| Accuracy (MAE of p50) | 30 | 24 % | `score.py` |
| Calibration (pinball p10/p90) | 20 | 16 % | `score.py` |
| Exceptional prices (spike Brier) | 20 | 16 % | `score.py` |
| Direction (three-class Brier) | 10 | 8 % | `score.py` |
| Reasoning chain | 20 | 16 % | jury (0–5) |
| Level 2: situational view & usability | — | 20 % | jury (0–5) |

About 64 % is automatic and 36 % is jury-judged.

### 8.2 Metrics (lower is better)
- **MAE:** mean |actual − p50|. It rewards the median, which matters here because of spikes up to
  EUR 4,000.
- **Pinball loss**, `mean(max(q(y−ŷ), (q−1)(y−ŷ)))`. For P90 (q = 0.9) with actual = 100: a forecast
  of 80 gives loss 18, a forecast of 120 gives loss 2. The wrong side costs much more. Coverage is
  reported for information only.
- **Spike Brier:** mean (p − outcome)². Saying 0.3 when it happened costs 0.49; saying 0.3 when it
  didn't costs 0.09. Spikes are defined against that quarter's spot price. Training shares: about
  9 % high, 7 % low.
- **Direction three-class Brier:** Σ_k (p_k − o_k)², range 0–2. For example, (up .6, down .3,
  none .1) when the actual was down gives .36 + .49 + .01 = 0.86.

### 8.3 Points
```
points = weight × clip((B − T) / (B − best), 0, 1)
```
Matching the baseline gives 0, the best team gets full points, and everyone else gets a linear share.
If nobody beats the baseline on a metric, everyone gets 0 for it. Final points depend on the other
teams, so aim to beat the baseline by as much as possible on all four metrics.

### 8.4 Baseline (validation period)

| Metric | Baseline |
|---|---|
| MAE | 66.20 EUR/MWh |
| mean pinball (p10, p90) | 24.18 |
| P10–P90 coverage | 0.68 (target 0.80) |
| spike Brier | 0.1132 |
| direction Brier | 0.4509 |
| spike quarters, high / low | 12.1 % / 13.0 % |

How the baseline works, and where it is weak:
- **p50** = the last known imbalance price, the same for all 40 steps. It ignores spot, the
  day-ahead forecasts and the time of day. Imbalance price autocorrelation is 0.83 at lag 1 but
  about 0.42 at lag 5, and at origin 11:00 the last known value is from 09:45.
- **p10/p90** = p50 plus fixed per-step error quantiles. They don't adapt to calm or volatile
  conditions.
- **Probabilities** = constant historical shares. Direction persistence is 0.84 at k=1, 0.70 at
  k=5 and 0.58 at k=40, so the latest direction plus context should beat a constant.

### 8.5 Scoring yourself
1. `python make_templates.py --test-start 2026-09-07 --test-end 2026-10-04 --output-dir my_validation_templates`
2. Forecast the validation period, training only on data before 7 Sep.
3. `python score.py --submission my_validation.csv --actuals data/actuals_validation.csv --spike-margin 50 --output-dir results/my_model --baseline-summary baseline_output/validation/score/score_summary.csv`
4. Read `score_summary.md` and `score_by_horizon.csv` (by forecast hour 1–10).

---

## 9. Level 2 (20 %) and the reasoning chain (16 %)

Level 2 is a UI for a trader or shift supervisor. The jury looks for:
- clarity and usability
- two time spans: "now / next 10 h" and "past performance" (previous day, week, month)
- a time slider into the past: what the model would have shown at a past moment
- inventiveness: new insight for experts

Extra credit:
- alerts when the balancing need or the price forecast changes significantly
- a performance track record
- justified suggestions for when to review trading, the production plan or capacity

Model sentence from the briefing: *"The risk of an exceptionally high price has increased for
16:00–18:00. The forecast is driven mainly by a lower wind power forecast, higher consumption and
the cross-border flow situation. Uncertainty is high, so the production plan and market position
should be checked."*

Reasoning chain: explain **why** the model predicts what it does (drivers, logic, validation
metrics). `top_drivers`, feature importance and SHAP all feed into this.

---

## 10. Rules

- Nord Pool spot data: hackathon use only. Don't share it or push it to a public repo (code may be
  public, data may not), and delete it after the event. This covers `spot_nordpool.csv` and the
  `spot_price` column of `actuals_validation.csv`.
- Other data is allowed, but you handle the licences and list every source. ENTSO-E API access can
  take days.
- Commercial cross-border flows may only be used as realised values.
- Data used before its availability time gives a score of 0.

The original deliverables were the forecast file, source code, an evaluation report, a source and
licence list, 5–8 slides, a demo video and a Level 2 dashboard. This public repo is a portfolio copy,
not the submission.
