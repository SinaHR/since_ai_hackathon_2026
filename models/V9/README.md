# V9 — V7 + Fingrid real-time balance data (first ver2 source)

> ✅ **Delay confirmed by the organisers (Q&A, 2026-11-07): 30 min is fine.** Rule:
> `first_usable_origin_utc = ceil_to_full_hour(quarter_end + 30 min)`. The 60-min sensitivity run
> is kept in `outputs_lag60/` for the report.

**Idea.** EDA rounds 2–4 showed two gaps:
- Direction is the bottleneck.
- The model is blind between the last published imbalance quarter (75–120 min old) and delivery.
  The largest losses come in the first 2 h of spike episodes it hasn't seen yet.

Fingrid's real-time measurements reach up to 30 min before the origin. They show the system
balance about an hour earlier than the imbalance price does.

**Change vs V7 (the only one).** 21 features in group `realtime_v9`, used by the direction model
and by the price branches:

| Source (CC BY 4.0) | Features |
|---|---|
| 397 calculated imbalance, 1 min (ACE open loop, + = surplus) | `R_imb` (last quarter mean), `R_imb_last` (last minute), `R_imb_m4` / `R_imb_m16` (1 h / 4 h mean), `R_imb_d4` (1-h change), `R_imb_min4` / `R_imb_max4` (1-h extremes) |
| 181 wind real-time, 3 min, minus DA forecast 246 | `R_wind_err` (realised − DA), `R_wind_err_m4`, `R_wind_err_d4`, `R_wind_err_z14` (vs trailing 14 d), `R_wind_err_rel` (relative to the forecast level) |
| 188 nuclear real-time, 3 min | `R_nuc`, `R_nuc_drop96` (vs 24-h max), `R_nuc_d4` (1-h drop using the quarter minimum), `R_nuc_trip_h` (hours since a drop > 300 MW, capped at 48) |
| 177 frequency, 1 min | `R_freq_dev` (mean − 50 Hz), `R_freq_dev_m4`, `R_freq_min4`, `R_freq_max4`, `R_freq_std` |

**Leak guards.**
- `fetch_fingrid.py` assigns each sample to the quarter in which it ends, then sets
  `first_usable_origin_utc`. It asserts that fu ≥ quarter end + lag, that fu falls on a full hour
  and that fu is monotone.
- `features.py` re-applies the rule to every quarter of the grid, so a missing quarter can never
  inherit an earlier fu.
- The wind error also requires the DA forecast's own fu.
- It asserts that the newest real-time quarter used at each origin ended at least LAG minutes
  earlier: with LAG = 30, the newest quarter starts 45 min before the origin.

**Data.** Raw caches, metadata, `extra_inputs.parquet` (starter long format, including
`first_usable_origin_utc`), `availability_extra.csv`, `quality_report_extra.md` and the live latency
probe are all in `data/`. Nothing is written to `data/` at the package root.

**Evidence for the delay.**
- Live probe (`probe_latency.py`, 7 Nov 2026, 30 min): first appearance after about 2 min for
  181/188/177 and about 22 min for 397; no revisions.
- Fingrid corrected 74/124 history for 14–16 Sep 2026 after the starter package was built (see
  the data caveat in the top-level README).

## Run (from the starter package root)
```
python models/V9/fetch_fingrid.py                # download + long format (needs a Fingrid API key)
python models/V9/train_predict.py val            # ~15 min
V9_LAG=60 python models/V9/train_predict.py val  # sensitivity -> outputs_lag60/
python models/V9/train_predict.py test
python models/compare.py
```

## Results (validation 7 Sep – 4 Oct 2026)

| | MAE | Pinball | Spike Brier | Direction Brier | Coverage |
|---|---|---|---|---|---|
| V7 | 42.30 | 11.52 | 0.0932 | 0.4090 | 0.81 |
| V9, lag 30 | **41.89** | **11.50** | **0.0918** | **0.4072** | 0.82 |
| V9, lag 60 | 42.09 | 11.51 | 0.0926 | 0.4101 | 0.82 |

- **Lag 30** is better than V7 on all four metrics, but no day-level 90 % CI excludes 0.
  - The gain is concentrated at steps 1–4: direction −0.0225, MAE −1.7.
- **Lag 60** keeps almost none of it: direction at steps 1–4 is +0.0004.
- **So the value of this data depends on how fresh it is.** The choice between V9 and V7 depends
  on the organisers' answer about the delay.
- **Outcome:** 30 min was confirmed. V9 (lag 30) is a member of the submitted ensemble V10.
