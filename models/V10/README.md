# V10 — equal-weight ensemble of V7 and V9 (FLAGSHIP, submitted)

> ✅ **Flagship, submitted** to the challenge (the per-row forecast file is not part of this public repo).
> - The organisers confirmed the 30-min delay and allowed the corrected (as-downloaded) Fingrid data
>   (2026-11-07), on condition that the revision caveat is disclosed (see the top-level README).
> - V7 (starter data only) is kept as the fully as-known reference.

**Idea (EDA round 5, R5.1 and R5.7).**
- V9 helps at steps 1–8, where real-time data is fresh. V7 is as good or slightly better later on.
- Averaging the two keeps the early gain and reduces variance at every step.
- It is the first change whose gain the day-level paired test establishes: MAE in both lag
  variants, and spike Brier at lag 30.

**Method.** No new fit; weights are fixed at 0.5/0.5 (not tuned).
- p10/p50/p90 are row-wise means, which stay ordered.
- p_up/p_down/p_none are means, renormalised to sum to 1.
- Spike probabilities are means; the sum stays ≤ 1.
- `top_drivers` lists the drivers of both members. The ensemble itself adds no new driver, so
  the reasoning chain is the members' chains.

## Validation (7 Sep – 4 Oct 2026, official `score.py`)

| | MAE | Pinball | Spike Brier | Direction Brier | Coverage |
|---|---|---|---|---|---|
| V7 | 42.30 | 11.52 | 0.0932 | 0.4090 | 0.81 |
| V9, lag 30 | 41.89 | 11.50 | 0.0918 | 0.4072 | 0.82 |
| **V10, lag 30** (V7 + V9 lag 30) | **41.86** | **11.48** | **0.0920** | **0.4055** | 0.82 |
| V10, lag 60 (V7 + V9 lag 60) | 41.94 | 11.49 | 0.0924 | 0.4069 | 0.82 |

Paired-day test vs V7 (90 % CI):

| | MAE | Spike Brier | Pinball | Direction |
|---|---|---|---|---|
| Lag 30 | −0.44 [−0.88, −0.01], 20/28 days | −0.0011 [−0.0024, −0.0000] | −0.036 | −0.0036 |
| Lag 60 | −0.36 [−0.72, −0.01] | | | |

Differences without a CI are not established.

## Run (from the starter package root; members must be built first)
```
python models/V10/ensemble.py val  [--lag 30|60]
python models/V10/ensemble.py test [--lag 30|60]
```
