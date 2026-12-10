# Model version comparison (validation 7 Sep – 4 Oct 2026)

Points are relative to the best version in this table (challenge formula, Level 1 only;
jury criteria — reasoning chain 16 %, dashboard 20 % — are not scored here).

## Figures of merit (lower is better, coverage target ≈ 0.80)

|          |   MAE p50 |   pinball p10/p90 |   spike Brier |   direction Brier |   coverage p10-p90 |   spike-high Brier |   spike-low Brier |   Level-1 points (of 80) |
|:---------|----------:|------------------:|--------------:|------------------:|-------------------:|-------------------:|------------------:|-------------------------:|
| baseline |   66.2033 |           24.1776 |        0.1132 |            0.4509 |             0.6829 |             0.1083 |            0.1181 |                   0      |
| V1       |   43.1813 |           13.5963 |        0.1011 |            0.4193 |             0.5469 |             0.103  |            0.0992 |                  63.3065 |
| V10      |   41.8584 |           11.483  |        0.092  |            0.4055 |             0.8195 |             0.0997 |            0.0843 |                  79.7782 |
| V2       |   43.4349 |           12.0886 |        0.0962 |            0.4193 |             0.6378 |             0.1008 |            0.0915 |                  69.9822 |
| V3       |   44.1102 |           12.466  |        0.0989 |            0.4286 |             0.6472 |             0.1017 |            0.0961 |                  63.9709 |
| V4       |   42.9628 |           12.0913 |        0.0953 |            0.4161 |             0.6574 |             0.1029 |            0.0877 |                  72.0887 |
| V5       |   42.9628 |           11.5759 |        0.0953 |            0.4161 |             0.8027 |             0.1029 |            0.0877 |                  72.9006 |
| V6       |   42.9628 |           11.6439 |        0.0953 |            0.4161 |             0.7981 |             0.1029 |            0.0877 |                  72.7935 |
| V7       |   42.3007 |           11.5184 |        0.0932 |            0.409  |             0.8134 |             0.1006 |            0.0857 |                  77.3414 |
| V8       |   42.8177 |           11.6405 |        0.0935 |            0.4166 |             0.8125 |             0.1013 |            0.0858 |                  74.4984 |
| V9       |   41.8929 |           11.4987 |        0.0918 |            0.4072 |             0.8219 |             0.0997 |            0.0839 |                  79.5502 |

## Skill vs baseline (1 − metric/baseline)

|          |   skill MAE p50 |   skill pinball p10/p90 |   skill spike Brier |   skill direction Brier |
|:---------|----------------:|------------------------:|--------------------:|------------------------:|
| baseline |           0     |                   0     |               0     |                   0     |
| V1       |           0.348 |                   0.438 |               0.107 |                   0.07  |
| V10      |           0.368 |                   0.525 |               0.187 |                   0.101 |
| V2       |           0.344 |                   0.5   |               0.15  |                   0.07  |
| V3       |           0.334 |                   0.484 |               0.126 |                   0.05  |
| V4       |           0.351 |                   0.5   |               0.158 |                   0.077 |
| V5       |           0.351 |                   0.521 |               0.158 |                   0.077 |
| V6       |           0.351 |                   0.518 |               0.158 |                   0.077 |
| V7       |           0.361 |                   0.524 |               0.177 |                   0.093 |
| V8       |           0.353 |                   0.519 |               0.174 |                   0.076 |
| V9       |           0.367 |                   0.524 |               0.189 |                   0.097 |

## Shift stress test (validation rows outside the training range)

Same validation forecasts, restricted to rows with DA wind > 4,516 MW or DA consumption > 9,257 MW (training-period p95). The test period has ~50 % of its consumption and ~13 % of its wind above the training *maximum*, so this subset is the best available proxy for test-period robustness.

|          |   rows |   MAE p50 |   pinball p10/p90 |   spike Brier |   direction Brier |   coverage p10-p90 |
|:---------|-------:|----------:|------------------:|--------------:|------------------:|-------------------:|
| baseline |   3270 |   17.1007 |            8.1853 |        0.0168 |            0.3415 |             0.9624 |
| V1       |   3270 |   11.8364 |            3.1755 |        0.0124 |            0.2627 |             0.6067 |
| V10      |   3270 |   10.9126 |            3.1112 |        0.0098 |            0.2599 |             0.878  |
| V2       |   3270 |   10.805  |            3.0731 |        0.0101 |            0.2627 |             0.6462 |
| V3       |   3270 |   10.5188 |            3.0013 |        0.0091 |            0.2706 |             0.6615 |
| V4       |   3270 |   10.5673 |            2.93   |        0.0092 |            0.2602 |             0.7131 |
| V5       |   3270 |   10.5673 |            3.076  |        0.0092 |            0.2602 |             0.8823 |
| V6       |   3270 |   10.5673 |            2.9573 |        0.0092 |            0.2602 |             0.8771 |
| V7       |   3270 |   11.0264 |            3.016  |        0.0098 |            0.2572 |             0.8673 |
| V8       |   3270 |   11.1345 |            3.2654 |        0.0089 |            0.2634 |             0.8713 |
| V9       |   3270 |   10.853  |            3.2232 |        0.0098 |            0.2644 |             0.8865 |

## Day-level paired comparison vs V7 (is a difference real?)

Mean of per-day differences (version − reference; negative = version better), day-bootstrap 90 % CI in brackets, and number of days the version is better. Errors come in multi-hour episodes (EDA R2.2), so ~28 validation days — not 26,700 rows — is the effective sample. A CI that contains 0 means the difference is not established.

|     | MAE p50                          | pinball p10/p90                  | spike Brier                      | direction Brier                  |
|:----|:---------------------------------|:---------------------------------|:---------------------------------|:---------------------------------|
| V1  | +0.9003 [-0.0107, +1.7854] 8/28  | +2.0797 [+0.8634, +3.3223] 12/28 | +0.0079 [+0.0012, +0.0155] 14/28 | +0.0107 [-0.0009, +0.0231] 13/28 |
| V10 | -0.4446 [-0.8920, -0.0147] 20/28 | -0.0359 [-0.0782, +0.0065] 14/28 | -0.0011 [-0.0024, -0.0000] 19/28 | -0.0036 [-0.0082, +0.0013] 17/28 |
| V2  | +1.1373 [+0.0448, +2.2348] 12/28 | +0.5736 [-0.0327, +1.2070] 16/28 | +0.0030 [-0.0001, +0.0063] 12/28 | +0.0107 [-0.0009, +0.0231] 13/28 |
| V3  | +1.8254 [+0.6282, +3.0982] 11/28 | +0.9459 [+0.2208, +1.7435] 14/28 | +0.0057 [+0.0025, +0.0090] 7/28  | +0.0199 [+0.0028, +0.0383] 11/28 |
| V4  | +0.6420 [-0.1657, +1.5288] 13/28 | +0.5661 [+0.0194, +1.1285] 16/28 | +0.0021 [-0.0001, +0.0044] 11/28 | +0.0067 [-0.0021, +0.0164] 13/28 |
| V5  | +0.6420 [-0.1490, +1.5264] 13/28 | +0.0542 [-0.0960, +0.2039] 11/28 | +0.0021 [-0.0001, +0.0044] 11/28 | +0.0067 [-0.0023, +0.0161] 13/28 |
| V6  | +0.6420 [-0.1884, +1.5065] 13/28 | +0.1216 [-0.0320, +0.2823] 13/28 | +0.0021 [-0.0001, +0.0043] 11/28 | +0.0067 [-0.0024, +0.0161] 13/28 |
| V8  | +0.5165 [-0.0891, +1.1369] 10/28 | +0.1237 [+0.0381, +0.2108] 10/28 | +0.0003 [-0.0006, +0.0013] 11/28 | +0.0076 [+0.0015, +0.0141] 12/28 |
| V9  | -0.4151 [-1.3669, +0.5026] 17/28 | -0.0202 [-0.1024, +0.0579] 13/28 | -0.0014 [-0.0037, +0.0008] 19/28 | -0.0019 [-0.0110, +0.0080] 14/28 |

## Explainability indicators

- *top-5 share*: concentration of p50 |SHAP| (higher = easier to explain)
- *weekday share*: SHAP share on a feature shown to be spurious in EDA (lower = better)
- *driver stability*: share of adjacent steps of one origin with the same top driver
- *incoherence*: mean rate of mutually inconsistent outputs, e.g. p_up > 0.5 with p50 < spot (lower = better)

|     | model family                                                                          |   n features |   n models |   p50 SHAP top-5 share |   weekday SHAP share (spurious) |   top-1 driver stability |   output incoherence (mean rate) |
|:----|:--------------------------------------------------------------------------------------|-------------:|-----------:|-----------------------:|--------------------------------:|-------------------------:|---------------------------------:|
| V1  | LightGBM, 6 independent global models (3 quantile + 3 binary)                         |           61 |          6 |                  0.537 |                           0.045 |                    0.869 |                           0.0463 |
| V10 | equal-weight ensemble of V7 and V9 (lag 30); no new fit                               |          113 |         50 |                        |                                 |                          |                                  |
| V2  | LightGBM direction mixture: P(up) + up/down conditional quantile branches             |           61 |         25 |                  0.394 |                           0.052 |                    0.845 |                           0.019  |
| V3  | V2 mixture + normalised fundamentals (shares, trailing-14d z/percentiles)             |           68 |         25 |                  0.35  |                           0.057 |                    0.869 |                           0.0191 |
| V4  | V2 mixture; direction on raw features, price branches on raw + normalised; no weekday |           84 |         25 |                  0.319 |                           0     |                    0.846 |                           0.0165 |
| V5  | V4 mixture + PIT recalibration of p10/p90 levels (per step bucket)                    |           84 |         25 |                  0.319 |                           0     |                    0.846 |                           0.0165 |
| V6  | V4 mixture + PIT recalibration of p10/p90 per (step bucket x raw-width tercile)       |           84 |         25 |                  0.319 |                           0     |                    0.846 |                           0.0165 |
| V7  | V6 + solar-relative time & spot day-shape features                                    |           92 |         25 |                  0.291 |                           0     |                    0.77  |                           0.0209 |
| V8  | V6 + spot day-shape features (V7 without sun-time features)                           |           88 |         25 |                  0.303 |                           0     |                    0.77  |                           0.022  |
| V9  | V7 + Fingrid real-time balance (397/181/188/177), lag 30 min                          |          113 |         25 |                  0.285 |                           0     |                    0.799 |                           0.0197 |
