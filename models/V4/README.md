# V4 — V2 mixture with a hybrid feature set per component

**Idea.** This combines the lessons from V2 and V3:
- **V3 lost direction skill** when MW levels were replaced: direction Brier went from 0.4193 to
  0.4286. Absolute solar, wind and consumption levels carry direction signal.
- **V3 gained on the out-of-range rows** for the price and spike outputs: MAE −2.7 %, spike Brier
  −10 % on the shift stress subset.
- **Weekday is spurious** in every probe. It ranks high in SHAP, but permuting it does not hurt
  validation, because there are only about 14 training weeks.

| Component | Features |
|---|---|
| direction P(up) | the **raw** V2 set (61 features), weekday → `weekend` |
| up / down price quantile branches, diagnostic spike classifiers | **raw + normalised** V3 features together (84 features), weekday → `weekend` |

Everything else is identical to V2: the mixture, the 11 quantile knots per branch, spikes read from
the mixture CDF, the hyper-parameters and the outputs.

**Not included:** calibrating the band toward 0.80 coverage. It is planned as a separate version, so
that its effect on pinball and coverage can be measured on its own.

## Run (from the starter package root)
```
python models/V4/train_predict.py val    # ~6 min
python models/V4/train_predict.py test   # ~6 min -> outputs/forecast_backtest.csv
python models/compare.py
```
