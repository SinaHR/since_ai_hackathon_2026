# Quality report: extra Fingrid series (ver2)

Window 2026-05-31 21:00:00+00:00 .. 2026-11-02 07:00:00+00:00 (exclusive), 15-min quarters. Lag rule: ceil_to_hour(quarter_end + 30 min). **⚠ Publication delay not yet confirmed by the organisers.**

Licence: CC BY 4.0, Fingrid Open Data (https://data.fingrid.fi).

|   dataset_id | series            | unit   |   raw_samples |   quarters_expected |   quarters_present |   quarters_missing |   longest_gap_q |   quarters_underfilled(<80% samples) | first                     | last                      |   value_min |   value_max |
|-------------:|:------------------|:-------|--------------:|--------------------:|-------------------:|-------------------:|----------------:|-------------------------------------:|:--------------------------|:--------------------------|------------:|------------:|
|          397 | fi_calc_imbalance | MW     |        222240 |               14824 |              14824 |                  0 |               0 |                                    2 | 2026-05-31 21:00:00+00:00 | 2026-11-02 06:45:00+00:00 |   -1739.84  |    1429.8   |
|          181 | fi_wind_rt        | MW     |         71998 |               14824 |              14824 |                  0 |               0 |                                  254 | 2026-05-31 21:00:00+00:00 | 2026-11-02 06:45:00+00:00 |     -35.499 |    7535.38  |
|          188 | fi_nuclear_rt     | MW     |         73597 |               14824 |              14824 |                  0 |               0 |                                   48 | 2026-05-31 21:00:00+00:00 | 2026-11-02 06:45:00+00:00 |    1578.78  |    4171.44  |
|          177 | fi_frequency      | Hz     |        222101 |               14824 |              14820 |                  4 |               4 |                                    0 | 2026-05-31 21:00:00+00:00 | 2026-11-02 06:45:00+00:00 |      49.77  |      50.181 |

Series in extra_inputs.parquet: fi_calc_imbalance, fi_calc_imbalance_last, fi_calc_imbalance_max, fi_calc_imbalance_min, fi_frequency, fi_frequency_max, fi_frequency_min, fi_frequency_std, fi_nuclear_rt, fi_nuclear_rt_last, fi_nuclear_rt_min, fi_wind_rt, fi_wind_rt_last
