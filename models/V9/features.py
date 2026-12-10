"""V9 feature builder: V7 dataset + Fingrid real-time balance features (ver2 extra data).

V9 adds group `realtime_v9` from models/V9/data/extra_inputs.parquet (built by fetch_fingrid.py):
Fingrid 397 calculated imbalance, 181 wind (realised minus DA forecast), 188 nuclear, 177 frequency.
AVAILABILITY: first_usable_origin_utc = ceil_to_full_hour(quarter_end + LAG) with LAG = env V9_LAG
(default 30 min, confirmed by the organisers at the Q&A on 2026-11-07). The block
is taken as-of the origin with the same merge_asof rule as every other lagged group.

V7 docstring follows.
----------------------------------------------------------------------------------------------
V7 feature builder: V6/V3 dataset + solar-relative time and spot day-shape features.

Leakage design (CLAUDE.md hard rule 1)
-------------------------------------
* Within every series, first_usable_origin_utc (fu) is monotone non-decreasing in timestamp_utc
  (checked). A rolling statistic computed at timestamp tau therefore only uses rows with fu <= fu(tau).
* "Lagged" series are grouped by publication behaviour. For each group a per-timestamp fu is taken
  as the MAX fu over the group's series (conservative). For an origin t we take the latest group row
  with fu <= t (merge_asof on fu). That is exactly rows_available_at() + "take the last row".
* "Future-known" series (spot, DA forecasts, FI-EE capacity, calendar) are joined at the delivery
  timestamp, and we assert that their fu <= origin for every (origin, step) pair used.

Nord Pool licence: nothing here prints spot rows. The cached dataset lives in models/V7/data/
(git-ignored together with data/).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent              # models/V9
ROOT = HERE.parent.parent                            # starter package root (read-only inputs)
DATA = ROOT / "data"
FIG = HERE / "outputs"
CACHE = HERE / "data"
FIG.mkdir(parents=True, exist_ok=True)
CACHE.mkdir(parents=True, exist_ok=True)

TRAIN_END = pd.Timestamp("2026-10-04T21:00:00Z")   # first test origin; train/tune strictly before
VAL_START = pd.Timestamp("2026-09-06T21:00:00Z")   # first validation origin
VAL_END = TRAIN_END
Q = pd.Timedelta(minutes=15)
STEPS = 40
SPIKE = 50.0

plt.rcParams.update({"figure.dpi": 110, "savefig.bbox": "tight", "axes.grid": True,
                     "grid.alpha": 0.3, "font.size": 9})


def read_long(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path, dtype={"dataset_id": str})
    for c in ("timestamp_utc", "first_usable_origin_utc"):
        df[c] = pd.to_datetime(df[c], utc=True)
    return df


def load_all() -> pd.DataFrame:
    inputs = read_long(DATA / "inputs.parquet")
    spot = read_long(DATA / "spot_nordpool.csv")
    return pd.concat([inputs, spot], ignore_index=True)


def wide_values(data: pd.DataFrame) -> pd.DataFrame:
    """Values on the full 15-min grid (descriptive use only — NOT availability-aware)."""
    w = data.pivot(index="timestamp_utc", columns="series_id", values="value").sort_index()
    grid = pd.date_range(w.index.min(), w.index.max(), freq="15min")
    return w.reindex(grid)


def wide_fu(data: pd.DataFrame) -> pd.DataFrame:
    f = data.pivot(index="timestamp_utc", columns="series_id", values="first_usable_origin_utc").sort_index()
    grid = pd.date_range(f.index.min(), f.index.max(), freq="15min")
    return f.reindex(grid)


def descriptive_frame(data: pd.DataFrame, until: pd.Timestamp = TRAIN_END) -> pd.DataFrame:
    """Quarter-level table for descriptive EDA, restricted to rows usable before `until`
    (for the target) so that no test-period targets are looked at."""
    w = wide_values(data)
    fu = wide_fu(data)
    w = w.rename(columns={"fi_spot_price": "spot"})
    w["prem"] = w.fi_imbalance_price - w.spot
    w["dir"] = w.fi_mfrr_direction
    w["spike_high"] = (w.prem > SPIKE).astype(float).where(w.prem.notna())
    w["spike_low"] = (w.prem < -SPIKE).astype(float).where(w.prem.notna())
    ok = fu["fi_imbalance_price"] <= until
    w = w[ok.reindex(w.index).fillna(False)]
    loc = w.index.tz_convert("Europe/Helsinki")
    w["hour"] = loc.hour
    w["wd"] = loc.weekday
    w["month"] = loc.month
    w["resload_fc"] = w.fi_consumption_fc_da - w.fi_wind_fc_da - w.fi_solar_fc_da
    return w


# ---------------------------------------------------------------------------------------------
# Leak-free origin x step dataset
# ---------------------------------------------------------------------------------------------
BAL = ["fi_imbalance_price", "fi_mfrr_direction", "fi_mfrr_up_price", "fi_mfrr_down_price",
       "fi_mfrr_up_activated", "fi_mfrr_down_activated"]
AFRR = ["fi_afrr_up_price", "fi_afrr_down_price"]
MEAS = ["fi_consumption", "fi_production", "fi_se1_flow", "fi_se3_flow", "fi_no4_flow", "fi_ee_flow"]
ENTSOE = ["se1_imbalance_price_long", "se3_imbalance_price_long", "ee_imbalance_price_long", "ee_load_fc_da"]
FUTURE = ["fi_spot_price", "fi_consumption_fc_da", "fi_wind_fc_da", "fi_solar_fc_da",
          "fi_ee_capacity_da", "ee_fi_capacity_da"]

# feature groups (used for grouped permutation importance)
GROUPS = {
    "imbalance_history": ["L_imb", "L_prem", "L_prem_m4", "L_prem_m8", "L_prem_m16", "L_prem_std8",
                          "L_imb_max8", "L_prem_m96", "L_age_min"],
    "direction_history": ["L_dir", "L_up_share8", "L_up_share32", "L_up_share96", "L_runlen",
                          "L_switches16"],
    "mfrr_volumes_prices": ["L_mfrr_up_act", "L_mfrr_dn_act", "L_mfrr_net4", "L_mfrr_net8",
                            "L_mfrr_up_prem", "L_mfrr_dn_prem"],
    "afrr": ["L_afrr_up_n8", "L_afrr_dn_n8", "L_afrr_up_prem"],
    "spike_history": ["L_spk_hi_n16", "L_spk_lo_n16", "L_spk_hi_n96", "L_spk_lo_n96"],
    "measured_balance": ["M_cons_err", "M_cons_err_m4", "M_netpos", "M_netexport", "M_se1", "M_se3",
                         "M_no4", "M_ee", "M_cons_err_d4"],
    "neighbours": ["N_se1_prem", "N_se3_prem", "N_ee_prem", "N_se1_m4", "N_ee_m4", "N_ee_load"],
    "spot_at_delivery": ["F_spot", "F_spot_rel", "F_spot_ramp1h", "F_spot_ramp_next1h",
                         "F_spot_minus_last"],
    "da_fundamentals": ["F_wind", "F_solar", "F_cons_fc", "F_resload", "F_resload_ramp1h",
                        "F_wind_ramp1h", "F_wind_minus_now", "F_cap_fi_ee", "F_cap_ee_fi"],
    "calendar_horizon": ["step", "hour", "wd", "holiday", "qh"],
}
GROUPS_RAW = GROUPS                     # V1/V2 feature set (raw columns stay in the dataset)

# V3: shift-robust replacements for MW-level features (EDA §5, test KS up to 0.72).
# Rules: shares of consumption, z-scores / percentiles vs a TRAILING 14-day window, ramps scaled by
# the trailing 14-day std. Spot stays raw (barely shifted, and the down branch needs EUR levels);
# residual load stays raw too (KS 0.15); capacities raw (KS 0.07). Price/direction history unchanged.
GROUPS = dict(GROUPS_RAW)
GROUPS["da_fundamentals"] = ["F_wind_share", "F_solar_share", "F_resload_share", "F_resload",
                             "F_cons_z14", "F_wind_z14", "F_resload_z14",
                             "F_cons_pct14", "F_wind_pct14", "F_resload_pct14",
                             "F_resload_ramp1h_n", "F_wind_ramp1h_n", "F_wind_minus_now_n",
                             "F_cap_fi_ee", "F_cap_ee_fi"]
GROUPS["measured_balance"] = ["M_cons_err_pct", "M_cons_err_m4_pct", "M_cons_err_d4_pct",
                              "M_netpos_share", "M_netexport_z14", "M_se1_z14", "M_se3_z14",
                              "M_no4_z14", "M_ee_z14"]
GROUPS["neighbours"] = ["N_se1_prem", "N_se3_prem", "N_ee_prem", "N_se1_m4", "N_ee_m4", "N_ee_load_z14"]
GROUPS["spot_at_delivery"] = GROUPS_RAW["spot_at_delivery"] + ["F_spot_rel7d"]
# V7 (EDA round 2, R2.3 + R2.7.2): solar-relative time and spot shape within the delivery day
V7_FEATS = ["F_h_since_sunon", "F_h_until_sunoff", "F_solar_frac_daymax", "F_solar_ramp1h",
            "F_spot_day_rank", "F_spot_minus_daymax", "F_spot_minus_daymin", "F_spot_minus_daymean"]
GROUPS["day_shape_v7"] = V7_FEATS
# V9: Fingrid real-time balance (397 / 181 / 188 / 177), as-of origin under the LAG rule
import os  # noqa: E402
LAG_MIN = int(os.environ.get("V9_LAG", "30"))
assert LAG_MIN >= 30, "V9_LAG below the organisers' 30-min rule is not allowed without their answer"
V9_FEATS = ["R_imb", "R_imb_last", "R_imb_m4", "R_imb_d4", "R_imb_min4", "R_imb_max4", "R_imb_m16",
            "R_wind_err", "R_wind_err_m4", "R_wind_err_d4", "R_wind_err_z14", "R_wind_err_rel",
            "R_nuc", "R_nuc_drop96", "R_nuc_d4", "R_nuc_trip_h",
            "R_freq_dev", "R_freq_dev_m4", "R_freq_min4", "R_freq_max4", "R_freq_std"]
GROUPS["realtime_v9"] = V9_FEATS
FEATURES = [f for g in GROUPS.values() for f in g]
SUN_FRAC = 0.10                         # "sun on" = solar fc above 10 % of the day's max (season-adaptive)
SUN_MIN_MW = 20.0                       # days with max solar fc below this get NaN sun times
W14 = 96 * 14                           # trailing window, quarters
MINP = 96 * 2


def _z(s: pd.Series, w: int = W14) -> pd.Series:
    r = s.rolling(w, min_periods=MINP)
    return (s - r.mean()) / r.std()


def _pct(s: pd.Series, w: int = W14) -> pd.Series:
    return s.rolling(w, min_periods=MINP).rank(pct=True)


def _asof(origins: pd.DatetimeIndex, block: pd.DataFrame, fu: pd.Series, prefix_ts: str) -> pd.DataFrame:
    """For each origin take the last block row with fu <= origin."""
    b = block.copy()
    b["_fu"] = fu.reindex(b.index)
    b[prefix_ts] = b.index
    b = b.dropna(subset=["_fu"]).sort_values(["_fu", prefix_ts])
    o = pd.DataFrame({"origin": origins}).sort_values("origin")
    out = pd.merge_asof(o, b, left_on="origin", right_on="_fu", direction="backward")
    return out.drop(columns="_fu").set_index("origin")


def _runlen(d: pd.Series) -> pd.Series:
    g = (d != d.shift()).cumsum()
    return d.groupby(g).cumcount() + 1


def build_dataset(force: bool = False) -> pd.DataFrame:
    path = CACHE / f"origin_step_dataset_lag{LAG_MIN}.parquet"
    if path.exists() and not force:
        return pd.read_parquet(path)
    data = load_all()
    W = wide_values(data)
    F = wide_fu(data)
    # Leak guard (audit F-003): the as-of gate (_asof + trailing rolling windows) is exact only if
    # first_usable_origin_utc never decreases with timestamp_utc within a series. Assert it for
    # every series instead of relying on it.
    for _c in F.columns:
        _s = pd.to_datetime(F[_c], utc=True).dropna()
        assert _s.is_monotonic_increasing, f"first_usable_origin_utc not monotone in {_c}: as-of gate unsafe"
    spot = W["fi_spot_price"]

    # ---- balancing group (Fingrid 319/369/mFRR/aFRR), lag 75-120 min -------------------------
    b = pd.DataFrame(index=W.index)
    imb = W.fi_imbalance_price
    prem = imb - spot
    d = W.fi_mfrr_direction
    b["L_imb"] = imb
    b["L_prem"] = prem
    for k in (4, 8, 16, 96):
        b[f"L_prem_m{k}"] = prem.rolling(k, min_periods=1).mean()
    b["L_prem_std8"] = prem.rolling(8, min_periods=2).std()
    b["L_imb_max8"] = imb.rolling(8, min_periods=1).max()
    b["L_dir"] = d
    for k in (8, 32, 96):
        b[f"L_up_share{k}"] = (d == 1).astype(float).rolling(k, min_periods=1).mean()
    b["L_runlen"] = _runlen(d)
    b["L_switches16"] = (d != d.shift()).astype(float).rolling(16, min_periods=1).sum()
    b["L_mfrr_up_act"] = W.fi_mfrr_up_activated
    b["L_mfrr_dn_act"] = W.fi_mfrr_down_activated
    net = W.fi_mfrr_up_activated.fillna(0) + W.fi_mfrr_down_activated.fillna(0)
    b["L_mfrr_net4"] = net.rolling(4, min_periods=1).sum()
    b["L_mfrr_net8"] = net.rolling(8, min_periods=1).sum()
    b["L_mfrr_up_prem"] = W.fi_mfrr_up_price - spot
    b["L_mfrr_dn_prem"] = W.fi_mfrr_down_price - spot
    # aFRR: sparse by design -> no row = no activation (0), not missing
    b["L_afrr_up_n8"] = W.fi_afrr_up_price.notna().astype(float).rolling(8, min_periods=1).sum()
    b["L_afrr_dn_n8"] = W.fi_afrr_down_price.notna().astype(float).rolling(8, min_periods=1).sum()
    b["L_afrr_up_prem"] = (W.fi_afrr_up_price - spot).ffill(limit=16)
    hi = (prem > SPIKE).astype(float)
    lo = (prem < -SPIKE).astype(float)
    for k in (16, 96):
        b[f"L_spk_hi_n{k}"] = hi.rolling(k, min_periods=1).sum()
        b[f"L_spk_lo_n{k}"] = lo.rolling(k, min_periods=1).sum()
    # aFRR rows are sparse; their (row-level) fu follows the same 75-120 min rule as 319, so the
    # group fu is the max over the dense balancing series (conservative for the aFRR counts too).
    fu_bal = F[BAL].max(axis=1)

    # ---- measured group (consumption/production/flows), lag 45-90 min -------------------------
    m = pd.DataFrame(index=W.index)
    cons_err = W.fi_consumption - W.fi_consumption_fc_da
    m["M_cons_err"] = cons_err
    m["M_cons_err_m4"] = cons_err.rolling(4, min_periods=1).mean()
    m["M_cons_err_d4"] = cons_err - cons_err.shift(4)
    m["M_netpos"] = W.fi_production - W.fi_consumption
    flows = W[["fi_se1_flow", "fi_se3_flow", "fi_no4_flow", "fi_ee_flow"]]
    m["M_netexport"] = flows.sum(axis=1, min_count=1)
    m["M_se1"], m["M_se3"], m["M_no4"], m["M_ee"] = (flows[c] for c in flows)
    # V3 normalised versions (rolling over measured timestamps only -> legal at the block's fu)
    m["M_cons_err_pct"] = cons_err / W.fi_consumption_fc_da
    m["M_cons_err_m4_pct"] = m.M_cons_err_m4 / W.fi_consumption_fc_da
    m["M_cons_err_d4_pct"] = m.M_cons_err_d4 / W.fi_consumption_fc_da
    m["M_netpos_share"] = m.M_netpos / W.fi_consumption
    for c in ("M_netexport", "M_se1", "M_se3", "M_no4", "M_ee"):
        m[f"{c}_z14"] = _z(m[c])
    fu_meas = F[MEAS].max(axis=1)

    # ---- ENTSO-E neighbours, lag 135-180 min ------------------------------------------------
    n = pd.DataFrame(index=W.index)
    n["N_se1_prem"] = W.se1_imbalance_price_long - spot
    n["N_se3_prem"] = W.se3_imbalance_price_long - spot
    n["N_ee_prem"] = W.ee_imbalance_price_long - spot
    n["N_se1_m4"] = n.N_se1_prem.rolling(4, min_periods=1).mean()
    n["N_ee_m4"] = n.N_ee_prem.rolling(4, min_periods=1).mean()
    n["N_ee_load"] = W.ee_load_fc_da
    n["N_ee_load_z14"] = _z(W.ee_load_fc_da)
    fu_ent = F[ENTSOE].max(axis=1)

    # ---- V9: Fingrid real-time block (397/181/188/177) ----------------------------------------
    X9 = pd.read_parquet(CACHE / "extra_inputs.parquet")
    X9["timestamp_utc"] = pd.to_datetime(X9.timestamp_utc, utc=True)
    X9["first_usable_origin_utc"] = pd.to_datetime(X9.first_usable_origin_utc, utc=True)
    fu_rule = (X9.timestamp_utc + Q + pd.Timedelta(minutes=LAG_MIN)).dt.ceil("h")
    # never earlier than what the file itself allows (the file was built with lag >= 30)
    X9["fu"] = np.maximum(fu_rule.to_numpy(), X9.first_usable_origin_utc.to_numpy())
    R = X9.pivot(index="timestamp_utc", columns="series_id", values="value").reindex(W.index)
    fu_rt = X9.pivot(index="timestamp_utc", columns="series_id", values="fu").reindex(W.index)
    fu_rt = pd.to_datetime(fu_rt.max(axis=1), utc=True)
    # the LAG rule applies to EVERY quarter of the grid (also where a real-time value is missing,
    # so a missing quarter can never inherit an earlier fu from another series)
    fu_grid = pd.Series((W.index + Q + pd.Timedelta(minutes=LAG_MIN)).ceil("h"), index=W.index)
    # wind error uses the DA wind forecast of the SAME (past) quarter -> its fu must also hold
    fu_rt = pd.concat([fu_rt, fu_grid, pd.to_datetime(F["fi_wind_fc_da"], utc=True)], axis=1).max(axis=1)
    r = pd.DataFrame(index=W.index)
    ci = R.fi_calc_imbalance
    r["R_imb"] = ci
    r["R_imb_last"] = R.fi_calc_imbalance_last
    r["R_imb_m4"] = ci.rolling(4, min_periods=1).mean()
    r["R_imb_m16"] = ci.rolling(16, min_periods=1).mean()
    r["R_imb_d4"] = ci - ci.shift(4)
    r["R_imb_min4"] = R.fi_calc_imbalance_min.rolling(4, min_periods=1).min()
    r["R_imb_max4"] = R.fi_calc_imbalance_max.rolling(4, min_periods=1).max()
    we = R.fi_wind_rt - W.fi_wind_fc_da
    r["R_wind_err"] = we
    r["R_wind_err_m4"] = we.rolling(4, min_periods=1).mean()
    r["R_wind_err_d4"] = we - we.shift(4)
    r["R_wind_err_z14"] = (we - we.rolling(W14, min_periods=MINP).mean()) / we.rolling(W14, min_periods=MINP).std()
    r["R_wind_err_rel"] = r.R_wind_err_m4 / (W.fi_wind_fc_da.rolling(4, min_periods=1).mean() + 200.0)
    nuc = R.fi_nuclear_rt
    r["R_nuc"] = nuc
    r["R_nuc_drop96"] = nuc - nuc.rolling(96, min_periods=1).max()
    r["R_nuc_d4"] = R.fi_nuclear_rt_min - nuc.shift(4)
    trip = (r.R_nuc_d4 < -300).astype(float)
    ts_ = pd.Series(W.index, index=W.index)
    last_trip = ts_.where(trip > 0).ffill()
    r["R_nuc_trip_h"] = ((ts_ - last_trip).dt.total_seconds() / 3600).clip(upper=48).fillna(48)
    fd = R.fi_frequency - 50.0
    r["R_freq_dev"] = fd
    r["R_freq_dev_m4"] = fd.rolling(4, min_periods=1).mean()
    r["R_freq_min4"] = R.fi_frequency_min.rolling(4, min_periods=1).min() - 50.0
    r["R_freq_max4"] = R.fi_frequency_max.rolling(4, min_periods=1).max() - 50.0
    r["R_freq_std"] = R.fi_frequency_std
    assert (fu_rt.dropna() >= (fu_rt.dropna().index + Q + pd.Timedelta(minutes=LAG_MIN))).all(), "realtime leak!"
    assert fu_rt.dropna().is_monotonic_increasing, "realtime fu not monotone"

    first = W.index.min().ceil("h") + pd.Timedelta(hours=24)       # 24 h warm-up
    last = pd.Timestamp("2026-11-01T21:00:00Z")      # last test origin (forecast_origins.csv)
    origins = pd.date_range(first, last, freq="h")
    Lb = _asof(origins, b, fu_bal, "last_bal_ts")
    Lm = _asof(origins, m, fu_meas, "last_meas_ts")
    Ln = _asof(origins, n, fu_ent, "last_ent_ts")
    Lr = _asof(origins, r, fu_rt, "last_rt_ts")
    Lb["L_age_min"] = (Lb.index - Lb.last_bal_ts).dt.total_seconds() / 60
    assert (Lr.last_rt_ts + Q + pd.Timedelta(minutes=LAG_MIN) <= Lr.index).all(), "realtime as-of leak!"
    O = pd.concat([Lb, Lm, Ln, Lr], axis=1)

    # ---- expand to origin x step -----------------------------------------------------------
    steps = np.arange(1, STEPS + 1)
    rep = O.loc[O.index.repeat(STEPS)].reset_index()
    rep["step"] = np.tile(steps, len(O))
    rep["delivery"] = rep.origin + (rep.step - 1) * Q

    # future-known series at delivery (asserted available at origin)
    fut = W[FUTURE]
    fut_fu = F[FUTURE].max(axis=1)
    dl = rep.delivery
    assert (fut_fu.reindex(dl).to_numpy() <= rep.origin.to_numpy()).all(), "future-known leak!"
    # Leak guard (audit F-008): F_spot_ramp_next1h also reads delivery + 1 h; where that value exists
    # it must already be usable at the origin.
    _fu1 = pd.to_datetime(fut_fu.reindex(dl + pd.Timedelta(hours=1)), utc=True)
    assert (_fu1.isna().to_numpy() | (_fu1.to_numpy() <= rep.origin.to_numpy())).all(), "future-known leak at delivery+1h!"
    s_d = spot.reindex(dl).to_numpy()
    rep["F_spot"] = s_d
    win_mean = rep.assign(s=s_d).groupby("origin")["s"].transform("mean")
    rep["F_spot_rel"] = s_d - win_mean
    rep["F_spot_ramp1h"] = s_d - spot.reindex(dl - pd.Timedelta(hours=1)).to_numpy()
    rep["F_spot_ramp_next1h"] = spot.reindex(dl + pd.Timedelta(hours=1)).to_numpy() - s_d
    # spot at the last known imbalance quarter (always known: spot is day-ahead)
    rep["F_spot_minus_last"] = s_d - spot.reindex(rep.last_bal_ts).to_numpy()
    rep["F_wind"] = fut.fi_wind_fc_da.reindex(dl).to_numpy()
    rep["F_solar"] = fut.fi_solar_fc_da.reindex(dl).to_numpy()
    rep["F_cons_fc"] = fut.fi_consumption_fc_da.reindex(dl).to_numpy()
    resl = fut.fi_consumption_fc_da - fut.fi_wind_fc_da - fut.fi_solar_fc_da
    rep["F_resload"] = resl.reindex(dl).to_numpy()
    rep["F_resload_ramp1h"] = rep.F_resload - resl.reindex(dl - pd.Timedelta(hours=1)).to_numpy()
    rep["F_wind_ramp1h"] = rep.F_wind - fut.fi_wind_fc_da.reindex(dl - pd.Timedelta(hours=1)).to_numpy()
    rep["F_wind_minus_now"] = rep.F_wind - fut.fi_wind_fc_da.reindex(rep.origin).to_numpy()
    rep["F_cap_fi_ee"] = fut.fi_ee_capacity_da.reindex(dl).to_numpy()
    rep["F_cap_ee_fi"] = fut.ee_fi_capacity_da.reindex(dl).to_numpy()
    # V3 normalised DA fundamentals. The trailing window ends at the delivery timestamp; every DA
    # value in it is for a time <= delivery and DA fu is monotone, so it is known at the origin.
    cons, wind, sol = fut.fi_consumption_fc_da, fut.fi_wind_fc_da, fut.fi_solar_fc_da
    rep["F_wind_share"] = (wind / cons).reindex(dl).to_numpy()
    rep["F_solar_share"] = (sol / cons).reindex(dl).to_numpy()
    rep["F_resload_share"] = (resl / cons).reindex(dl).to_numpy()
    for name, s in (("cons", cons), ("wind", wind), ("resload", resl)):
        rep[f"F_{name}_z14"] = _z(s).reindex(dl).to_numpy()
        rep[f"F_{name}_pct14"] = _pct(s).reindex(dl).to_numpy()
    wstd = wind.rolling(W14, min_periods=MINP).std().reindex(dl).to_numpy()
    rstd = resl.rolling(W14, min_periods=MINP).std().reindex(dl).to_numpy()
    rep["F_resload_ramp1h_n"] = rep.F_resload_ramp1h / rstd
    rep["F_wind_ramp1h_n"] = rep.F_wind_ramp1h / wstd
    rep["F_wind_minus_now_n"] = rep.F_wind_minus_now / wstd
    rep["F_spot_rel7d"] = s_d - spot.rolling(96 * 7, min_periods=96).mean().reindex(dl).to_numpy()
    # ---- V7: whole-delivery-day features from DA spot and DA solar --------------------------
    # Uses every quarter of the local delivery day -> assert the whole day is known at the origin.
    lday = pd.Series(W.index.tz_convert("Europe/Helsinki").date, index=W.index)
    day_fu = pd.to_datetime(F[["fi_spot_price", "fi_solar_fc_da"]].max(axis=1), utc=True).groupby(lday).transform("max")
    assert (day_fu.reindex(dl).to_numpy() <= rep.origin.to_numpy()).all(), "delivery-day leak!"
    g = spot.groupby(lday)
    rep["F_spot_day_rank"] = g.rank(pct=True).reindex(dl).to_numpy()
    rep["F_spot_minus_daymax"] = (spot - g.transform("max")).reindex(dl).to_numpy()
    rep["F_spot_minus_daymin"] = (spot - g.transform("min")).reindex(dl).to_numpy()
    rep["F_spot_minus_daymean"] = (spot - g.transform("mean")).reindex(dl).to_numpy()
    smax = sol.groupby(lday).transform("max")
    on = (sol > SUN_FRAC * smax) & (smax >= SUN_MIN_MW)
    ts = pd.Series(W.index, index=W.index)
    t_on = ts.where(on).groupby(lday).transform("min")
    t_off = ts.where(on).groupby(lday).transform("max")
    rep["F_h_since_sunon"] = ((ts - t_on).dt.total_seconds() / 3600).reindex(dl).to_numpy()
    rep["F_h_until_sunoff"] = ((t_off - ts).dt.total_seconds() / 3600).reindex(dl).to_numpy()
    rep["F_solar_frac_daymax"] = (sol / smax.where(smax >= SUN_MIN_MW)).reindex(dl).to_numpy()
    rep["F_solar_ramp1h"] = (sol - sol.shift(4)).reindex(dl).to_numpy()
    loc = pd.DatetimeIndex(dl).tz_convert("Europe/Helsinki")
    rep["hour"] = loc.hour
    rep["wd"] = loc.weekday
    rep["qh"] = loc.minute // 15
    rep["holiday"] = W.cal_is_holiday_fi.reindex(dl).to_numpy()

    # ---- targets (with their own fu, to enforce training cut-offs) ---------------------------
    rep["y"] = imb.reindex(dl).to_numpy()
    rep["y_dir"] = d.reindex(dl).to_numpy()
    rep["y_prem"] = rep.y - rep.F_spot
    rep["y_hi"] = (rep.y_prem > SPIKE).astype(float).where(rep.y_prem.notna())
    rep["y_lo"] = (rep.y_prem < -SPIKE).astype(float).where(rep.y_prem.notna())
    rep["y_fu"] = F.fi_imbalance_price.reindex(dl).to_numpy()
    rep.to_parquet(path)
    return rep


def split(ds: pd.DataFrame, which: str) -> pd.DataFrame:
    """train_for_val: origins & targets usable before VAL_START.  val: validation origins.
    train_full: everything usable before TRAIN_END (for final-style fits)."""
    if which == "train_for_val":
        return ds[(ds.origin < VAL_START) & (ds.y_fu <= VAL_START)]
    if which == "val":
        # scored validation deliveries end before VAL_END (= actuals_validation.csv coverage)
        return ds[(ds.origin >= VAL_START) & (ds.origin < VAL_END) & (ds.delivery < VAL_END)]
    if which == "train_full":
        return ds[(ds.origin < TRAIN_END) & (ds.y_fu <= TRAIN_END)]
    if which == "test":
        return ds[ds.origin >= TRAIN_END]
    raise ValueError(which)


def savefig(fig, name: str) -> str:
    p = FIG / name
    fig.savefig(p)
    plt.close(fig)
    return str(p.relative_to(HERE))
