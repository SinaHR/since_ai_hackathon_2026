"""Download the ver2 extra Fingrid series and convert them to the starter-package long format.

Datasets: 397 calculated imbalance (1 min), 181 wind production (3 min), 188 nuclear production
(3 min), 177 frequency (1 min). Licence: CC BY 4.0, Fingrid Open Data (data.fingrid.fi).

Outputs (never written into data/; the original files stay read-only):
  models/V9/data/raw/fingrid_<id>_<chunk start>.parquet   raw samples at native resolution (cache)
  models/V9/data/meta/fingrid_<id>.json               dataset metadata as returned by the API
  models/V9/data/extra_inputs.parquet                 15-min long format, same columns as
      data/inputs.parquet: series_id, source, dataset_id, timestamp_utc, value, unit,
      first_usable_origin_utc  (+ n_samples for quality checks)
  models/V9/data/availability_extra.csv               availability table, same schema as availability.csv
  models/V9/data/quality_report_extra.md

AVAILABILITY (hard rule 1). The API returns measurement times only, with no publication time.
CONFIRMED by the organisers at the Q&A on 2026-11-07: a 30 min delay is fine. We use their rule for Fingrid measured series
(availability.csv, lag_after_period_end = 30 min):
    first_usable_origin_utc = ceil_to_full_hour(quarter_end + LAG_MIN)
A sample belongs to the quarter in which its endTime falls (end exactly on a boundary -> the earlier
quarter), so every sample of a quarter ends no later than the quarter end.
Set LAG_MIN with --lag (default 30; use 60 for the sensitivity run). Never go below 30 without an
organiser answer.

API key: env FINGRID_API_KEY or ~/.config/fingrid/api_key (never printed, never stored in the repo).
Run: python models/V9/fetch_fingrid.py [--lag 30] [--refresh]
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import pandas as pd
import requests

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = HERE / "data"
RAW, META = DATA / "raw", DATA / "meta"
API = "https://data.fingrid.fi/api"
START = pd.Timestamp("2026-05-31T21:00:00Z")      # same window as data/inputs.parquet
END = pd.Timestamp("2026-11-02T07:00:00Z")        # exclusive
PAGE = 20000
MIN_INTERVAL = 2.2                                 # API: max one request per 2 s
Q = pd.Timedelta(minutes=15)

# dataset id -> (base series name, unit, aggregations per quarter)
DATASETS = {
    397: ("fi_calc_imbalance", "MW", ["mean", "min", "max", "last"]),
    181: ("fi_wind_rt", "MW", ["mean", "last"]),
    188: ("fi_nuclear_rt", "MW", ["mean", "min", "last"]),
    177: ("fi_frequency", "Hz", ["mean", "min", "max", "std"]),
}
NOMINAL_PER_Q = {397: 15, 181: 5, 188: 5, 177: 15}
_last_call = [0.0]


def api_key() -> str:
    k = os.environ.get("FINGRID_API_KEY")
    if not k:
        k = (Path.home() / ".config/fingrid/api_key").read_text().strip()
    return k


def get(path: str, params: dict | None = None) -> dict:
    for attempt in range(6):
        wait = MIN_INTERVAL - (time.time() - _last_call[0])
        if wait > 0:
            time.sleep(wait)
        r = requests.get(f"{API}{path}", params=params, headers={"x-api-key": api_key()}, timeout=120)
        _last_call[0] = time.time()
        if r.status_code == 200:
            return r.json()
        if r.status_code in (429, 500, 502, 503, 504):
            time.sleep(5 * 2 ** attempt)
            continue
        raise RuntimeError(f"{path}: HTTP {r.status_code} {r.text[:200]}")
    raise RuntimeError(f"{path}: gave up after retries")


def fetch_month(ds: int, a: pd.Timestamp, b: pd.Timestamp, refresh: bool) -> pd.DataFrame:
    f = RAW / f"fingrid_{ds}_{a:%Y%m%dT%H}.parquet"
    if f.exists() and not refresh:
        return pd.read_parquet(f)
    rows, page = [], 1
    while True:
        d = get(f"/datasets/{ds}/data", {"startTime": a.strftime("%Y-%m-%dT%H:%M:%SZ"),
                                         "endTime": b.strftime("%Y-%m-%dT%H:%M:%SZ"), "format": "json",
                                         "pageSize": PAGE, "page": page, "sortBy": "startTime",
                                         "sortOrder": "asc"})
        rows += d.get("data", [])
        if page == 1 and (d.get("pagination") or {}).get("total", 0) > PAGE:
            raise RuntimeError(f"{ds} {a}..{b}: more than one page; use smaller chunks")
        nxt = (d.get("pagination") or {}).get("nextPage")
        if not nxt:
            break
        page = nxt
    df = pd.DataFrame(rows, columns=["startTime", "endTime", "value"])
    for c in ("startTime", "endTime"):
        df[c] = pd.to_datetime(df[c], utc=True)
    df = df.drop_duplicates(["startTime", "endTime"]).sort_values("startTime").reset_index(drop=True)
    df.to_parquet(f, index=False)
    print(f"  {ds} {a:%Y-%m-%d}..{b:%Y-%m-%d}: {len(df):,} samples ({page} page(s))")
    return df


def to_quarters(ds: int, raw: pd.DataFrame, lag_min: int) -> pd.DataFrame:
    base, unit, aggs = DATASETS[ds]
    raw = raw.copy()
    # quarter that contains the sample END; an end exactly on a boundary belongs to the earlier quarter
    raw["q"] = (raw.endTime - pd.Timedelta(microseconds=1)).dt.floor("15min")
    g = raw.groupby("q")["value"]
    out = []
    for a in aggs:
        v = getattr(g, a)()
        name = base if a == "mean" else f"{base}_{a}"
        out.append(pd.DataFrame({"series_id": name, "timestamp_utc": v.index, "value": v.to_numpy()}))
    out = pd.concat(out, ignore_index=True)
    n = g.size()
    out["n_samples"] = n.reindex(out.timestamp_utc).to_numpy()
    out["source"], out["dataset_id"], out["unit"] = "fingrid", str(ds), unit
    out["first_usable_origin_utc"] = (out.timestamp_utc + Q + pd.Timedelta(minutes=lag_min)).dt.ceil("h")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lag", type=int, default=30, help="minutes after quarter end (>= 30)")
    ap.add_argument("--refresh", action="store_true", help="re-download raw caches")
    args = ap.parse_args()
    assert args.lag >= 30, "Never below the organisers' 30-min rule without an organiser answer"
    for d in (RAW, META):
        d.mkdir(parents=True, exist_ok=True)

    # 10-day chunks: <= 14,400 one-minute samples, i.e. a single page. (Monthly requests were
    # silently cut at 2 pages = 40,000 samples, so pagination is not trusted.)
    bounds = list(pd.date_range(START, END, freq="10D")) + [END]
    bounds = sorted(set(bounds))
    frames, quality = [], []
    for ds in DATASETS:
        meta = get(f"/datasets/{ds}")
        (META / f"fingrid_{ds}.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
        raw = pd.concat([fetch_month(ds, a, b, args.refresh) for a, b in zip(bounds[:-1], bounds[1:])],
                        ignore_index=True).drop_duplicates(["startTime", "endTime"])
        q = to_quarters(ds, raw, args.lag)
        q = q[(q.timestamp_utc >= START) & (q.timestamp_utc < END)]
        frames.append(q)
        grid = pd.date_range(START, END - Q, freq="15min")
        main_s = q[q.series_id == DATASETS[ds][0]].set_index("timestamp_utc")
        have = main_s.index
        miss = grid.difference(have)
        runs = (pd.Series(1, index=miss).index.to_series().diff() != Q).cumsum() if len(miss) else pd.Series(dtype=int)
        quality.append({
            "dataset_id": ds, "series": DATASETS[ds][0], "unit": DATASETS[ds][1],
            "raw_samples": len(raw), "quarters_expected": len(grid), "quarters_present": len(have),
            "quarters_missing": len(miss), "longest_gap_q": int(runs.value_counts().max()) if len(miss) else 0,
            "quarters_underfilled(<80% samples)": int((main_s.n_samples < 0.8 * NOMINAL_PER_Q[ds]).sum()),
            "first": str(have.min()), "last": str(have.max()),
            "value_min": round(float(raw.value.min()), 3), "value_max": round(float(raw.value.max()), 3),
        })

    X = pd.concat(frames, ignore_index=True)
    X = X[["series_id", "source", "dataset_id", "timestamp_utc", "value", "unit",
           "first_usable_origin_utc", "n_samples"]].sort_values(["series_id", "timestamp_utc"])

    # ---- leak guards (hard rule 1) ----
    assert (X.first_usable_origin_utc >= X.timestamp_utc + Q + pd.Timedelta(minutes=args.lag)).all()
    assert (X.first_usable_origin_utc.dt.minute == 0).all() and (X.first_usable_origin_utc.dt.second == 0).all()
    for sid, s in X.groupby("series_id"):
        assert s.first_usable_origin_utc.is_monotonic_increasing, sid
    X.to_parquet(DATA / "extra_inputs.parquet", index=False)

    av = pd.DataFrame([{
        "source": "fingrid", "series_group": f"{DATASETS[ds][0]}_realtime", "dataset_id": ds,
        "availability_type": "lag_after_period_end", "lag_minutes": args.lag, "publish_day_offset": "",
        "publish_time_local": "", "confidence": "vahvistettu" if args.lag == 30 else "oletus",
        "note": "CONFIRMED by organisers at the Q&A on 2026-11-07: a 30 min delay after the quarter end "
                "is fine; ceil to full hour. Same rule as Fingrid measured series (124/74) in availability.csv"} for ds in DATASETS])
    av.to_csv(DATA / "availability_extra.csv", index=False)

    QR = pd.DataFrame(quality)
    md = ["# Quality report: extra Fingrid series (ver2)", "",
          f"Window {START} .. {END} (exclusive), 15-min quarters. Lag rule: ceil_to_hour(quarter_end + "
          f"{args.lag} min). Delay confirmed by the organisers (Q&A, 2026-11-07).", "",
          "Licence: CC BY 4.0, Fingrid Open Data (https://data.fingrid.fi).", "",
          QR.to_markdown(index=False), "",
          f"Series in extra_inputs.parquet: {', '.join(sorted(X.series_id.unique()))}", ""]
    (DATA / "quality_report_extra.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
