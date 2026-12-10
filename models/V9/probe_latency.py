"""Measure the LIVE publication delay and short-term revisions of Fingrid 397/181/188/177.

The API has no publication timestamp, so we observe it: every ROUND_S seconds we request the last
90 min of each dataset and record (poll time, sample endTime, value). From this:
  * first-seen delay = first poll time at which a sample appears - its endTime (upper bound ~ROUND_S)
  * revisions        = a sample whose value changes between polls
Evidence for the (now resolved) publication-delay question, see CLAUDE.md "Resolved questions"; it
measures today's behaviour, not 2026 history.
Run: python models/V9/probe_latency.py [minutes=30]  -> models/V9/data/latency_probe/
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fetch_fingrid import DATA, get  # noqa: E402

OUT = DATA / "latency_probe"
ROUND_S = 60
DS = (397, 181, 188, 177)


def main() -> None:
    minutes = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    OUT.mkdir(parents=True, exist_ok=True)
    rows, t_end = [], time.time() + minutes * 60
    while time.time() < t_end:
        t0 = time.time()
        for ds in DS:
            now = pd.Timestamp.now(tz="UTC")
            d = get(f"/datasets/{ds}/data", {"startTime": (now - pd.Timedelta(minutes=90)).strftime("%Y-%m-%dT%H:%M:%SZ"),
                                             "endTime": (now + pd.Timedelta(minutes=5)).strftime("%Y-%m-%dT%H:%M:%SZ"),
                                             "format": "json", "pageSize": 1000})
            for r in d.get("data", []):
                rows.append({"ds": ds, "poll": now, "end": r["endTime"], "value": r["value"]})
        pd.DataFrame(rows).to_parquet(OUT / "polls.parquet", index=False)
        time.sleep(max(0, ROUND_S - (time.time() - t0)))
    P = pd.DataFrame(rows)
    P["end"] = pd.to_datetime(P.end, utc=True)
    first = P.groupby(["ds", "end"]).poll.min().reset_index()
    t_start = P.poll.min()
    first = first[first.end > t_start]                    # only samples that appeared during the probe
    first["delay_min"] = (first.poll - first.end).dt.total_seconds() / 60
    rev = P.groupby(["ds", "end"]).value.agg(lambda v: v.max() - v.min()).reset_index(name="range")
    summ = first.groupby("ds").delay_min.describe(percentiles=[.5, .9])[["count", "min", "50%", "90%", "max"]]
    summ["revised_samples"] = rev[rev.range.abs() > 1e-9].groupby("ds").size().reindex(summ.index).fillna(0).astype(int)
    summ["samples_seen"] = rev.groupby("ds").size()
    txt = (f"Probe {t_start} .. {P.poll.max()}, poll every {ROUND_S} s (delay upper bound includes up to "
           f"{ROUND_S} s of polling granularity)\n\n" + summ.round(2).to_markdown())
    (OUT / "summary.md").write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
