"""Download the data for the covariance problem set.

Usage:  python ps_covariance/get_data.py [--out ps_covariance/data]

Stocks: daily total returns for MSFT, CAT, IBM, MMM, MRK from Yahoo Finance's chart API,
computed from the split- and dividend-adjusted close. Market: the Fama-French daily market
return (Mkt-RF + RF) from Ken French's data library, i.e. the CRSP value-weighted return of
US common stocks on NYSE, AMEX and NASDAQ. Both are in percent per day. The raw downloads are
saved next to the merged file so the analysis can be rerun without network access.
"""
import argparse
import io
import json
import time
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

TICKERS = ["MSFT", "CAT", "IBM", "MMM", "MRK"]
START = "1990-01-01"
UA = {"User-Agent": "Mozilla/5.0 (research script)"}
FF_URL = ("https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
          "F-F_Research_Data_Factors_daily_CSV.zip")


def get(url):
    req = urllib.request.Request(url, headers=UA)
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read()
        except Exception:
            if attempt == 3:
                raise
            time.sleep(2 ** (attempt + 1))


def yahoo(ticker):
    p1 = int(pd.Timestamp(START).timestamp())
    p2 = int(pd.Timestamp.now().timestamp())
    url = (f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}?period1={p1}&period2={p2}"
           "&interval=1d&events=div%7Csplit&includeAdjustedClose=true")
    js = json.loads(get(url))
    res = js["chart"]["result"][0]
    idx = pd.to_datetime(res["timestamp"], unit="s").normalize()
    q = res["indicators"]["quote"][0]
    df = pd.DataFrame({"close": q["close"], "adjclose": res["indicators"]["adjclose"][0]["adjclose"]},
                      index=idx)
    ev = res.get("events", {})
    return df, js, ev


def french():
    z = zipfile.ZipFile(io.BytesIO(get(FF_URL)))
    raw = z.read(z.namelist()[0]).decode("latin-1")
    lines = raw.splitlines()
    start = next(i for i, l in enumerate(lines) if l.strip().startswith(",Mkt-RF"))
    rows = []
    for l in lines[start + 1:]:
        parts = [p.strip() for p in l.split(",")]
        if len(parts) < 5 or not parts[0].isdigit():
            break
        rows.append(parts)
    ff = pd.DataFrame(rows, columns=["date", "mktrf", "smb", "hml", "rf"])
    ff["date"] = pd.to_datetime(ff["date"], format="%Y%m%d")
    ff = ff.set_index("date").astype(float)
    return ff, raw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "data"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rets, meta = {}, {}
    for t in TICKERS:
        df, js, ev = yahoo(t)
        (out / f"yahoo_{t}.json").write_text(json.dumps(js))
        df = df.dropna()
        rets[t] = 100 * df["adjclose"].pct_change()
        meta[t] = {"first": str(df.index[0].date()), "last": str(df.index[-1].date()),
                   "splits": sorted(v["splitRatio"] for v in ev.get("splits", {}).values()),
                   "n_dividends": len(ev.get("dividends", {}))}
    ff, raw = french()
    (out / "ff_factors_daily.csv").write_text(raw)
    stk = pd.DataFrame(rets)
    data = stk.join(pd.DataFrame({"MKT": ff["mktrf"] + ff["rf"], "RF": ff["rf"]}), how="inner")
    data = data[data.index >= pd.Timestamp(START)].dropna()
    data.index.name = "date"
    data.to_csv(out / "returns_daily.csv", float_format="%.6f")
    meta["merged"] = {"first": str(data.index[0].date()), "last": str(data.index[-1].date()),
                      "T": len(data), "ff_last": str(ff.index[-1].date())}
    (out / "download_meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
