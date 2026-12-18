"""Download the WRDS data the problem set needs. Run this on a machine with WRDS access.

    pip install wrds pandas
    python fetch_wrds.py --username <your_wrds_username>

It asks for your WRDS password (and Duo approval) on first use, writes four CSV files to
./wrds/ and zips them into ps05_wrds_data.zip. Put the CSVs in data/wrds/ of this project,
or upload the zip, then run part1.py and part2.py.

Files written
-------------
crsp_msi.csv            CRSP monthly market indices: date, vwretd, vwretx, ewretd, sprtrn.
                        Part I uses vwretd (value-weighted, including distributions).
crsp_sp500_msf.csv      Monthly returns of S&P 500 members, only for months in which the
                        stock was in the index (crsp.msp500list), common shares (shrcd 10/11)
                        on NYSE/AMEX/NASDAQ (exchcd 1/2/3), from crsp.msf joined to
                        crsp.msenames. Delisting returns from crsp.msedelist are compounded
                        into the delisting month. Columns: permno, permco, yyyymm, ret, me.
crsp_sp500_names.csv    One row per permno: last ticker, company name and SIC code.
ff_factors_monthly.csv  Fama-French factors from ff.factors_monthly: date, mktrf, smb, hml, rf, umd.
"""
from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

import pandas as pd

SQL_MSI = "SELECT date, vwretd, vwretx, ewretd, sprtrn FROM crsp.msi ORDER BY date"

SQL_SP500 = """
SELECT a.permno, b.permco, a.date, a.ret, a.prc, a.shrout,
       b.ticker, b.comnam, b.siccd, b.shrcd, b.exchcd
FROM crsp.msf AS a
JOIN crsp.msp500list AS c
  ON a.permno = c.permno AND a.date BETWEEN c.start AND c.ending
JOIN crsp.msenames AS b
  ON a.permno = b.permno AND a.date BETWEEN b.namedt AND b.nameendt
WHERE b.shrcd IN (10, 11) AND b.exchcd IN (1, 2, 3)
"""

SQL_DELIST = "SELECT permno, dlstdt, dlret FROM crsp.msedelist WHERE dlret IS NOT NULL"

SQL_FF = "SELECT date, mktrf, smb, hml, rf, umd FROM ff.factors_monthly ORDER BY date"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--username", required=True, help="WRDS username")
    ap.add_argument("--out", default="wrds", help="output folder (default: ./wrds)")
    args = ap.parse_args()

    import wrds  # imported here so --help works without the package

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    db = wrds.Connection(wrds_username=args.username)
    try:
        msi = db.raw_sql(SQL_MSI, date_cols=["date"])
        msi.to_csv(out / "crsp_msi.csv", index=False, float_format="%.8f")
        print(f"crsp_msi: {len(msi)} months, {msi['date'].min():%Y-%m} to {msi['date'].max():%Y-%m}")

        ff = db.raw_sql(SQL_FF, date_cols=["date"])
        ff.to_csv(out / "ff_factors_monthly.csv", index=False, float_format="%.6f")
        print(f"ff.factors_monthly: {len(ff)} months")

        msf = db.raw_sql(SQL_SP500, date_cols=["date"])
        dl = db.raw_sql(SQL_DELIST, date_cols=["dlstdt"])
    finally:
        db.close()

    msf["yyyymm"] = msf["date"].dt.year * 100 + msf["date"].dt.month
    dl["yyyymm"] = dl["dlstdt"].dt.year * 100 + dl["dlstdt"].dt.month
    dl = dl.drop_duplicates(["permno", "yyyymm"])
    msf = msf.merge(dl[["permno", "yyyymm", "dlret"]], on=["permno", "yyyymm"], how="left")
    has_dl = msf["dlret"].notna()
    msf.loc[has_dl, "ret"] = (1 + msf.loc[has_dl, "ret"].fillna(0)) * (1 + msf.loc[has_dl, "dlret"]) - 1
    msf["me"] = msf["prc"].abs() * msf["shrout"] / 1000.0  # market equity, $ millions
    msf = msf.sort_values(["permno", "yyyymm"]).drop_duplicates(["permno", "yyyymm"], keep="last")

    msf[["permno", "permco", "yyyymm", "ret", "me"]].to_csv(
        out / "crsp_sp500_msf.csv", index=False, float_format="%.6f")
    names = msf.groupby("permno")[["ticker", "comnam", "siccd"]].last().reset_index()
    names.to_csv(out / "crsp_sp500_names.csv", index=False)
    print(f"S&P 500 members: {msf['permno'].nunique()} permnos, {len(msf)} stock-months, "
          f"{msf['yyyymm'].min()} to {msf['yyyymm'].max()}; delisting returns applied to {int(has_dl.sum())} rows")

    zpath = Path("ps05_wrds_data.zip")
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for f in ["crsp_msi.csv", "crsp_sp500_msf.csv", "crsp_sp500_names.csv", "ff_factors_monthly.csv"]:
            z.write(out / f, arcname=f)
    print(f"wrote {zpath.resolve()} ({zpath.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
