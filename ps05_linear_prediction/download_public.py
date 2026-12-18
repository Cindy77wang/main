"""Download the public data: the FRED-MD current vintage and the Fama-French 3 factors (monthly).

Run:  .venv/bin/python download_public.py
"""
import io
import urllib.request
import zipfile

import pslib as L

FREDMD = "https://www.stlouisfed.org/-/media/project/frbstl/stlouisfed/research/fred-md/monthly/current.csv"
FF3 = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_Factors_CSV.zip"


def fetch(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (research script)"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def main() -> None:
    L.DATA.mkdir(parents=True, exist_ok=True)
    (L.DATA / "fredmd_current.csv").write_bytes(fetch(FREDMD))
    with zipfile.ZipFile(io.BytesIO(fetch(FF3))) as z:
        z.extractall(L.DATA)
    print("wrote", sorted(p.name for p in L.DATA.iterdir()))


if __name__ == "__main__":
    main()
