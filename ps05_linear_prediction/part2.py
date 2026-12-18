"""Part II: the factor structure of S&P 500 stock returns.

Inputs (written by fetch_wrds.py) in data/wrds/:
    crsp_sp500_msf.csv     permno, permco, yyyymm, ret, me   (in-index months only)
    crsp_sp500_names.csv   permno, ticker, comnam, siccd
    ff_factors_monthly.csv date, mktrf, smb, hml, rf, umd    (optional: Ken French's file is the fallback)
    crsp_msi.csv           date, vwretd, ewretd, ...         (optional: equal-weighted market cross-check)

Run:  .venv/bin/python part2.py [--data-dir data/wrds] [--out output/part2]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

import pslib as L
from part1 import load_ff_monthly

MIN_MONTHS = 60
K_EM = 5          # PCs used in the interpretation (Q8)
K_SCREE = 20      # components in the full-sample (observed-cell) scree
BAL_YEARS = 20    # balanced-panel window for the full eigenvalue spectrum

NBER = [("1926-10", "1927-11"), ("1929-08", "1933-03"), ("1937-05", "1938-06"), ("1945-02", "1945-10"),
        ("1948-11", "1949-10"), ("1953-07", "1954-05"), ("1957-08", "1958-04"), ("1960-04", "1961-02"),
        ("1969-12", "1970-11"), ("1973-11", "1975-03"), ("1980-01", "1980-07"), ("1981-07", "1982-11"),
        ("1990-07", "1991-03"), ("2001-03", "2001-11"), ("2007-12", "2009-06"), ("2020-02", "2020-04")]

FF12 = {  # Fama-French 12-industry SIC ranges
    "NoDur": [(100, 999), (2000, 2399), (2700, 2749), (2770, 2799), (3100, 3199), (3940, 3989)],
    "Durbl": [(2500, 2519), (2590, 2599), (3630, 3659), (3710, 3711), (3714, 3714), (3716, 3716),
              (3750, 3751), (3792, 3792), (3900, 3939), (3990, 3999)],
    "Manuf": [(2520, 2589), (2600, 2699), (2750, 2769), (3000, 3099), (3200, 3569), (3580, 3629),
              (3700, 3709), (3712, 3713), (3715, 3715), (3717, 3749), (3752, 3791), (3793, 3799),
              (3830, 3839), (3860, 3899)],
    "Enrgy": [(1200, 1399), (2900, 2999)],
    "Chems": [(2800, 2829), (2840, 2899)],
    "BusEq": [(3570, 3579), (3660, 3692), (3694, 3699), (3810, 3829), (7370, 7379)],
    "Telcm": [(4800, 4899)],
    "Utils": [(4900, 4949)],
    "Shops": [(5000, 5999), (7200, 7299), (7600, 7699)],
    "Hlth": [(2830, 2839), (3693, 3693), (3840, 3859), (8000, 8099)],
    "Money": [(6000, 6999)],
}
FF12_NAME = {"NoDur": "Consumer nondurables", "Durbl": "Consumer durables", "Manuf": "Manufacturing",
             "Enrgy": "Energy", "Chems": "Chemicals", "BusEq": "Business equipment (tech)",
             "Telcm": "Telecom", "Utils": "Utilities", "Shops": "Retail & wholesale", "Hlth": "Healthcare",
             "Money": "Finance", "Other": "Other"}


def ff12(sic) -> str:
    try:
        s = int(sic)
    except (TypeError, ValueError):
        return "Other"
    for k, ranges in FF12.items():
        if any(a <= s <= b for a, b in ranges):
            return k
    return "Other"


# --------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------
def load_factors(data_dir: Path) -> tuple[pd.DataFrame, str]:
    p = data_dir / "ff_factors_monthly.csv"
    if p.exists():
        ff = pd.read_csv(p)
        ff.index = pd.PeriodIndex(pd.to_datetime(ff["date"]), freq="M")
        ff = ff.rename(columns={"mktrf": "MktRF", "smb": "SMB", "hml": "HML", "rf": "RF", "umd": "UMD"})
        ff = ff[[c for c in ["MktRF", "SMB", "HML", "RF", "UMD"] if c in ff]] * 100
        return ff, "WRDS ff.factors_monthly"
    return load_ff_monthly(), "Ken French data library (the source of WRDS ff.factors_monthly)"


def load_panel(data_dir: Path, ff: pd.DataFrame, start: str | None = None) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    msf = pd.read_csv(data_dir / "crsp_sp500_msf.csv")
    names = pd.read_csv(data_dir / "crsp_sp500_names.csv").set_index("permno")
    info: dict = {"raw_rows": int(len(msf)), "raw_permnos": int(msf["permno"].nunique())}
    msf = msf.dropna(subset=["ret"])
    info["rows_nonmissing"] = int(len(msf))
    # One security per firm: when a company has several share classes (e.g. GOOG/GOOGL), keep the
    # permno with the largest average market equity and drop the others.
    if "permco" in msf and "me" in msf:
        avg_me = msf.groupby(["permco", "permno"])["me"].mean().reset_index()
        keep = avg_me.sort_values("me").groupby("permco").tail(1)["permno"]
        info["dropped_share_classes"] = int(msf["permno"].nunique() - keep.nunique())
        msf = msf[msf["permno"].isin(keep)]
    msf["month"] = pd.PeriodIndex(pd.to_datetime(msf["yyyymm"].astype(str), format="%Y%m"), freq="M")
    msf = msf.drop_duplicates(["permno", "month"])
    r = msf.pivot(index="month", columns="permno", values="ret").sort_index() * 100
    r = r.loc[r.index.min():r.index.max()]
    r = r.reindex(pd.period_range(r.index.min(), r.index.max(), freq="M"))
    info["data_first"], info["data_last"] = str(r.index.min()), str(r.index.max())
    if start:
        r = r.loc[pd.Period(start, "M"):]
    rf = ff["RF"].reindex(r.index)
    info["months_without_rf"] = int(rf.isna().sum())
    r = r.loc[rf.notna()]
    x = r.sub(rf.loc[r.index], axis=0)  # excess returns, percent
    # Winsorize pooled stock-months at the 1st and 99th percentiles.
    vals = x.values[~np.isnan(x.values)]
    lo, hi = np.percentile(vals, [1, 99])
    info["winsor_bounds"] = [float(lo), float(hi)]
    info["winsorized_cells"] = int(((x < lo) | (x > hi)).sum().sum())
    x = x.clip(lo, hi)
    # Keep stocks with at least 60 non-missing months.
    n_obs = x.notna().sum()
    info["dropped_short_history"] = int((n_obs < MIN_MONTHS).sum())
    x = x.loc[:, n_obs >= MIN_MONTHS]
    x = x.loc[x.notna().any(axis=1)]
    info.update({"T": int(x.shape[0]), "N": int(x.shape[1]), "first": str(x.index[0]), "last": str(x.index[-1]),
                 "obs": int(x.notna().sum().sum()), "share_observed": float(x.notna().values.mean()),
                 "avg_stocks_per_month": float(x.notna().sum(1).mean()),
                 "min_stocks_per_month": int(x.notna().sum(1).min()),
                 "median_months_per_stock": float(x.notna().sum().median())})
    names = names.reindex(x.columns)
    names["ff12"] = [ff12(s) for s in names["siccd"]]
    return x, names, info


# --------------------------------------------------------------------------------------
# PCA estimators
# --------------------------------------------------------------------------------------
def ck_pca(x: np.ndarray) -> dict:
    """Asymptotic principal components of an unbalanced panel (Connor and Korajczyk, 1987).

    Builds the T x T matrix of cross-sectional average return cross-products,
        Omega_ts = (1 / N_ts) * sum over stocks observed in both t and s of x~_it x~_is,
    where x~ are returns demeaned over each stock's observed months, and takes its
    eigenvectors as the factor (PC) time series. No values are imputed; each entry uses only
    stocks present in both months. The trace of Omega is the sum over months of the
    cross-sectional mean squared return, so lambda_j / trace is the share of total variance
    explained by PC j.
    """
    m = ~np.isnan(x)
    mf = m.astype(float)
    r0 = np.where(m, x - np.nanmean(x, axis=0), 0.0)
    cnt = mf @ mf.T
    omega = np.where(cnt > 0, (r0 @ r0.T) / np.maximum(cnt, 1.0), 0.0)
    w, v = np.linalg.eigh(omega)
    w, v = w[::-1], v[:, ::-1]
    tr = float(np.trace(omega))
    return {"eig": w, "vec": v, "trace": tr, "f": v * np.sqrt(np.maximum(w, 0.0)),
            "min_overlap": int(cnt.min()), "share_pairs_lt30": float(np.mean(cnt < 30)),
            "neg_mass": float(-w[w < 0].sum() / tr), "n_neg": int((w < 0).sum())}


def loadings_ols(xc: np.ndarray, f: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-stock OLS of demeaned returns on factors over observed months: loadings and SSR."""
    n = xc.shape[1]
    b = np.full((n, f.shape[1]), np.nan)
    ssr = np.zeros(n)
    for i in range(n):
        m = ~np.isnan(xc[:, i])
        fi = f[m] - f[m].mean(0)
        yi = xc[m, i] - xc[m, i].mean()
        bi, *_ = np.linalg.lstsq(fi, yi, rcond=None)
        b[i] = bi
        ssr[i] = np.sum((yi - fi @ bi) ** 2)
    return b, ssr


def observed_scree(x: np.ndarray, f: np.ndarray) -> np.ndarray:
    """Share of observed variance explained by the first k factors (loadings re-fit by OLS)."""
    xc = x - np.nanmean(x, axis=0)
    sst = np.nansum(xc ** 2)
    r2 = [0.0]
    for k in range(1, f.shape[1] + 1):
        _, ssr = loadings_ols(xc, f[:, :k])
        r2.append(1 - ssr.sum() / sst)
    return np.array(r2)


def bai_ng(v: np.ndarray, n: float, t: float) -> dict:
    """Bai and Ng (2002) IC_p1, IC_p2, IC_p3 for k = 0..K given V(k) (mean squared residual)."""
    k = np.arange(len(v))
    c2 = min(n, t)
    pen = {"IC_p1": k * (n + t) / (n * t) * np.log(n * t / (n + t)),
           "IC_p2": k * (n + t) / (n * t) * np.log(c2),
           "IC_p3": k * np.log(c2) / c2}
    out = {name: np.log(v) + p for name, p in pen.items()}
    return {name: (int(np.argmin(ic)), ic) for name, ic in out.items()}


def ahn_horenstein(eig: np.ndarray, kmax: int) -> dict:
    """Eigenvalue-ratio (ER) and growth-ratio (GR) estimators of Ahn and Horenstein (2013)."""
    er = eig[:kmax] / eig[1:kmax + 1]
    v = np.array([eig[k:].sum() for k in range(kmax + 2)])
    gr = np.log(v[:kmax] / v[1:kmax + 1]) / np.log(v[1:kmax + 1] / v[2:kmax + 2])
    return {"ER": int(np.argmax(er) + 1), "GR": int(np.argmax(gr) + 1)}


def orient(f: np.ndarray, ffac: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """Fix signs: PC1 positively correlated with the market; PC2+ with their most-correlated FF factor."""
    f = f.copy()
    why = []
    for k in range(f.shape[1]):
        c = ffac.apply(lambda s: np.corrcoef(s, f[:, k])[0, 1])
        name = "MktRF" if k == 0 else c.abs().idxmax()
        if c[name] < 0:
            f[:, k] *= -1
        why.append(name)
    return f, why


# --------------------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------------------
def shade_nber(ax, start, end) -> None:
    for a, b in NBER:
        a_, b_ = pd.Period(a, "M"), pd.Period(b, "M")
        if b_ < start or a_ > end:
            continue
        ax.axvspan(a_.to_timestamp(), (b_ + 1).to_timestamp(), color="#efefef", lw=0, zorder=0)


def fig_scree(full_evr: np.ndarray, bal_evr: np.ndarray, k80: int, n_bal: int, t_bal: int, k_ret: int, path,
              full_label: str = "full sample") -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1), gridspec_kw={"width_ratios": [1.15, 1]})
    ax = axes[0]
    kk = np.arange(1, K_SCREE + 1)
    w = 0.38
    ax.bar(kk - w / 2, 100 * full_evr[:K_SCREE], width=w, color=L.SERIES[0], label=full_label)
    ax.bar(kk + w / 2, 100 * bal_evr[:len(kk)], width=w, color=L.SERIES[1],
           label=f"balanced panel, last {BAL_YEARS} years")
    ax.axvline(k_ret + 0.5, color=L.INK, lw=0.8)
    ax.text(k_ret + 0.7, ax.get_ylim()[1] * 0.95, f"retain {k_ret}", fontsize=7.5, color=L.INK, va="top")
    ax.set_xlabel("component")
    ax.set_ylabel("share of total variance (%)")
    ax.set_title("A. Scree: variance share of each PC")
    ax.legend(loc="upper right", bbox_to_anchor=(1, 0.86))
    ax.set_xticks([1, 5, 10, 15, 20])
    ax = axes[1]
    cum = np.cumsum(bal_evr)
    ax.plot(np.arange(1, len(cum) + 1), 100 * cum, color=L.SERIES[1])
    cf = np.cumsum(full_evr)
    ax.plot(np.arange(1, len(cf) + 1), 100 * np.minimum(cf, 1.0), color=L.SERIES[0])
    ax.axhline(80, color=L.MUTED, lw=0.8)
    ax.plot([k80], [100 * cum[k80 - 1]], marker="o", ms=7, color=L.SERIES[1], mec="white", mew=1.5)
    ax.annotate(f"80% reached at {k80} PCs\n(N = {n_bal} stocks, T = {t_bal} months)", (k80, 100 * cum[k80 - 1]),
                xytext=(10, -42), textcoords="offset points", ha="left", fontsize=7.5, color=L.INK2,
                arrowprops={"arrowstyle": "-", "color": L.MUTED, "lw": 0.6})
    ax.set_xlabel("number of components")
    ax.set_ylabel("cumulative share of variance (%)")
    ax.set_title("B. Cumulative explained variance")
    ax.set_ylim(0, 102)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_pc_ts(idx: pd.PeriodIndex, f: np.ndarray, path) -> None:
    t = idx.to_timestamp()
    fig, axes = plt.subplots(3, 1, figsize=(7.2, 7.0), sharex=True, gridspec_kw={"hspace": 0.28})
    events = [("1929-10", "1929 crash"), ("1932-07", "1932–33"), ("1987-10", "Oct 1987"),
              ("2000-03", "dot-com"), ("2008-10", "2008 crisis"), ("2020-03", "COVID-19")]
    for k, ax in enumerate(axes[:2]):
        shade_nber(ax, idx[0], idx[-1])
        ax.plot(t, f[:, k], color=L.SERIES[k], lw=0.7)
        ax.axhline(0, color=L.AXIS, lw=0.6)
        ax.set_ylabel(f"PC{k + 1} (standardized)")
        ax.set_title(f"{'AB'[k]}. PC{k + 1}, monthly (grey bands: NBER recessions)")
        # Label the largest spikes that coincide with known events.
        for when, txt in events:
            p = pd.Period(when, "M")
            if p in idx:
                j = idx.get_loc(p)
                lo_, hi_ = max(0, j - 3), min(len(idx), j + 4)
                jj = lo_ + int(np.argmax(np.abs(f[lo_:hi_, k])))
                if abs(f[jj, k]) > 3:
                    ax.annotate(txt, (t[jj], f[jj, k]), xytext=(3, 0), textcoords="offset points", fontsize=6.5,
                                color=L.INK2, va="center")
    ax = axes[2]
    shade_nber(ax, idx[0], idx[-1])
    cums = [np.cumsum(f[:, k]) for k in range(2)]
    span = max(np.ptp(c) for c in cums)
    ypos = L.spread_labels([c[-1] for c in cums], 0.08 * span)
    for k, c in enumerate(cums):
        ax.plot(t, c, color=L.SERIES[k], lw=1.2)
        ax.text(t[-1], ypos[k], f" PC{k + 1}", color=L.INK2, fontsize=7.5, va="center")
    ax.axhline(0, color=L.AXIS, lw=0.6)
    ax.set_ylabel("cumulative sum")
    ax.set_title("C. Cumulative sums (trends in the factor realizations)")
    ax.set_xlim(t[0], t[-1] + pd.Timedelta(days=2000))
    fig.savefig(path)
    plt.close(fig)


def scatter(ax, x, y, xlabel, ylabel, title, col) -> dict:
    res = L.ols(y, x)
    ax.scatter(x, y, s=6, color=col, alpha=0.45, lw=0)
    xx = np.linspace(np.min(x), np.max(x), 50)
    ax.plot(xx, res["b"][0] + res["b"][1] * xx, color=L.INK, lw=1.0)
    ax.text(0.03, 0.97, f"R² = {res['r2']:.2f}\ncorr = {np.corrcoef(x, y)[0, 1]:.2f}\n"
            f"slope = {res['b'][1]:.2f} (t = {res['t'][1]:.1f})", transform=ax.transAxes, va="top", fontsize=7.5,
            color=L.INK)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    return res


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(L.DATA / "wrds"))
    ap.add_argument("--out", default=str(L.OUT / "part2"))
    ap.add_argument("--start", default="1957-03",
                    help="first month of the sample (default: March 1957, when the S&P 500 index begins)")
    args = ap.parse_args()
    data_dir, out = Path(args.data_dir), Path(args.out)
    (out / "tables").mkdir(parents=True, exist_ok=True)
    L.set_style()

    ff, ff_src = load_factors(data_dir)
    x, names, info = load_panel(data_dir, ff, args.start)
    info["ff_source"] = ff_src
    print(json.dumps(info, indent=1))
    R: dict = {"data": info}
    tables: dict[str, str] = {}
    fac = ff.reindex(x.index)[["MktRF", "SMB", "HML"]]
    assert fac.notna().all().all(), "factor data do not cover the return sample"

    # ---------------- Full-sample PCs (unbalanced panel, Connor-Korajczyk) ----------------
    xv = x.values
    ck = ck_pca(xv)
    f_all = ck["f"][:, :K_SCREE]
    f_all = (f_all - f_all.mean(0)) / f_all.std(0)
    scree_full = observed_scree(xv, f_all)
    f5, why = orient(f_all[:, :K_EM].copy(), fac)
    evr_ck = ck["eig"] / ck["trace"]
    k80_ck = int(np.searchsorted(np.cumsum(evr_ck), 0.80) + 1)
    R["ck"] = {"min_overlap": ck["min_overlap"], "share_pairs_lt30": ck["share_pairs_lt30"],
               "neg_mass": ck["neg_mass"], "n_neg": ck["n_neg"], "evr": [float(e) for e in evr_ck[:30]],
               "k80": k80_ck, "k50": int(np.searchsorted(np.cumsum(evr_ck), 0.50) + 1),
               "cum5": float(evr_ck[:5].sum()), "cum10": float(evr_ck[:10].sum()), "orient": why}

    # Bai-Ng on the full sample, using V(k) from observed cells.
    n_eff = info["obs"] / info["T"]
    sst = np.nansum((xv - np.nanmean(xv, 0)) ** 2)
    v = sst * (1 - scree_full) / info["obs"]
    bn_full = bai_ng(v, n_eff, info["T"])

    # ---------------- Balanced panel: full eigenvalue spectrum ----------------
    last = x.index[-1]
    win = x.loc[last - 12 * BAL_YEARS + 1:]
    bal = win.loc[:, win.notna().all()]
    xb = bal.values - bal.values.mean(0)
    sv = np.linalg.svd(xb, compute_uv=False)
    eig = sv ** 2 / (xb.shape[0] - 1)
    evr = eig / eig.sum()
    k80 = int(np.searchsorted(np.cumsum(evr), 0.80) + 1)
    k50 = int(np.searchsorted(np.cumsum(evr), 0.50) + 1)
    kmax = 20
    vb = np.array([eig[k:].sum() for k in range(kmax + 1)]) / bal.shape[1]
    bn_bal = bai_ng(vb, bal.shape[1], bal.shape[0])
    ah = ahn_horenstein(eig, kmax)
    # Marchenko-Pastur edge: eigenvalues above it are distinguishable from pure noise.
    gamma = bal.shape[1] / bal.shape[0]
    sigma2 = eig[kmax:].mean() if len(eig) > kmax else eig.mean()
    mp_edge = sigma2 * (1 + np.sqrt(gamma)) ** 2
    n_above_mp = int(np.sum(eig > mp_edge))
    R["balanced"] = {"window": f"{bal.index[0]} to {bal.index[-1]}", "T": int(bal.shape[0]), "N": int(bal.shape[1]),
                     "evr": [float(e) for e in evr[:30]], "k80": k80, "k50": k50,
                     "cum5": float(np.sum(evr[:5])), "cum10": float(np.sum(evr[:10])),
                     "rank": int(min(bal.shape) - 1),
                     "bai_ng": {kname: v_[0] for kname, v_ in bn_bal.items()}, "ahn_horenstein": ah,
                     "n_above_mp": n_above_mp}
    # Balanced-panel PCs over the same window, for comparison with the full-sample PCs.
    ub, sb, _ = np.linalg.svd(xb, full_matrices=False)
    fb = ub[:, :5] * sb[:5]
    fb = (fb - fb.mean(0)) / fb.std(0)
    fb, _ = orient(fb, fac.loc[bal.index])
    pos = [x.index.get_loc(p) for p in bal.index]
    R["balanced"]["corr_with_full_sample_pcs"] = [float(abs(np.corrcoef(fb[:, k], f5[pos, k])[0, 1]))
                                                  for k in range(5)]

    k_ret = 5
    R["full"] = {"scree": [float(v_) for v_ in np.diff(scree_full)], "cum": [float(v_) for v_ in scree_full[1:]],
                 "bai_ng": {kname: v_[0] for kname, v_ in bn_full.items()}, "k_retained": k_ret}
    fig_scree(evr_ck, evr, k80, bal.shape[1], bal.shape[0], k_ret, out / "q7_scree.png",
              f"full sample, {x.index[0].year}–{x.index[-1].year} (N = {x.shape[1]})")

    tab = pd.DataFrame({
        "Full sample, share (%)": [L.fmt(100 * v_, 2) for v_ in evr_ck[:10]],
        "Full sample, cumulative (%)": [L.fmt(100 * v_, 1) for v_ in np.cumsum(evr_ck)[:10]],
        "Full sample, observed-cell R² (%)": [L.fmt(100 * v_, 1) for v_ in scree_full[1:11]],
        "Balanced panel, share (%)": [L.fmt(100 * v_, 2) for v_ in evr[:10]],
        "Balanced panel, cumulative (%)": [L.fmt(100 * v_, 1) for v_ in np.cumsum(evr)[:10]],
    }, index=pd.Index([f"PC{k}" for k in range(1, 11)], name="Component"))
    tables["q7_scree"] = L.md_table(tab)
    sel = {"Scree elbow (visual)": ["see Figure"] * 2,
           "Bai–Ng IC_p1": [str(bn_full["IC_p1"][0]), str(bn_bal["IC_p1"][0])],
           "Bai–Ng IC_p2": [str(bn_full["IC_p2"][0]), str(bn_bal["IC_p2"][0])],
           "Bai–Ng IC_p3": [str(bn_full["IC_p3"][0]), str(bn_bal["IC_p3"][0])],
           "Ahn–Horenstein eigenvalue ratio": ["", str(ah["ER"])],
           "Ahn–Horenstein growth ratio": ["", str(ah["GR"])],
           "Eigenvalues above Marchenko–Pastur edge": ["", str(n_above_mp)]}
    tsel = pd.DataFrame(sel, index=["Full sample", f"Balanced, last {BAL_YEARS} years"]).T
    tsel.index.name = "Criterion (k_max = 20)"
    tables["q7_select"] = L.md_table(tsel)

    fig_pc_ts(x.index, f5, out / "q7_pc_timeseries.png")
    # Episodes: largest |PC| months.
    top = {}
    for k in range(2):
        s = pd.Series(f5[:, k], index=x.index.astype(str))
        top[f"PC{k + 1}"] = {m: float(v_) for m, v_ in s.reindex(s.abs().sort_values(ascending=False).index[:10]).items()}
    R["pc_extremes"] = top
    vol = pd.DataFrame(f5[:, :2], index=x.index, columns=["PC1", "PC2"])
    dec = vol.groupby((vol.index.year // 10) * 10).std()
    R["pc_decade_sd"] = {str(k): {c: float(v_) for c, v_ in row.items()} for k, row in dec.iterrows()}

    # ---------------- Q8: interpretation ----------------
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    r1 = scatter(ax, fac["MktRF"].values, f5[:, 0], "market excess return, Mkt−RF (%)", "PC1 (standardized)",
                 "PC1 against the market", L.SERIES[0])
    fig.tight_layout()
    fig.savefig(out / "q8_pc1_mkt.png")
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3), sharey=True)
    r2h = scatter(axes[0], fac["HML"].values, f5[:, 1], "HML (%)", "PC2 (standardized)", "PC2 against HML",
                  L.SERIES[1])
    r2s = scatter(axes[1], fac["SMB"].values, f5[:, 1], "SMB (%)", "", "PC2 against SMB", L.SERIES[2])
    fig.tight_layout()
    fig.savefig(out / "q8_pc2_hml_smb.png")
    plt.close(fig)

    corr = pd.DataFrame([[np.corrcoef(f5[:, k], fac[c])[0, 1] for c in fac] for k in range(5)],
                        index=[f"PC{k}" for k in range(1, 6)], columns=["Mkt−RF", "SMB", "HML"])
    corr.index.name = "Correlation"
    tables["q8_corr"] = L.md_table(corr.map(lambda v_: L.fmt(v_, 2)))
    msi_p = data_dir / "crsp_msi.csv"
    if msi_p.exists():
        msi = pd.read_csv(msi_p)
        msi.index = pd.PeriodIndex(pd.to_datetime(msi["date"]), freq="M")
        ew = (100 * msi["ewretd"]).reindex(x.index) - ff["RF"].reindex(x.index)
        vw = (100 * msi["vwretd"]).reindex(x.index) - ff["RF"].reindex(x.index)
        ok = ew.notna()
        R["pc1_vs_ew"] = float(np.corrcoef(f5[ok.values, 0], ew[ok])[0, 1])
        R["pc1_vs_vw"] = float(np.corrcoef(f5[ok.values, 0], vw[ok])[0, 1])
    # Equal-weighted average of the sample stocks themselves (the PCA's own "market").
    ewp = x.mean(axis=1).values
    R["pc1_vs_sample_ew"] = float(np.corrcoef(f5[:, 0], ewp)[0, 1])

    regs = {}
    rows = {}
    for k in range(5):
        res = L.ols(f5[:, k], fac.values)
        regs[f"PC{k + 1}"] = res
        p = 1 - stats.f.cdf(res["F"], *res["df"])
        rows[f"PC{k + 1}"] = [*(f"{L.fmt(b_, 3)} ({L.fmt(t_, 1)})" for b_, t_ in zip(res["b"][1:], res["t"][1:])),
                              L.fmt(100 * res["r2"], 1), L.fmt(res["F"], 1), "<0.001" if p < 0.001 else L.fmt(p, 3)]
    t8 = pd.DataFrame(rows, index=["β Mkt−RF (t)", "β SMB (t)", "β HML (t)", "R² (%)", "F (all β = 0)",
                                   "p-value"]).T
    t8.index.name = "Dependent variable"
    tables["q8_ff_regressions"] = L.md_table(t8)
    R["ff_regs"] = {k: {"b": [float(b_) for b_ in v_["b"]], "t": [float(t_) for t_ in v_["t"]],
                        "r2": float(v_["r2"]), "F": float(v_["F"])} for k, v_ in regs.items()}
    R["pc1_univariate"] = {"r2": float(r1["r2"]), "slope": float(r1["b"][1]), "t": float(r1["t"][1])}
    R["pc2_univariate"] = {"hml_r2": float(r2h["r2"]), "smb_r2": float(r2s["r2"]),
                           "hml_corr": float(np.corrcoef(f5[:, 1], fac["HML"])[0, 1]),
                           "smb_corr": float(np.corrcoef(f5[:, 1], fac["SMB"])[0, 1])}

    # Spanning: canonical correlations between the five PCs and the three FF factors,
    # the reverse regressions (each FF factor on the five PCs), and stock-level tests.
    fz = (fac - fac.mean()).values
    q1, _ = np.linalg.qr(f5 - f5.mean(0))
    q2, _ = np.linalg.qr(fz)
    cc = np.linalg.svd(q1.T @ q2, compute_uv=False)
    R["canonical_corr"] = [float(c) for c in cc]
    # Bartlett test of H0: canonical correlations j..3 are zero.
    n_t = len(f5)
    bart = []
    for j in range(3):
        stat = -(n_t - 1 - (5 + 3 + 1) / 2) * np.sum(np.log(1 - cc[j:] ** 2))
        dfree = (5 - j) * (3 - j)
        bart.append((float(stat), dfree, float(1 - stats.chi2.cdf(stat, dfree))))
    R["bartlett"] = bart
    rev = {c: L.ols(fac[c].values, f5) for c in fac}
    R["reverse_r2"] = {c: float(v_["r2"]) for c, v_ in rev.items()}
    # Stock level: does adding PC1-PC5 to the FF3 time-series regression raise explanatory power?
    xc = x.values
    pass_, r2_ff, r2_both = [], [], []
    for i in range(xc.shape[1]):
        m = ~np.isnan(xc[:, i])
        y = xc[m, i]
        a = L.ols(y, fac.values[m])
        b = L.ols(y, np.column_stack([fac.values[m], f5[m]]))
        fstat = ((a["rss"] - b["rss"]) / 5) / (b["rss"] / (m.sum() - 9))
        pass_.append(1 - stats.f.cdf(fstat, 5, m.sum() - 9))
        r2_ff.append(a["r2"])
        r2_both.append(b["r2"])
    pass_ = np.array(pass_)
    R["stock_level"] = {"share_reject_5pct": float(np.mean(pass_ < 0.05)), "avg_r2_ff3": float(np.mean(r2_ff)),
                        "avg_r2_ff3_pc5": float(np.mean(r2_both)), "n": int(len(pass_))}
    t_span = pd.DataFrame({
        "R² on Mkt−RF, SMB, HML (%)": [L.fmt(100 * regs[f"PC{k}"]["r2"], 1) for k in range(1, 6)],
        "Unexplained (%)": [L.fmt(100 * (1 - regs[f"PC{k}"]["r2"]), 1) for k in range(1, 6)],
    }, index=pd.Index([f"PC{k}" for k in range(1, 6)], name="Component"))
    tables["q8_spanning"] = L.md_table(t_span)
    t_cc = pd.DataFrame({"Canonical correlation": [L.fmt(c, 3) for c in cc],
                         "Bartlett χ² (this and later = 0)": [L.fmt(b_[0], 1) for b_ in bart],
                         "df": [str(b_[1]) for b_ in bart],
                         "p-value": ["<0.001" if b_[2] < 0.001 else L.fmt(b_[2], 3) for b_ in bart]},
                        index=pd.Index(["1st", "2nd", "3rd"], name="Pair"))
    tables["q8_canonical"] = L.md_table(t_cc)

    # Loadings: per-stock OLS on the five standardized PCs; averages by FF12 industry.
    b, _ = loadings_ols(x.values - np.nanmean(x.values, 0), f5)
    lo = pd.DataFrame(b, index=x.columns, columns=[f"PC{k}" for k in range(1, 6)])
    lo["ff12"] = names["ff12"].values
    ind = lo.groupby("ff12")[[f"PC{k}" for k in range(1, 6)]].mean()
    ind["Stocks"] = lo.groupby("ff12").size()
    ind.index = [FF12_NAME[i] for i in ind.index]
    ind.index.name = "Industry (FF12)"
    tables["q8_industry_loadings"] = L.md_table(
        ind.sort_values("PC2").apply(lambda col: col.map(lambda v_: L.fmt(v_, 2) if col.name != "Stocks" else str(int(v_)))))
    R["industry_loadings"] = {c: ind[c].to_dict() for c in ind.columns}
    lo["name"] = names["comnam"].astype(str).str.title().values
    lo["ticker"] = names["ticker"].astype(str).values
    ext = {}
    for k in [2, 3, 4, 5]:
        s = lo.sort_values(f"PC{k}")
        ext[f"PC{k}"] = {"low": [f"{r.name} ({r.ticker}, {r.ff12})" for r in s.head(6).itertuples()],
                         "high": [f"{r.name} ({r.ticker}, {r.ff12})" for r in s.tail(6).itertuples()][::-1]}
    R["extreme_loadings"] = ext

    (out / "results.json").write_text(json.dumps(R, indent=1, default=float))
    for k, v_ in tables.items():
        (out / "tables" / f"{k}.md").write_text(v_)
    pd.DataFrame(f5, index=x.index.astype(str), columns=[f"PC{k}" for k in range(1, 6)]).to_csv(out / "pcs.csv")
    print(json.dumps({k: v_ for k, v_ in R.items() if k not in ("data", "pc_extremes")}, indent=1, default=float)[:5000])


if __name__ == "__main__":
    main()
