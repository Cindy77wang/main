"""Shared helpers for the linear-prediction problem set.

FRED-MD loading and transformation (McCracken and Ng, 2016), the extra
preprocessing used in Part I, small regression utilities and the figure style.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = ROOT / "output"

# --------------------------------------------------------------------------------------
# Figure style: static images for a printed report (reference palette, light mode).
# --------------------------------------------------------------------------------------
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK = "#191919"
INK2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
MUTED = "#9c9c9c"


def set_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 100,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.labelsize": 9,
        "axes.labelcolor": INK2,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "grid.linestyle": "-",
        "xtick.color": INK2,
        "ytick.color": INK2,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "text.color": INK,
        "legend.frameon": False,
        "legend.fontsize": 8,
        "lines.linewidth": 1.5,
        "axes.prop_cycle": matplotlib.cycler(color=SERIES),
    })


# --------------------------------------------------------------------------------------
# FRED-MD
# --------------------------------------------------------------------------------------
# Groups and short descriptions follow the FRED-MD appendix (McCracken and Ng).
GROUPS = {
    "Output & income": "RPI W875RX1 INDPRO IPFPNSS IPFINAL IPCONGD IPDCONGD IPNCONGD IPBUSEQ IPMAT "
                       "IPDMAT IPNMAT IPMANSICS IPB51222S IPFUELS CUMFNS",
    "Labor market": "HWI HWIURATIO CLF16OV CE16OV UNRATE UEMPMEAN UEMPLT5 UEMP5TO14 UEMP15OV UEMP15T26 "
                    "UEMP27OV CLAIMSx PAYEMS USGOOD CES1021000001 USCONS MANEMP DMANEMP NDMANEMP SRVPRD "
                    "USTPU USWTRADE USTRADE USFIRE USGOVT CES0600000007 AWOTMAN AWHMAN CES0600000008 "
                    "CES2000000008 CES3000000008",
    "Housing": "HOUST HOUSTNE HOUSTMW HOUSTS HOUSTW PERMIT PERMITNE PERMITMW PERMITS PERMITW",
    "Consumption & orders": "DPCERA3M086SBEA CMRMTSPLx RETAILx ACOGNO AMDMNOx ANDENOx AMDMUOx BUSINVx "
                            "ISRATIOx UMCSENTx",
    "Money & credit": "M1SL M2SL M2REAL BOGMBASE TOTRESNS NONBORRES BUSLOANS REALLN NONREVSL CONSPI "
                      "DTCOLNVHFNM DTCTHFNM INVEST",
    "Interest & FX rates": "FEDFUNDS CP3Mx TB3MS TB6MS GS1 GS5 GS10 AAA BAA COMPAPFFx TB3SMFFM TB6SMFFM "
                           "T1YFFM T5YFFM T10YFFM AAAFFM BAAFFM TWEXAFEGSMTHx EXSZUSx EXJPUSx EXUSUKx EXCAUSx",
    "Prices": "WPSFD49207 WPSFD49502 WPSID61 WPSID62 OILPRICEx PPICMM CPIAUCSL CPIAPPSL CPITRNSL CPIMEDSL "
              "CUSR0000SAC CUSR0000SAD CUSR0000SAS CPIULFSL CUSR0000SA0L2 CUSR0000SA0L5 PCEPI "
              "DDURRG3M086SBEA DNDGRG3M086SBEA DSERRG3M086SBEA",
    "Stock market": "S&P_500 S&P_div_yield S&P_PE_ratio S&P:_indust VIXCLSx",
}
GROUP_OF = {s.replace("_", " "): g for g, names in GROUPS.items() for s in names.split()}

DESC = {
    "RPI": "Real personal income", "W875RX1": "Real personal income ex transfers",
    "INDPRO": "Industrial production index", "IPFPNSS": "IP: final products and nonind. supplies",
    "IPFINAL": "IP: final products", "IPCONGD": "IP: consumer goods", "IPDCONGD": "IP: durable consumer goods",
    "IPNCONGD": "IP: nondurable consumer goods", "IPBUSEQ": "IP: business equipment", "IPMAT": "IP: materials",
    "IPDMAT": "IP: durable materials", "IPNMAT": "IP: nondurable materials", "IPMANSICS": "IP: manufacturing",
    "IPB51222S": "IP: residential utilities", "IPFUELS": "IP: fuels", "CUMFNS": "Capacity utilization: manufacturing",
    "HWI": "Help-wanted index", "HWIURATIO": "Help wanted / unemployed", "CLF16OV": "Civilian labor force",
    "CE16OV": "Civilian employment", "UNRATE": "Unemployment rate", "UEMPMEAN": "Mean duration of unemployment",
    "UEMPLT5": "Unemployed < 5 weeks", "UEMP5TO14": "Unemployed 5-14 weeks", "UEMP15OV": "Unemployed 15+ weeks",
    "UEMP15T26": "Unemployed 15-26 weeks", "UEMP27OV": "Unemployed 27+ weeks", "CLAIMSx": "Initial claims",
    "PAYEMS": "Nonfarm payrolls", "USGOOD": "Employment: goods-producing", "CES1021000001": "Employment: mining",
    "USCONS": "Employment: construction", "MANEMP": "Employment: manufacturing",
    "DMANEMP": "Employment: durable goods", "NDMANEMP": "Employment: nondurable goods",
    "SRVPRD": "Employment: service-providing", "USTPU": "Employment: trade, transport., utilities",
    "USWTRADE": "Employment: wholesale trade", "USTRADE": "Employment: retail trade",
    "USFIRE": "Employment: financial activities", "USGOVT": "Employment: government",
    "CES0600000007": "Avg weekly hours: goods-producing", "AWOTMAN": "Avg weekly overtime hours: manuf.",
    "AWHMAN": "Avg weekly hours: manufacturing", "CES0600000008": "Avg hourly earnings: goods-producing",
    "CES2000000008": "Avg hourly earnings: construction", "CES3000000008": "Avg hourly earnings: manufacturing",
    "HOUST": "Housing starts: total", "HOUSTNE": "Housing starts: Northeast", "HOUSTMW": "Housing starts: Midwest",
    "HOUSTS": "Housing starts: South", "HOUSTW": "Housing starts: West", "PERMIT": "Building permits: total",
    "PERMITNE": "Building permits: Northeast", "PERMITMW": "Building permits: Midwest",
    "PERMITS": "Building permits: South", "PERMITW": "Building permits: West",
    "DPCERA3M086SBEA": "Real personal consumption", "CMRMTSPLx": "Real manuf. and trade sales",
    "RETAILx": "Retail and food services sales", "ACOGNO": "New orders: consumer goods",
    "AMDMNOx": "New orders: durable goods", "ANDENOx": "New orders: nondefense capital goods",
    "AMDMUOx": "Unfilled orders: durable goods", "BUSINVx": "Total business inventories",
    "ISRATIOx": "Inventories / sales ratio", "UMCSENTx": "Consumer sentiment (Michigan)",
    "M1SL": "M1 money stock", "M2SL": "M2 money stock", "M2REAL": "Real M2", "BOGMBASE": "Monetary base",
    "TOTRESNS": "Total bank reserves", "NONBORRES": "Nonborrowed reserves", "BUSLOANS": "C&I loans",
    "REALLN": "Real estate loans", "NONREVSL": "Nonrevolving consumer credit",
    "CONSPI": "Consumer credit / personal income", "DTCOLNVHFNM": "Consumer motor vehicle loans",
    "DTCTHFNM": "Total consumer loans and leases", "INVEST": "Securities in bank credit",
    "FEDFUNDS": "Fed funds rate", "CP3Mx": "3-month commercial paper rate", "TB3MS": "3-month T-bill rate",
    "TB6MS": "6-month T-bill rate", "GS1": "1-year Treasury yield", "GS5": "5-year Treasury yield",
    "GS10": "10-year Treasury yield", "AAA": "Aaa corporate bond yield", "BAA": "Baa corporate bond yield",
    "COMPAPFFx": "Commercial paper minus fed funds", "TB3SMFFM": "3-month T-bill minus fed funds",
    "TB6SMFFM": "6-month T-bill minus fed funds", "T1YFFM": "1-year Treasury minus fed funds",
    "T5YFFM": "5-year Treasury minus fed funds", "T10YFFM": "10-year Treasury minus fed funds",
    "AAAFFM": "Aaa yield minus fed funds", "BAAFFM": "Baa yield minus fed funds",
    "TWEXAFEGSMTHx": "Trade-weighted US dollar index", "EXSZUSx": "CHF per USD", "EXJPUSx": "JPY per USD",
    "EXUSUKx": "USD per GBP", "EXCAUSx": "CAD per USD", "WPSFD49207": "PPI: finished goods",
    "WPSFD49502": "PPI: finished consumer goods", "WPSID61": "PPI: intermediate materials",
    "WPSID62": "PPI: crude materials", "OILPRICEx": "Crude oil price", "PPICMM": "PPI: metals",
    "CPIAUCSL": "CPI: all items", "CPIAPPSL": "CPI: apparel", "CPITRNSL": "CPI: transportation",
    "CPIMEDSL": "CPI: medical care", "CUSR0000SAC": "CPI: commodities", "CUSR0000SAD": "CPI: durables",
    "CUSR0000SAS": "CPI: services", "CPIULFSL": "CPI: all items less food",
    "CUSR0000SA0L2": "CPI: all items less shelter", "CUSR0000SA0L5": "CPI: all items less medical care",
    "PCEPI": "PCE price index", "DDURRG3M086SBEA": "PCE prices: durable goods",
    "DNDGRG3M086SBEA": "PCE prices: nondurable goods", "DSERRG3M086SBEA": "PCE prices: services",
    "S&P 500": "S&P 500 index", "S&P div yield": "S&P 500 dividend yield", "S&P PE ratio": "S&P 500 P/E ratio",
    "S&P: indust": "S&P industrials index", "VIXCLSx": "VIX (VXO before 1990)",
}

TCODE_LABEL = {1: "level", 2: "Δx", 3: "Δ²x", 4: "log x", 5: "Δlog x", 6: "Δ²log x", 7: "Δ(x/x₋₁−1)"}


def load_fredmd(path: Path = DATA / "fredmd_current.csv") -> tuple[pd.DataFrame, pd.Series]:
    raw = pd.read_csv(path)
    first = raw.columns[0]
    tcodes = raw.iloc[0, 1:].astype(float).astype(int)
    df = raw.iloc[1:].dropna(subset=[first]).copy()
    df.index = pd.to_datetime(df[first], format="%m/%d/%Y").dt.to_period("M")
    df = df.drop(columns=first).astype(float)
    df.index.name = "month"
    return df, tcodes


def transform_series(x: pd.Series, code: int) -> pd.Series:
    if code == 1:
        return x
    if code == 2:
        return x.diff()
    if code == 3:
        return x.diff().diff()
    if code == 4:
        return np.log(x)
    if code == 5:
        return np.log(x).diff()
    if code == 6:
        return np.log(x).diff().diff()
    if code == 7:
        return (x / x.shift(1) - 1.0).diff()
    raise ValueError(f"unknown tcode {code}")


def transform_fredmd(df: pd.DataFrame, tcodes: pd.Series) -> pd.DataFrame:
    return pd.DataFrame({c: transform_series(df[c], int(tcodes[c])) for c in df.columns})


def em_impute(x: np.ndarray, n_factors: int = 8, tol: float = 1e-6, max_iter: int = 1000) -> np.ndarray:
    """McCracken-Ng/Stock-Watson EM imputation of missing values with a static factor model.

    Missing cells start at the column mean; each iteration standardizes the completed
    panel, extracts `n_factors` principal components and replaces the missing cells
    with their common-component fit, until the fitted values stop changing.
    """
    miss = np.isnan(x)
    if not miss.any():
        return x.copy()
    filled = np.where(miss, np.nanmean(x, axis=0), x)
    prev = None
    for _ in range(max_iter):
        mu, sd = filled.mean(0), filled.std(0)
        z = (filled - mu) / sd
        u, s, vt = np.linalg.svd(z, full_matrices=False)
        fit = (u[:, :n_factors] * s[:n_factors]) @ vt[:n_factors]
        fit = fit * sd + mu
        filled = np.where(miss, fit, x)
        if prev is not None:
            err = np.sum((fit - prev) ** 2) / np.sum(prev ** 2)
            if err < tol:
                break
        prev = fit
    return filled


# --------------------------------------------------------------------------------------
# Regression helpers
# --------------------------------------------------------------------------------------
def ols(y: np.ndarray, x: np.ndarray, add_const: bool = True, hac_lags: int | None = None) -> dict:
    """OLS with heteroskedasticity-robust (White, HC0) or Newey-West standard errors."""
    y = np.asarray(y, float)
    x = np.asarray(x, float)
    if x.ndim == 1:
        x = x[:, None]
    xx = np.column_stack([np.ones(len(y)), x]) if add_const else x
    n, k = xx.shape
    xtx_inv = np.linalg.inv(xx.T @ xx)
    b = xtx_inv @ xx.T @ y
    e = y - xx @ b
    xe = xx * e[:, None]
    meat = xe.T @ xe
    if hac_lags:
        for lag in range(1, hac_lags + 1):
            w = 1 - lag / (hac_lags + 1)
            g = xe[lag:].T @ xe[:-lag]
            meat += w * (g + g.T)
    cov = xtx_inv @ meat @ xtx_inv
    se = np.sqrt(np.diag(cov))
    tss = np.sum((y - y.mean()) ** 2) if add_const else np.sum(y ** 2)
    rss = np.sum(e ** 2)
    r2 = 1 - rss / tss
    adj = 1 - (1 - r2) * (n - 1) / (n - k) if add_const else np.nan
    # Classical F-test that all slopes are zero.
    q = k - 1 if add_const else k
    f = ((tss - rss) / q) / (rss / (n - k)) if q > 0 else np.nan
    return {"b": b, "se": se, "t": b / se, "resid": e, "r2": r2, "adj_r2": adj, "rss": rss,
            "n": n, "k": k, "F": f, "df": (q, n - k)}


def r2_oos(y: np.ndarray, yhat: np.ndarray, bench: np.ndarray | float) -> float:
    y, yhat = np.asarray(y), np.asarray(yhat)
    bench = np.broadcast_to(np.asarray(bench, float), y.shape)
    return 1 - np.sum((y - yhat) ** 2) / np.sum((y - bench) ** 2)


def clark_west(y: np.ndarray, yhat: np.ndarray, bench: np.ndarray | float, lags: int = 0) -> tuple[float, float]:
    """Clark-West (2007) MSPE-adjusted test of a model against a nested benchmark.

    Returns the t-statistic and one-sided p-value for H0: equal predictive accuracy,
    H1: the model beats the benchmark.
    """
    from scipy import stats

    y, yhat = np.asarray(y), np.asarray(yhat)
    bench = np.broadcast_to(np.asarray(bench, float), y.shape)
    f = (y - bench) ** 2 - ((y - yhat) ** 2 - (bench - yhat) ** 2)
    res = ols(f, np.empty((len(f), 0)), add_const=True, hac_lags=lags or None)
    t = float(res["t"][0])
    return t, float(1 - stats.norm.cdf(t))


def fmt(x: float, d: int = 3) -> str:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return ""
    return f"{x:.{d}f}".replace("-", "−")


def md_table(df: pd.DataFrame, align: str | None = None) -> str:
    """Render a DataFrame (already formatted as strings) as a pandoc pipe table."""
    cols = [str(df.index.name or "")] + [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |"]
    if align is None:
        align = "l" + "r" * len(df.columns)
    sep = {"l": ":---", "r": "---:", "c": ":---:"}
    lines.append("|" + "|".join(sep[a] for a in align) + "|")
    for idx, row in df.iterrows():
        lines.append("| " + " | ".join([str(idx)] + [str(v) for v in row.values]) + " |")
    return "\n".join(lines) + "\n"


def spread_labels(ys, min_gap: float) -> list[float]:
    """Nudge label y-positions apart (keeping order) so that neighbours are >= min_gap apart."""
    ys = np.asarray(ys, float)
    order = np.argsort(ys)
    pos = ys[order].copy()
    for _ in range(200):
        moved = False
        for i in range(1, len(pos)):
            gap = pos[i] - pos[i - 1]
            if gap < min_gap:
                shift = (min_gap - gap) / 2
                pos[i - 1] -= shift
                pos[i] += shift
                moved = True
        if not moved:
            break
    out = np.empty_like(pos)
    out[order] = pos
    return list(out)
