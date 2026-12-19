"""Part I: forecasting the aggregate market return with FRED-MD macro predictors.

Design: X_t (transformed FRED-MD, month t) predicts the market excess return in month
t+1. Estimation uses targets through December 2010 only; out-of-sample forecasts start
in January 2011 and keep the December-2010 parameters fixed.

Run:  .venv/bin/python part1.py
Writes figures, tables and results.json to output/part1/.
"""
from __future__ import annotations

import json
import re
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Lasso, LassoCV, LinearRegression, lasso_path
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import make_pipeline

import pslib as L

warnings.filterwarnings("ignore", category=ConvergenceWarning)

OUT = L.OUT / "part1"
TRAIN_END = pd.Period("2010-12", "M")  # last target month used in estimation
N_FOLDS = 10
EM_FACTORS = 8
OUTLIER_IQR = 10.0
MAX_STEPS = 50


# --------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------
def load_ff_monthly(path=L.DATA / "F-F_Research_Data_Factors.csv") -> pd.DataFrame:
    """Monthly Fama-French factors (percent) from Ken French's CSV (annual block dropped)."""
    rows = []
    with open(path) as fh:
        for line in fh:
            m = re.match(r"^\s*(\d{6})\s*,(.*)$", line)
            if m:
                rows.append([m.group(1)] + [float(v) for v in m.group(2).split(",")])
            elif rows and line.strip() == "":
                break  # end of the monthly block
    ff = pd.DataFrame(rows, columns=["yyyymm", "MktRF", "SMB", "HML", "RF"])
    ff.index = pd.PeriodIndex(pd.to_datetime(ff.pop("yyyymm"), format="%Y%m"), freq="M")
    return ff


def load_market() -> tuple[pd.Series, dict]:
    """Market excess return in percent: CRSP VW (if the WRDS file is present) minus RF."""
    ff = load_ff_monthly()
    info: dict = {}
    crsp_path = L.DATA / "wrds" / "crsp_msi.csv"
    if crsp_path.exists():
        msi = pd.read_csv(crsp_path)
        msi.index = pd.PeriodIndex(pd.to_datetime(msi["date"]), freq="M")
        vw = 100 * msi["vwretd"].astype(float)
        y = (vw - ff["RF"]).dropna()
        info["source"] = "CRSP value-weighted return including distributions (crsp.msi vwretd) minus the 1-month T-bill rate"
        info["source_short"] = "CRSP VW"
        both = pd.concat([y, ff["MktRF"]], axis=1).dropna()
        info["corr_with_ff_mkt"] = float(both.corr().iloc[0, 1])
        if "sprtrn" in msi:
            info["sprtrn"] = (100 * msi["sprtrn"].astype(float)).to_dict()
    else:
        y = ff["MktRF"].dropna()
        info["source"] = ("Fama-French market excess return (Mkt-RF): the value-weighted return of all CRSP "
                          "common stocks on NYSE/AMEX/NASDAQ minus the 1-month T-bill rate")
        info["source_short"] = "FF Mkt-RF (CRSP-based stand-in)"
    y.name = "mkt_excess"
    info["ff"] = ff
    return y, info


def prepare(verbose: bool = True) -> dict:
    raw, tcodes = L.load_fredmd()
    xt = L.transform_fredmd(raw, tcodes)
    y, minfo = load_market()

    # Predictive alignment: row t holds X_t and the target r_{t+1}.
    target = y.reindex(xt.index + 1)
    target.index = xt.index
    first_t = xt.index[2]  # two observations lost to second differences
    t_train = xt.index[(xt.index >= first_t) & (xt.index + 1 <= TRAIN_END)]
    # Test rows: X_t mostly observed (ragged edge forward-filled) and r_{t+1} available.
    miss_share = xt.isna().mean(axis=1)
    t_test = xt.index[(xt.index + 1 > TRAIN_END) & (miss_share < 0.10) & target.notna().values]

    x_tr = xt.loc[t_train].copy()
    x_te = xt.loc[t_test].copy()

    # (1) Outliers: clip to median +/- 10 IQR (McCracken-Ng's threshold; bounds from training data).
    med = x_tr.median()
    iqr = x_tr.quantile(0.75) - x_tr.quantile(0.25)
    lo, hi = med - OUTLIER_IQR * iqr, med + OUTLIER_IQR * iqr
    ok = iqr > 0
    n_clip_tr = int(((x_tr.lt(lo) | x_tr.gt(hi)) & x_tr.notna()).loc[:, ok].sum().sum())
    n_clip_te = int(((x_te.lt(lo) | x_te.gt(hi)) & x_te.notna()).loc[:, ok].sum().sum())
    clip_te_by = ((x_te.lt(lo) | x_te.gt(hi)) & x_te.notna()).loc[:, ok]
    clip_months_te = clip_te_by.sum(axis=1)
    x_tr.loc[:, ok] = x_tr.loc[:, ok].clip(lo[ok], hi[ok], axis=1)
    x_te.loc[:, ok] = x_te.loc[:, ok].clip(lo[ok], hi[ok], axis=1)

    # (2) Missing values in the training window: EM imputation with 8 factors (McCracken-Ng).
    miss_tr = x_tr.isna()
    n_imp = int(miss_tr.sum().sum())
    x_tr = pd.DataFrame(L.em_impute(x_tr.values, EM_FACTORS), index=x_tr.index, columns=x_tr.columns)
    # (3) Test window: forward-fill the ragged edge (only past values are used).
    n_ffill = int(x_te.isna().sum().sum())
    x_te = pd.concat([x_tr.iloc[[-1]], x_te]).ffill().iloc[1:]

    # (4) Standardize with training moments.
    mu, sd = x_tr.mean(), x_tr.std(ddof=0)
    z_tr = (x_tr - mu) / sd
    z_te = (x_te - mu) / sd

    y_tr = target.loc[t_train].values
    y_te = target.loc[t_test].values

    info = {
        "fredmd_vintage_last_obs": str(raw.index.max()),
        "n_series": int(xt.shape[1]),
        "train_first_target": str(t_train[0] + 1),
        "train_last_target": str(t_train[-1] + 1),
        "test_first_target": str(t_test[0] + 1),
        "test_last_target": str(t_test[-1] + 1),
        "T_train": int(len(t_train)),
        "T_test": int(len(t_test)),
        "n_clipped_train": n_clip_tr,
        "n_clipped_test": n_clip_te,
        "clipped_test_months": {str(k + 1): int(v) for k, v in clip_months_te[clip_months_te > 0].items()},
        "n_imputed_train": n_imp,
        "imputed_series": {c: int(v) for c, v in miss_tr.sum().items() if v > 0},
        "n_ffill_test": n_ffill,
        "tcode_counts": {L.TCODE_LABEL[int(k)]: int(v) for k, v in tcodes.value_counts().sort_index().items()},
        "y_source": minfo["source"],
        "y_source_short": minfo["source_short"],
        "y_mean_train": float(np.mean(y_tr)),
        "y_sd_train": float(np.std(y_tr, ddof=1)),
        "y_mean_test": float(np.mean(y_te)),
        "y_sd_test": float(np.std(y_te, ddof=1)),
    }
    if "corr_with_ff_mkt" in minfo:
        info["corr_crsp_ff"] = minfo["corr_with_ff_mkt"]
    # Cross-check against the S&P 500 in FRED-MD (log change in the monthly-average index level).
    sp = np.log(raw["S&P 500"]).diff() * 100
    mkt_total = (y + minfo["ff"]["RF"]).dropna()
    both = pd.concat([mkt_total, sp], axis=1).dropna()
    info["corr_mkt_fredmd_sp500"] = float(both.corr().iloc[0, 1])
    both_lead = pd.concat([mkt_total, sp.shift(-1)], axis=1).dropna()
    info["corr_mkt_fredmd_sp500_next"] = float(both_lead.corr().iloc[0, 1])
    if "sprtrn" in minfo:
        s = pd.Series(minfo["sprtrn"])
        s.index = pd.PeriodIndex(s.index, freq="M")
        info["corr_crsp_sp500_fredmd"] = float(pd.concat([s, sp], axis=1).dropna().corr().iloc[0, 1])
    if verbose:
        print(json.dumps({k: v for k, v in info.items() if not isinstance(v, dict)}, indent=1))
    return {"z_tr": z_tr, "z_te": z_te, "y_tr": y_tr, "y_te": y_te, "t_train": t_train,
            "t_test": t_test, "info": info, "tcodes": tcodes}


def label(c: str) -> str:
    return f"{c} ({L.DESC.get(c, c)})"


# --------------------------------------------------------------------------------------
# Q1 + Q4a: LASSO, cross-validation and information criteria along the path
# --------------------------------------------------------------------------------------
def lasso_block(d: dict) -> dict:
    x, y = d["z_tr"].values, d["y_tr"]
    n = len(y)
    yc = y - y.mean()
    a_max = np.max(np.abs(x.T @ yc)) / n
    alphas = np.logspace(np.log10(a_max), np.log10(a_max * 1e-4), 100)
    cv = KFold(N_FOLDS, shuffle=False)  # contiguous blocks: respects time-series dependence
    lcv = LassoCV(alphas=alphas, cv=cv, max_iter=200_000, tol=1e-8).fit(x, y)
    mse = lcv.mse_path_  # (n_alphas, n_folds), alphas in descending order
    m, se = mse.mean(1), mse.std(1, ddof=1) / np.sqrt(N_FOLDS)
    i_min = int(np.argmin(m))
    i_1se = int(np.min(np.where(m <= m[i_min] + se[i_min])[0]))  # largest alpha within 1 SE

    _, coefs, _ = lasso_path(x, yc, alphas=lcv.alphas_, max_iter=200_000, tol=1e-8)
    nnz = (np.abs(coefs) > 1e-10).sum(0)
    rss = np.array([np.sum((yc - x @ coefs[:, j]) ** 2) for j in range(len(lcv.alphas_))])
    aic = n * np.log(rss / n) + 2 * (nnz + 1)
    bic = n * np.log(rss / n) + np.log(n) * (nnz + 1)
    i_aic, i_bic = int(np.argmin(aic)), int(np.argmin(bic))

    names = d["z_tr"].columns
    coef_min = pd.Series(lcv.coef_, index=names)
    sel = coef_min[coef_min.abs() > 1e-10].sort_values(key=np.abs, ascending=False)

    res = {
        "alphas": lcv.alphas_, "cv_mean": m, "cv_se": se, "nnz": nnz, "coefs": coefs,
        "aic": aic, "bic": bic, "i_min": i_min, "i_1se": i_1se, "i_aic": i_aic, "i_bic": i_bic,
        "model_cv": lcv, "selected": sel, "names": names,
    }
    # In-sample fit of each selected model (training data).
    res["r2_in"] = {k: float(1 - rss[i] / np.sum(yc ** 2)) for k, i in
                    [("cv", i_min), ("1se", i_1se), ("aic", i_aic), ("bic", i_bic)]}
    # Null-model CV MSE: the predictions at alpha_max are the training-fold means.
    res["cv_null"] = float(m[0])
    return res


# --------------------------------------------------------------------------------------
# Q2 / Q3: principal components and partial least squares
# --------------------------------------------------------------------------------------
def pc_block(d: dict, kmax: int = 5) -> dict:
    x, y = d["z_tr"].values, d["y_tr"]
    pca = PCA(n_components=kmax, svd_solver="full").fit(x)
    load = pca.components_.T.copy()  # N x k
    # Orient each component so that its largest-magnitude loading is positive.
    sign = np.sign(load[np.argmax(np.abs(load), axis=0), range(kmax)])
    load *= sign
    f_tr = x @ load
    scale = f_tr.std(0, ddof=0)
    f_tr /= scale
    f_te = (d["z_te"].values @ load) / scale
    regs = [L.ols(y, f_tr[:, :k]) for k in range(1, kmax + 1)]
    # Marginal R^2 of each series on each component (for interpretation).
    corr = np.array([[np.corrcoef(x[:, j], f_tr[:, k])[0, 1] for k in range(kmax)] for j in range(x.shape[1])])
    return {"pca": pca, "load": load, "scale": scale, "f_tr": f_tr, "f_te": f_te, "regs": regs,
            "evr": pca.explained_variance_ratio_, "corr": corr, "sign": sign}


def pls_block(d: dict, kmax: int = 5) -> dict:
    x, y = d["z_tr"].values, d["y_tr"]
    pls = PLSRegression(n_components=kmax, scale=False).fit(x, y)
    t_tr = pls.x_scores_.copy()
    scale = t_tr.std(0, ddof=0)
    t_tr /= scale
    regs = [L.ols(y, t_tr[:, :k]) for k in range(1, kmax + 1)]
    # Share of Var(X) captured by each PLS direction (deflation-based).
    tot = np.sum(x ** 2)
    xvar = [float(np.sum(np.outer(pls.x_scores_[:, k], pls.x_loadings_[:, k]) ** 2) / tot) for k in range(kmax)]
    corr = np.array([[np.corrcoef(x[:, j], t_tr[:, k])[0, 1] for k in range(kmax)] for j in range(x.shape[1])])
    # Consistency check: OLS of y on the first k PLS scores reproduces sklearn's k-component fit.
    for k in range(1, kmax + 1):
        pk = PLSRegression(n_components=k, scale=False).fit(x, y)
        assert np.allclose(pk.predict(x).ravel(), y.mean() + (t_tr[:, :k] @ regs[k - 1]["b"][1:]), atol=1e-6)
    return {"pls": pls, "t_tr": t_tr, "regs": regs, "xvar": xvar, "corr": corr,
            "weights": pls.x_weights_}


def cv_components(d: dict, kind: str, kmax: int = 5) -> dict:
    x, y = d["z_tr"].values, d["y_tr"]
    cv = KFold(N_FOLDS, shuffle=False)
    out = {}
    # k = 0: the historical-mean forecast (fold-training mean), as a reference.
    errs = []
    for tr, va in cv.split(x):
        errs.append(np.mean((y[va] - y[tr].mean()) ** 2))
    out[0] = (float(np.mean(errs)), float(np.std(errs, ddof=1) / np.sqrt(N_FOLDS)))
    for k in range(1, kmax + 1):
        if kind == "pc":
            model = make_pipeline(PCA(n_components=k, svd_solver="full"), LinearRegression())
        else:
            model = PLSRegression(n_components=k, scale=False)
        s = -cross_val_score(model, x, y, cv=cv, scoring="neg_mean_squared_error")
        out[k] = (float(s.mean()), float(s.std(ddof=1) / np.sqrt(N_FOLDS)))
    k_star = min(range(1, kmax + 1), key=lambda k: out[k][0])
    return {"cv": out, "k_star": k_star}


# --------------------------------------------------------------------------------------
# Q4b: forward stepwise regression
# --------------------------------------------------------------------------------------
def forward_stepwise(d: dict, max_steps: int = MAX_STEPS) -> dict:
    x, y = d["z_tr"].values.copy(), d["y_tr"]
    n, p = x.shape
    q = [np.ones(n) / np.sqrt(n)]
    e = y - y.mean()
    xr = x - x.mean(0)  # residualized on the intercept
    chosen, rss = [], [float(e @ e)]
    for _ in range(max_steps):
        num = (xr.T @ e) ** 2
        den = np.einsum("ij,ij->j", xr, xr)
        gain = np.where(den > 1e-10 * n, num / np.maximum(den, 1e-300), -np.inf)
        gain[chosen] = -np.inf
        j = int(np.argmax(gain))
        chosen.append(j)
        qj = xr[:, j] / np.sqrt(den[j])
        e = e - (qj @ e) * qj
        xr = xr - np.outer(qj, qj @ xr)  # Gram-Schmidt update of all candidates
        rss.append(float(e @ e))
    rss = np.array(rss)
    k = np.arange(len(rss))
    aic = n * np.log(rss / n) + 2 * (k + 1)
    bic = n * np.log(rss / n) + np.log(n) * (k + 1)
    names = list(d["z_tr"].columns)
    return {"order": [names[j] for j in chosen], "rss": rss, "aic": aic, "bic": bic,
            "k_aic": int(np.argmin(aic)), "k_bic": int(np.argmin(bic)),
            "r2": 1 - rss / rss[0]}


# --------------------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------------------
def fig_lasso(lb: dict, path) -> None:
    la = np.log10(lb["alphas"])
    names = list(lb["names"])
    fig = plt.figure(figsize=(7.2, 7.4))
    gs = fig.add_gridspec(3, 1, height_ratios=[2.2, 0.9, 2.2], hspace=0.5)
    ax = fig.add_subplot(gs[0])
    ax_n = fig.add_subplot(gs[1], sharex=ax)
    ax_c = fig.add_subplot(gs[2])
    ax.fill_between(la, lb["cv_mean"] - lb["cv_se"], lb["cv_mean"] + lb["cv_se"], color=L.SERIES[0],
                    alpha=0.15, lw=0)
    ax.plot(la, lb["cv_mean"], color=L.SERIES[0])
    ax.axhline(lb["cv_null"], color=L.MUTED, lw=0.8)
    ax.text(la[-1], lb["cv_null"] - 0.2, "historical-mean (null) model", color=L.INK2, fontsize=7.5,
            ha="left", va="top")
    # Group criteria that pick the same lambda into one label.
    groups: dict[int, list[str]] = {}
    for key, name in [("i_min", "CV min"), ("i_1se", "CV 1-SE"), ("i_bic", "BIC"), ("i_aic", "AIC")]:
        groups.setdefault(lb[key], []).append(name)
    ytop = np.max(lb["cv_mean"] + lb["cv_se"])
    for j, crit in groups.items():
        col = L.SERIES[1] if crit == ["AIC"] else L.INK
        for a in (ax, ax_n):
            a.axvline(la[j], color=col, lw=0.8)
        at_edge = j == 0
        txt = ("\n".join(crit) if at_edge else " = ".join(crit)) + f"\n{lb['nnz'][j]} predictors"
        ax.text(la[j] + (0.04 if at_edge else -0.04), ytop, txt, color=col, fontsize=7.5, va="top",
                ha="left" if at_edge else "right")
    ax.set_xlim(la[-1] - 0.1, la[0] + 0.55)
    ax.set_ylabel("10-fold CV MSE (%²)")
    ax.set_title("A. Cross-validated MSE (mean ± 1 SE across the 10 folds)")
    ax_n.step(la, lb["nnz"], where="mid", color=L.SERIES[0])
    ax_n.set_ylabel("non-zero\ncoefficients")
    ax_n.set_title("B. Model size along the path")
    ax_n.set_xlabel("log₁₀ λ    (left: little shrinkage, close to OLS;  right edge: λ_max, every coefficient is zero)")
    # C. Zoom on the top of the path, where the first variables enter.
    lo = la[0] - 1.6
    keep = la >= lo
    first = []
    for j in range(len(names)):
        nz = np.where(np.abs(lb["coefs"][j]) > 1e-10)[0]
        if len(nz):
            first.append((nz.min(), j))
    first.sort()
    lead = [j for _, j in first[:6]]
    for j in range(len(names)):
        if j not in lead:
            ax_c.plot(la[keep], lb["coefs"][j][keep], color=L.GRID, lw=0.7)
    for c, j in enumerate(lead):
        ax_c.plot(la[keep], lb["coefs"][j][keep], color=L.SERIES[c], lw=1.5,
                  label=f"{names[j]}: {L.DESC.get(names[j], names[j])}")
    ax_c.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=7, handlelength=1.5)
    ax_c.axvline(la[lb["i_aic"]], color=L.SERIES[1], lw=0.8)
    ax_c.text(la[lb["i_aic"]] - 0.02, ax_c.get_ylim()[0], "AIC λ", color=L.SERIES[1], fontsize=7.5, va="bottom",
              ha="right")
    ax_c.set_xlim(la[keep][-1] - 0.03, la[0] + 0.03)
    ax_c.set_ylabel("coefficient (% per 1 SD of X)")
    ax_c.set_xlabel("log₁₀ λ (zoom on the largest values)")
    ax_c.set_title("C. Coefficient paths near λ_max (first six predictors to enter in colour)")
    fig.savefig(path)
    plt.close(fig)


def fig_stepwise(sw: dict, path) -> None:
    k = np.arange(len(sw["aic"]))
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9))
    for ax, key, col, name in [(axes[0], "aic", L.SERIES[1], "AIC"), (axes[1], "bic", L.SERIES[2], "BIC")]:
        v = sw[key] - sw[key][0]
        ax.plot(k, v, color=col, marker="o", ms=2.5)
        kk = sw[f"k_{key}"]
        ax.plot([kk], [v[kk]], marker="o", ms=8, color=col, mec="white", mew=1.5, zorder=5)
        ax.annotate(f"minimum: {kk} predictors", (kk, v[kk]), xytext=(0.55, 0.82) if key == "aic" else (0.12, 0.55),
                    textcoords="axes fraction", fontsize=7.5, color=L.INK2,
                    arrowprops={"arrowstyle": "-", "color": L.MUTED, "lw": 0.6})
        ax.axhline(0, color=L.AXIS, lw=0.8)
        ax.set_title(f"{name}, relative to intercept only")
        ax.set_xlabel("number of predictors (forward stepwise)")
    axes[0].set_ylabel("criterion − criterion(0 predictors)")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_oos(dates, y, fc: dict, bench: float, path, labels: dict) -> None:
    t = dates.to_timestamp()
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 6.6), sharex=True, gridspec_kw={"hspace": 0.18,
                                                                                 "height_ratios": [1, 1.4]})
    indiv = np.array([v for k, v in fc.items() if k != "Combination"])
    ax = axes[0]
    combo_col = L.SERIES[list(fc).index("Combination")]
    ax.fill_between(t, indiv.min(0), indiv.max(0), color=L.AXIS, alpha=0.45, lw=0)
    ax.plot(t, fc["Combination"], color=combo_col, lw=1.3)
    ax.axhline(bench, color=L.INK, lw=0.9)
    ax.text(t[-1], bench, f" historical mean\n {bench:.2f}%", color=L.INK, fontsize=7, va="center")
    ax.text(t[3], ax.get_ylim()[1], "shaded: range of the five model forecasts (a)–(e);  line: their average",
            color=L.INK2, fontsize=7.5, va="top")
    ax.set_ylabel("forecast of next-month\nexcess return (%)")
    ax.set_title("A. Out-of-sample forecasts, parameters fixed at December 2010")
    ax = axes[1]
    ends = {}
    for c, (name, f) in enumerate(fc.items()):
        cum = np.cumsum((y - bench) ** 2 - (y - f) ** 2)
        ax.plot(t, cum, color=L.SERIES[c], lw=1.0 if name != "Combination" else 1.8)
        ends[name] = cum[-1]
    lo, hi = min(min(ends.values()), 0), max(ends.values())
    ypos = L.spread_labels(list(ends.values()), 0.055 * (ax.get_ylim()[1] - ax.get_ylim()[0]))
    for (name, _), yp in zip(ends.items(), ypos):
        ax.text(t[-1] + pd.Timedelta(days=40), yp, labels.get(name, name), color=L.INK2, fontsize=7,
                va="center")
    ax.axhline(0, color=L.AXIS, lw=0.8)
    for when, txt in [("2020-04-15", "COVID-19\nrebound"), ("2022-06-15", "2022 inflation\nand rate hikes")]:
        ax.annotate(txt, (pd.Timestamp(when), ax.get_ylim()[1]), xytext=(4, -2), textcoords="offset points",
                    fontsize=7, color=L.INK2, va="top")
    ax.set_ylabel("cumulative SSE(mean) − SSE(model)  (%²)")
    ax.set_title("B. Cumulative squared-error gain over the historical mean (rising = model better)")
    ax.set_xlim(t[0], t[-1] + pd.Timedelta(days=1500))
    fig.savefig(path)
    plt.close(fig)


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------
def coef_table(regs: list, prefix: str) -> pd.DataFrame:
    kmax = len(regs)
    rows = {}
    for k in range(kmax + 1):
        name = "Intercept" if k == 0 else f"{prefix}{k}"
        rows[name] = [L.fmt(r["b"][k], 3) if k < len(r["b"]) else "" for r in regs]
        rows[f"{name} t"] = [f"({L.fmt(r['t'][k], 2)})" if k < len(r["b"]) else "" for r in regs]
    rows["R² (%)"] = [L.fmt(100 * r["r2"], 2) for r in regs]
    rows["Adj. R² (%)"] = [L.fmt(100 * r["adj_r2"], 2) for r in regs]
    rows["F-stat"] = [L.fmt(r["F"], 2) for r in regs]
    df = pd.DataFrame(rows, index=[f"k = {k}" for k in range(1, kmax + 1)]).T
    df.index = [i if not i.endswith(" t") else "" for i in df.index]
    df.index.name = ""
    return df


def top_series(corr: np.ndarray, names, k: int, n: int = 5) -> str:
    r2 = corr[:, k] ** 2
    idx = np.argsort(-r2)[:n]
    return "; ".join(f"{names[j]} ({'+' if corr[j, k] > 0 else '−'}{r2[j]:.2f})" for j in idx)


def group_shares(corr: np.ndarray, names, k: int) -> str:
    r2 = pd.Series(corr[:, k] ** 2, index=names)
    g = r2.groupby(lambda c: L.GROUP_OF.get(c, "Other")).mean().sort_values(ascending=False)
    return ", ".join(f"{name} {v:.2f}" for name, v in g.head(3).items())


def main() -> None:
    L.set_style()
    (OUT / "tables").mkdir(parents=True, exist_ok=True)
    d = prepare()
    names = list(d["z_tr"].columns)
    R: dict = {"data": d["info"]}
    tables: dict[str, str] = {}

    # ---------------- Q1 / Q4a: LASSO ----------------
    lb = lasso_block(d)
    fig_lasso(lb, OUT / "q1_lasso_cv.png")
    a = lb["alphas"]
    R["lasso"] = {
        "alpha_max": float(a[0]), "alpha_min_grid": float(a[-1]),
        "lambda_cv": float(a[lb["i_min"]]), "lambda_1se": float(a[lb["i_1se"]]),
        "lambda_aic": float(a[lb["i_aic"]]), "lambda_bic": float(a[lb["i_bic"]]),
        "nnz_cv": int(lb["nnz"][lb["i_min"]]), "nnz_1se": int(lb["nnz"][lb["i_1se"]]),
        "nnz_aic": int(lb["nnz"][lb["i_aic"]]), "nnz_bic": int(lb["nnz"][lb["i_bic"]]),
        "nnz_smallest_lambda": int(lb["nnz"][-1]),
        "cv_mse_min": float(lb["cv_mean"][lb["i_min"]]), "cv_se_min": float(lb["cv_se"][lb["i_min"]]),
        "cv_mse_null": lb["cv_null"], "cv_mse_smallest_lambda": float(lb["cv_mean"][-1]),
        "cv_r2_min": float(1 - lb["cv_mean"][lb["i_min"]] / lb["cv_null"]),
        "cv_r2_smallest_lambda": float(1 - lb["cv_mean"][-1] / lb["cv_null"]),
        "r2_in": lb["r2_in"],
        "selected": {k: float(v) for k, v in lb["selected"].items()},
    }
    # Robustness: randomly shuffled folds (more favourable to finding predictability).
    shuf = []
    for seed in range(5):
        m_ = LassoCV(alphas=a, cv=KFold(N_FOLDS, shuffle=True, random_state=seed), max_iter=200_000,
                     tol=1e-8).fit(d["z_tr"].values, d["y_tr"])
        mm = m_.mse_path_.mean(1)
        shuf.append({"seed": seed, "nnz": int(np.sum(np.abs(m_.coef_) > 1e-10)),
                     "cv_r2": float(1 - mm.min() / mm[0])})
    R["lasso"]["shuffled"] = shuf
    sel = lb["selected"]
    t1 = pd.DataFrame({
        "Description": [L.DESC.get(c, c) for c in sel.index],
        "Group": [L.GROUP_OF.get(c, "Other") for c in sel.index],
        "Transform": [L.TCODE_LABEL[int(d["tcodes"][c])] for c in sel.index],
        "Coefficient": [L.fmt(v, 3) for v in sel.values],
    }, index=pd.Index(sel.index, name="Series"))
    tables["q1_lasso_selected"] = L.md_table(t1, "llllr")
    # Selection-criteria comparison table.
    rows = {}
    for key, name in [("i_min", "10-fold CV (minimum)"), ("i_1se", "10-fold CV (1-SE rule)"),
                      ("i_aic", "AIC"), ("i_bic", "BIC")]:
        j = lb[key]
        rows[name] = [L.fmt(a[j], 4), str(int(lb["nnz"][j])), L.fmt(100 * (1 - (lb["cv_mean"][j] / lb["cv_null"])), 2),
                      L.fmt(100 * (1 - np.sum((d["y_tr"] - d["y_tr"].mean() - d["z_tr"].values @ lb["coefs"][:, j]) ** 2)
                                   / np.sum((d["y_tr"] - d["y_tr"].mean()) ** 2)), 2)]
    t4 = pd.DataFrame(rows, index=["λ", "Non-zero coefficients", "CV R² (%)", "In-sample R² (%)"]).T
    t4.index.name = "Criterion"
    tables["q4_lasso_criteria"] = L.md_table(t4)
    # Which variables do AIC / BIC LASSO add?
    for key in ["i_aic", "i_bic", "i_1se"]:
        j = lb[key]
        nz = pd.Series(lb["coefs"][:, j], index=names)
        nz = nz[nz.abs() > 1e-10].sort_values(key=np.abs, ascending=False)
        R["lasso"][f"selected_{key[2:]}"] = {k: float(v) for k, v in nz.items()}

    # ---------------- Q2: PCs ----------------
    pcb = pc_block(d)
    tables["q2_pc"] = L.md_table(coef_table(pcb["regs"], "PC"))
    interp = pd.DataFrame({
        "Share of Var(X) (%)": [L.fmt(100 * v, 1) for v in pcb["evr"]],
        "Highest marginal R² series (sign, R²)": [top_series(pcb["corr"], names, k, 4) for k in range(5)],
    }, index=pd.Index([f"PC{k}" for k in range(1, 6)], name="Component"))
    tables["q2_pc_interp"] = L.md_table(interp, "lrl")
    R["pc"] = {"evr": [float(v) for v in pcb["evr"]],
               "r2": [float(r["r2"]) for r in pcb["regs"]],
               "adj_r2": [float(r["adj_r2"]) for r in pcb["regs"]],
               "t_last": [[float(t) for t in r["t"]] for r in pcb["regs"]],
               "b_last": [[float(t) for t in r["b"]] for r in pcb["regs"]],
               "groups": [group_shares(pcb["corr"], names, k) for k in range(5)],
               "top": [top_series(pcb["corr"], names, k, 6) for k in range(5)]}

    # ---------------- Q3: PLS ----------------
    plb = pls_block(d)
    tables["q3_pls"] = L.md_table(coef_table(plb["regs"], "PLS"))
    w = plb["weights"]
    interp = pd.DataFrame({
        "Share of Var(X) (%)": [L.fmt(100 * v, 1) for v in plb["xvar"]],
        "Highest marginal R² series (sign, R²)": [top_series(plb["corr"], names, k, 4) for k in range(5)],
    }, index=pd.Index([f"PLS{k}" for k in range(1, 6)], name="Component"))
    tables["q3_pls_interp"] = L.md_table(interp, "lrl")
    w1 = pd.Series(w[:, 0], index=names)
    # Orient PLS1 so the reported weights match the sign convention of the table.
    R["pls"] = {"xvar": plb["xvar"], "r2": [float(r["r2"]) for r in plb["regs"]],
                "adj_r2": [float(r["adj_r2"]) for r in plb["regs"]],
                "t_last": [[float(t) for t in r["t"]] for r in plb["regs"]],
                "b_last": [[float(t) for t in r["b"]] for r in plb["regs"]],
                "w1_top": {k: float(v) for k, v in w1.reindex(w1.abs().sort_values(ascending=False).index[:10]).items()},
                "groups": [group_shares(plb["corr"], names, k) for k in range(5)],
                "top": [top_series(plb["corr"], names, k, 6) for k in range(5)],
                "corr_pls1_pc": [float(np.corrcoef(plb["t_tr"][:, 0], pcb["f_tr"][:, k])[0, 1]) for k in range(5)]}

    # CV choice of the number of components (Q5d, Q5e).
    cvpc, cvpls = cv_components(d, "pc"), cv_components(d, "pls")
    t_cv = pd.DataFrame({
        "PC: CV MSE": [L.fmt(cvpc["cv"][k][0], 3) for k in range(6)],
        "PC: CV R² (%)": [L.fmt(100 * (1 - cvpc["cv"][k][0] / cvpc["cv"][0][0]), 2) for k in range(6)],
        "PLS: CV MSE": [L.fmt(cvpls["cv"][k][0], 3) for k in range(6)],
        "PLS: CV R² (%)": [L.fmt(100 * (1 - cvpls["cv"][k][0] / cvpls["cv"][0][0]), 2) for k in range(6)],
    }, index=pd.Index(["0 (historical mean)"] + [str(k) for k in range(1, 6)], name="Components"))
    tables["q5_cv_components"] = L.md_table(t_cv)
    R["cv_components"] = {"pc": {str(k): v for k, v in cvpc["cv"].items()}, "pc_k": cvpc["k_star"],
                          "pls": {str(k): v for k, v in cvpls["cv"].items()}, "pls_k": cvpls["k_star"]}

    # ---------------- Q4b: forward stepwise ----------------
    sw = forward_stepwise(d)
    fig_stepwise(sw, OUT / "q4_stepwise_ic.png")
    R["stepwise"] = {"k_aic": sw["k_aic"], "k_bic": sw["k_bic"], "order": sw["order"],
                     "r2_aic": float(sw["r2"][sw["k_aic"]]), "r2_bic": float(sw["r2"][sw["k_bic"]]),
                     "r2_50": float(sw["r2"][-1])}
    for key in ["aic", "bic"]:
        k = sw[f"k_{key}"]
        vars_ = sw["order"][:k]
        tab = pd.DataFrame({"Description": [L.DESC.get(c, c) for c in vars_],
                            "Group": [L.GROUP_OF.get(c, "Other") for c in vars_],
                            "R² after adding (%)": [L.fmt(100 * sw["r2"][i + 1], 2) for i in range(k)]},
                           index=pd.Index([f"{i + 1}. {c}" for i, c in enumerate(vars_)], name="Step"))
        tables[f"q4_stepwise_{key}"] = L.md_table(tab, "lllr")

    # ---------------- Q5: out-of-sample ----------------
    xtr, xte, ytr, yte = d["z_tr"].values, d["z_te"].values, d["y_tr"], d["y_te"]
    bench = float(ytr.mean())
    fc: dict[str, np.ndarray] = {}
    fc["LASSO (CV)"] = lb["model_cv"].predict(xte)
    fc["LASSO (AIC)"] = Lasso(alpha=a[lb["i_aic"]], max_iter=200_000, tol=1e-8).fit(xtr, ytr).predict(xte)
    sel_bic = sw["order"][:sw["k_bic"]]
    idx = [names.index(c) for c in sel_bic]
    fc["Stepwise (BIC)"] = (LinearRegression().fit(xtr[:, idx], ytr).predict(xte[:, idx])
                            if idx else np.full(len(yte), bench))
    fc["PC (CV)"] = make_pipeline(PCA(n_components=cvpc["k_star"], svd_solver="full"),
                                  LinearRegression()).fit(xtr, ytr).predict(xte)
    fc["PLS (CV)"] = PLSRegression(n_components=cvpls["k_star"], scale=False).fit(xtr, ytr).predict(xte).ravel()
    main5 = list(fc)
    fc["Combination"] = np.mean([fc[k] for k in main5], axis=0)
    # Extra rows reported for completeness (not part of the equal-weight combination).
    extra = {}
    extra["LASSO (BIC)"] = Lasso(alpha=a[lb["i_bic"]], max_iter=200_000, tol=1e-8).fit(xtr, ytr).predict(xte) \
        if lb["nnz"][lb["i_bic"]] > 0 else np.full(len(yte), bench)
    extra["LASSO (CV 1-SE)"] = Lasso(alpha=a[lb["i_1se"]], max_iter=200_000, tol=1e-8).fit(xtr, ytr).predict(xte) \
        if lb["nnz"][lb["i_1se"]] > 0 else np.full(len(yte), bench)
    sel_aic = sw["order"][:sw["k_aic"]]
    idx = [names.index(c) for c in sel_aic]
    extra["Stepwise (AIC)"] = LinearRegression().fit(xtr[:, idx], ytr).predict(xte[:, idx])
    extra["OLS (all predictors)"] = LinearRegression().fit(xtr, ytr).predict(xte)
    for k in range(1, 6):
        extra[f"PC, k = {k}"] = make_pipeline(PCA(n_components=k, svd_solver="full"),
                                              LinearRegression()).fit(xtr, ytr).predict(xte)
        extra[f"PLS, k = {k}"] = PLSRegression(n_components=k, scale=False).fit(xtr, ytr).predict(xte).ravel()

    def stats(f):
        cw_t, cw_p = L.clark_west(yte, f, bench)
        err = yte - f
        return {"r2_mean": float(L.r2_oos(yte, f, bench)), "r2_zero": float(L.r2_oos(yte, f, 0.0)),
                "cw_t": cw_t, "cw_p": cw_p, "mse": float(np.mean(err ** 2)),
                "bias": float(np.mean(f - yte)), "sd_fc": float(np.std(f, ddof=1)),
                "corr": float(np.corrcoef(f, yte)[0, 1]) if np.std(f) > 0 else float("nan"),
                "max_abs_fc": float(np.max(np.abs(f)))}

    oos = {k: stats(v) for k, v in fc.items()}
    oos_extra = {k: stats(v) for k, v in extra.items()}
    bench_zero = float(L.r2_oos(yte, np.full(len(yte), bench), 0.0))
    R["oos"] = {"models": oos, "extra": oos_extra, "bench_mean": bench, "r2_mean_vs_zero": bench_zero,
                "mse_bench": float(np.mean((yte - bench) ** 2)), "mse_zero": float(np.mean(yte ** 2)),
                "pc_k": cvpc["k_star"], "pls_k": cvpls["k_star"]}

    labels = {"LASSO (CV)": f"(a) LASSO, 10-fold CV λ ({R['lasso']['nnz_cv']} vars)",
              "LASSO (AIC)": f"(b) LASSO, AIC λ ({R['lasso']['nnz_aic']} vars)",
              "Stepwise (BIC)": f"(c) Forward stepwise, BIC ({sw['k_bic']} vars)",
              "PC (CV)": f"(d) PC regression, CV k = {cvpc['k_star']}",
              "PLS (CV)": f"(e) PLS, CV k = {cvpls['k_star']}",
              "Combination": "Q6: equal-weight combination of (a)–(e)"}

    def oos_row(s):
        return [L.fmt(100 * s["r2_mean"], 2), L.fmt(100 * s["r2_zero"], 2), L.fmt(s["cw_t"], 2),
                L.fmt(s["cw_p"], 3), L.fmt(s["sd_fc"], 2), L.fmt(s["corr"], 3)]

    cols = ["R²oos vs mean (%)", "R²oos vs zero (%)", "Clark–West t", "p-value", "SD of forecast (%)",
            "Corr(forecast, realized)"]
    t5 = pd.DataFrame({labels[k]: oos_row(v) for k, v in oos.items()}, index=cols).T
    t5.index.name = "Model"
    tables["q5_oos"] = L.md_table(t5)
    sm = {"Historical mean (benchmark)": ["0.00", L.fmt(100 * bench_zero, 2), "", "", "0.00", ""]}
    extra_labels = {"LASSO (BIC)": f"LASSO, BIC λ ({R['lasso']['nnz_bic']} vars)",
                    "LASSO (CV 1-SE)": f"LASSO, CV 1-SE λ ({R['lasso']['nnz_1se']} vars)",
                    "Stepwise (AIC)": f"Forward stepwise, AIC ({sw['k_aic']} vars)",
                    "OLS (all predictors)": f"OLS on all {len(names)} predictors"}
    for k, v in oos_extra.items():
        sm[extra_labels.get(k, k)] = oos_row(v)
    t5b = pd.DataFrame(sm, index=cols).T
    t5b.index.name = "Model"
    tables["q5_oos_extra"] = L.md_table(t5b)

    # Q6: ambiguity decomposition of the combination's MSE.
    f5 = np.array([fc[k] for k in main5])
    avg_mse = float(np.mean([np.mean((yte - f) ** 2) for f in f5]))
    diversity = float(np.mean((f5 - f5.mean(0)) ** 2))
    R["combo"] = {"avg_individual_mse": avg_mse, "diversity": diversity,
                  "combo_mse": float(np.mean((yte - fc["Combination"]) ** 2)),
                  "best_individual": max(main5, key=lambda k: oos[k]["r2_mean"]),
                  "constant": [k for k in main5 if np.std(fc[k]) == 0],
                  "half_shrunk_r2": float(L.r2_oos(yte, 0.5 * fc["Combination"] + 0.5 * bench, bench))}
    nonconst = [k for k in main5 if np.std(fc[k]) > 0]
    tc = pd.DataFrame(np.array([fc[k] for k in nonconst]).T, columns=nonconst).corr()
    off = tc.values[~np.eye(len(tc), dtype=bool)]
    R["combo"]["fc_corr_min"], R["combo"]["fc_corr_max"] = float(off.min()), float(off.max())
    tc.index.name = ""
    tables["q6_fc_corr"] = L.md_table(tc.map(lambda v: L.fmt(v, 2)))

    short = {"LASSO (CV)": f"(a) LASSO, CV ({R['lasso']['nnz_cv']} vars)", "LASSO (AIC)": "(b) LASSO, AIC",
             "Stepwise (BIC)": "(c) Stepwise, BIC", "PC (CV)": f"(d) PC, k = {cvpc['k_star']}",
             "PLS (CV)": f"(e) PLS, k = {cvpls['k_star']}", "Combination": "Combination"}
    fig_oos(d["t_test"] + 1, yte, fc, bench, OUT / "q5_oos.png", short)
    # Sub-period check: excluding 2020 (the COVID shock in the predictors).
    mask = np.array([(t + 1).year != 2020 for t in d["t_test"]])
    R["oos_ex2020"] = {k: float(L.r2_oos(yte[mask], v[mask], bench)) for k, v in fc.items()}

    (OUT / "results.json").write_text(json.dumps(R, indent=1, default=float))
    for k, v in tables.items():
        (OUT / "tables" / f"{k}.md").write_text(v)
    pd.DataFrame({**fc, "realized": yte}, index=(d["t_test"] + 1).astype(str)).to_csv(OUT / "oos_forecasts.csv")
    print(json.dumps({k: v for k, v in R.items() if k in ("lasso", "stepwise", "oos", "combo", "cv_components",
                                                              "oos_ex2020")}, indent=1, default=float)[:6000])


if __name__ == "__main__":
    main()
