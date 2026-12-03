"""Problem Set: Covariance Models (MGT 927) -- all computations and figures.

Usage:  python ps_covariance/covariance_ps.py [--data ps_covariance/data/returns_daily.csv]

Run get_data.py first to download the data (Yahoo Finance total returns for the five stocks,
Ken French's daily market return). Returns are in percent per day. Every likelihood is coded
by hand and maximized with scipy. Writes results.json and figures/ next to this file. The
written answers are in covariance_ps.tex / Covariance_PS_solutions.pdf.
"""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize
from scipy.signal import lfilter
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.lines
import matplotlib.dates as mdates

OUT = Path(__file__).resolve().parent
FIG = OUT / "figures"
TICK = ["MSFT", "CAT", "IBM", "MMM", "MRK"]
PAIRS = list(itertools.combinations(TICK, 2))
# categorical palette (validated for colour-vision deficiencies), fixed order by ticker
COL = {"MSFT": "#257de0", "CAT": "#f47230", "IBM": "#00b894", "MMM": "#f2a600", "MRK": "#ee7fac"}
PENALTY = -1e6


# ---------------------------------------------------------------------------
# Univariate GARCH(1,1) with robust (sandwich) standard errors
# ---------------------------------------------------------------------------
def garch_filter(eps, omega, alpha, beta):
    T = eps.size
    s2 = np.empty(T)
    s2[0] = np.mean(eps**2)
    for t in range(1, T):
        s2[t] = omega + alpha * eps[t - 1] ** 2 + beta * s2[t - 1]
    return s2


def ll_garch_n(theta, r):
    mu, omega, alpha, beta = theta
    eps = r - mu
    with np.errstate(over="ignore", invalid="ignore"):
        s2 = garch_filter(eps, omega, alpha, beta)
    if not (np.all(np.isfinite(s2)) and np.all(s2 > 0)):
        return np.full(r.size, PENALTY)
    return -0.5 * (np.log(2 * np.pi) + np.log(s2) + eps**2 / s2)


def num_scores(f, theta, x, rel=1e-5):
    G = np.empty((len(f(theta, x)), theta.size))
    for i in range(theta.size):
        h = rel * max(abs(theta[i]), 1e-3)
        tp, tm = theta.copy(), theta.copy()
        tp[i] += h
        tm[i] -= h
        G[:, i] = (f(tp, x) - f(tm, x)) / (2 * h)
    return G


def num_hessian(F, theta, rel=1e-4):
    k = theta.size
    H = np.empty((k, k))
    hs = rel * np.maximum(np.abs(theta), 1e-3)
    for i in range(k):
        for j in range(i, k):
            def sh(a, b):
                t = theta.copy()
                t[i] += a
                t[j] += b
                return F(t)
            hi, hj = hs[i], hs[j]
            H[i, j] = H[j, i] = (sh(hi, hj) - sh(hi, -hj) - sh(-hi, hj) + sh(-hi, -hj)) / (4 * hi * hj)
    return H


def fit(f, x0, bnds, x, cons=()):
    res = optimize.minimize(lambda th: -np.sum(f(th, x)), x0, method="SLSQP", bounds=bnds,
                            constraints=cons, options={"maxiter": 2000, "ftol": 1e-12})
    th = res.x
    H = num_hessian(lambda t: np.sum(f(t, x)), th)
    G = num_scores(f, th, x)
    Hinv = np.linalg.inv(-H)
    V = Hinv @ (G.T @ G) @ Hinv
    return {"theta": th, "V": V, "se": np.sqrt(np.diag(V)), "ll": float(-res.fun),
            "success": bool(res.success)}


def fit_garch_n(r):
    v = np.var(r)
    x0 = np.array([r.mean(), 0.05 * v, 0.08, 0.90])
    bnds = [(None, None), (1e-8, None), (0, 1), (0, 1)]
    cons = ({"type": "ineq", "fun": lambda th: 0.99999 - th[2] - th[3]},)
    g = fit(ll_garch_n, x0, bnds, r, cons)
    mu, om, a, b = g["theta"]
    g["s2"] = garch_filter(r - mu, om, a, b)
    g["z"] = (r - mu) / np.sqrt(g["s2"])
    w = np.array([0, 0, 1, 1])
    g["pers"] = float(a + b)
    g["pers_se"] = float(np.sqrt(w @ g["V"] @ w))
    return g


# ---------------------------------------------------------------------------
# cDCC(1,1) of Aielli: Q_t = (1-a-b) S + a z*_{t-1} z*_{t-1}' + b Q_{t-1},
# z*_t = diag(Q_t)^{1/2} z_t, R_t = diag(Q_t)^{-1/2} Q_t diag(Q_t)^{-1/2}
# ---------------------------------------------------------------------------
def cdcc_Q(z, a, b, S):
    T, N = z.shape
    q = np.empty((T, N))
    q[0] = np.diag(S)
    for t in range(1, T):  # the diagonal is a scalar recursion per asset
        q[t] = (1 - a - b) * np.diag(S) + (a * z[t - 1] ** 2 + b) * q[t - 1]
    zs = z * np.sqrt(q)
    X = zs[:, :, None] * zs[:, None, :]
    u = ((1 - a - b) * S[None] + a * X[:-1]).reshape(T - 1, N * N)
    y, _ = lfilter([1.0], [1.0, -b], u, axis=0, zi=(b * S).reshape(1, N * N))
    Q = np.empty((T, N, N))
    Q[0] = S
    Q[1:] = y.reshape(T - 1, N, N)
    return Q, q, zs


def corr_from_Q(Q, q):
    d = 1 / np.sqrt(q)
    return Q * d[:, :, None] * d[:, None, :]


def ll_corr(R, z):
    """Correlation part of the Gaussian log likelihood, per observation."""
    _, logdet = np.linalg.slogdet(R)
    x = np.linalg.solve(R, z[:, :, None])[:, :, 0]
    return -0.5 * (logdet + np.sum(z * x, axis=1) - np.sum(z**2, axis=1))


def ll_cdcc(theta, z, S):
    a, b = theta
    if a < 0 or b < 0 or a + b >= 1:
        return np.full(z.shape[0], PENALTY)
    Q, q, _ = cdcc_Q(z, a, b, S)
    return ll_corr(corr_from_Q(Q, q), z)


def to_corr(M):
    d = 1 / np.sqrt(np.diag(M))
    return M * d[:, None] * d[None, :]


def fit_cdcc(z, max_iter=20, tol=1e-7):
    """Correlation targeting: S is the sample second moment of z*_t (rescaled to unit
    diagonal), which depends on (a, b); alternate between S and (a, b) to a fixed point."""
    S = np.corrcoef(z.T)
    x0 = np.array([0.02, 0.97])
    bnds = [(0, 1), (0, 1)]
    cons = ({"type": "ineq", "fun": lambda th: 0.99999 - th[0] - th[1]},)
    for it in range(max_iter):
        res = optimize.minimize(lambda th: -np.sum(ll_cdcc(th, z, S)), x0, method="SLSQP",
                                bounds=bnds, constraints=cons, options={"ftol": 1e-12})
        x0 = res.x
        Q, q, zs = cdcc_Q(z, x0[0], x0[1], S)
        S_new = to_corr(zs.T @ zs / z.shape[0])
        if np.max(np.abs(S_new - S)) < tol:
            S = S_new
            break
        S = S_new
    g = fit(lambda th, zz: ll_cdcc(th, zz, S), x0, bnds, z, cons)
    g["S"] = S
    g["iterations"] = it + 1
    Q, q, _ = cdcc_Q(z, g["theta"][0], g["theta"][1], S)
    g["R"] = corr_from_Q(Q, q)
    return g


def mvp(H):
    """Minimum-variance weights for one covariance matrix or a stack of them."""
    ones = np.ones(H.shape[:-1] + (1,))
    x = np.linalg.solve(H, ones)[..., 0]
    return x / x.sum(axis=-1, keepdims=True)


def pair_label(p):
    return f"{p[0]}-{p[1]}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(OUT / "data" / "returns_daily.csv"))
    args = ap.parse_args()
    FIG.mkdir(exist_ok=True, parents=True)
    d = pd.read_csv(args.data, parse_dates=["date"], index_col="date")
    dates = d.index
    Rt = d[TICK].to_numpy()
    rm = d["MKT"].to_numpy()
    T, N = Rt.shape
    out = {"T": T, "start": str(dates[0].date()), "end": str(dates[-1].date())}

    # ---------------- descriptive statistics and unconditional correlations ----------------
    out["desc"] = {t: {"mean_ann": float(252 * d[t].mean()), "vol_ann": float(np.sqrt(252) * d[t].std()),
                       "beta": float(np.cov(d[t], d["MKT"])[0, 1] / d["MKT"].var())} for t in TICK}
    C = d[TICK].corr()
    out["uncond_corr"] = {pair_label(p): float(C.loc[p[0], p[1]]) for p in PAIRS}
    # by decade, to show how much the static numbers move
    out["uncond_corr_by_period"] = {}
    for lo, hi in [("1990", "1999"), ("2000", "2009"), ("2010", "2019"), ("2020", "2026")]:
        Cp = d.loc[lo:hi, TICK].corr()
        out["uncond_corr_by_period"][f"{lo}-{hi}"] = {pair_label(p): float(Cp.loc[p[0], p[1]]) for p in PAIRS}

    # ---------------- Q1(b): univariate GARCH(1,1), then cDCC(1,1) ----------------
    uni = {t: fit_garch_n(d[t].to_numpy()) for t in TICK}
    out["garch"] = {t: {"theta": uni[t]["theta"].tolist(), "se": uni[t]["se"].tolist(),
                        "persistence": uni[t]["pers"], "persistence_se": uni[t]["pers_se"],
                        "ll": uni[t]["ll"]} for t in TICK}
    Z = np.column_stack([uni[t]["z"] for t in TICK])
    S2 = np.column_stack([uni[t]["s2"] for t in TICK])
    dcc = fit_cdcc(Z)
    a, b = dcc["theta"]
    R = dcc["R"]
    S_ccc = np.corrcoef(Z.T)
    ll_ccc = float(np.sum(ll_corr(np.broadcast_to(S_ccc, (T, N, N)), Z)))
    out["dcc"] = {"a": float(a), "b": float(b), "a_se": float(dcc["se"][0]), "b_se": float(dcc["se"][1]),
                  "a_plus_b": float(a + b), "half_life_days": float(np.log(0.5) / np.log(a + b)),
                  "ll_corr": dcc["ll"], "ll_corr_ccc": ll_ccc, "LR_vs_ccc": 2 * (dcc["ll"] - ll_ccc),
                  "S": dcc["S"].tolist(), "S_iterations": dcc["iterations"],
                  "se_note": "two-step QML sandwich s.e. that ignore first-stage GARCH estimation error"}
    rho = {pair_label(p): R[:, TICK.index(p[0]), TICK.index(p[1])] for p in PAIRS}
    rho_df = pd.DataFrame(rho, index=dates)
    roll = {pair_label(p): d[p[0]].rolling(252).corr(d[p[1]]) for p in PAIRS}
    out["dcc_corr_stats"] = {}
    for k, s in rho_df.items():
        out["dcc_corr_stats"][k] = {"uncond": out["uncond_corr"][k], "mean": float(s.mean()), "sd": float(s.std()),
                                    "min": float(s.min()), "min_date": str(s.idxmin().date()),
                                    "max": float(s.max()), "max_date": str(s.idxmax().date()),
                                    "p05": float(s.quantile(.05)), "p95": float(s.quantile(.95))}
    avg = rho_df.mean(axis=1)
    out["avg_corr"] = {"mean": float(avg.mean()), "min": float(avg.min()), "min_date": str(avg.idxmin().date()),
                       "max": float(avg.max()), "max_date": str(avg.idxmax().date())}

    # ---------------- Q1(c): when do all pairs spike together? ----------------
    # percentile of each pair's correlation within its own history; the "all-pair" spike is the
    # date on which the lowest of the ten percentiles is highest.
    pct = rho_df.rank(pct=True)
    low = pct.min(axis=1)
    spikes = []
    work = low.copy()
    for _ in range(5):  # five separate episodes (at least 120 trading days apart)
        t0 = work.idxmax()
        spikes.append({"date": str(t0.date()), "min_pair_percentile": float(work[t0]),
                       "avg_corr": float(avg[t0]),
                       "pair_corrs": {k: float(rho_df.loc[t0, k]) for k in rho_df.columns}})
        i0 = dates.get_loc(t0)
        work.iloc[max(0, i0 - 120): i0 + 120] = -1
    out["all_pair_spikes"] = spikes
    # market volatility at those dates (GARCH on the market, used again in Q3)
    gm = fit_garch_n(rm)
    for sp in spikes:
        i0 = dates.get_loc(pd.Timestamp(sp["date"]))
        sp["mkt_vol_ann"] = float(np.sqrt(252 * gm["s2"][i0]))
        sp["mkt_vol_ann_max_prev_60d"] = float(np.sqrt(252 * gm["s2"][max(0, i0 - 60): i0 + 1].max()))
        sp["mkt_vol_peak_date_prev_60d"] = str(dates[max(0, i0 - 60) + int(np.argmax(gm["s2"][max(0, i0 - 60): i0 + 1]))].date())

    # ---------------- Q2: minimum-variance portfolios ----------------
    Sig = d[TICK].cov().to_numpy()
    w_static = mvp(Sig)
    D = np.sqrt(S2)
    H_dcc = R * D[:, :, None] * D[:, None, :]
    H_ccc = S_ccc[None] * D[:, :, None] * D[:, None, :]
    W_dcc, W_ccc = mvp(H_dcc), mvp(H_ccc)
    wd = pd.DataFrame(W_dcc, index=dates, columns=TICK)
    wc = pd.DataFrame(W_ccc, index=dates, columns=TICK)

    def wstats(W):
        dev = W - w_static[None]
        turn = np.abs(np.diff(W, axis=0)).sum(axis=1)
        return {"mean": dict(zip(TICK, W.mean(0).tolist())), "sd": dict(zip(TICK, W.std(0).tolist())),
                "min": dict(zip(TICK, W.min(0).tolist())), "max": dict(zip(TICK, W.max(0).tolist())),
                "p05": dict(zip(TICK, np.quantile(W, .05, axis=0).tolist())),
                "p95": dict(zip(TICK, np.quantile(W, .95, axis=0).tolist())),
                "mean_abs_dev_from_static": dict(zip(TICK, np.abs(dev).mean(0).tolist())),
                "mean_abs_dev_avg": float(np.abs(dev).mean()),
                "frac_days_any_dev_gt_10pp": float(np.mean(np.abs(dev).max(1) > 0.10)),
                "frac_days_any_short": float(np.mean(W.min(1) < 0)),
                "turnover_daily_mean": float(turn.mean()), "turnover_annual": float(252 * turn.mean())}

    port = {"static": Rt @ w_static, "ccc": np.sum(W_ccc * Rt, 1), "dcc": np.sum(W_dcc * Rt, 1),
            "equal": Rt.mean(1)}
    out["mvp"] = {"w_static": dict(zip(TICK, w_static.tolist())),
                  "static_vol_ann": float(np.sqrt(252 * w_static @ Sig @ w_static)),
                  "dcc": wstats(W_dcc), "ccc": wstats(W_ccc),
                  "dcc_vs_ccc_mean_abs_diff": float(np.abs(W_dcc - W_ccc).mean()),
                  "realized_vol_ann": {k: float(np.sqrt(252) * v.std()) for k, v in port.items()},
                  "realized_vol_by_period": {}}
    for lo, hi in [("1990", "1999"), ("2000", "2009"), ("2010", "2019"), ("2020", "2026")]:
        m = (dates >= lo) & (dates <= f"{hi}-12-31")
        out["mvp"]["realized_vol_by_period"][f"{lo}-{hi}"] = {k: float(np.sqrt(252) * v[m].std())
                                                              for k, v in port.items()}
    # rebalancing less often: hold the DCC weights fixed between rebalancing dates
    out["mvp"]["dcc_by_rebalance"] = {}
    for lab, h in [("daily", 1), ("weekly", 5), ("monthly", 21)]:
        idx = (np.arange(T) // h) * h
        Wh = W_dcc[idx]
        rp = np.sum(Wh * Rt, 1)
        tu = np.abs(np.diff(Wh, axis=0)).sum(axis=1)
        out["mvp"]["dcc_by_rebalance"][lab] = {"realized_vol_ann": float(np.sqrt(252) * rp.std()),
                                              "turnover_annual": float(252 * tu.mean())}
    out["mvp"]["note"] = ("weights use one-step-ahead forecasts (information through t-1); model "
                          "parameters and the static covariance use the full sample")

    # ---------------- Q3: factor GARCH ----------------
    mu_m, om_m, a_m, b_m = gm["theta"]
    s2m = gm["s2"]
    beta = (Rt * rm[:, None]).sum(0) / (rm**2).sum()      # r_i = beta_i r_m + e_i (no intercept)
    E = Rt - rm[:, None] * beta[None]
    s2e = (E**2).mean(0)                                    # iid N(0, sigma_i^2) residuals
    Hf = beta[None, :, None] * beta[None, None, :] * s2m[:, None, None]
    Hf = Hf + np.eye(N)[None] * s2e[None, None, :]
    df_ = np.sqrt(np.diagonal(Hf, axis1=1, axis2=2))
    Rf = Hf / (df_[:, :, None] * df_[:, None, :])
    rhof_df = pd.DataFrame({pair_label(p): Rf[:, TICK.index(p[0]), TICK.index(p[1])] for p in PAIRS},
                           index=dates)
    Ce = np.corrcoef(E.T)
    out["factor"] = {"market_garch": {"theta": gm["theta"].tolist(), "se": gm["se"].tolist(),
                                      "persistence": gm["pers"], "persistence_se": gm["pers_se"]},
                     "beta": dict(zip(TICK, beta.tolist())),
                     "resid_vol_ann": dict(zip(TICK, np.sqrt(252 * s2e).tolist())),
                     "resid_corr": {pair_label(p): float(Ce[TICK.index(p[0]), TICK.index(p[1])]) for p in PAIRS},
                     "pairs": {}}
    for k in rho_df.columns:
        x, y = rho_df[k], rhof_df[k]
        out["factor"]["pairs"][k] = {"dcc_mean": float(x.mean()), "factor_mean": float(y.mean()),
                                     "dcc_sd": float(x.std()), "factor_sd": float(y.std()),
                                     "factor_min": float(y.min()), "factor_max": float(y.max()),
                                     "corr_of_paths": float(np.corrcoef(x, y)[0, 1]),
                                     "mean_abs_diff": float((x - y).abs().mean())}
    # average across pairs, and episodes
    avgf = rhof_df.mean(axis=1)
    out["factor"]["avg_corr_paths_corr"] = float(np.corrcoef(avg, avgf)[0, 1])
    out["factor"]["episodes"] = {}
    for lab, (lo, hi) in {"1999-2000 tech boom": ("1999-01-01", "2000-12-31"),
                          "2008-09 financial crisis": ("2008-09-01", "2009-06-30"),
                          "2011 US downgrade": ("2011-08-01", "2011-10-31"),
                          "2020 COVID crash": ("2020-02-20", "2020-05-31"),
                          "2017 calm year": ("2017-01-01", "2017-12-31")}.items():
        m = (dates >= lo) & (dates <= hi)
        out["factor"]["episodes"][lab] = {"dcc_avg": float(avg[m].mean()), "factor_avg": float(avgf[m].mean()),
                                          "mkt_vol_ann": float(np.mean(np.sqrt(252 * s2m[m])))}
    # Gaussian log likelihood of the five returns under each model (fit comparison)
    mu_i = np.array([uni[t]["theta"][0] for t in TICK])
    ll_dcc_total = float(sum(uni[t]["ll"] for t in TICK) + dcc["ll"])
    Mf = beta[None] * (mu_m + 0 * rm[:, None])               # E_t r_i = beta_i mu under the factor model
    ef = Rt - Mf
    _, ldf = np.linalg.slogdet(Hf)
    xf = np.linalg.solve(Hf, ef[:, :, None])[:, :, 0]
    ll_f = float(np.sum(-0.5 * (N * np.log(2 * np.pi) + ldf + np.sum(ef * xf, 1))))
    out["loglik_5_stocks"] = {"dcc": ll_dcc_total, "factor_garch": ll_f,
                              "n_params_dcc": 4 * N + 2, "n_params_factor": 4 + 2 * N}

    # ---------------- figures ----------------
    blue, grey = "#257de0", "#9c9c9c"
    yrs = mdates.YearLocator(5)

    # Fig 1: DCC correlations for the ten pairs
    fig, axes = plt.subplots(5, 2, figsize=(10, 11), sharex=True, sharey=True)
    for ax, p in zip(axes.flat, PAIRS):
        k = pair_label(p)
        ax.plot(dates, roll[k], color=grey, lw=0.6, label="rolling 1-year sample correlation")
        ax.plot(dates, rho_df[k], color=blue, lw=0.6, label="cDCC(1,1) conditional correlation")
        ax.axhline(out["uncond_corr"][k], color="k", ls="--", lw=0.7, label="full-sample correlation")
        ax.set_title(k, fontsize=9)
        ax.set_ylim(-0.2, 1.0)
        ax.grid(alpha=0.25)
        ax.xaxis.set_major_locator(yrs)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax.tick_params(labelsize=8)
    axes[0, 0].legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG / "dcc_correlations.png", dpi=200)
    plt.close(fig)

    # Fig 2: average pairwise correlation and market volatility (two panels, one axis each)
    fig, ax = plt.subplots(2, 1, figsize=(10, 5), sharex=True, gridspec_kw={"height_ratios": [3, 2]})
    ax[0].plot(dates, avg, color=blue, lw=0.7)
    for sp in spikes[:3]:
        t0 = pd.Timestamp(sp["date"])
        ax[0].axvline(t0, color="k", lw=0.6, ls=":")
        ax[0].annotate(t0.strftime("%b %Y"), (t0, sp["avg_corr"]), xytext=(4, 4),
                       textcoords="offset points", fontsize=8)
    ax[0].set_ylabel("average of the ten\npairwise correlations", fontsize=9)
    ax[0].set_ylim(0, 0.75)
    ax[0].grid(alpha=0.25)
    ax[1].plot(dates, np.sqrt(252 * s2m), color="#5a5a5a", lw=0.6)
    ax[1].set_ylabel("market volatility\n(GARCH, % a year)", fontsize=9)
    ax[1].grid(alpha=0.25)
    ax[1].xaxis.set_major_locator(yrs)
    ax[1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.tight_layout()
    fig.savefig(FIG / "avg_correlation.png", dpi=200)
    plt.close(fig)

    # Fig 3: MVP weights over time, one panel per stock
    fig, axes = plt.subplots(5, 1, figsize=(10, 10), sharex=True)
    for ax, t in zip(axes, TICK):
        ax.plot(dates, wc[t], color=grey, lw=0.5, label="constant correlation (CCC), GARCH volatilities")
        ax.plot(dates, wd[t], color=COL[t], lw=0.6, label="cDCC(1,1)")
        ax.axhline(w_static[TICK.index(t)], color="k", ls="--", lw=0.8, label="static full-sample MVP")
        ax.axhline(0, color="k", lw=0.4)
        ax.set_ylabel(f"{t} weight", fontsize=9)
        ax.grid(alpha=0.25)
        ax.tick_params(labelsize=8)
    axes[-1].xaxis.set_major_locator(yrs)
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    h, l = axes[0].get_legend_handles_labels()
    h[1] = matplotlib.lines.Line2D([], [], color="k", lw=0.8, label="cDCC(1,1) (colour by stock)")
    fig.legend(h, [x.get_label() if i == 1 else l[i] for i, x in enumerate(h)], loc="upper center",
               ncol=3, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(FIG / "mvp_weights.png", dpi=200)
    plt.close(fig)

    # Fig 4: factor GARCH vs DCC correlations
    fig, axes = plt.subplots(5, 2, figsize=(10, 11), sharex=True, sharey=True)
    for ax, p in zip(axes.flat, PAIRS):
        k = pair_label(p)
        ax.plot(dates, rho_df[k], color=blue, lw=0.5, label="cDCC(1,1)")
        ax.plot(dates, rhof_df[k], color="#f47230", lw=0.6, label="factor GARCH")
        ax.set_title(k, fontsize=9)
        ax.set_ylim(-0.2, 1.0)
        ax.grid(alpha=0.25)
        ax.xaxis.set_major_locator(yrs)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax.tick_params(labelsize=8)
    axes[0, 0].legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG / "factor_vs_dcc.png", dpi=200)
    plt.close(fig)

    def conv(o):
        if isinstance(o, dict):
            return {k: conv(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [conv(v) for v in o]
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        return o
    (OUT / "results.json").write_text(json.dumps(conv(out), indent=1))
    print(json.dumps(conv({k: out[k] for k in ["T", "start", "end", "dcc", "avg_corr"]}), indent=1))


if __name__ == "__main__":
    main()
