---
title: "Problem Set: Prediction"
subtitle: "Linear prediction, shrinkage, factor models and model selection"
author: "Cindy Wang"
---

All results below are produced by the code in `ps05_linear_prediction/` (`part1.py`, `part2.py`,
`build_report.py`). Every number in this document is filled in from the results files of the latest
run. Standard errors are heteroskedasticity-robust (White) unless stated otherwise; returns are in
percent per month.

# Part I — Forecasting aggregate returns with macro predictors

## Data and transformations

**Predictors (X).** FRED-MD, current vintage (last observation 2025-09),
126 monthly series. Each series is transformed with the code in the McCracken–Ng
appendix: 11 level, 19 Δx, 10 log x, 52 Δlog x, 33 Δ²log x, 1 Δ(x/x₋₁−1). The extra steps I take, in order:

1. **Predictive alignment.** Row $t$ pairs $X_t$ with the return in month $t+1$, so every forecast
   uses only information dated $t$ or earlier. The estimation sample has targets
   1959-04 to 2010-12 ($T$ = 621). The out-of-sample
   period has targets 2011-01 to 2025-09 ($T$ = 177): the
   first forecast uses $X$ for December 2010, and no parameter uses any 2011+ data.
2. **Outliers.** Following McCracken and Ng's threshold, values more than 10 interquartile ranges
   from the median are treated as outliers. I clip them to that bound instead of deleting them, using
   medians and IQRs from the estimation sample only, so the rule is causal. This touches
   56 cells in the estimation sample and 86 afterwards
   (66 of them in the COVID months of 2020).
3. **Missing values.** Some series start late. I fill the 988 missing training cells
   with McCracken and Ng's EM algorithm (8 static factors, estimated on the training sample):
   ACOGNO (396), UMCSENTx (227), TWEXAFEGSMTHx (167), ANDENOx (108), VIXCLSx (40), PERMIT (10), PERMITNE (10), PERMITMW (10), PERMITS (10), PERMITW (10). In the evaluation period, the only gaps are at the ragged edge of the vintage
   (8 cells), which I forward-fill.
4. **Standardization.** Each predictor is z-scored with its estimation-sample mean and standard
   deviation. LASSO and PCA are scale-dependent, so this matters, and all coefficients below are per
   one standard deviation of the predictor.

**Target (Y).** Fama-French market excess return (Mkt-RF): the value-weighted return of all CRSP common stocks on NYSE/AMEX/NASDAQ minus the 1-month T-bill rate, in percent. I forecast the *excess* return because the T-bill rate
is itself predictable from the interest-rate block of FRED-MD, and that mechanical predictability is
not what the problem asks about. Over the estimation sample Y has mean 0.46% and
standard deviation 4.48%; over 2011–2025 the mean is 1.07%. As the
footnote suggests, I cross-check against FRED-MD's S&P 500 level: the correlation between the
market return and the log change of the FRED-MD index is 0.67. It is far from 1 because
FRED-MD records the S&P 500 as a *monthly average* of daily closes, so its log change is a smoothed,
partly lagged return (the correlation with the next month's change is still 0.55).
That is also why the index level should not be used as the return series.

> *Caveat on real-time information.* FRED-MD values for month $t$ are mostly published during month
> $t+1$, so a strict real-time exercise would lag $X$ one more month. This affects every model
> equally and does not change the comparisons below.

## 1. Shrinkage: LASSO with 10-fold cross-validation

I fit the LASSO on a grid of 100 penalties, log-spaced from λ<sub>max</sub> (the smallest
λ that sets every coefficient to zero, 0.613) down to 10<sup>−4</sup>·λ<sub>max</sub>,
which is almost OLS. The objective is
$\tfrac{1}{2T}\lVert y-\alpha-X\beta\rVert^2+\lambda\lVert\beta\rVert_1$. The 10 folds are
**contiguous blocks** of months, not shuffled observations: predictors are highly persistent, so
shuffled folds would leak information from neighbouring months into the validation folds.

**Preferred model.** Cross-validated MSE is minimized at λ<sub>max</sub>
(λ = 0.613): the preferred model has **0 non-zero coefficients**.
The CV-optimal forecast is the historical mean of the market excess return. The one-standard-error
rule (0 predictors) and BIC (0) agree. The result is robust. With randomly
shuffled folds, which are more favourable to finding predictability, five different seeds select
0, 5, 0, 4 and 0 predictors, and the best CV $R^2$ is never above 0.10%.

**Which variables come closest?** No predictor survives cross-validation. The order in which
variables enter the LASSO path as λ falls from λ<sub>max</sub> still shows where the
marginal signal is. The first entrants are the change in the **5-year Treasury yield** (GS5, −),
**inflation** (CPI less food, CPIULFSL, −), the **1-year Treasury minus fed funds spread**
(T1YFFM, +), the change in the **6-month T-bill rate** (TB6MS, −), the **3-month T-bill minus fed
funds** spread (TB3SMFFM, +) and the change in the **Baa yield** (BAA, −). At the AIC-preferred
λ (question 4) the active set is: T1YFFM (+), GS5 (−), CPIULFSL (−), TB6MS (−), IPBUSEQ (+), WPSID61 (−), DTCTHFNM (+), HWI (−), EXCAUSx (−), TB3SMFFM (+), BAA (−), CUSR0000SAD (−), UNRATE (+), CES1021000001 (−), USWTRADE (−), BUSINVx (−).

Economically, these are the classic monetary and discount-rate predictors, not real activity:

* *Rising interest rates predict lower returns* (GS5, TB6MS, BAA all enter negatively). This is the
  "relative T-bill rate" effect of Campbell (1987) and the short-rate evidence of Ang and Bekaert
  (2007): tighter money raises discount rates and lowers near-term returns.
* *A steep short end of the yield curve predicts higher returns* (T1YFFM, TB3SMFFM positive),
  matching the term-spread evidence in Fama and French (1989): the slope is high when expected
  business-cycle risk premia are high.
* *Inflation predicts lower returns* (CPIULFSL and PPI components negative), as in Fama and Schwert (1977)
  and Fama's (1981) proxy hypothesis.
* Output, employment and housing hardly enter. The market is forward-looking, so published
  real-activity news is already in prices.

The signs are sensible, but the effects are tiny relative to monthly return noise
(SD ≈ 4.48%). Every attempt to estimate them adds more variance than it removes bias, so
the LASSO sets them all to zero.

![LASSO with 10-fold CV. Panel A: CV MSE with ±1 SE band; the grey line is the CV MSE of the
historical-mean model. Panel B: number of non-zero coefficients. Panel C: coefficient paths for the
largest values of λ, with the first six variables to enter in colour.](part1/q1_lasso_cv.png)

**What happens as λ rises from zero to its maximum (Panel A).** Near λ = 0 the model is
essentially OLS on all predictors (125 non-zero coefficients). Its CV MSE
is 32.11, far above the null model's 20.22 (a CV $R^2$ of
−59%). As λ increases, coefficients shrink and drop out (Panel B), and CV
error falls almost monotonically. There is no interior minimum: at every λ, the variance
removed by more shrinkage outweighs the bias added. The curve flattens over the last order of magnitude of
λ, where the model holds only a handful of predictors and its forecasts barely differ from
the mean. It reaches its minimum exactly at λ<sub>max</sub>. The ±1 SE band is wide throughout,
because fold-level forecast errors are dominated by a few volatile episodes. This is the bias–variance
trade-off in its starkest form: the signal-to-noise ratio is so low that the optimal amount of
shrinkage is total.

## 2. Principal components forecasting

I extract principal components from the standardized estimation-sample $X$, normalize each to unit
variance, and regress $r_{t+1}$ on the first $k$ of them, $k = 1, \dots, 5$. Because the PCs are
orthogonal in sample, the coefficient on a given PC is the same in every column. Only the standard
errors move, slightly, as residual variance falls.

|  | k = 1 | k = 2 | k = 3 | k = 4 | k = 5 |
|:---|---:|---:|---:|---:|---:|
| Intercept | 0.456 | 0.456 | 0.456 | 0.456 | 0.456 |
|  | (2.54) | (2.56) | (2.57) | (2.58) | (2.58) |
| PC1 | −0.207 | −0.207 | −0.207 | −0.207 | −0.207 |
|  | (−0.85) | (−0.89) | (−0.86) | (−0.87) | (−0.87) |
| PC2 |  | −0.637 | −0.637 | −0.637 | −0.637 |
|  |  | (−2.72) | (−2.75) | (−2.85) | (−2.85) |
| PC3 |  |  | 0.387 | 0.387 | 0.387 |
|  |  |  | (1.76) | (1.76) | (1.76) |
| PC4 |  |  |  | −0.398 | −0.398 |
|  |  |  |  | (−1.96) | (−1.95) |
| PC5 |  |  |  |  | −0.083 |
|  |  |  |  |  | (−0.42) |
| R² (%) | 0.21 | 2.23 | 2.98 | 3.77 | 3.80 |
| Adj. R² (%) | 0.05 | 1.92 | 2.51 | 3.14 | 3.02 |
| F-stat | 1.33 | 7.06 | 6.31 | 6.03 | 4.86 |

: Predictive regressions of the next-month market excess return on the first $k$ principal
components of FRED-MD (estimation sample). Coefficients are in % per one-SD move of the component;
White $t$-statistics in parentheses.

To read the components, the table below lists the share of $X$'s variance each component explains,
and the four series most correlated with it (squared correlation in parentheses).

| Component | Share of Var(X) (%) | Highest marginal R² series (sign, R²) |
|:---|---:|:---|
| PC1 | 15.7 | USGOOD (+0.75); PAYEMS (+0.73); IPMANSICS (+0.68); MANEMP (+0.67) |
| PC2 | 6.9 | CUSR0000SAC (+0.64); DNDGRG3M086SBEA (+0.63); CUSR0000SA0L2 (+0.62); CPIAUCSL (+0.61) |
| PC3 | 6.7 | T10YFFM (+0.54); AAAFFM (+0.53); T5YFFM (+0.52); BAAFFM (+0.51) |
| PC4 | 5.7 | GS1 (+0.45); GS5 (+0.44); AAA (+0.43); TB6MS (+0.42) |
| PC5 | 4.4 | T1YFFM (+0.27); TB6SMFFM (+0.27); TB3SMFFM (+0.24); T5YFFM (+0.20) |

: What the principal components measure.

**Interpretation.** The first five PCs summarize 39.4% of the variation in the 126 macro
series. PC1 is a **real-activity** factor (goods-producing employment, payrolls, manufacturing
output). PC2 is an **inflation** factor (consumer and producer prices). PC3 is a **term- and
credit-spread** factor (10-year, 5-year, Aaa and Baa yields minus fed funds). PC4 captures **changes
in interest-rate levels**, and PC5 the **short end of the yield curve**. The forecasting results
mirror the LASSO path:

* The real-activity factor, the dominant source of macro variation, has **no predictive power**
  ($t$ = −0.87; $R^2$ = 0.21% with PC1 alone).
* Inflation (PC2, $t$ = −2.85) and interest-rate levels (PC4, $t$ = −1.95) predict
  *lower* returns, while wider term and credit spreads (PC3, $t$ = 1.76) predict *higher*
  returns.
* With all five PCs, $R^2$ = 3.80% (adjusted 3.02%).

This is the central weakness of principal-components regression: the components are chosen to
explain $X$, not $Y$. The ordering by explained macro variance is unrelated to the ordering by
predictive content, so the most important PC for $X$ is useless for returns, while the useful
information sits in lower-ranked components.

## 3. PhD\*: Partial least squares

PLS builds directions in $X$ that maximize covariance with $Y$: PLS1 is $X$ weighted by each
predictor's univariate covariance with returns, and later directions do the same for deflated $X$.
I regress $r_{t+1}$ on the first $k$ (unit-variance) PLS components. For a single target this OLS
fit reproduces the $k$-component PLS forecast exactly; the code checks this.

|  | k = 1 | k = 2 | k = 3 | k = 4 | k = 5 |
|:---|---:|---:|---:|---:|---:|
| Intercept | 0.456 | 0.456 | 0.456 | 0.456 | 0.456 |
|  | (2.60) | (2.62) | (2.68) | (2.70) | (2.72) |
| PLS1 | −1.024 | −1.024 | −1.024 | −1.024 | −1.024 |
|  | (−4.99) | (−4.98) | (−5.28) | (−5.51) | (−5.56) |
| PLS2 |  | 0.554 | 0.554 | 0.554 | 0.554 |
|  |  | (2.31) | (2.47) | (2.53) | (2.54) |
| PLS3 |  |  | −0.869 | −0.869 | −0.869 |
|  |  |  | (−4.53) | (−4.46) | (−4.52) |
| PLS4 |  |  |  | 0.562 | 0.562 |
|  |  |  |  | (3.04) | (3.04) |
| PLS5 |  |  |  |  | 0.500 |
|  |  |  |  |  | (2.70) |
| R² (%) | 5.22 | 6.75 | 10.52 | 12.09 | 13.34 |
| Adj. R² (%) | 5.07 | 6.45 | 10.08 | 11.52 | 12.63 |
| F-stat | 34.10 | 22.37 | 24.17 | 21.18 | 18.93 |

: Predictive regressions on the first $k$ PLS components (estimation sample). Same conventions as
the PC table.

| Component | Share of Var(X) (%) | Highest marginal R² series (sign, R²) |
|:---|---:|:---|
| PLS1 | 8.7 | TB6MS (+0.41); CP3Mx (+0.40); GS1 (+0.40); ACOGNO (+0.38) |
| PLS2 | 12.5 | IPMANSICS (+0.63); INDPRO (+0.59); CUMFNS (+0.58); USGOOD (+0.56) |
| PLS3 | 3.0 | HWIURATIO (+0.24); UNRATE (−0.17); HWI (+0.14); M2REAL (+0.13) |
| PLS4 | 4.1 | GS1 (+0.24); TB6MS (+0.22); AAA (+0.22); CP3Mx (+0.20) |
| PLS5 | 3.0 | M1SL (+0.14); M2SL (+0.11); CUSR0000SA0L2 (+0.11); DNDGRG3M086SBEA (+0.11) |

: What the PLS components measure.

**Interpretation.** Because it targets $Y$, PLS fits far better in sample. One PLS component gives
$R^2$ = 5.22% ($t$ = −4.99), against 0.21% for one PC. Five components give
13.34% (adjusted 12.63%). PLS1 accounts for only 8.7% of the variance of
$X$. It loads on short-term interest rates and inflation, and its correlations with the PCs are
PC1 0.49, PC2 0.67, PC3 −0.39, PC4 0.34, PC5 0.06. So it is a blend of the inflation and rate factors that the PC regression found
useful, with the coefficient negative: rising rates and inflation predict lower returns.

These in-sample $t$-statistics should not be taken at face value. The PLS regressors are built from
the same $Y$ they are then used to explain, so they are correlated with the regression noise by
construction, and the usual $t$ and $F$ distributions do not apply. The 10-fold CV $R^2$ makes this
plain: −0.18% with one PLS component and −23% with five. Every extra
component fits noise. In the language of Kelly and Pruitt (2013, 2015), PLS is a three-pass
regression filter that uses the target itself as the proxy. That works when the predictive factor is
pervasive in $X$; here the return-relevant signal is weak, and supervision mainly buys overfitting.

## 4. Model selection: AIC, BIC and cross-validation

For a Gaussian linear model with $k$ estimated coefficients (plus an intercept) and residual sum of
squares $\mathrm{RSS}_k$:

$$\mathrm{AIC}_k = T\log(\mathrm{RSS}_k/T) + 2(k+1),\qquad \mathrm{BIC}_k = T\log(\mathrm{RSS}_k/T) + \log(T)\,(k+1).$$

For the LASSO, the degrees of freedom of a given λ equal its number of non-zero
coefficients (Zou, Hastie and Tibshirani, 2007). Both criteria are evaluated along the same
λ path used for cross-validation.

**LASSO.** The three criteria do not agree on sparsity. Cross-validation (**0** non-zero
coefficients) and BIC (**0**) both choose λ<sub>max</sub>, while AIC chooses a much
smaller penalty (λ = 0.183) with **16** non-zero coefficients. AIC's model
raises the in-sample $R^2$ to 6.3%, but its 10-fold CV $R^2$ is negative.

| Criterion | λ | Non-zero coefficients | CV R² (%) | In-sample R² (%) |
|:---|---:|---:|---:|---:|
| 10-fold CV (minimum) | 0.6126 | 0 | 0.00 | 0.00 |
| 10-fold CV (1-SE rule) | 0.6126 | 0 | 0.00 | 0.00 |
| AIC | 0.1828 | 16 | −2.51 | 6.26 |
| BIC | 0.6126 | 0 | 0.00 | 0.00 |

: LASSO models chosen by each criterion. CV $R^2$ is relative to the CV MSE of the historical mean.

**PhD\*: Forward stepwise regression (0 to 50 predictors).** At each step I add the predictor that
lowers the RSS most, given those already included. AIC is minimized at **13 predictors**
(in-sample $R^2$ = 9.3%) and BIC at **3 predictors**
($R^2$ = 4.6%). With all 50 predictors the in-sample $R^2$ reaches 17.6%, all of
it in-sample fit.

![AIC and BIC for forward stepwise regression, relative to the intercept-only model. Lower is
better.](part1/q4_stepwise_ic.png)

| Step | Description | Group | R² after adding (%) |
|:---|:---|:---|---:|
| 1. GS5 | 5-year Treasury yield | Interest & FX rates | 1.87 |
| 2. T1YFFM | 1-year Treasury minus fed funds | Interest & FX rates | 3.48 |
| 3. CPIULFSL | CPI: all items less food | Prices | 4.56 |

: Variables in the BIC-preferred stepwise model, in order of entry.

| Step | Description | Group | R² after adding (%) |
|:---|:---|:---|---:|
| 1. GS5 | 5-year Treasury yield | Interest & FX rates | 1.87 |
| 2. T1YFFM | 1-year Treasury minus fed funds | Interest & FX rates | 3.48 |
| 3. CPIULFSL | CPI: all items less food | Prices | 4.56 |
| 4. DTCTHFNM | Total consumer loans and leases | Money & credit | 5.10 |
| 5. EXCAUSx | CAD per USD | Interest & FX rates | 5.53 |
| 6. HWI | Help-wanted index | Labor market | 5.95 |
| 7. IPBUSEQ | IP: business equipment | Output & income | 6.49 |
| 8. PAYEMS | Nonfarm payrolls | Labor market | 7.18 |
| 9. WPSID61 | PPI: intermediate materials | Prices | 7.55 |
| 10. CUSR0000SA0L2 | CPI: all items less shelter | Prices | 8.11 |
| 11. USFIRE | Employment: financial activities | Labor market | 8.49 |
| 12. IPMAT | IP: materials | Output & income | 8.99 |
| 13. IPFINAL | IP: final products | Output & income | 9.34 |

: Variables in the AIC-preferred stepwise model, in order of entry.

The BIC model — the 5-year yield, the 1-year-minus-fed-funds spread and inflation — is the same
"rates, slope, inflation" trio that heads the LASSO path. The AIC model adds employment and
production series, consumer credit, the Canadian dollar and further price indices. Each of these
adds a little in-sample fit with $t$-statistics around 2.

**PhD\*: Why AIC and BIC disagree, and which to use.** AIC charges 2 per parameter and BIC charges
$\log T \approx$ 6.4. Equivalently, AIC admits a variable whose $|t|$ exceeds about $\sqrt{2}$,
while BIC demands about $\sqrt{\log T} \approx 2.5$. They disagree whenever there are many marginal
predictors with $|t|$ between 1.4 and 2.5, which is exactly the situation with 126 noisy macro
series. AIC targets expected out-of-sample prediction error (it is asymptotically equivalent to
leave-one-out CV) and is not consistent. BIC approximates the posterior probability of each model
and consistently picks a true sparse model. For return *forecasting* I would use **BIC, or an even
heavier penalty**. AIC's correction assumes a single pre-specified model, but we searched greedily
over 126 candidates, so the selected variables' in-sample fit is biased upward by much more than
$2k$. With a signal-to-noise ratio this low, BIC's harsher penalty is the better approximation to
out-of-sample loss. The evidence in question 5 confirms this: the AIC stepwise model loses
−25.0% out of sample, against −3.66% for the BIC model.

## 5. Out-of-sample evaluation (January 2011 onward)

Every model keeps the parameters estimated through December 2010 (coefficients, standardization,
outlier bounds, PCA rotation and PLS weights) and forecasts $r_{t+1}$ from $X_t$ for
2011-01 to 2025-09. Following Kelly and Pruitt (2013) and Campbell
and Thompson (2008), the out-of-sample $R^2$ compares each model with the historical-mean forecast
$\bar r$ (the estimation-sample mean, 0.46%, which uses the same information set):

$$R^2_{OOS} = 1 - \frac{\sum_{t}(r_{t+1}-\hat r_{t+1})^2}{\sum_{t}(r_{t+1}-\bar r)^2}.$$

I also report the version in Gu, Kelly and Xiu (2020), whose benchmark is a forecast of zero, and
the Clark and West (2007) test of equal accuracy against the nested historical-mean model (one-sided
$p$-values). The number of components for (d) and (e) is chosen by 10-fold CV on the estimation
sample: $k$ = 4 for PCs (CV $R^2$ = 1.87%) and $k$ = 1 for PLS
(the least negative CV $R^2$).

| Model | R²oos vs mean (%) | R²oos vs zero (%) | Clark–West t | p-value | SD of forecast (%) | Corr(forecast, realized) |
|:---|---:|---:|---:|---:|---:|---:|
| (a) LASSO, 10-fold CV λ (0 vars) | 0.00 | 4.02 |  |  | 0.00 |  |
| (b) LASSO, AIC λ (16 vars) | −1.91 | 2.18 | 0.05 | 0.481 | 0.61 | 0.011 |
| (c) Forward stepwise, BIC (3 vars) | −3.66 | 0.50 | −0.44 | 0.671 | 0.66 | −0.044 |
| (d) PC regression, CV k = 4 | −0.57 | 3.47 | 0.54 | 0.294 | 0.59 | 0.024 |
| (e) PLS, CV k = 1 | −1.25 | 2.82 | 0.57 | 0.283 | 0.78 | 0.043 |
| Q6: equal-weight combination of (a)–(e) | −0.77 | 3.28 | 0.22 | 0.412 | 0.47 | 0.011 |

: Out-of-sample performance, 2011-01 to 2025-09. The Clark–West
statistic is undefined for (a), whose forecast equals the benchmark.

| Components | PC: CV MSE | PC: CV R² (%) | PLS: CV MSE | PLS: CV R² (%) |
|:---|---:|---:|---:|---:|
| 0 (historical mean) | 20.165 | 0.00 | 20.165 | 0.00 |
| 1 | 20.223 | −0.29 | 20.202 | −0.18 |
| 2 | 20.048 | 0.58 | 20.771 | −3.01 |
| 3 | 20.083 | 0.41 | 23.408 | −16.08 |
| 4 | 19.789 | 1.87 | 24.224 | −20.13 |
| 5 | 19.863 | 1.50 | 24.798 | −22.98 |

: 10-fold CV choice of the number of components for questions 5(d) and 5(e). CV $R^2$ is relative to
the historical mean.

![Panel A: the range of the five model forecasts and their average. Panel B: cumulative
squared-error gain of each model over the historical mean (rising when the model beats the
mean).](part1/q5_oos.png)

**Interpretation.**

* **No model beats the historical mean.** The CV LASSO forecast *is* the historical mean
  ($R^2_{OOS}$ = 0.00%). Every model that uses predictors has a negative $R^2_{OOS}$: LASSO-AIC
  −1.91%, stepwise-BIC −3.66%, PC with $k$ = 4 −0.57%, PLS −1.25%. None comes
  close to significance (Clark–West $p$-values between 0.28 and 0.67). This is the
  Welch and Goyal (2008) result, out of sample, with 126 macro predictors instead of a dozen.
* **Out-of-sample loss grows with model flexibility.** The AIC stepwise model scores −25.0%,
  unpenalized OLS on all predictors −112%, and PLS with five components −28.2% (see the
  table below). The CV-chosen models lose far less because CV, like BIC, chose heavy regularization.
  Dimension reduction holds up best among the predictor-based models: one PC alone gives
  0.83% ($p$ = 0.19), positive but not significant.
* **The losses are episodic (Panel B).** The macro variables move to extreme values in spring 2020.
  The models read the collapse in rates and inflation as bullish, predicted large returns for April
  and May 2020, and gained when the market rebounded. In mid-2022 they forecast high returns again
  just before the August–September sell-off, and gave everything back. Outside these episodes the
  forecasts mostly add noise around the mean.
* **The zero benchmark is easy to beat.** Against zero, every model has a positive $R^2$, including
  the historical mean itself (4.02%). That is because 2011–2025 had an unusually high
  average excess return (1.07% per month). A positive equity premium is the one thing
  these data forecast reliably.

| Model | R²oos vs mean (%) | R²oos vs zero (%) | Clark–West t | p-value | SD of forecast (%) | Corr(forecast, realized) |
|:---|---:|---:|---:|---:|---:|---:|
| Historical mean (benchmark) | 0.00 | 4.02 |  |  | 0.00 |  |
| LASSO, BIC λ (0 vars) | 0.00 | 4.02 |  |  | 0.00 |  |
| LASSO, CV 1-SE λ (0 vars) | 0.00 | 4.02 |  |  | 0.00 |  |
| Forward stepwise, AIC (13 vars) | −24.99 | −19.97 | −1.19 | 0.883 | 1.67 | −0.072 |
| OLS on all 126 predictors | −112.15 | −103.63 | −2.00 | 0.977 | 3.68 | −0.148 |
| PC, k = 1 | 0.83 | 4.82 | 0.88 | 0.189 | 0.27 | 0.086 |
| PLS, k = 1 | −1.25 | 2.82 | 0.57 | 0.283 | 0.78 | 0.043 |
| PC, k = 2 | −1.12 | 2.94 | 0.69 | 0.245 | 0.77 | 0.037 |
| PLS, k = 2 | −5.40 | −1.17 | −0.65 | 0.741 | 0.80 | −0.043 |
| PC, k = 3 | 0.02 | 4.04 | 0.98 | 0.163 | 0.60 | 0.023 |
| PLS, k = 3 | −19.25 | −14.46 | −1.15 | 0.875 | 1.42 | −0.048 |
| PC, k = 4 | −0.57 | 3.47 | 0.54 | 0.294 | 0.59 | 0.024 |
| PLS, k = 4 | −23.59 | −18.62 | −1.04 | 0.850 | 1.69 | −0.053 |
| PC, k = 5 | −0.63 | 3.41 | 0.54 | 0.294 | 0.60 | 0.021 |
| PLS, k = 5 | −28.22 | −23.06 | −1.14 | 0.872 | 1.84 | −0.064 |

: Additional out-of-sample results, for comparison (not part of the combination in question 6).

## 6. PhD\*: Forecast combination

The equal-weighted average of forecasts (a)–(e) has $R^2_{OOS}$ = **−0.77%**
(Clark–West $p$ = 0.41). That is **worse than the best individual model**, the CV LASSO
(the historical mean, 0.00%), and slightly worse than the PC model (−0.57%). It is **better
than 3 of the five** ((b), (c), (e)) and better than the typical model. Its MSE of
18.45 is below the average individual MSE of 18.59; the benchmark MSE is
18.31.

|  | LASSO (AIC) | Stepwise (BIC) | PC (CV) | PLS (CV) |
|:---|---:|---:|---:|---:|
| LASSO (AIC) | 1.00 | 0.66 | 0.58 | 0.77 |
| Stepwise (BIC) | 0.66 | 1.00 | 0.80 | 0.74 |
| PC (CV) | 0.58 | 0.80 | 1.00 | 0.86 |
| PLS (CV) | 0.77 | 0.74 | 0.86 | 1.00 |

: Correlations between the four non-constant model forecasts (the CV LASSO forecast is constant).

**Interpretation.** For squared error, the "ambiguity decomposition" holds exactly:

$$\mathrm{MSE}(\bar f) \;=\; \frac{1}{M}\sum_{m=1}^{M} \mathrm{MSE}(f_m) \;-\; \frac{1}{M}\sum_{m=1}^{M}\frac{1}{T}\sum_{t}\big(f_{m,t}-\bar f_t\big)^2 .$$

Combining always beats the *average* model, by the average disagreement between the forecasts
(0.13 here). That is the variance-reduction side of the bias–variance trade-off: averaging
imperfectly correlated estimation errors shrinks them, and the combination's forecast SD
(0.47%) is below every individual model's. Two things limit the gain here. First, the
forecasts are highly correlated (0.58 to 0.86) because all of them load on the
same rate and inflation signals, so their errors do not diversify. In 2020 and 2022 all four
non-constant models swing together. Second, combining reduces variance but does nothing about the common bias: every model
under-predicted the 2011–2025 bull market.

This matches the forecast-combination literature. Bates and Granger (1969) and Timmermann (2006)
show combinations help when forecast errors are imperfectly correlated. Rapach, Strauss and Zhou
(2010) find that equal-weight combinations of single-predictor forecasts give small but reliably
positive $R^2_{OOS}$ for the equity premium, because averaging acts as strong shrinkage toward the
historical mean. The "forecast combination puzzle" (Stock and Watson, 2004; Smith and Wallis, 2009)
is that equal weights usually beat estimated "optimal" weights, because estimating the weights
reintroduces variance. Here even the equal-weight average is not enough shrinkage: each ingredient
is itself too noisy. Moving the combination halfway toward the historical mean raises $R^2_{OOS}$ to
−0.07%, essentially zero. The lesson: with predictability this weak, the best forecast is one
that barely moves away from the mean.

<div class="pagebreak"></div>

# Part II — The factor structure of stock returns

*Pending the CRSP data.* Part II needs monthly returns for S&P 500 constituents from CRSP, which is
licensed through WRDS and cannot be downloaded from this environment. `fetch_wrds.py` pulls exactly
the required tables. Once its output is in `data/wrds/`, `part2.py` produces every figure and table
for questions 7 and 8, and this section is regenerated.
