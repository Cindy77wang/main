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

**Predictors (X).** FRED-MD, current vintage (last observation {{d_fredmd_vintage_last_obs}}),
{{d_n_series}} monthly series. Each series is transformed with the code in the McCracken–Ng
appendix: {{d_tcodes}}. The extra steps I take, in order:

1. **Predictive alignment.** Row $t$ pairs $X_t$ with the return in month $t+1$, so every forecast
   uses only information dated $t$ or earlier. The estimation sample has targets
   {{d_train_first_target}} to {{d_train_last_target}} ($T$ = {{d_T_train}}). The out-of-sample
   period has targets {{d_test_first_target}} to {{d_test_last_target}} ($T$ = {{d_T_test}}): the
   first forecast uses $X$ for December 2010, and no parameter uses any 2011+ data.
2. **Outliers.** Following McCracken and Ng's threshold, values more than 10 interquartile ranges
   from the median are treated as outliers. I clip them to that bound instead of deleting them, using
   medians and IQRs from the estimation sample only, so the rule is causal. This touches
   {{d_n_clipped_train}} cells in the estimation sample and {{d_n_clipped_test}} afterwards
   ({{d_clipped_covid}} of them in the COVID months of 2020).
3. **Missing values.** Some series start late. I fill the {{d_n_imputed_train}} missing training cells
   with McCracken and Ng's EM algorithm (8 static factors, estimated on the training sample):
   {{d_imputed}}. In the evaluation period, the only gaps are at the ragged edge of the vintage
   ({{d_n_ffill_test}} cells), which I forward-fill.
4. **Standardization.** Each predictor is z-scored with its estimation-sample mean and standard
   deviation. LASSO and PCA are scale-dependent, so this matters, and all coefficients below are per
   one standard deviation of the predictor.

**Target (Y).** {{d_y_source}}, in percent. I forecast the *excess* return because the T-bill rate
is itself predictable from the interest-rate block of FRED-MD, and that mechanical predictability is
not what the problem asks about. Over the estimation sample Y has mean {{d_y_mean_train}}% and
standard deviation {{d_y_sd_train}}%; over 2011–2025 the mean is {{d_y_mean_test}}%. As the
footnote suggests, I cross-check against FRED-MD's S&P 500 level: the correlation between the
market return and the log change of the FRED-MD index is {{d_corr_sp}}. It is far from 1 because
FRED-MD records the S&P 500 as a *monthly average* of daily closes, so its log change is a smoothed,
partly lagged return (the correlation with the next month's change is still {{d_corr_sp_next}}).
That is also why the index level should not be used as the return series.

> *Caveat on real-time information.* FRED-MD values for month $t$ are mostly published during month
> $t+1$, so a strict real-time exercise would lag $X$ one more month. This affects every model
> equally and does not change the comparisons below.

## 1. Shrinkage: LASSO with 10-fold cross-validation

I fit the LASSO on a grid of 100 penalties, log-spaced from λ<sub>max</sub> (the smallest
λ that sets every coefficient to zero, {{l_alpha_max}}) down to 10<sup>−4</sup>·λ<sub>max</sub>,
which is almost OLS. The objective is
$\tfrac{1}{2T}\lVert y-\alpha-X\beta\rVert^2+\lambda\lVert\beta\rVert_1$. The 10 folds are
**contiguous blocks** of months, not shuffled observations: predictors are highly persistent, so
shuffled folds would leak information from neighbouring months into the validation folds.

**Preferred model.** Cross-validated MSE is minimized at λ<sub>max</sub>
(λ = {{l_lambda_cv}}): the preferred model has **{{l_nnz_cv}} non-zero coefficients**.
The CV-optimal forecast is the historical mean of the market excess return. The one-standard-error
rule ({{l_nnz_1se}} predictors) and BIC ({{l_nnz_bic}}) agree. The result is robust. With randomly
shuffled folds, which are more favourable to finding predictability, five different seeds select
{{l_shuf_nnz}} predictors, and the best CV $R^2$ is never above {{l_shuf_maxr2}}%.

**Which variables come closest?** No predictor survives cross-validation. The order in which
variables enter the LASSO path as λ falls from λ<sub>max</sub> still shows where the
marginal signal is. The first entrants are the change in the **5-year Treasury yield** (GS5, −),
**inflation** (CPI less food, CPIULFSL, −), the **1-year Treasury minus fed funds spread**
(T1YFFM, +), the change in the **6-month T-bill rate** (TB6MS, −), the **3-month T-bill minus fed
funds** spread (TB3SMFFM, +) and the change in the **Baa yield** (BAA, −). At the AIC-preferred
λ (question 4) the active set is: {{l_aic_vars}}.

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
(SD ≈ {{d_y_sd_train}}%). Every attempt to estimate them adds more variance than it removes bias, so
the LASSO sets them all to zero.

![LASSO with 10-fold CV. Panel A: CV MSE with ±1 SE band; the grey line is the CV MSE of the
historical-mean model. Panel B: number of non-zero coefficients. Panel C: coefficient paths for the
largest values of λ, with the first six variables to enter in colour.](part1/q1_lasso_cv.png)

**What happens as λ rises from zero to its maximum (Panel A).** Near λ = 0 the model is
essentially OLS on all predictors ({{l_nnz_smallest_lambda}} non-zero coefficients). Its CV MSE
is {{l_cv_mse_small}}, far above the null model's {{l_cv_mse_null}} (a CV $R^2$ of
{{l_cv_r2_small}}%). As λ increases, coefficients shrink and drop out (Panel B), and CV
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

{{table:part1/tables/q2_pc}}

: Predictive regressions of the next-month market excess return on the first $k$ principal
components of FRED-MD (estimation sample). Coefficients are in % per one-SD move of the component;
White $t$-statistics in parentheses.

To read the components, the table below lists the share of $X$'s variance each component explains,
and the four series most correlated with it (squared correlation in parentheses).

{{table:part1/tables/q2_pc_interp}}

: What the principal components measure.

**Interpretation.** The first five PCs summarize {{pc_evr_sum}}% of the variation in the 126 macro
series. PC1 is a **real-activity** factor (goods-producing employment, payrolls, manufacturing
output). PC2 is an **inflation** factor (consumer and producer prices). PC3 is a **term- and
credit-spread** factor (10-year, 5-year, Aaa and Baa yields minus fed funds). PC4 captures **changes
in interest-rate levels**, and PC5 the **short end of the yield curve**. The forecasting results
mirror the LASSO path:

* The real-activity factor, the dominant source of macro variation, has **no predictive power**
  ($t$ = {{pc_t1}}; $R^2$ = {{pc_r2_1}}% with PC1 alone).
* Inflation (PC2, $t$ = {{pc_t2}}) and interest-rate levels (PC4, $t$ = {{pc_t4}}) predict
  *lower* returns, while wider term and credit spreads (PC3, $t$ = {{pc_t3}}) predict *higher*
  returns.
* With all five PCs, $R^2$ = {{pc_r2_5}}% (adjusted {{pc_adj_5}}%).

This is the central weakness of principal-components regression: the components are chosen to
explain $X$, not $Y$. The ordering by explained macro variance is unrelated to the ordering by
predictive content, so the most important PC for $X$ is useless for returns, while the useful
information sits in lower-ranked components.

## 3. PhD\*: Partial least squares

PLS builds directions in $X$ that maximize covariance with $Y$: PLS1 is $X$ weighted by each
predictor's univariate covariance with returns, and later directions do the same for deflated $X$.
I regress $r_{t+1}$ on the first $k$ (unit-variance) PLS components. For a single target this OLS
fit reproduces the $k$-component PLS forecast exactly; the code checks this.

{{table:part1/tables/q3_pls}}

: Predictive regressions on the first $k$ PLS components (estimation sample). Same conventions as
the PC table.

{{table:part1/tables/q3_pls_interp}}

: What the PLS components measure.

**Interpretation.** Because it targets $Y$, PLS fits far better in sample. One PLS component gives
$R^2$ = {{pls_r2_1}}% ($t$ = {{pls_t1}}), against {{pc_r2_1}}% for one PC. Five components give
{{pls_r2_5}}% (adjusted {{pls_adj_5}}%). PLS1 accounts for only {{pls_xvar1}}% of the variance of
$X$. It loads on short-term interest rates and inflation, and its correlations with the PCs are
{{pls_corr_pc}}. So it is a blend of the inflation and rate factors that the PC regression found
useful, with the coefficient negative: rising rates and inflation predict lower returns.

These in-sample $t$-statistics should not be taken at face value. The PLS regressors are built from
the same $Y$ they are then used to explain, so they are correlated with the regression noise by
construction, and the usual $t$ and $F$ distributions do not apply. The 10-fold CV $R^2$ makes this
plain: {{cv_pls_r2_1}}% with one PLS component and {{cv_pls_r2_5}}% with five. Every extra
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

**LASSO.** The three criteria do not agree on sparsity. Cross-validation (**{{l_nnz_cv}}** non-zero
coefficients) and BIC (**{{l_nnz_bic}}**) both choose λ<sub>max</sub>, while AIC chooses a much
smaller penalty (λ = {{l_lambda_aic}}) with **{{l_nnz_aic}}** non-zero coefficients. AIC's model
raises the in-sample $R^2$ to {{l_r2_in_aic}}%, but its 10-fold CV $R^2$ is negative.

{{table:part1/tables/q4_lasso_criteria}}

: LASSO models chosen by each criterion. CV $R^2$ is relative to the CV MSE of the historical mean.

**PhD\*: Forward stepwise regression (0 to 50 predictors).** At each step I add the predictor that
lowers the RSS most, given those already included. AIC is minimized at **{{sw_k_aic}} predictors**
(in-sample $R^2$ = {{sw_r2_aic}}%) and BIC at **{{sw_k_bic}} predictors**
($R^2$ = {{sw_r2_bic}}%). With all 50 predictors the in-sample $R^2$ reaches {{sw_r2_50}}%, all of
it in-sample fit.

![AIC and BIC for forward stepwise regression, relative to the intercept-only model. Lower is
better.](part1/q4_stepwise_ic.png)

{{table:part1/tables/q4_stepwise_bic}}

: Variables in the BIC-preferred stepwise model, in order of entry.

{{table:part1/tables/q4_stepwise_aic}}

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
{{o_sw_aic}}% out of sample, against {{o_c}}% for the BIC model.

## 5. Out-of-sample evaluation (January 2011 onward)

Every model keeps the parameters estimated through December 2010 (coefficients, standardization,
outlier bounds, PCA rotation and PLS weights) and forecasts $r_{t+1}$ from $X_t$ for
{{d_test_first_target}} to {{d_test_last_target}}. Following Kelly and Pruitt (2013) and Campbell
and Thompson (2008), the out-of-sample $R^2$ compares each model with the historical-mean forecast
$\bar r$ (the estimation-sample mean, {{o_bench}}%, which uses the same information set):

$$R^2_{OOS} = 1 - \frac{\sum_{t}(r_{t+1}-\hat r_{t+1})^2}{\sum_{t}(r_{t+1}-\bar r)^2}.$$

I also report the version in Gu, Kelly and Xiu (2020), whose benchmark is a forecast of zero, and
the Clark and West (2007) test of equal accuracy against the nested historical-mean model (one-sided
$p$-values). The number of components for (d) and (e) is chosen by 10-fold CV on the estimation
sample: $k$ = {{cv_pc_k}} for PCs (CV $R^2$ = {{cv_pc_r2}}%) and $k$ = {{cv_pls_k}} for PLS
(the least negative CV $R^2$).

{{table:part1/tables/q5_oos}}

: Out-of-sample performance, {{d_test_first_target}} to {{d_test_last_target}}. The Clark–West
statistic is undefined for (a), whose forecast equals the benchmark.

{{table:part1/tables/q5_cv_components}}

: 10-fold CV choice of the number of components for questions 5(d) and 5(e). CV $R^2$ is relative to
the historical mean.

![Panel A: the range of the five model forecasts and their average. Panel B: cumulative
squared-error gain of each model over the historical mean (rising when the model beats the
mean).](part1/q5_oos.png)

**Interpretation.**

* **No model beats the historical mean.** The CV LASSO forecast *is* the historical mean
  ($R^2_{OOS}$ = {{o_a}}%). Every model that uses predictors has a negative $R^2_{OOS}$: LASSO-AIC
  {{o_b}}%, stepwise-BIC {{o_c}}%, PC with $k$ = {{cv_pc_k}} {{o_d}}%, PLS {{o_e}}%. None comes
  close to significance (Clark–West $p$-values between {{o_min_p}} and {{o_max_p}}). This is the
  Welch and Goyal (2008) result, out of sample, with 126 macro predictors instead of a dozen.
* **Out-of-sample loss grows with model flexibility.** The AIC stepwise model scores {{o_sw_aic}}%,
  unpenalized OLS on all predictors {{o_ols}}%, and PLS with five components {{o_pls5}}% (see the
  table below). The CV-chosen models lose far less because CV, like BIC, chose heavy regularization.
  Dimension reduction holds up best among the predictor-based models: one PC alone gives
  {{o_pc1}}% ($p$ = {{o_pc1_p}}), positive but not significant.
* **The losses are episodic (Panel B).** The macro variables move to extreme values in spring 2020.
  The models read the collapse in rates and inflation as bullish, predicted large returns for April
  and May 2020, and gained when the market rebounded. In mid-2022 they forecast high returns again
  just before the August–September sell-off, and gave everything back. Outside these episodes the
  forecasts mostly add noise around the mean.
* **The zero benchmark is easy to beat.** Against zero, every model has a positive $R^2$, including
  the historical mean itself ({{o_bench_zero}}%). That is because 2011–2025 had an unusually high
  average excess return ({{d_y_mean_test}}% per month). A positive equity premium is the one thing
  these data forecast reliably.

{{table:part1/tables/q5_oos_extra}}

: Additional out-of-sample results, for comparison (not part of the combination in question 6).

## 6. PhD\*: Forecast combination

The equal-weighted average of forecasts (a)–(e) has $R^2_{OOS}$ = **{{o_combo}}%**
(Clark–West $p$ = {{o_combo_p}}). That is **worse than the best individual model**, the CV LASSO
(the historical mean, {{o_a}}%), and slightly worse than the PC model ({{o_d}}%). It is **better
than {{cb_beats}} of the five** ({{cb_beats_list}}) and better than the typical model. Its MSE of
{{cb_mse}} is below the average individual MSE of {{cb_avg_mse}}; the benchmark MSE is
{{cb_bench_mse}}.

{{table:part1/tables/q6_fc_corr}}

: Correlations between the four non-constant model forecasts (the CV LASSO forecast is constant).

**Interpretation.** For squared error, the "ambiguity decomposition" holds exactly:

$$\mathrm{MSE}(\bar f) \;=\; \frac{1}{M}\sum_{m=1}^{M} \mathrm{MSE}(f_m) \;-\; \frac{1}{M}\sum_{m=1}^{M}\frac{1}{T}\sum_{t}\big(f_{m,t}-\bar f_t\big)^2 .$$

Combining always beats the *average* model, by the average disagreement between the forecasts
({{cb_div}} here). That is the variance-reduction side of the bias–variance trade-off: averaging
imperfectly correlated estimation errors shrinks them, and the combination's forecast SD
({{o_combo_sd}}%) is below every individual model's. Two things limit the gain here. First, the
forecasts are highly correlated ({{cb_corr_min}} to {{cb_corr_max}}) because all of them load on the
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
{{cb_half}}%, essentially zero. The lesson: with predictability this weak, the best forecast is one
that barely moves away from the mean.

<div class="pagebreak"></div>

<!-- PART II -->
