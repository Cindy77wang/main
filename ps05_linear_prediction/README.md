# Problem Set: Prediction (linear prediction, shrinkage, factor models)

Solutions to the prediction problem set: forecasting the market return with FRED-MD macro
predictors (Part I) and the factor structure of S&P 500 stock returns (Part II). The write-up is
[`report/ps05_report.pdf`](report/ps05_report.pdf). Every number in it is filled in from the result
files, so re-running the scripts regenerates the whole report.

| File | Purpose |
|---|---|
| `download_public.py` | FRED-MD current vintage and the Fama-French factors (public) |
| `fetch_wrds.py` | CRSP market index, S&P 500 member returns and FF factors from WRDS (run where you have WRDS access) |
| `part1.py` | Questions 1–6: LASSO, PCR, PLS, AIC/BIC/CV, forward stepwise, out-of-sample R², forecast combination |
| `part2.py` | Questions 7–8: PCA of the stock-return panel, scree, factor-number criteria, PCs against Fama-French factors |
| `pslib.py` | FRED-MD transformations, EM imputation, regression and out-of-sample helpers, figure style |
| `build_report.py` | Fills `report/report_template.md` with the results and renders the PDF |

## Reproduce

```bash
uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python numpy pandas scikit-learn statsmodels matplotlib scipy
.venv/bin/python download_public.py
# On a machine with WRDS access (needs `pip install wrds`), then copy wrds/*.csv to data/wrds/:
python fetch_wrds.py --username <wrds_user>
.venv/bin/python part1.py
.venv/bin/python part2.py
.venv/bin/python build_report.py      # needs pandoc and Node with Playwright for the PDF
```

Part I uses the CRSP value-weighted return (`data/wrds/crsp_msi.csv`) when it is present. Otherwise
it falls back to the Fama-French market excess return, which is built from the same CRSP stocks.
CRSP data is licensed through WRDS, and `data/` is git-ignored so that it is never committed.
