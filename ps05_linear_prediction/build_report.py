"""Render report/report_template.md into report/ps05_report.md, .html and .pdf.

Numbers in the template come from output/part*/results.json through {{name}} placeholders,
and tables through {{table:part1/q2_pc}}, so the text always matches the latest run.
Needs pandoc and Node with Playwright (both preinstalled in the cloud container).

Run:  .venv/bin/python build_report.py
"""
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import pslib as L

ROOT = L.ROOT
REPORT = ROOT / "report"


def pct(x, d=2):
    return L.fmt(100 * x, d)


def num(x, d=2):
    return L.fmt(x, d)


def context() -> dict:
    p1 = json.loads((L.OUT / "part1" / "results.json").read_text())
    c: dict[str, str] = {}
    d = p1["data"]
    for k in ["fredmd_vintage_last_obs", "train_first_target", "train_last_target", "test_first_target",
              "test_last_target", "T_train", "T_test", "n_series", "n_clipped_train", "n_clipped_test",
              "n_imputed_train", "n_ffill_test", "y_source", "y_source_short"]:
        c[f"d_{k}"] = str(d[k])
    c["d_y_mean_train"] = num(d["y_mean_train"])
    c["d_y_sd_train"] = num(d["y_sd_train"])
    c["d_y_mean_test"] = num(d["y_mean_test"])
    c["d_y_sd_test"] = num(d["y_sd_test"])
    c["d_corr_sp"] = num(d["corr_mkt_fredmd_sp500"])
    c["d_corr_sp_next"] = num(d["corr_mkt_fredmd_sp500_next"])
    c["d_corr_crsp_ff"] = num(d.get("corr_crsp_ff", float("nan")), 4)
    c["d_corr_crsp_sp"] = num(d.get("corr_crsp_sp500_fredmd", float("nan")))
    c["d_tcodes"] = ", ".join(f"{v} {k}" for k, v in d["tcode_counts"].items())
    c["d_imputed"] = ", ".join(f"{k} ({v})" for k, v in sorted(d["imputed_series"].items(), key=lambda kv: -kv[1]))
    covid = sum(v for k, v in d["clipped_test_months"].items() if k.startswith("2020"))
    c["d_clipped_covid"] = str(covid)
    c["d_crsp"] = "yes" if "corr_crsp_ff" in d else "no"

    la = p1["lasso"]
    for k in ["nnz_cv", "nnz_1se", "nnz_aic", "nnz_bic", "nnz_smallest_lambda"]:
        c[f"l_{k}"] = str(la[k])
    for k in ["lambda_cv", "lambda_1se", "lambda_aic", "lambda_bic", "alpha_max"]:
        c[f"l_{k}"] = num(la[k], 3)
    c["l_cv_mse_null"] = num(la["cv_mse_null"])
    c["l_cv_mse_small"] = num(la["cv_mse_smallest_lambda"])
    c["l_cv_r2_small"] = pct(la["cv_r2_smallest_lambda"], 0)
    c["l_r2_in_aic"] = pct(la["r2_in"]["aic"], 1)
    sh = la["shuffled"]
    c["l_shuf_nnz"] = ", ".join(str(s["nnz"]) for s in sh[:-1]) + " and " + str(sh[-1]["nnz"])
    c["l_shuf_maxr2"] = pct(max(s["cv_r2"] for s in sh), 2)
    sel_aic = list(la["selected_aic"].items())
    c["l_aic_vars"] = ", ".join(f"{k} ({'+' if v > 0 else '−'})" for k, v in sel_aic)

    pc = p1["pc"]
    c["pc_evr"] = ", ".join(pct(v, 1) + "%" for v in pc["evr"])
    c["pc_evr_sum"] = pct(sum(pc["evr"]), 1)
    c["pc_r2_1"], c["pc_r2_5"] = pct(pc["r2"][0]), pct(pc["r2"][4])
    c["pc_adj_5"] = pct(pc["adj_r2"][4])
    for j in range(5):
        c[f"pc_b{j + 1}"] = num(pc["b_last"][4][j + 1], 2)
        c[f"pc_t{j + 1}"] = num(pc["t_last"][4][j + 1], 2)
    pls = p1["pls"]
    c["pls_r2_1"], c["pls_r2_5"] = pct(pls["r2"][0]), pct(pls["r2"][4])
    c["pls_adj_5"] = pct(pls["adj_r2"][4])
    c["pls_b1"], c["pls_t1"] = num(pls["b_last"][0][1], 2), num(pls["t_last"][0][1], 2)
    c["pls_corr_pc"] = ", ".join(f"PC{j + 1} {num(v, 2)}" for j, v in enumerate(pls["corr_pls1_pc"]))
    c["pls_xvar1"] = pct(pls["xvar"][0], 1)
    cvc = p1["cv_components"]
    c["cv_pc_k"], c["cv_pls_k"] = str(cvc["pc_k"]), str(cvc["pls_k"])
    null = cvc["pc"]["0"][0]
    c["cv_pc_r2"] = pct(1 - cvc["pc"][str(cvc["pc_k"])][0] / null)
    c["cv_pls_r2_1"] = pct(1 - cvc["pls"]["1"][0] / null)
    c["cv_pls_r2_5"] = pct(1 - cvc["pls"]["5"][0] / null, 0)

    sw = p1["stepwise"]
    c["sw_k_aic"], c["sw_k_bic"] = str(sw["k_aic"]), str(sw["k_bic"])
    c["sw_r2_aic"], c["sw_r2_bic"], c["sw_r2_50"] = pct(sw["r2_aic"], 1), pct(sw["r2_bic"], 1), pct(sw["r2_50"], 1)
    c["sw_bic_vars"] = ", ".join(sw["order"][:sw["k_bic"]])
    c["sw_aic_vars"] = ", ".join(sw["order"][:sw["k_aic"]])

    o = p1["oos"]
    m = o["models"]
    keys = {"a": "LASSO (CV)", "b": "LASSO (AIC)", "c": "Stepwise (BIC)", "d": "PC (CV)", "e": "PLS (CV)",
            "combo": "Combination"}
    for s, k in keys.items():
        c[f"o_{s}"] = pct(m[k]["r2_mean"])
        c[f"o_{s}_zero"] = pct(m[k]["r2_zero"])
        c[f"o_{s}_p"] = num(m[k]["cw_p"], 2) if m[k]["cw_p"] == m[k]["cw_p"] else "n/a"
        c[f"o_{s}_sd"] = num(m[k]["sd_fc"], 2)
    ex = o["extra"]
    c["o_sw_aic"] = pct(ex["Stepwise (AIC)"]["r2_mean"], 1)
    c["o_ols"] = pct(ex["OLS (all predictors)"]["r2_mean"], 0)
    c["o_pc1"] = pct(ex["PC, k = 1"]["r2_mean"])
    c["o_pc1_p"] = num(ex["PC, k = 1"]["cw_p"], 2)
    c["o_pls5"] = pct(ex["PLS, k = 5"]["r2_mean"], 1)
    c["o_bench_zero"] = pct(o["r2_mean_vs_zero"])
    c["o_bench"] = num(o["bench_mean"])
    best_p = max(v["cw_p"] for k, v in m.items() if v["cw_p"] == v["cw_p"])
    min_p = min(v["cw_p"] for k, v in m.items() if v["cw_p"] == v["cw_p"])
    c["o_min_p"], c["o_max_p"] = num(min_p, 2), num(best_p, 2)
    c["o_ex2020_combo"] = pct(p1["oos_ex2020"]["Combination"])
    cb = p1["combo"]
    c["cb_avg_mse"], c["cb_div"], c["cb_mse"] = num(cb["avg_individual_mse"]), num(cb["diversity"]), num(cb["combo_mse"])
    c["cb_bench_mse"] = num(o["mse_bench"])
    c["cb_half"] = pct(cb["half_shrunk_r2"])
    c["cb_corr_min"], c["cb_corr_max"] = num(cb["fc_corr_min"], 2), num(cb["fc_corr_max"], 2)
    indiv = {k: m[v]["r2_mean"] for k, v in keys.items() if k != "combo"}
    beaten = [k for k, v in indiv.items() if m["Combination"]["r2_mean"] > v]
    c["cb_beats"] = str(len(beaten))
    c["cb_beats_list"] = ", ".join(f"({k})" for k in beaten)
    return c


def render(template: str, ctx: dict) -> str:
    def table(mo):
        return (L.OUT / f"{mo.group(1)}.md").read_text().rstrip("\n")
    text = re.sub(r"\{\{table:([\w/]+)\}\}", table, template)

    def sub(mo):
        key = mo.group(1)
        if key not in ctx:
            raise KeyError(f"unknown placeholder {{{{{key}}}}}")
        return ctx[key]
    text = re.sub(r"\{\{(\w+)\}\}", sub, text)
    return text


def main() -> None:
    import argparse  # noqa: PLC0415

    ap = argparse.ArgumentParser()
    ap.add_argument("--part1-only", action="store_true",
                    help="write report/ps05_part1_answers.pdf with questions 1-6 only")
    args = ap.parse_args()
    ctx = context()
    p2 = L.OUT / "part2" / "results.json"
    tpl = (REPORT / "report_template.md").read_text()
    stem = "ps05_report"
    if args.part1_only:
        stem = "ps05_part1_answers"
        tpl = tpl.split("<!-- PART II -->")[0].replace('<div class="pagebreak"></div>', "").rstrip() + "\n"
        tpl = tpl.replace('subtitle: "Linear prediction, shrinkage, factor models and model selection"',
                          'subtitle: "Part I: questions 1–6"')
    elif p2.exists():
        from build_report_part2 import context_part2  # noqa: PLC0415
        ctx.update(context_part2(json.loads(p2.read_text())))
        tpl = tpl.replace("<!-- PART II -->", "")
    else:
        tpl = tpl.split("<!-- PART II -->")[0] + (REPORT / "part2_pending.md").read_text()
    md = render(tpl, ctx)
    (REPORT / f"{stem}.md").write_text(md)
    html = REPORT / f"{stem}.html"
    subprocess.run(["pandoc", str(REPORT / f"{stem}.md"), "-o", str(html), "--standalone", "--mathml",
                    "--embed-resources", f"--resource-path={L.OUT}:{REPORT}", "--css", str(REPORT / "style.css"),
                    "--metadata", "pagetitle=Problem Set: Prediction"], check=True)
    pdf = REPORT / f"{stem}.pdf"
    js = f"""
const {{ chromium }} = require('playwright');
(async () => {{
  const b = await chromium.launch();
  const p = await b.newPage();
  await p.goto('file://{html}', {{ waitUntil: 'load' }});
  await p.pdf({{ path: '{pdf}', format: 'Letter', printBackground: true,
    margin: {{ top: '0.8in', bottom: '0.8in', left: '0.85in', right: '0.85in' }},
    displayHeaderFooter: true, headerTemplate: '<span></span>',
    footerTemplate: '<div style="font-size:8px;width:100%;text-align:center;color:#666">' +
      '<span class="pageNumber"></span> / <span class="totalPages"></span></div>' }});
  await b.close();
}})();
"""
    subprocess.run(["node", "-e", js], check=True, cwd="/tmp")
    print(f"wrote {pdf}")


if __name__ == "__main__":
    main()
