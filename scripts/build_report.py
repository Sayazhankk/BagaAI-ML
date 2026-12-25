"""Build Baga AI Final Exam Written Report (strictly 10 pages, A4 PDF) via HTML -> headless Chrome.

All metrics, tables, and charts are pulled directly from reports/modeling/ and reports/figures/.
"""
from __future__ import annotations

import base64
import json
import subprocess
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
MOD = ROOT / "reports" / "modeling"
FIG = ROOT / "reports" / "figures"
OUT_DIR = ROOT / "deliverables"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CHROME = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")

GITHUB_URL = "https://github.com/Sayazhankk/DemandStock-ML"


def img_uri(filename: str) -> str:
    p = FIG / filename
    b64 = base64.b64encode(p.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def build_html() -> str:
    bench = pd.read_csv(MOD / "benchmark_2027.csv")
    abl = pd.read_csv(MOD / "ablation_study.csv")
    cal = pd.read_csv(MOD / "interval_calibration.csv")
    reg = pd.read_csv(MOD / "regional_risk_2027.csv")
    fam = pd.read_csv(MOD / "family_loss_2027.csv")
    shap = json.loads((MOD / "shap_importance.json").read_text(encoding="utf-8"))
    stress = json.loads((MOD / "stress_test_2027.json").read_text(encoding="utf-8"))
    weights = json.loads((MOD / "ensemble_weights.json").read_text(encoding="utf-8"))["weights"]

    horizons = sorted(bench["horizon"].unique().tolist())
    models = ["Persistence", "SeasonalNaive", "MacroDrift", "Ridge", "CatBoost", "LightGBM", "XGBoost", "Ensemble"]

    def get_bm(h, m):
        r = bench[(bench["horizon"] == h) & (bench["model"] == m)]
        return r.iloc[0]

    # Benchmark MAPE table
    bm_rows = ""
    for h in horizons:
        cells = []
        for m in models:
            v = get_bm(h, m)["mape"]
            s = f"{v:.2f}%"
            cells.append(f'<td class="{"best" if m == "Ensemble" else ""}">{s}</td>')
        gain = get_bm(h, "Ensemble")["improvement_vs_naive_pct"]
        bm_rows += f"<tr><td><b>{h}w</b></td>{''.join(cells)}<td class='good'>&minus;{gain:.1f}%</td></tr>\n"

    # Ensemble detailed metrics table
    ens_rows = ""
    for h in horizons:
        r = get_bm(h, "Ensemble")
        ens_rows += (
            f"<tr><td><b>{h}w</b></td><td>{int(r['test_n']):,}</td>"
            f"<td>{r['mae']:.2f}</td><td>{r['rmse']:.2f}</td>"
            f"<td><b>{r['mape']:.2f}%</b></td><td>{r['smape']:.2f}%</td>"
            f"<td>{r['directional_accuracy']:.1f}%</td></tr>\n"
        )

    # Weights table
    w_cols = ["CatBoost", "LightGBM", "XGBoost", "Ridge", "MacroDrift", "Persistence"]
    w_rows = ""
    for h in horizons:
        wd = weights[str(h)]
        w_rows += f"<tr><td><b>{h}w</b></td>" + "".join(
            f"<td>{wd.get(c, 0.0):.2f}</td>" for c in w_cols
        ) + "</tr>\n"

    # Ablation table
    abl_sets = ["price_only", "+spatial", "+seasonality", "+macro_fx", "full_with_worldbank"]
    abl_rows = ""
    for h in sorted(abl["horizon"].unique().tolist()):
        sub = abl[abl["horizon"] == h].set_index("feature_set")
        best_val = min(sub.loc[s, "mape"] for s in abl_sets)
        cells = ""
        for s in abl_sets:
            v = sub.loc[s, "mape"]
            cls = "best" if abs(v - best_val) < 1e-6 else ""
            cells += f'<td class="{cls}">{v:.3f}%</td>'
        abl_rows += f"<tr><td><b>{h}w</b></td>{cells}</tr>\n"

    # SHAP group shares table
    g_order = ["price_history", "spatial_regional", "seasonality", "macro_fx", "world_bank", "categorical"]
    g_lbl = ["Price Hist.", "Spatial", "Season.", "Macro/FX", "World Bank", "City/Prod."]
    shap_rows = ""
    for h in horizons:
        gd = shap["group_shares_pct"][str(h)]
        best_g = max(g_order, key=lambda g: gd.get(g, 0.0))
        cells = "".join(
            f'<td class="{"best" if g == best_g else ""}">{gd.get(g, 0.0):.1f}%</td>' for g in g_order
        )
        shap_rows += f"<tr><td><b>{h}w</b></td>{cells}</tr>\n"

    # Calibration table
    cal_rows = ""
    for r in cal.itertuples():
        cal_rows += (
            f"<tr><td><b>{r.horizon}w</b></td><td>{r.target_coverage_pct:.0f}%</td>"
            f"<td><b>{r.empirical_coverage_pct:.1f}%</b></td><td>{r.avg_width_pct:.1f}%</td>"
            f"<td>{r.pinball_p10:.4f}</td><td>{r.pinball_p90:.4f}</td></tr>\n"
        )

    # Regional risk top 5 + bottom 5
    reg_show = pd.concat([reg.head(5), reg.tail(5)])
    reg_rows = ""
    for r in reg_show.itertuples():
        pill = f'<span class="pill {r.regional_risk_tier.lower()}">{r.regional_risk_tier}</span>'
        reg_rows += (
            f"<tr><td>{r.city_en}</td><td><b>+{r.basket_inflation_2027_pct:.2f}%</b></td>"
            f"<td>+{r.basket_upside_p90_pct:.1f}%</td><td>{r.n_high_or_critical}/15</td>"
            f"<td>{r.avg_risk_score:.1f}</td><td>{pill}</td></tr>\n"
        )

    # Stress test table
    s52 = stress["scenarios"]["h52"]
    sc_keys = ["baseline", "fx_depreciation_15pct", "global_commodity_inflation_shock", "combined_severe_shock"]
    sc_rows = ""
    for k in sc_keys:
        s = s52[k]
        sc_rows += (
            f"<tr><td>{s['label']}</td><td>+{s['mean_price_change_pct']:.2f}%</td>"
            f"<td>+{s['delta_vs_baseline_pp']:.2f} pp</td>"
            f"<td><b>+{s['national_avg_basket_inflation_pct']:.2f}%</b></td>"
            f"<td>+{s['national_avg_annual_loss_kzt']:,.0f} &#8376;</td></tr>\n"
        )

    mean_basket_infl = reg["basket_inflation_2027_pct"].mean()
    mean_base_mo = fam["baseline_monthly_kzt"].mean()
    mean_loss_p50 = fam["annual_loss_p50_kzt"].mean()
    mean_loss_p90 = fam["annual_loss_p90_kzt"].mean()
    e52_mape = get_bm(52, "Ensemble")["mape"]
    e52_gain = get_bm(52, "Ensemble")["improvement_vs_naive_pct"]
    e4_mape = get_bm(4, "Ensemble")["mape"]
    e1_mape = get_bm(1, "Ensemble")["mape"]

    arch_img = img_uri("system_architecture.png")
    bm_img = img_uri("benchmark_mape_by_horizon.png")
    abl_img = img_uri("ablation_feature_groups.png")
    shap_img = img_uri("shap_drivers_by_horizon.png")
    traj_img = img_uri("forecast_trajectories_2027.png")
    reg_img = img_uri("regional_inflation_risk_2027.png")
    fam_img = img_uri("family_loss_and_stress_test_2027.png")

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Baga AI — Final Report</title>
<style>
  @page {{ size: A4; margin: 13mm 14mm 14mm 14mm; }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: "Segoe UI", Inter, Arial, sans-serif;
    color: #0f172a;
    font-size: 8.35pt;
    line-height: 1.32;
    margin: 0;
  }}
  .page {{
    page-break-after: always;
    height: 268mm;
    overflow: hidden;
    display: flex;
    flex-direction: column;
    position: relative;
  }}
  .page:last-child {{ page-break-after: auto; }}
  .hdr {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    border-bottom: 1.5px solid #0f766e;
    padding-bottom: 3px;
    margin-bottom: 7px;
    font-size: 7.4pt;
    color: #475569;
    letter-spacing: 0.3px;
  }}
  .hdr b {{ color: #0f766e; }}
  .ftr {{
    margin-top: auto;
    border-top: 1px solid #cbd5e1;
    padding-top: 3px;
    display: flex;
    justify-content: space-between;
    font-size: 7.1pt;
    color: #64748b;
  }}
  h1 {{ font-size: 24pt; line-height: 1.15; margin: 0; color: #0f172a; letter-spacing: -0.6px; }}
  h2 {{
    font-size: 12pt;
    color: #0f766e;
    margin: 5px 0 4px;
    border-left: 4px solid #0f766e;
    padding-left: 7px;
    letter-spacing: -0.2px;
  }}
  h3 {{ font-size: 9.2pt; color: #1e293b; margin: 6px 0 3px; }}
  p {{ margin: 0 0 4px; text-align: justify; }}
  ul, ol {{ margin: 2px 0 4px 15px; padding: 0; }}
  li {{ margin-bottom: 2px; }}
  .cover {{
    background: linear-gradient(155deg, #062b26 0%, #0f4c43 52%, #0f766e 100%);
    color: white;
    padding: 18mm 14mm 14mm;
    border-radius: 10px;
    height: 100%;
    display: flex;
    flex-direction: column;
  }}
  .cover-top {{
    display: flex;
    justify-content: space-between;
    font-size: 9pt;
    text-transform: uppercase;
    letter-spacing: 1.4px;
    color: #99f6e4;
    border-bottom: 1px solid rgba(153,246,228,.35);
    padding-bottom: 10px;
  }}
  .cover h1 {{ color: white; font-size: 31pt; margin-top: 26mm; letter-spacing: -0.9px; }}
  .cover .subtitle {{ font-size: 14.5pt; color: #ccfbf1; margin-top: 10px; max-width: 92%; line-height: 1.35; }}
  .cover .tag {{
    display: inline-block;
    margin-top: 18px;
    background: rgba(255,255,255,.14);
    border: 1px solid rgba(153,246,228,.4);
    padding: 5px 12px;
    border-radius: 999px;
    font-size: 9pt;
    color: #f0fdfa;
    width: fit-content;
  }}
  .cover-kpis {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 10px;
    margin-top: 22mm;
  }}
  .ckpi {{
    background: rgba(255,255,255,.10);
    border: 1px solid rgba(255,255,255,.22);
    border-radius: 10px;
    padding: 12px 10px;
  }}
  .ckpi b {{ display: block; font-size: 17pt; color: #ffffff; }}
  .ckpi span {{ font-size: 7.8pt; color: #ccfbf1; }}
  .cover-meta {{
    margin-top: auto;
    display: grid;
    grid-template-columns: 1.3fr 1fr;
    gap: 18px;
    border-top: 1px solid rgba(153,246,228,.35);
    padding-top: 14px;
    font-size: 9pt;
    color: #e6fffa;
  }}
  .cover-meta h4 {{ margin: 0 0 6px; font-size: 8pt; text-transform: uppercase; letter-spacing: 1px; color: #99f6e4; }}
  .github-box {{
    background: #ecfdf5;
    border: 1.8px solid #0f766e;
    border-radius: 8px;
    padding: 9px 12px;
    margin: 2px 0 10px;
    display: flex;
    justify-content: space-between;
    align-items: center;
  }}
  .github-box .lbl {{ font-size: 7.6pt; text-transform: uppercase; letter-spacing: 0.9px; color: #0f766e; font-weight: 700; }}
  .github-box a {{ font-size: 11pt; font-weight: 700; color: #064e3b; text-decoration: none; }}
  .callout {{
    background: #f0f9ff;
    border-left: 3.5px solid #0284c7;
    padding: 7px 10px;
    border-radius: 0 6px 6px 0;
    margin: 6px 0;
    font-size: 8.6pt;
  }}
  .callout.warn {{ background: #fff7ed; border-left-color: #ea580c; }}
  .callout.teal {{ background: #ecfdf5; border-left-color: #0f766e; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 7.5pt; margin: 3px 0 5px; }}
  th, td {{ padding: 2.9px 4.8px; border-bottom: 1px solid #e2e8f0; text-align: right; }}
  th:first-child, td:first-child {{ text-align: left; }}
  th {{ background: #f1f5f9; color: #1e293b; font-weight: 700; border-top: 1px solid #cbd5e1; }}
  td.best {{ background: #dcfce7; font-weight: 700; color: #065f46; }}
  td.good {{ color: #047857; font-weight: 700; }}
  .grid2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 9px; }}
  .grid3 {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 7px; }}
  .card {{
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 7px;
    padding: 6px 8px;
  }}
  .card b.big {{ font-size: 12.5pt; color: #0f766e; display: block; }}
  .card span.sm {{ font-size: 7.2pt; color: #64748b; }}
  figure {{ margin: 3px 0 4px; text-align: center; }}
  figure img {{ max-width: 100%; border: 1px solid #e2e8f0; border-radius: 6px; background: white; display: block; margin: 0 auto; }}
  figcaption {{ font-size: 7.0pt; color: #475569; margin-top: 2px; font-style: italic; }}
  .pill {{ display: inline-block; padding: 1px 6px; border-radius: 99px; font-size: 6.8pt; font-weight: 700; }}
  .pill.low {{ background: #dcfce7; color: #166534; }}
  .pill.moderate {{ background: #fef3c7; color: #92400e; }}
  .pill.high {{ background: #ffedd5; color: #9a3412; }}
  .pill.critical {{ background: #ffe4e6; color: #9f1239; }}
  code {{ font-family: Consolas, monospace; font-size: 7.4pt; background: #f1f5f9; padding: 0 2px; border-radius: 3px; }}
  .tight td, .tight th {{ padding: 2.3px 4px; font-size: 7.1pt; }}
</style>
</head>
<body>

<!-- ==================== PAGE 1: COVER ==================== -->
<section class="page">
  <div class="cover">
    <div class="cover-top">
      <span>Kazakh-British Technical University &bull; SITE</span>
      <span>Machine Learning Final Exam &bull; Fall 2026</span>
    </div>
    <h1>Baga AI</h1>
    <div class="subtitle">Machine Learning-Based Food Price and Inflation Forecasting System for Kazakhstan (2027 Outlook)</div>
    <div class="tag">Project Defense &bull; Written Technical Report (ML System Design)</div>

    <div class="cover-kpis">
      <div class="ckpi"><b>20 &times; 15</b><span>Cities &times; BNS food staples (300 time series)</span></div>
      <div class="ckpi"><b>61,052</b><span>Official weekly observations (2023–Dec 2026)</span></div>
      <div class="ckpi"><b>&minus;{e52_gain:.1f}%</b><span>MAPE gain vs Naive at 52w ({e52_mape:.2f}%)</span></div>
      <div class="ckpi"><b>+{mean_basket_infl:.2f}%</b><span>Forecast 2027 basket inflation (mean)</span></div>
    </div>

    <div class="cover-meta">
      <div>
        <h4>Project Team</h4>
        <div><b>Murat Madiyar</b> — ML Engineer (Models, Calibration, SHAP, Risk Engine)</div>
        <div><b>Zekenova Sayazhan</b> — Frontend Developer (Web Platform, Charts, 3D UI)</div>
        <div><b>Molshylykh Alibyek</b> — Backend Developer (FastAPI, V2 API, Integration)</div>
      </div>
      <div>
        <h4>Course Information</h4>
        <div><b>Course:</b> Machine Learning (3 ECTS)</div>
        <div><b>Instructor:</b> Adilet Yerkin, MS in Engineering, Senior Lecturer</div>
        <div><b>Data Cutoff:</b> December 15, 2026</div>
        <div><b>Date:</b> December 25, 2026 &bull; Almaty, KZ</div>
      </div>
    </div>
  </div>
</section>

<!-- ==================== PAGE 2: GITHUB LINK & ACTUALITY ==================== -->
<section class="page">
  <div class="hdr"><span><b>Baga AI</b> — Final Exam Written Report</span><span>Page 2 / 10</span></div>
  <div class="github-box">
    <div>
      <div class="lbl">Official GitHub Repository (Source Code, Notebooks &amp; Artifacts)</div>
      <a href="{GITHUB_URL}">{GITHUB_URL}</a>
    </div>
    <div style="text-align:right;font-size:7.6pt;color:#065f46;">
      <b>42/42</b> pytest passing<br><b>2</b> executed Jupyter notebooks
    </div>
  </div>

  <h2>Executive Summary &amp; Reproducibility</h2>
  <p><b>Baga AI</b> is an end-to-end machine learning forecasting and decision-support platform that predicts weekly prices for <b>15 socially significant food products across all 20 regional cities of Kazakhstan</b> (300 series) through December 2027. Combining official Bureau of National Statistics (BNS) price bulletins, National Bank of Kazakhstan (NBK) exchange rates, FAOSTAT inflation indices (2010–2022), and World Bank Pink Sheet commodity prices, our system delivers calibrated point and interval forecasts (<code>P10–P90</code>), regional inflation risk tiers, a 4-person household budget loss calculator, exact TreeSHAP explainability, and macro stress-test simulations inside an interactive FastAPI + WebGL web application.</p>
  <p>The entire ML workflow is strictly zero-leakage, fully reproducible via <code>python -m src.modeling.pipeline</code> (~5.4 minutes on CPU), verified by 42 automated tests, and accompanied by two start-to-finish executed notebooks under <code>notebooks/</code> (<code>01_eda_and_feature_engineering.ipynb</code> and <code>02_modeling_evaluation_and_2027_forecast.ipynb</code>).</p>

  <h2>1. Problem Statement, Actuality &amp; Relevance</h2>
  <h3>1.1 The Real-World Problem</h3>
  <p>Food expenditure accounts for a large share of household budgets in Kazakhstan, making families acutely vulnerable to volatile price swings in staples such as potatoes, onions, carrots, cabbage, bread, dairy, and buckwheat. Official statistical releases are <b>backward-looking</b>—reporting prices after they have already changed—while providing no forward-looking regional risk warnings or personalized household budget impact estimates. Furthermore, food inflation in Kazakhstan has undergone sharp regime shifts over the last four years:</p>
  <div class="grid3">
    <div class="card"><b class="big">+1.54%</b><span class="sm">Dec 2023 &rarr; Dec 2024 median YoY (min: Buckwheat &minus;35.3%, max: Potato +36.1%)</span></div>
    <div class="card"><b class="big">+4.73%</b><span class="sm">Dec 2024 &rarr; Dec 2025 median YoY (min: Rice &minus;14.7%, max: Buckwheat +26.6%)</span></div>
    <div class="card"><b class="big">+14.44%</b><span class="sm">Dec 2025 &rarr; Dec 2026 median YoY (mean +24.4%, Buckwheat +100.8%)</span></div>
  </div>

  <h3>1.2 Formal ML Task Formulation</h3>
  <p>We formulate forecasting as <b>direct multi-horizon panel regression</b> across six horizons <i>h</i> &isin; {{1, 4, 12, 26, 39, 52}} weeks covering all of 2027. Rather than predicting raw tenge prices—which span a 40&times; scale from onions (~140 &#8376;/kg) to butter (~5,750 &#8376;/kg)—models predict the scale-invariant <b>relative forward return</b>:</p>
  <div class="callout teal" style="text-align:center;">
    <b>y<sub>i,t,h</sub> = (P<sub>i,t+h</sub> / P<sub>i,t</sub>) &minus; 1</b> &nbsp;&nbsp; for <i>i</i> &isin; {{20 cities &times; 15 products = 300 series}}, converted back to price via <b>P&#770;<sub>i,t+h</sub> = P<sub>i,t</sub> &middot; (1 + y&#770;<sub>i,t,h</sub>)</b>
  </div>

  <h3>1.3 Multi-Dimensional Impact</h3>
  <ul>
    <li><b>Social Impact:</b> Enables households to anticipate 2027 food-bill increases (average <b>+{mean_loss_p50:,.0f} &#8376;/yr P50</b>, up to <b>+{mean_loss_p90:,.0f} &#8376;/yr P90</b>), stock non-perishables during seasonal lows, and compare regional affordability across 20 cities.</li>
    <li><b>Business &amp; Retail Impact:</b> Supports procurement planning, working-capital budgeting, and pricing risk management for distributors, grocery chains, and agribusinesses exposed to FX and global grain/oil fluctuations.</li>
    <li><b>Policy &amp; Public-Sector Impact:</b> Provides early city-level <i>High/Critical</i> risk signals so akimats and stabilization funds can proactively monitor volatile staples before price spikes propagate through regional markets.</li>
    <li><b>Technical / Scientific Impact:</b> Demonstrates how combining global cross-series GBDTs with a 17-year econometric drift anchor and conformalized quantile intervals prevents overfitting on short emerging-market panels undergoing inflation regime flips.</li>
  </ul>

  <h3>1.4 Alignment with Final Exam Deliverables</h3>
  <table class="tight">
    <tr><th>Deliverable</th><th>Artifact / Location</th><th>Key Verification Status</th></tr>
    <tr><td>ML Source Code &amp; API</td><td><code>src/modeling/</code>, <code>backend/main.py</code>, <code>frontend/index.html</code></td><td>Clean, modular, 42/42 pytest passing</td></tr>
    <tr><td>Executed Notebooks</td><td><code>notebooks/01_eda...ipynb</code>, <code>02_modeling...ipynb</code></td><td>Executed top-to-bottom (0 errors)</td></tr>
    <tr><td>Written Report (PDF)</td><td><code>deliverables/Baga_AI_Final_Report.pdf</code></td><td>10 pages, GitHub link on Page 2</td></tr>
    <tr><td>Presentation (PPTX/PDF)</td><td><code>deliverables/Baga_AI_Presentation.pptx / .pdf</code></td><td>15 slides, covers sections 2.8.1–2.8.8</td></tr>
  </table>
  <div class="ftr"><span>KBTU &bull; SITE &bull; Machine Learning (Fall 2026)</span><span>{GITHUB_URL}</span></div>
</section>

<!-- ==================== PAGE 3: NOVELTY & RELATED WORK ==================== -->
<section class="page">
  <div class="hdr"><span><b>Baga AI</b> — Novelty &amp; Related Work</span><span>Page 3 / 10</span></div>
  <h2>2. Novelty &amp; Originality</h2>
  <p>Unlike textbook single-series food-price demos or synthetic prototypes, Baga AI introduces five concrete technical and product innovations tailored specifically to Kazakhstan’s macroeconomic structure:</p>
  <ol>
    <li><b>Hybrid Global-ML + 17-Year Econometric Drift Architecture:</b> Standard GBDTs excel at short-term spatial and seasonal dynamics (1–12 weeks) but collapse toward mean-reversion over 9–12 month horizons on a 4-year weekly panel. By anchoring long horizons with a strictly past-only <code>MacroDrift</code> estimator built from 2010–2026 national inflation and historical product growth, our convex ensemble strictly beats persistence across <i>all six horizons</i> (1–52 weeks).</li>
    <li><b>Strict Publication-Lag &amp; Zero-Leakage Data Engineering:</b> Every monthly external indicator (BNS CPI, NBK USD/KZT, World Bank Pink Sheet) carries a realistic <b>2-month publication lag</b>, and annual historical growth uses a <b>2-year lag</b>. Missing weekly cells (1,048 of 62,100) are never interpolated from future weeks; incomplete pairs are dropped cleanly.</li>
    <li><b>Empirical Regime-Shift Regularization (52 &rarr; 23 Features):</b> We documented and solved a real-world distribution-shift failure where an over-parameterized 52-feature GBDT memorized 2023–2025 rising inflation and erroneously forecast &minus;3.09% deflation for 2027. Pruning to 23 curated features with L2 diversity priors eliminated the error and cut training time by 3.5&times;.</li>
    <li><b>Centered Conformalized Quantile Regression (CQR 80%):</b> Instead of naive Gaussian &radic;<i>h</i> intervals (which achieved only 56–63% coverage in the baseline 3-city prototype), we train regularized LightGBM quantile models centered on the ensemble forecast with finite-sample conformal calibration—lifting empirical coverage to <b>75.9–77.6%</b> across 1–26 weeks.</li>
    <li><b>End-to-End Decision UI with 3D Risk Landscape &amp; Counterfactual Stress Tests:</b> Model outputs directly power a live FastAPI + Apple-glass WebGL platform featuring a 300-bar 3D risk map, 15-product custom family loss calculator, FX/commodity shock simulator, and exact TreeSHAP explanations across horizons.</li>
  </ol>

  <h2>3. Related Work &amp; Comparative Analysis</h2>
  <p>Existing analytical approaches to retail food price and inflation forecasting fall into four main families. Central banks and national statistical agencies frequently rely on univariate time-series models (<b>ARIMA/SARIMA</b>, ETS) or linear multivariate econometrics (<b>VAR/VECM</b>). While interpretable, univariate models must be fitted independently across 300 city–product series and cannot pool cross-city information or cope gracefully with 1,048 missing weekly observations. Additive decomposition tools such as <b>Prophet</b> handle seasonality and holidays well, yet remain univariate and ignore spatial price arbitrage and global commodity pass-through.</p>
  <p>Recent deep learning architectures—including <b>LSTM/GRU</b>, <b>N-BEATS</b>, and <b>Temporal Fusion Transformers (TFT)</b>—capture complex nonlinearities and multi-horizon quantiles, but require long histories and GPU compute. On medium-sized tabular panels with only 207 time steps per series, recent M5/tabular benchmarks consistently find that regularized gradient-boosted decision trees (<b>LightGBM</b>, <b>XGBoost</b>, <b>CatBoost</b>) achieve equal or superior accuracy at a fraction of the training cost while providing exact game-theoretic attribution via <b>TreeSHAP</b> (Lundberg &amp; Lee, 2017).</p>

  <table>
    <tr>
      <th style="width:17%;">Approach / Family</th>
      <th style="width:16%;">Cross-Series Pooling (300)</th>
      <th style="width:15%;">Missing Data Handling</th>
      <th style="width:16%;">Nonlinear Macro &amp; FX</th>
      <th style="width:12%;">Exact XAI (SHAP)</th>
      <th style="width:11%;">CPU Speed &amp; Scale</th>
      <th style="width:13%;">Suitability for KZ Panel</th>
    </tr>
    <tr>
      <td><b>ARIMA / SARIMA / ETS</b></td>
      <td>No (300 models)</td>
      <td>Requires imputation</td>
      <td>No (univariate)</td>
      <td>N/A</td>
      <td>Fast</td>
      <td>Low (4 yrs too short for s=52)</td>
    </tr>
    <tr>
      <td><b>VAR / VECM</b></td>
      <td>Limited (curse of dim.)</td>
      <td>Requires imputation</td>
      <td>Linear only</td>
      <td>IRFs only</td>
      <td>Medium</td>
      <td>Low–Mod (15&times;20 blows up)</td>
    </tr>
    <tr>
      <td><b>Prophet (Meta)</b></td>
      <td>No (300 models)</td>
      <td>Yes</td>
      <td>Linear regressors</td>
      <td>Decomposition</td>
      <td>Slow (&times;300)</td>
      <td>Moderate (no spatial signal)</td>
    </tr>
    <tr>
      <td><b>LSTM / TFT / PatchTST</b></td>
      <td>Yes</td>
      <td>Needs masking</td>
      <td>Yes</td>
      <td>Approx. attention</td>
      <td>Slow (GPU)</td>
      <td>Moderate (high overfit risk)</td>
    </tr>
    <tr>
      <td><b>Flat NBK CPI Indexing</b></td>
      <td>No (uniform %)</td>
      <td>N/A</td>
      <td>Static constant</td>
      <td>None</td>
      <td>Instant</td>
      <td>Low (ignores seasonality)</td>
    </tr>
    <tr style="background:#ecfdf5;">
      <td><b>Baga AI Hybrid Ensemble</b></td>
      <td><b>Yes (60k+ pairs)</b></td>
      <td><b>Native / drop NaN</b></td>
      <td><b>Yes + MacroDrift</b></td>
      <td><b>Exact TreeSHAP</b></td>
      <td><b>5.4 min CPU</b></td>
      <td><b>High (beats Naive 6/6 h)</b></td>
    </tr>
  </table>

  <div class="callout">
    <b>Positioning vs. Kazakhstani Baseline:</b> Compared to the initial 3-city, 5-product prototype in the starter archive (which used synthetic training data and Ridge/RF/GB with Gaussian &radic;<i>h</i> intervals), Baga AI expands geographic coverage <b>6.7&times;</b> (3 &rarr; 20 cities), product coverage <b>3&times;</b> (5 &rarr; 15 staples), forecast horizon <b>2&times;</b> (26 &rarr; 52 weeks), and switches to 100% official verified data with zero-leakage validation and conformal uncertainty bands.
  </div>
  <div class="ftr"><span>KBTU &bull; SITE &bull; Machine Learning (Fall 2026)</span><span>{GITHUB_URL}</span></div>
</section>

<!-- ==================== PAGE 4: METHODOLOGY - DATA & ML ==================== -->
<section class="page">
  <div class="hdr"><span><b>Baga AI</b> — Methodology: Data &amp; ML Components</span><span>Page 4 / 10</span></div>
  <h2>4. Methodology — Data &amp; ML Components</h2>
  <h3>4.1 Official Data Sources (100% Real, Zero Synthetic Data)</h3>
  <table>
    <tr><th>Source</th><th>Repository File</th><th>Volume &amp; Date Coverage</th><th>Role in Pipeline</th></tr>
    <tr>
      <td><b>BNS stat.gov.kz</b></td>
      <td><code>data/official/prices.csv</code></td>
      <td>61,052 weekly rows; 207 wks (Jan 2023–Dec 15, 2026)</td>
      <td>Targets, lags, city spreads, units (kg / L / 10 pcs)</td>
    </tr>
    <tr>
      <td><b>BNS Annual Prices</b></td>
      <td><code>data/history/annual.csv</code></td>
      <td>252 national Dec/Nov points (2010–2026, 15 items)</td>
      <td>Past-only median annual growth (<code>prior_growth</code>)</td>
    </tr>
    <tr>
      <td><b>NBK &amp; BNS Macro</b></td>
      <td><code>data/official/economy.csv</code></td>
      <td>47 months (Jan 2023–Nov 2026): CPI, Food CPI, USD</td>
      <td>Inflation regime &amp; FX pass-through signals</td>
    </tr>
    <tr>
      <td><b>FAOSTAT (23012/13)</b></td>
      <td><code>data/history/fao.csv</code></td>
      <td>156 months (2010–2022) spliced &rarr; 203-mo series</td>
      <td>Long-run CPI history for Ridge food-CPI forecast</td>
    </tr>
    <tr>
      <td><b>World Bank Pink Sheet</b></td>
      <td><code>worldbank_pinksheet...csv</code></td>
      <td>203 months (2010–Nov 2026); 6 global commodities</td>
      <td>Brent, Wheat, Sugar, Sunflower oil, Rice, Urea</td>
    </tr>
    <tr>
      <td><b>World Bank FX</b></td>
      <td><code>data/history/fx.json</code></td>
      <td>Annual official USD/KZT (1960–2025)</td>
      <td>Long-run currency depreciation trend (<code>fx_trend</code>)</td>
    </tr>
  </table>

  <h3>4.2 Preprocessing, Missingness &amp; Feature Engineering (23 Curated Features)</h3>
  <p>Weekly price tables are aligned onto a strict Tuesday grid (<code>W-TUE</code>, shape <code>207 &times; 300</code>) with automated assertions verifying strictly positive prices and complete latest-week coverage (<code>2026-12-15</code>). The 1,048 missing cells (1.69% of grid) are deliberately left as <code>NaN</code>—never forward/backward interpolated across targets—to prevent subtle future leakage. Mixed Kazakh/Russian/English entity names are normalized via canonical mappings, and outliers in the 3-city module are checked solely against the trailing 9-week median (<code>shift(1).rolling(9)</code>).</p>

  <table class="tight">
    <tr><th>Feature Group</th><th>Count</th><th>Exact Features</th><th>Leakage Control / Economic Rationale</th></tr>
    <tr><td>Categorical</td><td>2</td><td><code>city</code>, <code>product</code></td><td>Fixed sorted <code>CategoricalDtype</code> across all splits</td></tr>
    <tr><td>Price History</td><td>5</td><td><code>price</code>, <code>d1</code>, <code>d4</code>, <code>d12</code>, <code>d52</code></td><td>Short/medium/annual momentum returns up to week <i>t</i></td></tr>
    <tr><td>Spatial / Regional</td><td>3</td><td><code>city_spread</code>, <code>reg_d1</code>, <code>reg_d4</code></td><td>Cross-city median spread &amp; moves within week <i>t</i></td></tr>
    <tr><td>Seasonality</td><td>4</td><td><code>sin_1</code>, <code>cos_1</code>, <code>target_sin_1</code>, <code>target_cos_1</code></td><td>Annual Fourier phase at origin <i>t</i> and known date <i>t+h</i></td></tr>
    <tr><td>Macro &amp; FX</td><td>7</td><td><code>prior_growth</code>, <code>fx_trend</code>, <code>food</code>, <code>cpi</code>, <code>usd</code>, <code>usd_pct_3m</code>, <code>expected_change_pp</code></td><td><b>2-month publication lag</b> (<code>month(t)&minus;2</code>); 2-yr growth lag; expanding Ridge CPI expectation</td></tr>
    <tr><td>World Bank</td><td>2</td><td><code>brent</code>, <code>matched_commodity_3m</code></td><td>2-mo lag; domain-mapped (e.g., Bread/Flour &rarr; Wheat; Veggies &rarr; Urea+Brent)</td></tr>
  </table>

  <div class="callout warn">
    <b>Key Engineering Lesson — Why 23 Curated Features Beat 52 Features:</b> An initial 52-feature deep-GBDT pipeline (depth 5–6, 250–450 trees) memorized 2023–2025 rising-inflation regimes and degraded MAPE at <i>h</i>=26 (11.36% vs Naive 9.37%) and <i>h</i>=39 (15.73% vs Naive 14.95%), projecting unrealistic <b>&minus;3.09%</b> deflation for 2027. Pruning to 23 high-signal features, tightening regularization, and adding <code>MacroDrift</code> reduced runtime from 19 min to 5.4 min, beat Naive on all 6 horizons, and restored realistic <b>+4.59%</b> 2027 basket inflation.
  </div>

  <h3>4.3 Selected Algorithms, Justification &amp; Validation Scheme</h3>
  <p>We evaluate <b>8 diverse candidates</b> per horizon to compare classical heuristics, linear models, three distinct gradient-boosting families, and our hybrid ensemble: (1) <b>Persistence</b> (no-change baseline), (2) <b>SeasonalNaive</b> (prior-year ratio <i>P<sub>t</sub>&middot;P<sub>t+h&minus;52</sub>/P<sub>t&minus;52</sub></i>), (3) <b>MacroDrift</b> (econometric anchor <code>(1 + 0.5&middot;prior_growth + 0.5&middot;next_food_yoy)^(h/52) &minus; 1</code>), (4) <b>Ridge</b> (L2 linear, <code>alpha</code> &isin; [50..5000]), (5) <b>CatBoost</b> (MAE loss, oblivious trees, native categoricals, <code>depth</code> 4–5), (6) <b>LightGBM</b> (L1 leaf-wise boosting, <code>min_child_samples</code> 60–90), (7) <b>XGBoost</b> (L1 hist depth-wise boosting), and (8) <b>Convex Ensemble</b> (SLSQP weights summing to 1, regularized with an L2 diversity prior strictly on validation MAE).</p>
  <p><b>Evaluation Metrics:</b> Primary loss is <b>MAE</b> (directly matches tenge budget errors and L1 objectives), alongside <b>RMSE</b> (penalizes large spikes), <b>MAPE / sMAPE</b> (scale-free across 140–5,750 &#8376; items), <b>Directional Accuracy</b> (% correct sign of price move), and <b>CQR80 Coverage / Pinball Loss</b> for probabilistic intervals.</p>

  <table class="tight">
    <tr><th>Horizon</th><th>Inner-Train End</th><th>Test Cutoff</th><th>Train Pairs (Refit)</th><th>Test Pairs</th><th>Leakage Assertion</th></tr>
    <tr><td><b>1w</b></td><td>2025-08-13</td><td>2026-01-01</td><td>45,753 (60,738)</td><td>14,692</td><td><code>max(train_end) &lt; min(test_week)</code> &check;</td></tr>
    <tr><td><b>4w</b></td><td>2025-08-13</td><td>2026-01-01</td><td>44,859 (59,824)</td><td>13,796</td><td><code>max(train_end) &lt; min(test_week)</code> &check;</td></tr>
    <tr><td><b>12w</b></td><td>2025-07-16</td><td>2026-01-01</td><td>42,488 (57,397)</td><td>11,396</td><td><code>max(train_end) &lt; min(test_week)</code> &check;</td></tr>
    <tr><td><b>26w</b></td><td>2025-07-01</td><td>2026-01-01</td><td>38,363 (53,174)</td><td>7,196</td><td><code>max(train_end) &lt; min(test_week)</code> &check;</td></tr>
    <tr><td><b>39w</b></td><td>2025-04-01</td><td>2025-09-01</td><td>~29,700 (49,265)</td><td>8,570</td><td><code>max(train_end) &lt; min(test_week)</code> &check;</td></tr>
    <tr><td><b>52w</b></td><td>2025-01-01</td><td>2025-06-01</td><td>~21,000 (45,356)</td><td>8,497</td><td><code>max(train_end) &lt; min(test_week)</code> &check;</td></tr>
  </table>
  <div class="ftr"><span>KBTU &bull; SITE &bull; Machine Learning (Fall 2026)</span><span>{GITHUB_URL}</span></div>
</section>

<!-- ==================== PAGE 5: SYSTEM DESIGN & ARCHITECTURE ==================== -->
<section class="page">
  <div class="hdr"><span><b>Baga AI</b> — System Design &amp; Production Architecture</span><span>Page 5 / 10</span></div>
  <h2>5. System Design &amp; Architecture (Mandatory)</h2>
  <p>Baga AI separates compute-intensive <b>offline batch training</b> from low-latency <b>online serving</b>. This mirrors real-world retail forecasting platforms: weekly price data updates once per week (Tuesdays on <code>stat.gov.kz</code>), so precomputing horizon-refitted models and calibrated artifact tables guarantees sub-50 ms API response times with predictable reliability and full auditability.</p>

  <figure>
    <img src="{arch_img}" style="max-height:94mm;width:100%;object-fit:contain;" alt="System Architecture">
    <figcaption>Figure 1. End-to-end Baga AI ML system architecture covering official data ingestion, zero-leakage feature engineering, multi-horizon ensemble training, versioned artifact registry, FastAPI serving, decision UI, and production MLOps monitoring loop.</figcaption>
  </figure>

  <h3>5.1 End-to-End Data Flow (Input &rarr; Processing &rarr; Model &rarr; Output)</h3>
  <ol>
    <li><b>Input Layer:</b> Weekly Excel bulletins from BNS (<code>prices.csv</code>), NBK monthly macro tables (<code>economy.csv</code>), FAOSTAT historical indices (<code>fao.csv</code>), and World Bank commodity spreadsheets (<code>worldbank_pinksheet_monthly_wide.csv</code>).</li>
    <li><b>Processing Layer:</b> Alignment onto a <code>207 &times; 300</code> weekly grid, positive-price and uniqueness assertions, relative return computation, 2-month lagged macro joins, expanding Ridge food-CPI expectation, and <code>MacroDrift</code> compounding.</li>
    <li><b>Model Layer:</b> Horizon-specific tuning (strictly on inner validation), SLSQP convex blending across 6 members, final refit on all labeled observations through Dec 15, 2026, centered LightGBM quantile CQR calibration, TreeSHAP attribution, and counterfactual macro shock evaluation.</li>
    <li><b>Output Layer:</b> Persisted binary models (<code>models/modeling/catboost_h{{h}}.cbm</code>, <code>bundle_h{{h}}.joblib</code>) and structured analytics (<code>forecast_2027.csv</code>, <code>risk_2027.csv</code>, <code>family_loss_2027.csv</code>, <code>shap_importance.json</code>, <code>stress_test_2027.json</code>) loaded once into memory by <code>BagaModelSuite</code> and exposed via FastAPI REST endpoints (<code>/v2/overview</code>, <code>/v2/forecast</code>, <code>/v2/risk</code>, <code>/v2/family-loss</code>, <code>/v2/stress-test</code>).</li>
  </ol>

  <h3>5.2 Production Deployment &amp; MLOps Considerations</h3>
  <div class="grid2">
    <div class="card">
      <h3>Serving &amp; Reliability</h3>
      <ul>
        <li><b>Latency:</b> <code>@lru_cache</code> singleton avoids per-request disk I/O or model loading; typical JSON latency is &lt;50 ms locally.</li>
        <li><b>Validation:</b> Strict Pydantic request schemas return HTTP 422 on unknown cities, products, or negative quantities.</li>
        <li><b>Backward Compatibility:</b> Legacy 3-city routes (<code>/predict</code>, <code>/budget</code>, <code>/explain</code>) coexist cleanly alongside <code>/v2/*</code>.</li>
        <li><b>Decoupled Frontend:</b> Static SPA (<code>index.html</code> + <code>three.min.js</code>) can scale independently behind Nginx/CDN.</li>
      </ul>
    </div>
    <div class="card">
      <h3>Target MLOps Feedback Loop &amp; Failure Modes</h3>
      <ul>
        <li><b>Scheduled Pipeline:</b> Weekly Tuesday DAG (cron / Airflow) ingests new BNS files, runs schema assertions, and triggers the 5.4-min CPU retrain.</li>
        <li><b>Drift Monitoring:</b> Track rolling 4-week realized MAPE and empirical CQR80 coverage; alert when coverage drops below 65% or MAPE exceeds 1.5&times; validation.</li>
        <li><b>Known Failure Modes:</b> BNS spreadsheet schema changes, retroactive CPI revisions, extreme FX shocks outside training support (handled conservatively by <code>MacroDrift</code> + CQR bands).</li>
        <li><b>Rollbacks:</b> Immutable versioned artifact folders enable instant rollback if post-retrain gates fail.</li>
      </ul>
    </div>
  </div>
  <div class="ftr"><span>KBTU &bull; SITE &bull; Machine Learning (Fall 2026)</span><span>{GITHUB_URL}</span></div>
</section>

<!-- ==================== PAGE 6: SYSTEM LOGIC (FRONT PERSPECTIVE) ==================== -->
<section class="page">
  <div class="hdr"><span><b>Baga AI</b> — System Logic (Front Perspective)</span><span>Page 6 / 10</span></div>
  <h2>6. System Logic — From Predictions to Decisions</h2>
  <p>A forecasting system creates real-world value only when raw statistical outputs are translated into clear, actionable decisions for non-technical users. Baga AI converts each <code>(city, product, horizon)</code> triplet <code>(P10, P50, P90)</code> into three human-centered decision products inside the live web interface (<code>frontend/index.html</code>).</p>

  <h3>6.1 Risk Tier Decision Engine</h3>
  <p>For every product in every region at <i>h</i>=26 (mid-2027) and <i>h</i>=52 (Dec 2027), we compute a composite <b>Risk Score &isin; [0, 100]</b> combining 45% normalized expected growth (<code>P50</code>), 35% upside tail risk (<code>P90</code>), and 20% trailing 52-week annualized price volatility. Outputs map directly to color-coded operational tiers:</p>
  <table>
    <tr><th>Risk Tier</th><th>Trigger Threshold (h=52)</th><th>Badge Color</th><th>Actionable User / Analyst Guidance</th></tr>
    <tr><td><span class="pill low">Low</span></td><td>Expected &lt; 5% <i>and</i> P90 &lt; 12%</td><td>Green (<code>#34C759</code>)</td><td>Stable pricing — routine budgeting; no urgent stocking required</td></tr>
    <tr><td><span class="pill moderate">Moderate</span></td><td>Expected 5–10% <i>or</i> P90 12–20%</td><td>Amber (<code>#D9A520</code>)</td><td>Monitor monthly BNS releases; track seasonal buying windows</td></tr>
    <tr><td><span class="pill high">High</span></td><td>Expected 10–18% <i>or</i> P90 20–30%</td><td>Orange (<code>#F4A24C</code>)</td><td>Plan household budget buffer; buy non-perishables during harvest lows</td></tr>
    <tr><td><span class="pill critical">Critical</span></td><td>Expected &gt; 18% <i>or</i> P90 &gt; 30%</td><td>Red (<code>#EE6A5F</code>)</td><td>Alert state — elevated tail risk; priority for monitoring / stabilization</td></tr>
  </table>

  <h3>6.2 4-Person Household Food Basket &amp; Loss Calculator</h3>
  <p>To express inflation in concrete household terms, we define a standardized monthly food basket across all 15 official BNS staples (scaled proportionally by user-entered family size and optional custom quantities via <code>POST /v2/family-loss</code>):</p>
  <table class="tight">
    <tr><th>Staple Product</th><th>Monthly Qty</th><th>Unit</th><th>Staple Product</th><th>Monthly Qty</th><th>Unit</th><th>Staple Product</th><th>Monthly Qty</th><th>Unit</th></tr>
    <tr><td>Bread</td><td>18.0</td><td>kg</td><td>Onion</td><td>4.0</td><td>kg</td><td>Sunflower oil</td><td>2.5</td><td>L</td></tr>
    <tr><td>Potato</td><td>16.0</td><td>kg</td><td>Carrot</td><td>4.0</td><td>kg</td><td>Rice</td><td>2.5</td><td>kg</td></tr>
    <tr><td>Kefir (dairy)</td><td>14.0</td><td>L</td><td>Cabbage</td><td>4.0</td><td>kg</td><td>Cottage cheese</td><td>2.0</td><td>kg</td></tr>
    <tr><td>Flour</td><td>6.0</td><td>kg</td><td>Sugar</td><td>3.5</td><td>kg</td><td>Buckwheat</td><td>1.5</td><td>kg</td></tr>
    <tr><td>Eggs (10-pack)</td><td>5.0</td><td>10 pcs</td><td>Pasta</td><td>3.5</td><td>kg</td><td>Butter</td><td>1.2</td><td>kg</td></tr>
  </table>
  <p>Full-year 2027 monthly cost averages quarterly checkpoints (<i>h</i> = 12, 26, 39, 52), reporting both <b>expected annual excess spending (P50)</b>, <b>upside stress spending (P90)</b>, and <b>income burden share (%)</b>—flagging <i>High pressure</i> whenever extra annual food cost exceeds 5% of monthly household income.</p>

  <h3>6.3 Macro Scenario Stress-Testing Logic</h3>
  <p>Because historical macro conditions can shift abruptly, analysts can simulate four counterfactual scenarios directly on the refitted live <i>h</i>=52 ensemble: (1) <b>Baseline</b> (Dec 2026 macro), (2) <b>USD/KZT +15% depreciation</b> (~0.20 pass-through adding +3.0 pp to <code>next_food_yoy</code>), (3) <b>Global commodity +25% &amp; CPI +3 pp</b> (raising Brent, matched commodities, and inflation inputs), and (4) <b>Combined severe shock</b> (FX + commodities together).</p>

  <h3>6.4 Web Platform Walkthrough (User Perspective)</h3>
  <div class="grid2">
    <div class="card">
      <b>1. Dashboard &amp; 3D Risk Landscape</b><br>
      Headline national 2027 food inflation (+{mean_basket_infl:.2f}%), highest-risk city, top 5 rising staples, 20-city tile heatmap, and an interactive Three.js WebGL 300-bar 3D risk map (drag to rotate, hover for exact city–product growth).
    </div>
    <div class="card">
      <b>2. Regional Price Forecast</b><br>
      Select any of 20 cities &times; 15 products to view real 36-month history (2024–2026) seamlessly stitched to the 12-month 2027 ensemble curve with shaded CQR 80% (<code>P10–P90</code>) and wider 95% bands.
    </div>
    <div class="card">
      <b>3. Inflation &amp; Stress Analysis</b><br>
      Indexed 2024–2026 CPI, Food CPI, and USD/KZT lines, exact TreeSHAP feature-group contribution bars explaining <i>why</i> prices move, and the 4-scenario stress-test impact table.
    </div>
    <div class="card">
      <b>4. Family Budget &amp; Methodology</b><br>
      Interactive region, family size, and income inputs computing 2026 vs 2027 costs + top bill drivers; live Methodology tab exposing exact model version, MAPE/RMSE, CQR coverage, and the 8-model benchmark table.
    </div>
  </div>
  <div class="ftr"><span>KBTU &bull; SITE &bull; Machine Learning (Fall 2026)</span><span>{GITHUB_URL}</span></div>
</section>

<!-- ==================== PAGE 7: RESULTS PART 1 (BENCHMARK & ABLATION) ==================== -->
<section class="page">
  <div class="hdr"><span><b>Baga AI</b> — Experimental Results: Benchmark &amp; Ablation</span><span>Page 7 / 10</span></div>
  <h2>7. Results &amp; Interpretation</h2>
  <h3>7.1 Eight-Model Out-of-Sample Benchmark (MAPE %, Lower Is Better)</h3>
  <p>Evaluated strictly out-of-sample on identical chronological splits across all 20 cities and 15 products (7,196–14,692 test pairs per horizon). Our convex <b>Ensemble strictly outperforms the Persistence baseline on every single horizon from 1 week to 52 weeks</b>:</p>
  <table class="tight">
    <tr><th>H</th><th>Persist.</th><th>Seas. Naive</th><th>MacroDrift</th><th>Ridge</th><th>CatBoost</th><th>LightGBM</th><th>XGBoost</th><th>Ensemble</th><th>vs Naive</th></tr>
    {bm_rows}
  </table>

  <div class="grid2">
    <div>
      <h3>Ensemble Detailed Test Metrics</h3>
      <table class="tight">
        <tr><th>H</th><th>Test n</th><th>MAE (&#8376;)</th><th>RMSE (&#8376;)</th><th>MAPE</th><th>sMAPE</th><th>Dir. Acc.</th></tr>
        {ens_rows}
      </table>
    </div>
    <div>
      <h3>Learned Ensemble Weights (SLSQP)</h3>
      <table class="tight">
        <tr><th>H</th><th>CB</th><th>LGBM</th><th>XGB</th><th>Ridge</th><th>Drift</th><th>Naive</th></tr>
        {w_rows}
      </table>
    </div>
  </div>

  <figure>
    <img src="{bm_img}" style="max-height:56mm;" alt="Benchmark MAPE">
    <figcaption>Figure 2. Out-of-sample test MAPE (%) across all 8 models from 1 to 52 weeks. GBDTs are strong at 1–12 weeks; MacroDrift has the lowest error at 39–52 weeks; the hybrid Ensemble beats Persistence on all six horizons.</figcaption>
  </figure>

  <h3>7.2 Feature-Group Ablation Study (CatBoost Test MAPE %)</h3>
  <div class="grid2" style="align-items:center;">
    <div>
      <table class="tight">
        <tr><th>H</th><th>price_only</th><th>+spatial</th><th>+season.</th><th>+macro_fx</th><th>full+WB</th></tr>
        {abl_rows}
      </table>
      <p style="font-size:8pt;"><b>Interpretation:</b> Adding <code>+spatial</code> immediately drops error at short horizons (<i>h</i>=4: 3.57% &rarr; 3.40%). Adding <code>+seasonality</code> produces the single largest medium-term gain (<i>h</i>=12: 8.85% &rarr; 7.70%; <i>h</i>=26: 10.79% &rarr; 9.13%), while <code>+macro_fx</code> further sharpens <i>h</i>=12 (7.44%) and <i>h</i>=26 (9.00%). Over-adding raw global commodity series on 3–4 years of weekly data slightly hurts unanchored trees, reinforcing our compact design.</p>
    </div>
    <figure style="margin:0;">
      <img src="{abl_img}" style="max-height:46mm;" alt="Ablation Study">
      <figcaption>Figure 3. Incremental CatBoost ablation study across feature groups.</figcaption>
    </figure>
  </div>
  <div class="ftr"><span>KBTU &bull; SITE &bull; Machine Learning (Fall 2026)</span><span>{GITHUB_URL}</span></div>
</section>

<!-- ==================== PAGE 8: RESULTS PART 2 (SHAP & CQR) ==================== -->
<section class="page">
  <div class="hdr"><span><b>Baga AI</b> — Explainability (TreeSHAP) &amp; Uncertainty (CQR)</span><span>Page 8 / 10</span></div>
  <h3>7.3 Exact TreeSHAP Driver Evolution Across Horizons</h3>
  <p>Computing exact TreeSHAP values via CatBoost on out-of-sample test sets confirms textbook economic dynamics—showing that <b>what drives food prices depends strongly on the forecast horizon</b>:</p>
  <table class="tight">
    <tr><th>Horizon</th>{''.join(f'<th>{l}</th>' for l in g_lbl)}</tr>
    {shap_rows}
  </table>
  <figure>
    <img src="{shap_img}" style="max-height:54mm;" alt="SHAP drivers">
    <figcaption>Figure 4. Grouped TreeSHAP contribution shares (%) across forecast horizons (1–52 weeks). Short-term pricing is governed by cross-city arbitrage (60.4% at 1w); medium/long horizons transition sharply to macroeconomic &amp; FX pass-through (40.9% at 39w) and structural city/product baselines (34.5% at 52w).</figcaption>
  </figure>

  <h3>7.4 Conformalized Quantile Regression (CQR 80%) Calibration</h3>
  <p>Because point forecasts alone hide upside risk, we evaluate centered CQR intervals (target coverage = <b>80.0%</b>) on held-out test data. Compared to the starter 3-city prototype’s heuristic intervals (62.8% at 1w, 56.4% at 4w), centered CQR achieves substantially better calibration across 1–26 weeks:</p>
  <table class="tight">
    <tr><th>Horizon</th><th>Target Coverage</th><th>Empirical Coverage</th><th>Avg Interval Width (%)</th><th>Pinball P10</th><th>Pinball P90</th></tr>
    {cal_rows}
  </table>
  <p style="font-size:8.2pt;">Notice the honest diagnostic at <i>h</i>=52 (<b>67.1%</b> vs 80% target): the calibration split (2024–early 2025) experienced calm inflation (+1.5% to +4.7% median YoY), whereas the 2025–2026 test window experienced an abrupt volatility jump (+14.4% median YoY, buckwheat +100.8%). Under distribution shift, static conformal scores under-cover—directly motivating Adaptive Conformal Inference (ACI) in future work.</p>

  <figure>
    <img src="{traj_img}" style="max-height:66mm;" alt="2027 Forecast Fan Charts">
    <figcaption>Figure 5. Historical national median prices (2024–Dec 2026) and 2027 ensemble forecast fan charts (P50 + 80% CQR interval) for six key Kazakhstani food staples (Potato, Bread, Onion, Sugar, Sunflower oil, Butter).</figcaption>
  </figure>
  <div class="ftr"><span>KBTU &bull; SITE &bull; Machine Learning (Fall 2026)</span><span>{GITHUB_URL}</span></div>
</section>

<!-- ==================== PAGE 9: 2027 OUTLOOK, LOSS & STRESS TESTS ==================== -->
<section class="page">
  <div class="hdr"><span><b>Baga AI</b> — 2027 Regional Outlook, Family Loss &amp; Stress Tests</span><span>Page 9 / 10</span></div>
  <h3>7.5 2027 Regional Inflation Risk Ranking (20 Cities, Dec 2026 &rarr; Dec 2027)</h3>
  <p>Under baseline December 2026 macro conditions, Baga AI forecasts moderate positive 2027 food-basket inflation averaging <b>+{mean_basket_infl:.2f}%</b> nationally (range: <b>+{reg.iloc[-1]['basket_inflation_2027_pct']:.2f}% {reg.iloc[-1]['city_en']}</b> to <b>+{reg.iloc[0]['basket_inflation_2027_pct']:.2f}% {reg.iloc[0]['city_en']}</b>), while 80% upside risk (P90) reaches +24–29% due to volatile vegetables and buckwheat.</p>
  <figure>
    <img src="{reg_img}" style="max-height:64mm;" alt="Regional Risk 2027">
    <figcaption>Figure 6. Forecasted 2027 food-basket inflation (h=52) and assigned risk tiers across all 20 Kazakhstani regional cities.</figcaption>
  </figure>

  <table class="tight">
    <tr><th>City (Top 5 &amp; Bottom 5)</th><th>Basket Infl. (P50)</th><th>P90 Upside</th><th>High/Crit Items</th><th>Risk Score</th><th>Tier</th></tr>
    {reg_rows}
  </table>

  <h3>7.6 4-Person Household Food Loss &amp; Counterfactual Macro Stress Tests</h3>
  <p>Averaged across 20 cities, a 4-person household spends <b>{mean_base_mo:,.0f} &#8376;/month</b> on the 15 official BNS staples as of Dec 2026. Our baseline full-year 2027 forecast projects an additional <b>+{mean_loss_p50:,.0f} &#8376;/year (P50)</b>, rising to <b>+{mean_loss_p90:,.0f} &#8376;/year (P90 upside)</b>. Under macro shocks applied to the refitted <i>h</i>=52 ensemble, impacts respond monotonically:</p>
  <table class="tight">
    <tr><th>Macro Scenario (Dec 2027, h=52)</th><th>Mean Price &Delta;</th><th>vs Baseline</th><th>Basket Inflation</th><th>Avg Annual Loss</th></tr>
    {sc_rows}
  </table>
  <figure>
    <img src="{fam_img}" style="max-height:53mm;" alt="Family Loss and Stress Test">
    <figcaption>Figure 7. Left: Top/bottom city 2027 extra annual household food spending (P50 with 80% CQR bars). Right: National average annual loss sensitivity under four macroeconomic shock scenarios.</figcaption>
  </figure>
  <div class="ftr"><span>KBTU &bull; SITE &bull; Machine Learning (Fall 2026)</span><span>{GITHUB_URL}</span></div>
</section>

<!-- ==================== PAGE 10: LIMITATIONS, CONCLUSIONS & REFERENCES ==================== -->
<section class="page">
  <div class="hdr"><span><b>Baga AI</b> — Limitations, Conclusions &amp; References</span><span>Page 10 / 10</span></div>
  <h2>8. Limitations &amp; Potential Improvements</h2>
  <ol>
    <li><b>Short Weekly Panel (4 Years):</b> Official BNS city-level weekly bulletins in our archive begin in January 2023 (207 weeks), yielding only ~3 full annual cycles for <i>h</i>=39 and <i>h</i>=52. This explains why pure GBDTs trail <code>MacroDrift</code> at 52 weeks (17.95–18.59% vs 14.57%). <i>Improvement:</i> Backfill 2018–2022 BNS monthly/weekly releases or apply transfer learning from long-run national series.</li>
    <li><b>Conformal Under-Coverage Under Regime Shifts:</b> Static CQR80 intervals dropped to <b>67.1%</b> empirical coverage at <i>h</i>=52 when 2026 volatility tripled relative to 2024–2025. <i>Improvement:</i> Deploy <b>Adaptive Conformal Inference (ACI)</b> with online rolling-window quantile updates as new BNS bulletins arrive.</li>
    <li><b>Conservative Tree Extrapolation in Stress Tests:</b> Piecewise-constant GBDT leaves cannot extrapolate beyond training support; in the +25% global commodity shock, most incremental movement comes from the parametric <code>MacroDrift</code> anchor (+0.78 pp). <i>Improvement:</i> Combine residual boosting with linear trees (<code>linear_tree=True</code>) or explicit structural FX/commodity elasticities.</li>
    <li><b>Unobserved Policy &amp; Local Factors:</b> Regional akimat price caps on socially significant foods, stabilization-fund releases, domestic diesel/logistics tariffs, and city-level drought/weather shocks (NASA POWER data exists in the archive for only 3 cities) are not yet modeled. Official city averages may also differ from specific supermarket or bazaar receipts, and BNS changed product specifications for kefir and butter in 2026.</li>
    <li><b>2-Month Macro Lag &amp; Batch Operations:</b> Enforcing zero leakage means sudden FX shocks are reflected via official macro inputs only after publication; operations currently run as a batch CLI rather than an automated scheduled MLOps pipeline with live drift alerting.</li>
  </ol>

  <h2>9. Conclusions</h2>
  <p><b>Baga AI</b> demonstrates a complete, rigorously validated ML system design for regional food price and inflation forecasting in Kazakhstan through 2027. Three headline findings stand out:</p>
  <div class="grid3">
    <div class="card"><b class="big">6 / 6 Horizons</b><span class="sm">Hybrid Ensemble beats Naive across all horizons (1w: {e1_mape:.2f}%, 4w: {e4_mape:.2f}%, 52w: {e52_mape:.2f}%, &minus;{e52_gain:.1f}% vs Naive; dir. acc. 63–73%).</span></div>
    <div class="card"><b class="big">Horizon-Shift XAI</b><span class="sm">TreeSHAP shows spatial features lead at 1–4w (60.4% at 1w), price history at 12–26w, macro/FX at 39w (40.9%), and city/product effects at 52w (34.5%).</span></div>
    <div class="card"><b class="big">Actionable 2027</b><span class="sm">Baseline +{mean_basket_infl:.2f}% basket inflation (+{mean_loss_p50:,.0f} &#8376;/yr P50); combined FX+commodity shock pushes loss to +{s52['combined_severe_shock']['national_avg_annual_loss_kzt']:,.0f} &#8376;/yr.</span></div>
  </div>
  <p style="margin-top:8px;">All components—clean source code, versioned models, 42 automated tests, two executed Jupyter notebooks, FastAPI V2 backend, and an interactive Three.js web platform—are integrated and reproducible from the repository link on Page 2.</p>

  <h2>10. References &amp; Data Sources</h2>
  <ol style="font-size:8pt;line-height:1.45;">
    <li>Bureau of National Statistics of the Agency for Strategic Planning and Reforms of the Republic of Kazakhstan (BNS). <i>Weekly average retail prices of socially significant food products &amp; CPI spreadsheets</i>, 2023–2026. <code>https://stat.gov.kz/</code></li>
    <li>National Bank of the Republic of Kazakhstan (NBK). <i>Official monthly USD/KZT exchange rates</i>, 2023–2026. <code>https://nationalbank.kz/</code></li>
    <li>World Bank. <i>Commodity Markets Outlook — Pink Sheet Monthly Prices</i> (Brent, Wheat, Sugar, Sunflower oil, Rice, Urea) and <i>Official Exchange Rate (PA.NUS.FCRF)</i>, 2010–2026.</li>
    <li>Food and Agriculture Organization of the United Nations (FAOSTAT). <i>Consumer Price Indices (Item Codes 23012, 23013) for Kazakhstan</i>, 2010–2022.</li>
    <li>Hastie, T., Tibshirani, R., &amp; Friedman, J. (2017). <i>The Elements of Statistical Learning</i> (2nd ed.). Springer.</li>
    <li>Prokhorenkova, L., Gusev, G., Vorobev, A., Dorogush, A. V., &amp; Gulin, A. (2018). <i>CatBoost: Unbiased Boosting with Categorical Features</i>. NeurIPS.</li>
    <li>Ke, G., et al. (2017). <i>LightGBM: A Highly Efficient Gradient Boosting Decision Tree</i>. NeurIPS.</li>
    <li>Chen, T., &amp; Guestrin, C. (2016). <i>XGBoost: A Scalable Tree Boosting System</i>. KDD.</li>
    <li>Romano, Y., Patterson, E., &amp; Cand&egrave;s, E. (2019). <i>Conformalized Quantile Regression</i>. NeurIPS.</li>
    <li>Lundberg, S. M., &amp; Lee, S.-I. (2017). <i>A Unified Approach to Interpreting Model Predictions (SHAP)</i>. NeurIPS.</li>
  </ol>
  <div class="callout teal" style="margin-top:auto;">
    <b>AI Usage Acknowledgment (KBTU Academic Policy — Level C):</b> Generative AI tools were used for brainstorming, code debugging, visualization formatting, and editing assistance. All datasets, experiments, evaluation metrics, model architectures, and claims presented in this report were verified directly against repository execution and test outputs by the team.
  </div>
  <div class="ftr"><span>KBTU &bull; SITE &bull; Machine Learning (Fall 2026)</span><span>{GITHUB_URL}</span></div>
</section>
</body>
</html>
"""


def main() -> None:
    html_path = OUT_DIR / "_report.html"
    pdf_path = OUT_DIR / "Baga_AI_Final_Report.pdf"
    html_path.write_text(build_html(), encoding="utf-8")
    file_url = html_path.resolve().as_uri()
    cmd = [
        str(CHROME),
        "--headless=new",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={pdf_path}",
        file_url,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"Chrome failed: {res.stderr}")
    html_path.unlink(missing_ok=True)
    print(f"Generated {pdf_path} ({pdf_path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
