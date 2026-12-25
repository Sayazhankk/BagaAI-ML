# Baga AI — Kazakhstan Food Price & Inflation Forecasting System (2027 Outlook)

[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688.svg)](http://127.0.0.1:8000/docs)
[![Models](https://img.shields.io/badge/ML-CatBoost%20%7C%20LightGBM%20%7C%20XGBoost-orange.svg)](MODEL_CARD.md)
[![Tests](https://img.shields.io/badge/pytest-42%20passed-brightgreen.svg)](tests/)

An end-to-end machine learning platform that forecasts weekly retail prices of **15 essential food products across all 20 regional cities of Kazakhstan** (300 city–product series) over **1–52 week horizons**, estimates calibrated **80% prediction intervals (CQR80)**, quantifies household budget losses, and runs macroeconomic stress tests for the **2027 outlook**.

Built exclusively on real, official data from the **Bureau of National Statistics (BNS)**, **National Bank of Kazakhstan (NBK)**, **FAOSTAT**, and the **World Bank** — zero synthetic records.

- **Repository:** [https://github.com/Sayazhankk/DemandStock-ML](https://github.com/Sayazhankk/DemandStock-ML)
- **Course:** Machine Learning (Fall 2026, 3 ECTS) — Kazakh-British Technical University (KBTU), School of IT and Engineering (SITE)
- **Instructor:** Adilet Yerkin, MS in Engineering, Senior Lecturer

### Team

| Name | GitHub | Role |
| :--- | :--- | :--- |
| **Murat Madiyar** | — | ML Engineer — Feature Engineering, Multi-Horizon Models, CQR80 Calibration, TreeSHAP, Stress Testing |
| **Zekenova Sayazhan** | [@Sayazhankk](https://github.com/Sayazhankk) | Frontend Developer — Apple-glass Web Platform, Interactive Charts, 3D Regional Risk Landscape |
| **Molshylykh Alibyek** | [@Alibyek1122](https://github.com/Alibyek1122) | Backend Developer — FastAPI Service, `/v2/*` ML Endpoints, Data Serving & Integration |

---

## System Architecture

![Baga AI System Architecture](reports/figures/system_architecture.png)

The production pipeline predicts relative log-free returns $y = P(t+h)/P(t) - 1$ using **23 curated, leakage-free features** (regional price spillovers, price lags, Fourier seasonality, lagged NBK/BNS macro & FX indicators, World Bank commodity indices, and an annual `MacroDrift` anchor). Across each horizon (`1, 4, 12, 26, 39, 52` weeks), an L2-regularized SLSQP convex **Ensemble** blends `CatBoost`, `LightGBM`, `XGBoost`, `Ridge`, `MacroDrift`, and `Persistence` weights strictly tuned on out-of-sample validation MAE.

---

## Quick Start

### 1. Install Dependencies & Launch the Web Platform

```bash
python -m pip install -r requirements.txt
python -m uvicorn backend.main:app --port 8000
```

- **Web App (3D Risk Map + 2027 Forecasts):** [http://127.0.0.1:8000/](http://127.0.0.1:8000/)
- **Interactive Swagger API Docs:** [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

> **Windows Tip:** If port `8000` is already in use (`WinError 10048`), launch with `--port 8001`. You can also use `start.bat` (Windows) or `bash run.command` (macOS/Linux). Pre-trained models are included in the repository under `models/`.

### 2. Re-run ML Pipelines, Tests & Notebooks

```bash
# Full 2027 multi-horizon ML suite (~5.4 min on CPU)
python -m src.modeling.pipeline

# Legacy 20-city extended CatBoost baseline
python -m src.extended

# Run automated test suite (42 unit, ML pipeline & API tests)
python -m pytest -q

# Re-execute research notebooks end-to-end
jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda_and_feature_engineering.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/02_modeling_evaluation_and_2027_forecast.ipynb
```

---

## Official Data Sources

No synthetic or interpolated target values are used. Missing weekly cells in the `207 × 300` panel grid (1,048 cells) remain `NaN`.

| Source | Dataset / File | Coverage & Volume | Role |
| :--- | :--- | :--- | :--- |
| **BNS (`stat.gov.kz`)** | `data/official/prices.csv` | 61,052 weekly rows · 207 weeks (`2023-01-04` – `2026-12-15`), 20 cities × 15 products | Primary supervised target & regional price features |
| **BNS (`stat.gov.kz`)** | `data/history/annual.csv` | 252 national Dec/Nov observations (`2010` – `2026`) | Long-horizon `prior_growth` anchor (2-year lag) |
| **NBK / BNS** | `data/official/economy.csv` | Monthly CPI, Food CPI, USD/KZT (`2023` – `2026-11`) | Domestic macro & FX pass-through (2-month lag) |
| **FAOSTAT** | `data/history/fao.csv` | Indices `23012`/`23013` (`2010` – `2022`), spliced with BNS → 203 months (`2010-01` – `2026-11`) | Long-run food inflation history |
| **World Bank** | `data/processed/external/worldbank_pinksheet_monthly_wide.csv` | 203 months × 71 columns (Brent, Wheat US HRW, Sugar, Sunflower Oil, Rice, Urea) | Global commodity cost pressures (2-month lag) |
| **World Bank** | `data/history/fx.json` | Annual USD/KZT exchange rate (`1960` – `2025`) | Long-term currency depreciation context |

Full provenance details are documented in [DATA_SOURCES.md](DATA_SOURCES.md) and [HISTORY.md](HISTORY.md).

---

## Key Results (Strict Out-of-Sample Evaluation)

![Ensemble vs Baseline MAPE by Horizon](reports/figures/benchmark_mape_by_horizon.png)

The **Ensemble** outperforms the `Persistence` (naive) baseline across **all 6/6 forecast horizons** (`reports/modeling/benchmark_2027.csv`, `reports/modeling/interval_calibration.csv`):

| Horizon | Cutoff | Test `n` | Naive MAPE | Ensemble MAPE | Gain vs Naive | Ensemble MAE (₸) | RMSE (₸) | Dir. Acc. | CQR80 Coverage | Avg Band Width |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1 week** | `2026-01-01` | 14,692 | 1.16% | **1.10%** | **-5.67%** | 4.82 ₸ | 16.94 ₸ | 70.6% | 77.0% | 2.8% |
| **4 weeks** | `2026-01-01` | 13,796 | 3.77% | **3.35%** | **-11.25%** | 14.88 ₸ | 36.89 ₸ | 65.0% | 75.9% | 8.7% |
| **12 weeks** | `2026-01-01` | 11,396 | 8.68% | **8.16%** | **-5.93%** | 36.58 ₸ | 66.68 ₸ | 63.0% | 76.1% | 22.1% |
| **26 weeks** | `2026-01-01` | 7,196 | 9.37% | **9.07%** | **-3.21%** | 52.13 ₸ | 94.58 ₸ | 63.8% | 77.6% | 35.3% |
| **39 weeks** | `2025-09-01` | 8,570 | 14.95% | **13.54%** | **-9.43%** | 85.91 ₸ | 160.10 ₸ | 72.1% | 73.7% | 50.6% |
| **52 weeks** | `2025-06-01` | 8,497 | 17.45% | **15.43%** | **-11.58%** | 106.97 ₸ | 194.89 ₸ | 73.3% | 67.1% | 48.4% |

- **Benchmark breadth:** All 8 models (`Persistence`, `SeasonalNaive`, `MacroDrift`, `Ridge`, `CatBoost`, `LightGBM`, `XGBoost`, `Ensemble`) are evaluated identically across every horizon. At `h=39` and `h=52`, pure `MacroDrift` provides strong annual drift anchoring (13.22% and 14.57% MAPE) and receives 50.8% and 47.8% ensemble weight respectively, stabilizing long-horizon forecasts.
- **Exact TreeSHAP drivers (`reports/modeling/shap_importance.json`):** Short horizons are governed by spatial/regional price spillovers and momentum (`1w`: spatial **60.4%**, price **32.2%**; `4w`: spatial **42.6%**, price **22.7%**), shifting smoothly to macro/FX and product fundamentals at long horizons (`26w`: price **42.7%**, macro/FX **27.9%**; `39w`: macro/FX **40.9%**, price **31.6%**; `52w`: city/product **34.5%**, macro/FX **30.1%**, price **23.4%**).

---

## 2027 Outlook & Macroeconomic Stress Tests

For a standard **4-person baseline monthly food basket** (average cost **42,113 ₸/mo** in Dec 2026 across 20 cities, detailed in `reports/modeling/family_loss_2027.csv` and `reports/modeling/regional_risk_2027.csv`):

- **End-of-year 2027 basket inflation (`h=52`, Dec 2026 → Dec 2027):** mean **+4.59%** (median **+4.57%**; range from **+3.77%** in Aktobe to **+5.42%** in Kokshetau).
- **Cumulative full-year 2027 extra household spending:** **+13,156 ₸/yr (P50)** mean across cities (median **+13,124 ₸/yr**), and **+86,096 ₸/yr (P90)** mean upper-tail risk (median **+86,793 ₸/yr**).

Counterfactual macro sensitivity analysis at **`h=52`** (`reports/modeling/stress_test_2027.json`):

| Scenario (`h=52`) | Basket Inflation | Mean Price Change | Δ vs Baseline | Monthly Basket | Annual Extra Cost |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline (Dec 2026 macro)** | +4.59% | +3.22% | 0.00 pp | 44,040 ₸ | +23,133 ₸/yr |
| **Global commodity +25% & CPI +3pp** | +5.36% | +4.00% | +0.78 pp | 44,363 ₸ | +27,012 ₸/yr |
| **USD/KZT +15% depreciation** | +8.64% | +7.63% | +4.41 pp | 45,740 ₸ | +43,535 ₸/yr |
| **Combined severe shock (FX + commodities)** | **+9.29%** | **+8.25%** | **+5.03 pp** | **46,014 ₸** | **+46,817 ₸/yr** |

---

## FastAPI Endpoints

Interactive OpenAPI docs are served at `/docs`. The web UI consumes the `/v2/*` suite directly.

### 2027 ML Suite (`/v2/*`)

| Method & Path | Description |
| :--- | :--- |
| `GET /v2/overview` | Full dashboard payload: 2024–2026 monthly history (`last_date`, `monthly_macro`, `monthly_prices`), 2027 forecasts + CQR80 bands, regional risk, family loss, benchmark, calibration, TreeSHAP, stress tests, and ensemble weights |
| `GET /v2/forecast?city=...&product=...` | Multi-horizon (`1–52w`) forecast curve and risk metrics for a single city–product pair |
| `GET /v2/risk?horizon=52` | Regional risk summary and top-30 highest-risk city–product items |
| `POST /v2/family-loss` | Custom household basket annual cost & P10/P50/P90 loss calculator (`{"city": "...", "items": {...}}`) |
| `GET /v2/stress-test` | Counterfactual FX depreciation, commodity shock, and combined severe scenario tables (`h=26`, `h=52`) |

### Legacy & Utility Routes

| Method & Path | Description |
| :--- | :--- |
| `GET /health` | API status, best legacy model, latest data date, and source metadata |
| `GET /cities`, `GET /products` | Lists of supported cities and products with Kazakh labels |
| `GET /history`, `GET /dataset`, `GET /analytics`, `GET /metrics` | Historical series, paginated raw CSV rows, market analytics, and legacy metrics |
| `POST /predict`, `POST /explain`, `POST /budget` | Legacy single-series forecast, SHAP explanation, and basket budget check |
| `GET /prices.csv`, `GET /history-file/{kind}` | Direct CSV downloads (`prices.csv`, `monthly.csv`, `annual.csv`) |

---

## Deliverables & Repository Structure

### Key Documents & Artifacts

- **Final Exam Report (10 pages, PDF):** [deliverables/Baga_AI_Final_Report.pdf](deliverables/Baga_AI_Final_Report.pdf)
- **Defense Presentation (15 slides, 16:9):** [deliverables/Baga_AI_Presentation.pptx](deliverables/Baga_AI_Presentation.pptx) · [deliverables/Baga_AI_Presentation.pdf](deliverables/Baga_AI_Presentation.pdf)
- **Model Card:** [MODEL_CARD.md](MODEL_CARD.md)
- **Research Notebooks:**
  - [notebooks/01_eda_and_feature_engineering.ipynb](notebooks/01_eda_and_feature_engineering.ipynb)
  - [notebooks/02_modeling_evaluation_and_2027_forecast.ipynb](notebooks/02_modeling_evaluation_and_2027_forecast.ipynb)
- **Documentation:** [DATA_SOURCES.md](DATA_SOURCES.md) · [HISTORY.md](HISTORY.md) · [audit/REVIEW.md](audit/REVIEW.md)

### Directory Tree

```text
DemandStock-ML/
├── backend/
│   └── main.py                  # FastAPI server (/v2/* ML suite + legacy routes)
├── data/
│   ├── official/                # BNS weekly prices (61,052 rows) & NBK/BNS macro
│   ├── history/                 # Annual BNS (2010–2026), FAOSTAT, monthly spliced series, WB FX
│   └── processed/external/      # World Bank Pink Sheet monthly commodities (203 × 71)
├── deliverables/
│   ├── Baga_AI_Final_Report.pdf
│   ├── Baga_AI_Presentation.pdf
│   └── Baga_AI_Presentation.pptx
├── frontend/
│   ├── index.html               # Single-file web app (live /v2/overview + 3D risk map)
│   └── three.min.js             # Local Three.js bundle
├── models/
│   └── modeling/                # Trained CatBoost (.cbm) & ensemble bundles (.joblib) for h=1..52
├── notebooks/
│   ├── 01_eda_and_feature_engineering.ipynb
│   └── 02_modeling_evaluation_and_2027_forecast.ipynb
├── reports/
│   ├── figures/                 # System architecture, benchmarks, SHAP, risk & stress-test plots
│   └── modeling/                # 12 CSV/JSON evaluation, calibration, forecast & risk artifacts
├── scripts/
│   ├── build_architecture_diagram.py
│   ├── build_presentation.py
│   └── build_report.py
├── src/
│   ├── modeling/                # Zero-leakage multi-horizon ML package (pipeline, inference, risk)
│   ├── collectors/              # Data collectors for official/external series
│   └── extended.py              # Backward-compatible 20-city extended CatBoost pipeline
├── tests/                       # 42 pytest checks (data, collectors, ML pipeline, API)
├── DATA_SOURCES.md
├── HISTORY.md
├── MODEL_CARD.md
└── requirements.txt
```

---

## Limitations & Responsible Use

- **Short weekly panel:** The supervised BNS weekly dataset spans ~4 years (`2023–2026`), limiting the number of independent annual cycles available for 52-week horizon training.
- **2026 regime shift & CQR80 coverage:** Food inflation accelerated sharply in 2026 (Dec-to-Dec median **+14.44%**, mean **+24.40%**, vs **+1.54%** in 2024 and **+4.73%** in 2025). Under this out-of-distribution shift, empirical `CQR80` coverage at `h=52` drops to **67.1%** (vs 80% target; `73.7%–77.6%` at `1–39w`).
- **Batch refresh & conservative extrapolation:** Forecasts are generated in batch mode rather than real-time streaming; tree-based stress-test extrapolations beyond historical macro support should be interpreted as conservative lower-bound sensitivities rather than structural general-equilibrium estimates.

### Academic Integrity & AI Acknowledgment (KBTU Policy Level C)

In accordance with KBTU Academic Policy **Level C**, AI assistance was used transparently during development for code scaffolding, refactoring, debugging, visualization/report layout automation, and documentation drafting. All official datasets, modeling assumptions, statistical evaluation results, and final deliverables were executed, verified, and approved by the project team.
