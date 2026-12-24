# Baga AI — Model Card & Technical Documentation

**System:** Multi-Horizon Food Price & Inflation Forecasting Engine for Kazakhstan  
**Scope:** 20 regional cities × 15 socially significant food products (300 series)  
**Data Cutoff:** December 15, 2026 (207 weekly observations + 203 monthly macro observations, 2010–2026)  
**Forecast Horizons:** 1, 4, 12, 26, 39, and 52 weeks ahead (covering all of 2027)

---

## 1. System Architecture

```text
Official Sources (Zero-Leakage Alignment)
 ├── BNS (stat.gov.kz): 207 weekly tables, 20 cities × 15 products (61,052 rows)
 ├── BNS / FAOSTAT: Monthly CPI & food inflation YoY (2010-01 to 2026-11)
 ├── NBK: Monthly USD/KZT exchange rate (2023–2026) + World Bank annual FX (2010–2025)
 └── World Bank Pink Sheet: Brent, Wheat, Sugar, Sunflower oil, Rice, Urea (2010–2026)
         │
         ▼
Feature Engineering (`src/modeling/features.py`)
 ├── 2-month publication lag on all macro / FX / World Bank series
 ├── 2-year lag on historical national Dec-to-Dec growth rates
 ├── Compact 23-feature curated design (no noisy raw-level overfitting)
 └── Econometric `MacroDrift` anchor: (1 + 0.5·prior_growth + 0.5·next_food_yoy)^(h/52) - 1
         │
         ▼
Multi-Horizon Ensemble (`src/modeling/models.py`, `pipeline.py`)
 ├── Base models tuned strictly on inner chronological validation MAE:
 │    CatBoost (MAE) · LightGBM (L1) · XGBoost (L1) · Ridge · MacroDrift · Persistence
 ├── Convex L2-regularized stacking weights optimized on validation MAE
 └── Centered Conformalized Quantile Regression (CQR, 80% target coverage)
         │
         ├──► 2027 Point & Interval Forecasts (`reports/modeling/forecast_2027.csv`)
         ├──► TreeSHAP Driver Attribution (`reports/modeling/shap_importance.json`)
         ├──► Regional Risk Tiers (`reports/modeling/risk_2027.csv`, `regional_risk_2027.csv`)
         ├──► 4-Person Family Loss Calculator (`reports/modeling/family_loss_2027.csv`)
         └──► Macro Scenario Stress Tests (`reports/modeling/stress_test_2027.json`)
```

---

## 2. Zero-Leakage Validation Protocol

All splits in `src/modeling/splits.py` enforce `max(train_target_date) < min(test_origin_date)` and `max(inner_train_target_date) < min(val_target_date)`:

| Horizon | Test Cutoff | Inner-Train End | External Macro Lag | Historical Product Growth Lag |
|---:|---|---|---|---|
| 1w, 4w, 12w | `2026-01-01` | `2025-07`–`2025-08` | 2 months | 2 years |
| 26w | `2026-01-01` | `2025-07-01` | 2 months | 2 years |
| 39w | `2025-09-01` | `2025-04-01` | 2 months | 2 years |
| 52w | `2025-06-01` | `2025-01-01` | 2 months | 2 years |

Target variable: relative forward return `y = (price_{t+h} / price_t) - 1`. Missing cells (1,048 of 62,100 in the weekly grid) are **never** artificially imputed; incomplete `(origin, target)` pairs are dropped.

---

## 3. Curated Feature Set (23 Features)

| Group | Count | Features |
|---|---:|---|
| Categorical | 2 | `city`, `product` (fixed sorted `CategoricalDtype`) |
| Price History | 5 | `price`, `d1`, `d4`, `d12`, `d52` |
| Spatial / Regional | 3 | `city_spread` (vs national median), `reg_d1`, `reg_d4` |
| Seasonality | 4 | `sin_1`, `cos_1` (origin), `target_sin_1`, `target_cos_1` (target week `t+h`) |
| Macro & FX | 7 | `prior_growth`, `fx_trend`, `food`, `cpi`, `usd`, `usd_pct_3m`, `expected_change_pp` |
| World Bank | 2 | `brent`, `matched_commodity_3m` (domain-mapped per product) |

**Design Lesson (Why 23 features beat 52 features):** An earlier 52-feature deep-GBDT experiment overfit to the 2023–2025 rising-inflation regime (`food` YoY 5%→13.5%, USD/KZT 460→540) and degraded at `h=26` (11.36% vs Naive 9.37%) and `h=39` (15.73% vs Naive 14.95%). Moving to 23 curated features, stronger regularization, and the `MacroDrift` anchor eliminated overfitting, cut runtime from 19 min to 5.4 min, beat `Persistence` across all 6 horizons, and shifted the 2027 forecast from unrealistic `-3.09%` deflation to economically realistic `+4.59%` basket inflation.

---

## 4. Eight-Model Out-of-Sample Benchmark

### Test MAPE (%) — Lower Is Better

| Horizon | Persistence | SeasonalNaive | MacroDrift | Ridge | CatBoost | LightGBM | XGBoost | **Ensemble** | vs Naive |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **1w** | 1.162 | 1.597 | 1.251 | 1.414 | 1.088 | 1.097 | 1.122 | **1.096** | **−5.67%** |
| **4w** | 3.769 | 4.175 | 3.931 | 4.451 | 3.364 | 3.349 | 3.374 | **3.345** | **−11.25%** |
| **12w** | 8.679 | 8.196 | 8.958 | 10.991 | 8.385 | 8.075 | 7.935 | **8.165** | **−5.93%** |
| **26w** | 9.371 | 10.245 | 9.567 | 21.223 | 9.436 | 10.597 | 10.918 | **9.070** | **−3.21%** |
| **39w** | 14.948 | 15.782 | 13.219 | 14.789 | 16.017 | 15.613 | 15.174 | **13.538** | **−9.43%** |
| **52w** | 17.451 | 17.451 | 14.574 | 21.979 | 18.586 | 18.001 | 17.952 | **15.431** | **−11.58%** |

### Ensemble Full Metrics

| Horizon | Test Pairs | MAE (₸) | RMSE (₸) | MAPE (%) | sMAPE (%) | Directional Acc. (%) |
|---:|---:|---:|---:|---:|---:|---:|
| 1w | 14,692 | 4.82 | 16.94 | 1.10 | 1.10 | 70.59 |
| 4w | 13,796 | 14.88 | 36.89 | 3.35 | 3.35 | 64.96 |
| 12w | 11,396 | 36.58 | 66.68 | 8.16 | 8.17 | 62.95 |
| 26w | 7,196 | 52.13 | 94.58 | 9.07 | 9.50 | 63.81 |
| 39w | 8,570 | 85.91 | 160.10 | 13.54 | 15.38 | 72.09 |
| 52w | 8,497 | 106.97 | 194.89 | 15.43 | 17.85 | 73.29 |

---

## 5. Feature Group Ablation (CatBoost Test MAPE %)

| Horizon | `price_only` | `+spatial` | `+seasonality` | `+macro_fx` | `full_with_worldbank` |
|---:|---:|---:|---:|---:|---:|
| 1w | 1.131 | 1.089 | **1.083** | 1.085 | 1.089 |
| 4w | 3.571 | 3.400 | **3.325** | 3.326 | 3.367 |
| 12w | 8.758 | 8.851 | 7.704 | **7.443** | 8.204 |
| 26w | 10.327 | 10.791 | 9.133 | **8.997** | 9.401 |
| 52w | 17.884 | 18.059 | 18.000 | 18.699 | 18.603 |

**Key takeaway:** Spatial arbitrage drives short horizons (`1–4w`), seasonality + macro/FX drive medium horizons (`12–26w`), and the econometric `MacroDrift` anchor stabilizes annual horizons (`39–52w`).

---

## 6. TreeSHAP Driver Shares (%)

| Horizon | Price History | Spatial / Regional | Seasonality | Macro & FX | World Bank | City / Product |
|---:|---:|---:|---:|---:|---:|---:|
| 1w | 32.2% | **60.4%** | 3.5% | 3.0% | 0.9% | 0.0% |
| 4w | 22.7% | **42.6%** | 12.6% | 10.0% | 9.8% | 2.3% |
| 12w | **34.0%** | 24.6% | 10.6% | 14.1% | 13.3% | 3.5% |
| 26w | **42.7%** | 7.0% | 8.2% | 27.9% | 7.1% | 7.2% |
| 39w | 31.6% | 7.9% | 1.6% | **40.9%** | 6.5% | 11.5% |
| 52w | 23.4% | 5.5% | 2.8% | 30.1% | 3.7% | **34.5%** |

---

## 7. Uncertainty Calibration (Conformalized Quantile Regression, Target 80%)

| Horizon | Target Coverage | Empirical Coverage | Avg Width (%) | Pinball P10 | Pinball P90 |
|---:|---:|---:|---:|---:|---:|
| 1w | 80.0% | **77.0%** | 2.84% | 0.00318 | 0.00398 |
| 4w | 80.0% | **75.9%** | 8.67% | 0.00837 | 0.01153 |
| 12w | 80.0% | **76.1%** | 22.08% | 0.01937 | 0.02284 |
| 26w | 80.0% | **77.6%** | 35.30% | 0.02497 | 0.02873 |
| 39w | 80.0% | **73.7%** | 50.60% | 0.04120 | 0.08510 |
| 52w | 80.0% | **67.1%** | 48.39% | 0.04426 | 0.11837 |

Substantially improved over the legacy 3-city percentile intervals (62.8% at 1w, 56.4% at 4w). Under-coverage at `h=52` reflects the sharp structural inflation regime shift between 2024–2025 (+2% to +6% YoY) and 2026 (+14.4% median YoY).

---

## 8. 2027 Outlook, Household Loss & Macro Stress Tests

- **Baseline 2027 Forecast (Dec 2026 → Dec 2027):** National mean food-basket inflation **+4.59%** (median **+4.57%**, regional range **+3.77% Aktobe** to **+5.42% Kokshetau**), with 80% upside risk (P90) averaging **+25–29%**.
- **4-Person Family Basket:** Baseline **42,113 ₸/month** across 15 official BNS staples; full-year 2027 average excess spending **+13,156 ₸/year (P50)** and up to **+86,096 ₸/year (P90)**.
- **Macro Stress Tests (`h=52`, Dec 2027 run-rate):**

| Scenario | Mean Price Δ | vs Baseline | Basket Inflation | Avg Annual Loss (₸) |
|---|---:|---:|---:|---:|
| Baseline (Dec 2026 macro) | +3.22% | 0.00 pp | +4.59% | +23,133 |
| USD/KZT +15% depreciation | +7.63% | +4.41 pp | +8.64% | +43,535 |
| Global commodity +25% & CPI +3pp | +4.00% | +0.78 pp | +5.36% | +27,012 |
| **Combined severe shock** | **+8.25%** | **+5.03 pp** | **+9.29%** | **+46,817** |

---

## 9. Limitations

1. **Short weekly panel (4 years):** Weekly city-level BNS prices start in January 2023, limiting annual cycle observations for `h=39` and `h=52`.
2. **Regime shifts & revisions:** FAOSTAT→BNS index methodology switches in 2023; macro series may be retroactively revised after publication.
3. **Tree extrapolation:** Counterfactual stress tests show conservative response to extreme commodity spikes outside historical training support.
4. **City average vs retail:** Official prices reflect regional averages and may differ from individual supermarkets or bazaars.

---

## 10. Teammate Integration & Reproduction

```python
from src.modeling.inference import BagaModelSuite

suite = BagaModelSuite()
fc = suite.get_forecast("Алматы", "Картоп")          # 6-horizon P10/P50/P90 + risk tier
risks = suite.get_regional_risk()                     # All 20 cities ranked
loss = suite.get_family_loss("Астана")                # Default 4-person basket
custom = suite.get_family_loss("Астана", {"Картоп": 10, "Нан": 6})
shap = suite.get_shap_drivers(26)                     # Group shares & top features
stress = suite.get_stress_tests()                     # FX & commodity shock scenarios
```

**Reproduce end-to-end:**
```bash
python -m src.modeling.pipeline   # Full 6-horizon suite, CQR, SHAP, risk, stress, 6 figures
python -m src.extended            # Backward-compatible 20-city/15-product API artifacts
python -m pytest -q               # Full test suite verification
```

**Generated Figures (`reports/figures/`):**
1. `benchmark_mape_by_horizon.png`
2. `ablation_feature_groups.png`
3. `shap_drivers_by_horizon.png`
4. `regional_inflation_risk_2027.png`
5. `family_loss_and_stress_test_2027.png`
6. `forecast_trajectories_2027.png`
