# Baga AI — План и текст защиты проекта (10 минут)

**Регламент:** **7 минут** (выступление + Live Demo) + **3 минуты** (Q&A). Целевой тайминг речи: **6:45** (запас 15 сек до жёсткого лимита).

- **Презентация:** [Baga_AI_Presentation.pptx](Baga_AI_Presentation.pptx) · [Baga_AI_Presentation.pdf](Baga_AI_Presentation.pdf) (15 слайдов, 16:9)
- **Отчёт:** [Baga_AI_Final_Report.pdf](Baga_AI_Final_Report.pdf) (10 страниц)
- **Notebook для демо:** [02_modeling_evaluation_and_2027_forecast.ipynb](../notebooks/02_modeling_evaluation_and_2027_forecast.ipynb)
- **Репозиторий:** https://github.com/Sayazhankk/DemandStock-ML

---

## 1. Чек-лист подготовки за 10 минут до выхода

Откройте **заранее** на заряженном ноутбуке ровно **4 окна** (переключение по `Alt+Tab` / вкладкам браузера):

1. **Презентация:** `deliverables/Baga_AI_Presentation.pptx` (или `.pdf`) в полноэкранном режиме на Слайде 1.
2. **Локальный сервер уже запущен в терминале** (проверьте, что порт свободен):
   ```powershell
   python -m uvicorn backend.main:app --port 8000
   ```
   *(Если порт `8000` занят — запустите с `--port 8001`.)*
3. **Браузер с 2 открытыми и прогруженными вкладками:**
   - Вкладка 1: `http://127.0.0.1:8000/` — убедитесь, что демо-баннера нет и 3D-карта отрендерена.
   - Вкладка 2: `http://127.0.0.1:8000/docs` — Swagger API со списком `/v2/*`.
4. **Jupyter Notebook уже открыт с выполненными ячейками и графиками:** `notebooks/02_modeling_evaluation_and_2027_forecast.ipynb` (прокручен к итоговой таблице бенчмарка и графикам).

> **Важно:** Не запускайте обучение или пересчёт ячеек во время защиты — все графики и модели уже предвычислены и проверены (`42/42 pytest`). Любое время на загрузку файлов или починку технических проблем вычитается из 7 минут.

---

## 2. Тайминг выступления (строго 6:45 из 7:00)

| Время | Длит. | Спикер | Что показываем |
| :--- | :---: | :--- | :--- |
| `0:00 – 2:25` | 2:25 | **Murat Madiyar** (ML) | Слайды 1–7: проблема, актуальность, новизна, данные, zero-leakage, 8 моделей |
| `2:25 – 2:55` | 0:30 | **Molshylykh Alibyek** (Backend) | Слайд 8: архитектура, FastAPI `/v2/*`, кеширование и автотесты |
| `2:55 – 3:20` | 0:25 | **Zekenova Sayazhan** (Frontend) | Слайд 9: логика UI, тиры риска, калькулятор семьи и 5 модулей |
| `3:20 – 4:50` | 1:30 | **Murat Madiyar** (ML) | Слайды 10–14: результаты 6/6, TreeSHAP, CQR80, прогноз 2027, риски и стресс-тесты |
| `4:50 – 6:20` | 1:30 | **Sayazhan** (0:55) → **Alibyek** (0:15) → **Madiyar** (0:20) | **Live Demo:** веб-платформа (`:8000`), Swagger (`/docs`), выполненный Notebook |
| `6:20 – 6:45` | 0:25 | **Murat Madiyar** | Слайд 15: ограничения, roadmap, итог → переход к Q&A |

---

## 3. Текст выступления (по слайдам)

### Блок 1 · Murat Madiyar (ML Engineer) · `0:00 – 2:25`

**Слайд 1 — Title (`0:00 – 0:15`)**
> "Good morning/afternoon everyone. We are the **Baga AI** team — Madiyar, Sayazhan, and Alibyek. Today we present our machine learning system for regional food price and inflation forecasting in Kazakhstan for the **2027 outlook**."

**Слайд 2 — Problem Statement (`0:15 – 0:40`)**
> "Official BNS bulletins are backward-looking — families and retailers only see price spikes after they hit their budgets. Staple prices vary widely across Kazakhstan's 20 regional cities and swing by 30 to 100 percent year-over-year.
> Formally, we model **300 city–product series** jointly across **6 horizons from 1 to 52 weeks** using relative returns $y = P(t+h)/P(t) - 1$, which puts 140-tenge onions and 5,750-tenge butter on a single comparable scale."

**Слайд 3 — Actuality & Relevance (`0:40 – 1:00`)**
> "Why does this matter right now? Look at the regime shift in official BNS data: median December-to-December food inflation jumped from **+1.54%** in 2024, to **+4.73%** in 2025, and surged to **+14.44%** in 2026 — with buckwheat doubling. Households, retailers, and regional stabfunds need forward-looking risk signals, not static averages."

**Слайд 4 & 5 — Novelty & Related Work (`1:00 – 1:30`)**
*(переключай слайд 4 → 5 на середине)*
> "Classical ARIMA or Prophet would require 300 separate univariate models and fail on short 4-year weekly histories with missing values, while deep neural networks like TFT overfit small macro panels.
> Our key novelty is a **hybrid panel ensemble**: three GBDT families capture short-term regional dynamics, blended with a 17-year econometric **MacroDrift** anchor for 39-to-52-week stability — paired with calibrated **CQR80** intervals and exact **TreeSHAP** explanations. Compared to the starter prototype, we scaled from 3 to 20 cities, 5 to 15 products, 26 to 52 weeks, and replaced all synthetic data with 100% official records."

**Слайд 6 — Data & Feature Engineering (`1:30 – 2:00`)**
> "We integrate **four official sources** with zero synthetic records: 61,052 weekly BNS prices, 17 years of BNS annual series, NBK macro and FX data, FAOSTAT history, and World Bank commodity prices.
> To enforce strict zero-leakage, we apply a **2-month publication lag** on macro and commodity features, a **2-year lag** on annual growth, and keep 1,048 missing cells as `NaN` rather than interpolating from future weeks.
> A critical lesson from our experiments: our first 52-feature deep GBDT memorized historical inflation, got worse than Naive at 26 weeks, and predicted unrealistic −3.09% deflation. Pruning to **23 curated features** fixed both problems and sped up training 3.5× to 5.4 minutes on CPU."

**Слайд 7 — Models & Validation (`2:00 – 2:25`)**
> "We benchmark **8 models** — Persistence, SeasonalNaive, MacroDrift, Ridge, CatBoost, LightGBM, XGBoost, and an SLSQP convex **Ensemble** with an L2 diversity prior. There is no random K-Fold: every test split is strictly chronological so no training target date touches a test origin. For uncertainty, we use **Centered Conformalized Quantile Regression (CQR80)** calibrated on validation residuals. Now Alibyek will explain the system architecture."

---

### Блок 2 · Molshylykh Alibyek (Backend Developer) · `2:25 – 2:55`

**Слайд 8 — System Design & Production Architecture (`2:25 – 2:55`)**
> "Thank you, Madiyar. To keep inference fast and reliable, we decoupled offline ML training from online serving.
> The batch pipeline trains all 6 horizon bundles, computes TreeSHAP, risk tiers, and counterfactual stress tests, and writes versioned `.cbm`, `.joblib`, and CSV/JSON artifacts.
> Our **FastAPI backend** loads these artifacts once via `@lru_cache` and serves five `/v2/*` endpoints — `/v2/overview`, `/v2/forecast`, `/v2/risk`, `/v2/stress-test`, and `POST /v2/family-loss` for live custom basket calculations — with strict zero-NaN JSON serialization verified by **42 automated pytest tests**. Now Sayazhan will walk through the frontend logic."

---

### Блок 3 · Zekenova Sayazhan (Frontend Developer) · `2:55 – 3:20`

**Слайд 9 — Front Perspective (`2:55 – 3:20`)**
> "Thank you, Alibyek. On the frontend, our goal was to translate raw P10, P50, and P90 forecasts into actionable decisions for regular families and analysts.
> Every city–product pair is mapped into four transparent risk tiers — from **Low** to **Critical** — based on expected growth and P90 tail risk. The web platform pulls live data from `/v2/overview` across five modules: an interactive **3D WebGL risk landscape** of all 300 series, a regional forecast viewer with CQR bands, a macro stress-test panel, a 15-item **family budget loss calculator**, and a live methodology tab. Back to Madiyar for our experimental results."

---

### Блок 4 · Murat Madiyar (ML Engineer) · `3:20 – 4:50`

**Слайд 10 — Benchmark & Ablation (`3:20 – 3:50`)**
> "Here are our strict out-of-sample test results across all 6 horizons. Our **Ensemble beats the Persistence baseline on 6 out of 6 horizons**: MAPE is **1.10%** at 1 week, **3.35%** at 4 weeks, **9.07%** at 26 weeks, and **15.43%** at 52 weeks — an **11.6% error reduction** with **73.3% directional accuracy**. The ablation chart on the right confirms that removing macro or spatial groups degrades performance on long and short horizons respectively."

**Слайд 11 — TreeSHAP & CQR80 (`3:50 – 4:20`)**
> "Exact TreeSHAP reveals economically intuitive behavior: at 1 to 4 weeks, **spatial features** give **43 to 60%** of attribution; at 12 to 26 weeks, **price history leads (34–43%)** while **macro/FX grows to 28%**; by 39 weeks **macro/FX leads at 40.9%**, and at 52 weeks **city/product effects lead at 34.5%**.
> On the right, CQR80 lifts out-of-sample coverage from the legacy 56–63% heuristic up to **75.9–77.6%** across 1 to 26 weeks, and transparently shows coverage dropping to **67.1%** at 52 weeks due to the 2026 inflation shock."

**Слайды 12, 13 & 14 — 2027 Trajectories, Regional Risk, Family Loss & Stress Tests (`4:20 – 4:50`)**
*(плавно переключай 12 → 13 → 14 по ходу мысли)*
> "Turning to 2027: our baseline forecasts **+4.59%** mean food-basket inflation by December 2027, ranging from **+3.77%** in Aktobe to **+5.42%** in Kokshetau.
> For a standard 4-person basket costing **42,113 tenge/month** in December 2026, full-year 2027 extra spending averages **+13,156 tenge** at P50, with a **+86,096 tenge** P90 upside risk.
> Under macro stress tests, a **15% USD/KZT depreciation** pushes basket inflation to **+8.64%**, and a **combined FX + commodity shock** raises it to **+9.29%** — nearly **+46,800 tenge per year**. Let's show the live system."

---

### Блок 5 · Live Demonstration · `4:50 – 6:20` (ровно 1 мин 30 сек)

#### 1. Web Platform — Sayazhan (`4:50 – 5:45`, 55 сек)
Переключение на `http://127.0.0.1:8000/`:

- **0:15 — Dashboard + 3D карта:** покрутить 3D-карту мышкой, навести на высокий красный/оранжевый столбец.
  > "Here is our live web app connected to FastAPI. This interactive Three.js landscape visualizes all 300 city–product risk scores in real time — height and color encode 2027 upside risk."
- **0:15 — Regional Forecast:** выбрать город (например, Almaty или Kokshetau) и продукт (Buckwheat или Potato).
  > "In Regional Forecast, you see real 2024–2026 BNS prices seamlessly connected to our 2027 forecast curve and shaded CQR80 confidence interval."
- **0:15 — Family Loss Calculator:** изменить количество или город и показать пересчёт.
  > "In the Family Budget Calculator, changing city or basket quantities calls `POST /v2/family-loss` live and outputs exact 2026 vs 2027 costs plus P50 and P90 annual loss."
- **0:10 — Stress Tests / Methodology:** кликнуть вкладку Inflation/Stress Tests или Methodology.
  > "And the Stress Tests and Methodology tabs pull live TreeSHAP drivers, macro shocks, and the 8-model benchmark directly from `/v2/overview`."

#### 2. FastAPI Swagger — Alibyek (`5:45 – 6:00`, 15 сек)
Переключение на вкладку `http://127.0.0.1:8000/docs`:

- Прокрутить список `/v2/*` эндпоинтов (можно развернуть `/v2/risk` или показать уже выполненный `200 OK`).
  > "Here is our live OpenAPI documentation exposing all five `/v2/*` endpoints and legacy routes, backed by 42 passing automated tests."

#### 3. Executed Jupyter Notebook — Madiyar (`6:00 – 6:20`, 20 сек)
`Alt+Tab` на `notebooks/02_modeling_evaluation_and_2027_forecast.ipynb`:

- Показать уже выполненные таблицы бенчмарка, TreeSHAP и графики.
  > "Finally, our end-to-end Jupyter notebooks are fully executed and reproducible — containing the exact EDA, leakage checks, 8-model benchmark, and 2027 forecast outputs shown in the slides."

---

### Блок 6 · Финал · Murat Madiyar · `6:20 – 6:45`

**Слайд 15 — Limitations, Roadmap & Conclusions (`6:20 – 6:45`)**
*(вернуться на слайд 15)*
> "To be transparent about limitations: we only have 4 years of weekly BNS city data, static CQR80 under-covers at 52 weeks under the 2026 regime shift, and tree models extrapolate conservatively on extreme macro shocks.
> Going forward, we plan to backfill 2018–2022 data, switch to Adaptive Conformal Inference, and add regional weather and fuel features.
> In summary: Baga AI beats Naive on **6 out of 6 horizons**, passes **42/42 tests**, and delivers an interactive 2027 decision platform. Thank you — we are ready for your questions!"

---

## 4. Шпаргалка на 3-минутный Q&A (топ-7 вероятных вопросов)

Отвечайте коротко (**20–30 секунд на вопрос**), делите вопросы по ролям:

1. **«Почему не ARIMA / SARIMA / LSTM?» — Madiyar**
   > "ARIMA requires 300 separate univariate models, breaks on 1,048 missing cells, and can't learn cross-city spillovers or nonlinear FX pass-through. Deep models like LSTM/TFT overfit a 4-year macro panel. Global panel GBDTs pool 60,000+ rows across 300 series, handle NaNs natively, and give exact TreeSHAP."

2. **«Как вы доказали, что нет data leakage?» — Madiyar**
   > "Three guarantees: (1) strict chronological cutoffs where `max(train_target_date) < min(test_origin)`, (2) a 2-month publication lag on macro/FX/World Bank and 2-year lag on annual growth, and (3) missing weekly prices stay NaN instead of being interpolated. All three are enforced by automated tests in `test_ml_pipeline.py`."

3. **«Почему на 52 неделях MacroDrift (14.57%) чуть точнее Ensemble (15.43%)?» — Madiyar**
   > "Ensemble weights are chosen strictly on inner validation (before seeing the 2025–2026 test set) with an L2 diversity prior so we don't put 100% weight on one heuristic. Even without peeking at test data, MacroDrift automatically received 47.8% weight, keeping Ensemble 11.6% better than Naive while still reacting to regional and FX features."

4. **«Почему CQR80 на 52 неделях дал 67.1% вместо 80%?» — Madiyar**
   > "Because Conformal Prediction assumes exchangeability, and 2026 had a sharp inflation regime shift (+14.44% median vs +1.54% in 2024). On 1–26w it achieved 75.9–77.6% (up from 56–63% heuristic). Fixing 52w under non-stationarity is why Adaptive Conformal Inference (ACI) is item #2 on our roadmap."

5. **«Почему в стресс-тесте FX +15% даёт +4.41 п.п., а не +15%?» — Madiyar**
   > "Two reasons: economically, food baskets have domestic non-tradable components (bread, potatoes, local labor), so pass-through is partial; technically, decision trees extrapolate conservatively outside historical FX support — we explicitly note this as a conservative lower bound."

6. **«Как быстро отвечает API и что происходит при запросе пользователя?» — Alibyek**
   > "Models and precomputed 2027 outputs load once into memory via `@lru_cache`, so `/v2/overview` and `POST /v2/family-loss` respond in milliseconds with zero-NaN validated JSON. Heavy training runs offline in 5.4 minutes."

7. **«Что реально интерактивно на фронтенде, а что предвычислено?» — Sayazhan**
   > "All 300 forecasts, CQR bands, TreeSHAP bars, stress tests, and 3D risk scores come live from `/v2/overview`, and the Family Budget Calculator calls `POST /v2/family-loss` on every custom city/basket change."

---

## 5. Совет на репетицию

Прогоните выступление **один раз с секундомером** втроём, реально нажимая слайды и переключаясь на браузер/ноутбук. Если выходите за `6:50` — объедините слайды 4–5 в 20 секунд и сократите вращение 3D-карты.
