# Baga AI — Explainable ML-Based Food Price Forecasting and Household Budget Planning System for Kazakhstan

Қазақстандағы азық-түлік бағасын болжау және отбасылық бюджетті жоспарлауға арналған түсіндірілетін ML жүйесі.
Құрамы: **ML пайплайны + FastAPI backend + веб-интерфейс (frontend)**.

> ⚠️ **Деректер туралы маңызды ескерту.** Бұл архивте нақты stat.gov.kz файлдары жоқ, сондықтан жүйе
> **DEMO режимінде** нақты құрылымға ұқсас **синтетикалық** деректермен (207 апта × 3 қала × 5 өнім = 3105 жазба)
> жұмыс істейді. Интерфейсте "DEMO" белгісі көрінеді. Демо метрикалар нақты нәтиже емес.
> Нақты деректерге көшу: `data/raw/README.md`.

## Жылдам бастау

```bash
pip install -r requirements.txt
python -m src.train                      # деректер -> оқыту -> models/, reports/
uvicorn backend.main:app --port 8000     # API + frontend
```

- Интерфейс: http://localhost:8000
- Swagger: http://localhost:8000/docs
- Тесттер: `python -m pytest -q`

## Не істейді

| Бөлім | Сипаттама |
|---|---|
| Деректер | `data/raw/` нақты файлдар (болмаса — DEMO), тазалау, `data/processed/clean.csv` |
| Feature Engineering | City, Product, Year, Month, Week, Lag_1..4, Rolling_Mean_4, Rolling_Std_4, Price_Change (тек өткен деректен — leakage жоқ) |
| Модельдер | Naive Baseline, Ridge, Random Forest, Gradient Boosting |
| Бөлу | Хронологиялық 70/15/15; гиперпараметрлер VALIDATION-да таңдалады, TEST тек соңғы бағалауға |
| Таңдау | Үздік модель validation MAE бойынша; test нәтижесі жеке көрсетіледі |
| Болжам | Recursive multi-step (1–26 апта), шамамен интервал |
| XAI | Grouped permutation importance + SHAP (ағаштар) / сызықтық үлес (Ridge) |
| Бюджет | Σ баға × кг; қазір немесе N аптадан кейінгі болжам бағасымен |
| Frontend | Dashboard, Price Forecast, Budget Planner, Explainable AI, ML Laboratory, Dataset Explorer, Market Analytics |

## API

| Method | Endpoint | Қызметі |
|---|---|---|
| GET | `/health` | Күй, үздік модель, дереккөз |
| GET | `/cities`, `/products` | Тізімдер |
| GET | `/history?city&product&weeks` | Тарихи бағалар |
| GET | `/dataset?city&product&limit&offset` | Dataset Explorer |
| GET | `/analytics` | Қалалар, маусымдық индекс, YoY |
| GET | `/metrics` | Модель нәтижелері (`reports/metrics.json`) |
| POST | `/predict` | `{city, product, horizon, model?}` |
| POST | `/explain` | `{city, product, model?}` |
| POST | `/budget` | `{city, budget, items:[{product,kg}], weeks_ahead}` |

## Құрылым

```
BagaAI/
├── data/ (raw/, processed/, dataset.csv, DATA_SOURCE.json)
├── src/  config, data_collection, preprocessing, features, train, evaluate, predict, explain, analytics
├── models/ ridge / random_forest / gradient_boosting .joblib, meta.json
├── backend/main.py
├── frontend/ index.html, style.css, app.js
├── tests/ test_data.py, test_model.py, test_api.py
├── reports/ metrics.json, test_predictions.csv, figures/
├── requirements.txt, README.md, .gitignore
```

## Шектеулер

- Деректер: тек 3 қала, 5 өнім, апталық жиілік; инфляция, валюта бағамы, ауа райы feature ретінде жоқ.
- Test кезеңі шамамен 31 апта — модельдер арасындағы шағын айырма статистикалық мәнді болмауы мүмкін
  (walk-forward / TimeSeriesSplit валидациясы — болашақ жұмыс).
- Recursive болжамда қателік горизонтпен жинақталады; интервал — шамамен алынған.
- SHAP/permutation модель болжамын түсіндіреді, себеп-салдарлық байланысты дәлелдемейді.
- Болашақ: барлық облыстар, көбірек өнім, SARIMA/XGBoost салыстыру, сыртқы feature-лер.

## Әдебиет

Breiman (2001) Random Forests; Friedman (2001) Gradient Boosting Machine; Hoerl & Kennard (1970) Ridge Regression;
Lundberg & Lee (2017) A Unified Approach to Interpreting Model Predictions (SHAP).
