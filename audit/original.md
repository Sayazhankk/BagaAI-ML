# PROJECT_AUDIT — Baga AI (v1.0 күйі)

Аудит күні: 2026-12-19. Төмендегі тізім осы жұмыс орнындағы нақты файлдарға және іске қосылған тесттерге негізделген.

## 1. Бар деректер

| Дерек | Күйі |
|---|---|
| `data/dataset.csv`, `data/processed/clean.csv` | **Синтетикалық (demo)**. 207 апта × 3 қала × 5 өнім = 3105 жазба, 2023-01-04 … 2026-12-16. `src/data_collection.py` ішінде seed=42 арқылы генерацияланған. Нақты баға емес. |
| `data/raw/` | Бос (тек `README.md`). Нақты stat.gov.kz файлдары жоқ. |
| `data/DATA_SOURCE.json` | `type: synthetic-demo`, `is_synthetic: true` |

**Қорытынды:** жобада бірде-бір нақты экономикалық дерек жоқ.

## 2. Дереккөздер және collector-лер

- Нақты дереккөзге қосылатын collector **жоқ еді**. Тек `data/raw/*.csv|xlsx` оқитын `load_raw_directory` бар (Date, City, Product, Price бағандары).
- Сыртқы API клиенті, кэш, retry, provenance тіркеуі — жоқ (v2.0 жұмысында қосылды, қараңыз `src/collectors/`).

## 3. Модельдер мен метрикалар (синтетикалық деректе, TEST ~31 апта)

| Модель | MAE ₸ | MAPE % |
|---|---|---|
| Naive Baseline | 8.00 | 2.43 |
| Ridge | 7.94 | 2.41 |
| Random Forest | 8.63 | 2.57 |
| Gradient Boosting | 8.21 | 2.45 |

Үздік модель validation MAE бойынша — Ridge. Модельдер naive-тен әрең жақсы, айырма статистикалық мәнді деп есептелмейді. Бұл метрикалар нақты нәтиже емес.

Артефактілер: `models/{ridge,random_forest,gradient_boosting}.joblib`, `models/meta.json`, `reports/metrics.json`. Версиялау жоқ (қайта оқытқанда үстінен жазылады) — **білінетін шектеу**.

## 4. Backend / Frontend

- FastAPI: `/health /cities /products /history /dataset /analytics /metrics /predict /explain /budget` (+ статика).
- Frontend: 7 бөлім, vanilla JS + canvas, тек қазақ тілі. Браузерде көзбен тексерілмеді (синтаксис `node --check` арқылы ғана).
- PostgreSQL, Docker, MLflow, көп тілділік — жоқ.

## 5. Тесттер

17 pytest тесті, барлығы өтті: деректер құрылымы, тазалау, data leakage (lag), chronological split, модель болжамы/түсіндіруі, API, бюджет. Network, DB, frontend тесттері жоқ.

## 6. Шектеулер

1. Нақты деректер жоқ, тек 3 қала, 5 өнім, апталық.
2. Макро, валюта, сауда, тауар бағасы, климат feature-лері жоқ.
3. Тек lag-regression және 3 sklearn моделі; ARIMA/SARIMAX/VAR, XGBoost/LightGBM, DL — жоқ.
4. Walk-forward backtesting жоқ, тек бір split.
5. Scenario simulator, Optuna, MLflow, event dataset жоқ.
6. Prediction interval — test қателігінің квантильдерімен шамамен алынған, coverage тексерілмеген.

## 7. Ортадағы блокер (2026-12-19)

Осы жұмыс ортасынан stat.gov.kz, World Bank, FRED, FAO, IMF, NBK, NASA POWER, UN Comtrade **ашылмады** (прокси 403 / қосылым жоқ). Тек PyPI және GitHub ашық. Сондықтан деректер бұл жерде жиналмады. Collector-лер пайдаланушы компьютерінде іске қосуға арналған.

## 8. 2026-12-20 түзетулері

- `data/raw/CMO-Historical-Data-Monthly.xlsx` — World Bank Pink Sheet файлының жеке парсері (`src/collectors/pinksheet.py`) бар. Ол енді `src/collectors.run` командасына `pinksheet` көзі ретінде қосылды.
- Жалпы retail dataset loader `CMO-*.xlsx` файлын `Date, City, Product, Price` форматына күштеп оқымайды. Себебі Pink Sheet — әлемдік айлық USD тауар бағалары; Қазақстан қалаларындағы апталық бөлшек баға кестесі емес. Оны негізгі target кестесіне біріктіру дұрыс емес.
- Pink Sheet қайта өңделіп, `data/processed/external/worldbank_pinksheet_monthly_{long,wide,series_coverage}.csv` файлдары жасалды: 14 224 бақылау, 71 серия, 2010-01-01 — 2026-11-01.
- `requirements.txt` ішінде `scikit-learn==1.8.0` бекітілді; үш модель осы нұсқада қайта оқытылып сақталды.
- Қосымша регрессиялық тесттер қосылды. Соңғы нәтиже: **29 passed**, sklearn model-version warning жоқ.

**Қалған шектеу:** Pink Sheet әлі retail баға моделінің feature-леріне қосылмаған. Оны болашақта айлық әлемдік шикізат series-терінен тиісті lag жасап, тек экономикалық негізі бар өнімдерге қосу керек. Қазіргі retail dataset әлі `synthetic-demo`; нақты Қазақстандық дүкен/статистика бағалары ретінде ұсынуға болмайды.
