# DATA_SOURCES — күйі: 2026-12-19

**Жиналған нақты дерек: 0 датасет.** Толық тізім және күйі: `data/sources.csv` (30 жазба).

| Дереккөз | Collector | Күйі |
|---|---|---|
| World Bank (6 жылдық көрсеткіш) | `collect_worldbank` | Код бар, тесттен өтті (mock). Жұмыс ортасында хост блокталған (403), нақты жүктелмеген. |
| FRED (Brent, WTI, бидай, қант, жүгері, күріш) | `collect_fred` | Дәл сондай. Серия ID-лері жүктеу кезінде расталады. |
| NASA POWER (3 қала, айлық климат) | `collect_nasa_power` | Дәл сондай. |
| stat.gov.kz, Taldau, NBK, UN Comtrade (API кілті керек), IMF, FAO/FAOSTAT, CBR, China NBS, data.egov.kz, оқиғалар кестесі | — | `not_attempted`: collector жоқ. Қолмен алу рәсімі `data/sources.csv` -> `acquisition_procedure` бағанында. |

## Өз компьютеріңізде іске қосу

```bash
python -m pip install -r requirements.txt
python -m src.collectors.run            # worldbank + fred + nasa
```

Нәтиже: `data/raw/<source>/` (шикі файл + `.meta.json`, sha256), `data/processed/external/*.csv`,
`data/sources.csv`, `data/dataset_manifest.json`, `data/coverage_report.csv`.
Сәтсіз жүктеу `failed` + нақты себеппен жазылады; бұрын сәтті жиналған дерек сәтсіз жаңартумен өшірілмейді.

## Ережелер

- Синтетикалық дерекпен бос орын толтырылмайды. Бар `data/dataset.csv` — тек v1 DEMO, нақты зерттеуге қолданылмайды.
- Жылдық дерек айлыққа айналдырылмайды; жиілік бойынша бөлек датасеттер.
- Жарияланым күні белгісіз сериялар үшін feature жасағанда консервативті лаг қолданылады (келесі кезеңде).
