"""Автоматты collector жоқ дереккөздер. Олар `not_attempted` болып тіркеледі — ЖИНАЛДЫ деп есептелмейді.

Әр жазбада қолмен алу рәсімі бар. Файлды `data/raw/<source>/` ішіне салып, тиісті parser жазылғанда
статусы `collected`-ке ауысады.
"""
from __future__ import annotations

from .registry import make_record

_NA = "Collector іске асырылмаған"

MANUAL = [
    ("kz_food_retail_prices_weekly", "Ұлттық статистика бюросы (stat.gov.kz)",
     "https://stat.gov.kz/en/industries/economy/prices/spreadsheets/", "weekly", "KZT/кг (өнімге қарай)",
     "Баға бөлімі -> Spreadsheets -> жылды таңдап, апталық 'әлеуметтік маңызы бар азық-түлік' файлдарын жүктеу; "
     "data/raw/stat_gov_kz/ ішіне салу. 2010 жылдан бастап апталық файлдар бар-жоғы РАСТАЛМАҒАН."),
    ("kz_cpi_monthly", "Ұлттық статистика бюросы / Taldau", "https://taldau.stat.gov.kz/", "monthly",
     "индекс (база кезеңі файлға байланысты)", "Taldau -> Бағалар -> ТБИ; CSV/XLS экспорт. База кезеңдерін нормалау қажет."),
    ("kz_ppi_wholesale_import_export_price_indices", "Ұлттық статистика бюросы", "https://stat.gov.kz/",
     "monthly", "индекс", "stat.gov.kz баға бөлімінен тиісті кестелерді жүктеу."),
    ("kz_gdp_industry_agriculture_retail_wages", "Ұлттық статистика бюросы / Taldau",
     "https://taldau.stat.gov.kz/", "quarterly/annual", "әртүрлі", "Taldau индикаторларын экспорттау. "
     "Жылдық деректі айлыққа айналдыруға ТЫЙЫМ салынған."),
    ("usd_rub_eur_cny_kzt_official_rates", "ҚР Ұлттық банкі", "https://nationalbank.kz/", "daily", "KZT",
     "nationalbank.kz -> Ресми бағамдар (тарихи) -> күн аралығымен экспорт."),
    ("nbk_base_rate_history", "ҚР Ұлттық банкі", "https://nationalbank.kz/", "event", "%",
     "Базалық мөлшерлеме тарихы (өзгеру күндері) — сайттан қолмен жинау."),
    ("nbk_money_supply_reserves_credit", "ҚР Ұлттық банкі", "https://nationalbank.kz/", "monthly", "KZT/USD",
     "Ақша-кредит статистикасы бөлімінен экспорт."),
    ("kz_trade_hs_partner", "UN Comtrade", "https://comtradeplus.un.org/", "monthly/annual", "USD, кг",
     "Тегін API кілтін тіркеу (comtradedeveloper.un.org), reporter=398 (Kazakhstan), HS 07/17 тарауларына "
     "сұраныс; квота/лимитті сақтау. Кілтсіз жұмыс істемейді."),
    ("imf_commodity_prices_cpi", "IMF", "https://data.imf.org/", "monthly", "әртүрлі",
     "IMF Primary Commodity Prices Excel/SDMX жүктеу. (Кейбір тауар сериялары FRED арқылы да қолжетімді.)"),
    ("fao_food_price_index", "FAO", "https://www.fao.org/worldfoodsituation/foodpricesindex", "monthly", "индекс 2014-16=100",
     "FAO бетінен Excel/CSV жүктеу."),
    ("faostat_production_crop_yield", "FAOSTAT", "https://www.fao.org/faostat/", "annual", "тонна, га",
     "FAOSTAT -> Production -> Kazakhstan, картоп/пияз/сәбіз/қырыққабат/қант қызылшасы."),
    ("cbr_rub_rates", "Ресей Орталық банкі", "https://www.cbr.ru/", "daily", "RUB", "cbr.ru валюта бағамдары тарихы (XML/CSV)."),
    ("china_nbs_indicators", "China NBS", "https://www.stats.gov.cn/english/", "monthly", "әртүрлі", "Сайттан қолмен."),
    ("kz_open_data_egov", "data.egov.kz", "https://data.egov.kz/", "әртүрлі", "әртүрлі",
     "Қажетті датасетті іздеп, API кілтімен немесе CSV ретінде жүктеу."),
    ("economic_events", "Бірнеше ресми дереккөз", "—", "event", "—",
     "Күні, санаты, сипаттамасы, СІЛТЕМЕСІ бар оқиғалар кестесін қолмен құрастыру (бағам режимі, пандемия, "
     "салық/тариф өзгерістері). Дерексіз оқиға қосылмайды."),
]


def manual_records() -> list[dict]:
    return [make_record(n, pub, url, frequency=fq, license="Дереккөз шарттары бойынша тексеру қажет",
                        units=u, status="not_attempted", reason=_NA, procedure=proc)
            for n, pub, url, fq, u, proc in MANUAL]
