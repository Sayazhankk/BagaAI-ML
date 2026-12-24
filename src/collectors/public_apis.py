"""Ашық API collector-лері: World Bank, FRED, NASA POWER.

ЕСКЕРТУ: бұл код жазылған кезде (2026-12-19) жұмыс ортасынан бұл хосттарға қол жеткізу мүмкін
болмады, сондықтан collector-лер НЕТ ҚОСЫЛЫМЫМЕН ТЕКСЕРІЛГЕН ЖОҚ: парсерлер тек үлгі жауаптармен
(tests/test_collectors.py) тексерілді. Алғашқы нақты іске қосуды пайдаланушы өз компьютерінде жасайды.
Жауап форматы күтілгеннен өзгеше болса, нақты қате `reason` өрісіне жазылады.
"""
from __future__ import annotations

import json
from io import StringIO

import numpy as np
import pandas as pd

from .base import FetchError, fetch
from .registry import make_record, save_processed

START_YEAR = 2010

# ------------------------------------------------------------------ World Bank (жылдық)
WB_INDICATORS = {
    "FP.CPI.TOTL.ZG": ("kz_cpi_inflation_annual", "% (жылдық инфляция, CPI)"),
    "NY.GDP.MKTP.KD.ZG": ("kz_gdp_growth_annual", "% (нақты ЖІӨ өсімі)"),
    "NY.GDP.MKTP.CD": ("kz_gdp_current_usd", "АҚШ доллары (ағымдағы)"),
    "SL.UEM.TOTL.ZS": ("kz_unemployment_annual", "% еңбек күшінің (ILO моделі)"),
    "SP.POP.TOTL": ("kz_population", "адам"),
    "PA.NUS.FCRF": ("kz_official_fx_lcu_per_usd", "KZT / USD (жылдық орташа)"),
}


def parse_worldbank(content: bytes) -> pd.DataFrame:
    j = json.loads(content)
    if not (isinstance(j, list) and len(j) >= 2 and isinstance(j[1], list)):
        raise ValueError(f"World Bank күтпеген жауап: {str(j)[:200]}")
    rows = [(r["date"], r["value"]) for r in j[1] if r.get("value") is not None]
    if not rows:
        raise ValueError("World Bank: мәндер жоқ")
    df = pd.DataFrame(rows, columns=["year", "value"]).astype({"year": int})
    df["date"] = pd.to_datetime(df["year"].astype(str) + "-12-31")  # кезең соңы (жылдық)
    return df.sort_values("date")[["date", "year", "value"]].reset_index(drop=True)


def collect_worldbank(force=False, client=None) -> list[dict]:
    out = []
    for code, (name, units) in WB_INDICATORS.items():
        url = f"https://api.worldbank.org/v2/country/KAZ/indicator/{code}"
        params = {"format": "json", "per_page": 20000, "date": f"{START_YEAR}:2026"}
        kw = dict(frequency="annual", license="CC BY 4.0 (World Bank Open Data)", units=units,
                  source_url="https://data.worldbank.org/indicator/" + code)
        try:
            f = fetch(url, params, source="worldbank", filename=f"{code}.json", force=force, client=client)
            df = parse_worldbank(f.content)
            df.insert(1, "series", name)
            save_processed(df, name)
            out.append(make_record(name, "World Bank", fetch=f, df=df, status="collected",
                                   limitations="Жылдық дерек; жарияланым күні белгісіз — "
                                               "feature жасағанда консервативті лаг қолдану керек.", **kw))
        except (FetchError, ValueError, KeyError) as e:
            out.append(make_record(name, "World Bank", status="failed", reason=str(e),
                                   download_url=url, **kw))
    return out


# ------------------------------------------------------------------ FRED (күнделікті/айлық)
FRED_SERIES = {
    "DCOILBRENTEU": ("brent_usd_bbl", "daily", "USD/баррель"),
    "DCOILWTICO": ("wti_usd_bbl", "daily", "USD/баррель"),
    "PWHEAMTUSDM": ("wheat_usd_mt", "monthly", "USD/тонна (IMF бойынша)"),
    "PSUGAISAUSDM": ("sugar_usd_kg", "monthly", "USD/кг (IMF бойынша)"),
    "PMAIZMTUSDM": ("maize_usd_mt", "monthly", "USD/тонна (IMF бойынша)"),
    "PRICENPQUSDM": ("rice_usd_mt", "monthly", "USD/тонна (IMF бойынша)"),
}


def parse_fred(content: bytes) -> pd.DataFrame:
    df = pd.read_csv(StringIO(content.decode("utf-8")))
    if df.shape[1] != 2:
        raise ValueError(f"FRED күтпеген баған саны: {list(df.columns)}")
    df.columns = ["date", "value"]
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["value"] = pd.to_numeric(df["value"], errors="coerce")  # '.' = жоқ мән
    df = df.dropna(subset=["date"])
    if df["value"].notna().sum() == 0:
        raise ValueError("FRED: бір де мән жоқ")
    return df.reset_index(drop=True)


def collect_fred(force=False, client=None) -> list[dict]:
    out = []
    for sid, (name, freq, units) in FRED_SERIES.items():
        url = "https://fred.stlouisfed.org/graph/fredgraph.csv"
        kw = dict(frequency=freq, units=units, source_url=f"https://fred.stlouisfed.org/series/{sid}",
                  license="FRED шарттары; бастапқы көз иесінің құқығы сақталады (EIA / IMF)")
        try:
            f = fetch(url, {"id": sid, "cosd": f"{START_YEAR}-01-01"}, source="fred",
                      filename=f"{sid}.csv", force=force, client=client)
            df = parse_fred(f.content)
            df.insert(1, "series", name)
            save_processed(df, name)
            out.append(make_record(name, "FRED (St. Louis Fed)", fetch=f, df=df, status="collected",
                                   limitations="Бос мәндер (NaN) сақталған; толтырылмаған. "
                                               "Серия ID-лерінің дұрыстығы жүктеу кезінде расталады.", **kw))
        except (FetchError, ValueError) as e:
            out.append(make_record(name, "FRED (St. Louis Fed)", status="failed", reason=str(e),
                                   download_url=url, **kw))
    return out


# ------------------------------------------------------------------ NASA POWER (айлық климат)
CITY_COORDS = {"Almaty": (43.24, 76.89), "Astana": (51.17, 71.43), "Shymkent": (42.32, 69.59)}
NASA_PARAMS = "T2M,PRECTOTCORR,RH2M"


def parse_nasa_power(content: bytes, city: str) -> pd.DataFrame:
    j = json.loads(content)
    try:
        par = j["properties"]["parameter"]
    except (KeyError, TypeError):
        raise ValueError(f"NASA POWER күтпеген жауап: {str(j)[:200]}")
    rows = []
    for name, series in par.items():
        for key, v in series.items():
            if key.endswith("13"):  # жылдық орташа
                continue
            rows.append((pd.to_datetime(key + "01", format="%Y%m%d"), name,
                         np.nan if v == -999 else float(v)))
    if not rows:
        raise ValueError("NASA POWER: мәндер жоқ")
    df = pd.DataFrame(rows, columns=["date", "series", "value"])
    df["series"] = city + "_" + df["series"]
    return df.sort_values(["series", "date"]).reset_index(drop=True)


def collect_nasa_power(force=False, client=None, end_year=2025) -> list[dict]:
    out = []
    for city, (lat, lon) in CITY_COORDS.items():
        name = f"climate_{city.lower()}_monthly"
        url = "https://power.larc.nasa.gov/api/temporal/monthly/point"
        kw = dict(frequency="monthly", units="T2M °C; PRECTOTCORR мм/күн; RH2M %",
                  source_url="https://power.larc.nasa.gov/", license="NASA POWER ашық деректер саясаты")
        try:
            f = fetch(url, {"parameters": NASA_PARAMS, "community": "AG", "longitude": lon, "latitude": lat,
                            "start": START_YEAR, "end": end_year, "format": "JSON"},
                      source="nasa_power", filename=f"{city}.json", force=force, client=client)
            df = parse_nasa_power(f.content, city)
            save_processed(df, name)
            out.append(make_record(name, "NASA POWER", fetch=f, df=df, status="collected",
                                   limitations="Нүктелік (қала координаты) модельдік дерек, метеостанция өлшемі емес. "
                                               "-999 мәндері NaN-ға ауыстырылды.", **kw))
        except (FetchError, ValueError) as e:
            out.append(make_record(name, "NASA POWER", status="failed", reason=str(e), download_url=url, **kw))
    return out
