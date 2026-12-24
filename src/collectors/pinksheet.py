"""World Bank Commodity Price Data (Pink Sheet) — айлық, номиналды USD.

Файл қолмен жүктеледі (World Bank commodity-markets беті) және `data/raw/**/CMO-*.xlsx` ішіне салынады.
Шикі файл өзгертілмейді. Парсер "Monthly Prices" парағын оқиды:
  * тақырып қатарлары динамикалық табылады (алғашқы 'YYYYMmm' қатарынан 2 және 1 қатар жоғары);
  * '…', '..' және бос ұяшықтар = мән жоқ (NaN, ТОЛТЫРЫЛМАЙДЫ);
  * 2010-01-01 бастап өңделеді (шикі файлда 1960 бастап бар).
"""
from __future__ import annotations

import hashlib
import re
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from .. import config as C
from . import registry
from .registry import make_record

SHEET = "Monthly Prices"
PERIOD_RE = re.compile(r"^\d{4}M\d{2}$")
START = "2010-01-01"
NAME = "worldbank_pinksheet_monthly"


def find_file(raw_dir: Path | None = None) -> Path | None:
    raw_dir = raw_dir or C.RAW_DIR
    files = sorted(raw_dir.rglob("CMO-*.xlsx"))
    return files[-1] if files else None


def parse_pinksheet(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Қайтарады: (long: date, series, unit, value) және (series бойынша coverage)."""
    raw = pd.read_excel(path, sheet_name=SHEET, header=None)
    first = next((i for i in range(len(raw)) if PERIOD_RE.match(str(raw.iat[i, 0]))), None)
    if first is None or first < 2:
        raise ValueError(f"'{SHEET}' парағында 'YYYYMmm' кезең қатарлары табылмады — формат өзгерген.")
    names = [re.sub(r"\s*\*+\s*$", "", str(x)).strip() for x in raw.iloc[first - 2, 1:]]
    units = [str(x).strip().strip("()") for x in raw.iloc[first - 1, 1:]]
    if len(set(names)) != len(names) or any(n in ("", "nan") for n in names):
        raise ValueError("Баған атаулары бос немесе қайталанады — формат өзгерген.")

    body = raw.iloc[first:].copy()
    body = body[body.iloc[:, 0].astype(str).str.match(PERIOD_RE)]
    body.columns = ["period"] + names
    body["date"] = pd.to_datetime(body["period"].str.replace("M", "-") + "-01")
    body = body[body["date"] >= START]

    long = body.melt(id_vars="date", value_vars=names, var_name="series", value_name="value")
    long["value"] = pd.to_numeric(long["value"], errors="coerce")  # '…' -> NaN
    unit_of = dict(zip(names, units))
    long["unit"] = long["series"].map(unit_of)

    n_expected = body["date"].nunique()
    cov = (long.groupby("series").agg(n_obs=("value", "count"),
                                      first_obs=("date", lambda s: s[long.loc[s.index, "value"].notna()].min()),
                                      last_obs=("date", lambda s: s[long.loc[s.index, "value"].notna()].max()))
           .reset_index())
    cov["unit"] = cov["series"].map(unit_of)
    cov["n_expected"] = n_expected
    cov["n_missing"] = cov["n_expected"] - cov["n_obs"]
    cov = cov[["series", "unit", "first_obs", "last_obs", "n_obs", "n_expected", "n_missing"]]
    return long.dropna(subset=["value"]).sort_values(["series", "date"]).reset_index(drop=True), cov


def collect_pinksheet(raw_dir: Path | None = None) -> list[dict]:
    kw = dict(frequency="monthly", license="CC BY 4.0 (World Bank Open Data)",
              units="номиналды USD; өлшем бірлігі series бойынша (unit бағанында)",
              source_url="https://www.worldbank.org/en/research/commodity-markets")
    path = find_file(raw_dir)
    if path is None:
        return [make_record(NAME, "World Bank", status="failed", reason="data/raw ішінде CMO-*.xlsx табылмады",
                            procedure="Commodity Markets бетінен 'Monthly prices' Excel файлын жүктеп, "
                                      "data/raw/worldbank_pinksheet/ ішіне салыңыз.", **kw)]
    try:
        long, cov = parse_pinksheet(path)
    except (ValueError, KeyError) as e:
        return [make_record(NAME, "World Bank", status="failed", reason=str(e), **kw)]

    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    fetch = SimpleNamespace(actual_url=f"local file (қолмен жүктелген): {path.name}", sha256=sha,
                            downloaded_at=datetime.fromtimestamp(path.stat().st_mtime, timezone.utc)
                            .isoformat(timespec="seconds"))
    registry.save_processed(long, f"{NAME}_long")
    registry.save_processed(long.pivot(index="date", columns="series", values="value").reset_index(),
                            f"{NAME}_wide")
    registry.save_processed(cov, f"{NAME}_series_coverage")
    rec = make_record(
        NAME, "World Bank", fetch=fetch, df=long, status="collected",
        limitations=("Тек номиналды USD, ағымдағы баға; Қазақстанның ішкі бағасы емес (әлемдік нарық). "
                     "Файлдағы жаңарту күні 2026-12-02 дейін; әр айдың нақты жарияланым күні белгісіз — "
                     "модельде консервативті лаг қажет. Кейбір серия атауларындағы '**' ескертпелері "
                     "'Description' парағында. Мән жоқ ұяшықтар (…) толтырылмаған: "
                     f"{int((cov['n_missing'] > 0).sum())} серияда олқылық бар (series_coverage файлын қараңыз)."),
        procedure="World Bank Commodity Markets -> Pink Sheet -> Monthly prices (Excel).", **kw)
    rec["n_rows"] = len(long)
    return [rec]
