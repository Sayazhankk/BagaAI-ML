"""Pink Sheet parser: Excel құрылымын қайталайтын шағын тест-файл (құрылым фикстурасы, дерек емес)."""
import numpy as np
import pandas as pd
import pytest

from src import config as C
from src.collectors import pinksheet, registry


def make_xlsx(path, extra_header=True, drop_header=False):
    rows = [["World Bank Commodity Price Data (The Pink Sheet)"] + [None] * 3,
            ["monthly prices in nominal US dollars"] + [None] * 3,
            ["(note)"] + [None] * 3,
            ["Updated on test"] + [None] * 3,
            [None, "Wheat, US HRW", "Sugar, world", "Barley **"],
            [None, "($/mt)", "($/kg)", "($/mt)"],
            ["2009M12", 100.0, 0.4, 90.0],            # 2010-ға дейін: түсіріледі
            ["2010M01", 200.0, 0.5, 91.0],
            ["2010M02", 210.0, "…", "…"],
            ["2010M03", 220.0, 0.6, "..."]]
    if drop_header:
        rows = rows[:4] + rows[6:]
    df = pd.DataFrame(rows)
    with pd.ExcelWriter(path) as w:
        df.to_excel(w, sheet_name="Monthly Prices", header=False, index=False)
    return path


def test_parse_values_units_and_missing(tmp_path):
    long, cov = pinksheet.parse_pinksheet(make_xlsx(tmp_path / "CMO-x.xlsx"))
    assert long["date"].min() == pd.Timestamp("2010-01-01")  # 2009 түсірілді
    w = long[long.series == "Wheat, US HRW"]
    assert list(w["value"]) == [200.0, 210.0, 220.0] and w["unit"].iloc[0] == "$/mt"
    assert set(long.series) == {"Wheat, US HRW", "Sugar, world", "Barley"}  # '**' алынды
    assert not long["value"].isna().any()  # NaN жолдары long-та жоқ, толтырылмаған
    sugar = cov.set_index("series").loc["Sugar, world"]
    assert sugar.n_obs == 2 and sugar.n_missing == 1  # олқылық есепте көрсетілді
    barley = cov.set_index("series").loc["Barley"]
    assert barley.n_obs == 1 and barley.last_obs == pd.Timestamp("2010-01-01")


def test_format_change_is_reported_not_guessed(tmp_path):
    with pytest.raises(ValueError, match="формат өзгерген|табылмады"):
        pinksheet.parse_pinksheet(make_xlsx(tmp_path / "CMO-bad.xlsx", drop_header=True))


def test_collect_registers_with_checksum_and_handles_missing_file(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "RAW_DIR", tmp_path / "raw")
    monkeypatch.setattr(registry, "CANONICAL", tmp_path / "processed")
    (tmp_path / "raw").mkdir()
    rec = pinksheet.collect_pinksheet()[0]
    assert rec["status"] == "failed" and "табылмады" in rec["reason"]
    make_xlsx(tmp_path / "raw" / "CMO-Historical-Data-Monthly.xlsx")
    rec = pinksheet.collect_pinksheet()[0]
    assert rec["status"] == "collected" and len(rec["sha256"]) == 64
    assert rec["earliest_observation"] == "2010-01-01" and rec["latest_observation"] == "2010-03-01"
    assert (tmp_path / "processed" / "worldbank_pinksheet_monthly_wide.csv").exists()
