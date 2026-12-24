import numpy as np
import pandas as pd

from src import config as C
from src.data_collection import generate_synthetic, load_raw_directory
from src.evaluate import chronological_split
from src.features import FEATURES, build_features, row_features
from src.preprocessing import clean


def test_dataset_shape_and_columns():
    df = generate_synthetic()
    assert len(df) == C.N_WEEKS * len(C.CITIES) * len(C.PRODUCTS) == 3105
    assert list(df.columns) == ["Date", "City", "Product", "Price"]
    assert df["Date"].min() == pd.Timestamp("2023-01-04")


def test_clean_handles_dirty_data():
    df = generate_synthetic().head(300).copy()
    df["Product"] = df["Product"].replace({"Potato": "Картоп"})
    df.loc[5, "Price"] = np.nan
    df.loc[6, "Price"] = -10
    df = pd.concat([df, df.iloc[:3]])  # қайталанулар
    out, rep = clean(df)
    assert out["Price"].notna().all() and (out["Price"] > 0).all()
    assert rep["duplicates_removed"] >= 3
    assert not out.duplicated(["Date", "City", "Product"]).any()


def test_no_data_leakage_in_features():
    out, _ = clean(generate_synthetic())
    feat = build_features(out)
    # lag_1 нақты алдыңғы аптаның бағасы болуы керек
    r = feat[(feat.City == "Almaty") & (feat.Product == "Sugar")].reset_index(drop=True)
    full = out[(out.City == "Almaty") & (out.Product == "Sugar")].sort_values("Date").reset_index(drop=True)
    i = 50
    row = r[r.Date == full.Date[i]].iloc[0]
    assert row["lag_1"] == full.Price[i - 1] and row["lag_4"] == full.Price[i - 4]
    assert row["rolling_mean_4"] == np.mean(full.Price[i - 4:i])
    # қазіргі баға өзгерсе, белгілер өзгермеуі керек
    changed = out.copy()
    mask = (changed.City == "Almaty") & (changed.Product == "Sugar") & (changed.Date == full.Date[i])
    changed.loc[mask, "Price"] = 99999
    feat2 = build_features(changed)
    r2 = feat2[(feat2.City == "Almaty") & (feat2.Product == "Sugar") & (feat2.Date == full.Date[i])].iloc[0]
    assert (r2[FEATURES] == row[FEATURES]).all()


def test_single_row_features_match_training_features():
    out, _ = clean(generate_synthetic())
    feat = build_features(out)
    row = feat[(feat.City == "Astana") & (feat.Product == "Onion")].iloc[30]
    g = out[(out.City == "Astana") & (out.Product == "Onion")].sort_values("Date").reset_index(drop=True)
    idx = g.index[g.Date == row.Date][0]
    x = row_features(list(g.Price[idx - 4:idx]), row.Date, "Astana", "Onion")
    assert np.allclose(x.iloc[0].to_numpy(float), row[FEATURES].to_numpy(float))


def test_chronological_split_has_no_overlap():
    out, _ = clean(generate_synthetic())
    tr, va, te, info = chronological_split(build_features(out))
    assert tr.Date.max() < va.Date.min()
    assert va.Date.max() < te.Date.min()
    assert info["train"]["rows"] + info["validation"]["rows"] + info["test"]["rows"] == len(build_features(out))


def test_pinksheet_is_not_misread_as_retail_price_dataset(tmp_path):
    # Pink Sheet has a separate parser and must not be forced into Date/City/Product/Price.
    (tmp_path / "CMO-Historical-Data-Monthly.xlsx").touch()
    assert load_raw_directory(tmp_path) is None


def test_unsupported_root_file_does_not_silently_become_training_data(tmp_path):
    (tmp_path / "other.csv").write_text("observation_date,value\n2024-01-01,12\n", encoding="utf-8")
    import pytest
    with pytest.raises(ValueError, match="Date, City, Product, Price"):
        load_raw_directory(tmp_path)
