"""Деректерді тазалау: күн форматы, атаулар, қайталанулар, бос және қате мәндер."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C


def _parse_dates(s: pd.Series) -> pd.Series:
    out = pd.to_datetime(s, errors="coerce")
    bad = out.isna() & s.notna()
    if bad.any():  # 04.01.2023 сияқты форматтар
        out.loc[bad] = pd.to_datetime(s[bad], errors="coerce", dayfirst=True)
    return out


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Таза dataset және өңдеу есебін қайтарады."""
    rep = {"rows_in": int(len(df))}
    df = df.copy()
    df.columns = [str(c).strip().title() for c in df.columns]

    df["Date"] = _parse_dates(df["Date"])
    if df["Price"].dtype == object:
        df["Price"] = df["Price"].astype(str).str.replace(r"\s", "", regex=True).str.replace(",", ".")
    df["Price"] = pd.to_numeric(df["Price"], errors="coerce")

    for col in ("City", "Product"):
        key = df[col].astype(str).str.strip().str.lower()
        df[col] = key.map(C.ALIASES)
    rep["unknown_names_dropped"] = int(df[["City", "Product"]].isna().any(axis=1).sum())
    rep["bad_dates_dropped"] = int(df["Date"].isna().sum())
    df = df.dropna(subset=["Date", "City", "Product"])

    before = len(df)
    df = df.drop_duplicates(subset=["Date", "City", "Product"], keep="last")
    rep["duplicates_removed"] = int(before - len(df))

    df = df.sort_values(["City", "Product", "Date"]).reset_index(drop=True)

    # қате бағалар: <=0 және жергілікті медианадан 3 есе ауытқитындар
    df.loc[df["Price"] <= 0, "Price"] = np.nan
    med = df.groupby(["City", "Product"])["Price"].transform(
        lambda s: s.shift(1).rolling(9, min_periods=3).median()
    )
    outlier = (df["Price"] > 3 * med) | (df["Price"] < med / 3)
    rep["outliers_fixed"] = int(outlier.sum())
    df.loc[outlier, "Price"] = np.nan

    rep["missing_before_fill"] = int(df["Price"].isna().sum())
    df["Price"] = df.groupby(["City", "Product"])["Price"].transform(
        lambda s: s.ffill(limit=1)
    )
    df = df.dropna(subset=["Price"])

    rep["rows_out"] = int(len(df))
    rep["date_min"] = df["Date"].min().date().isoformat()
    rep["date_max"] = df["Date"].max().date().isoformat()
    rep["n_weeks"] = int(df["Date"].nunique())
    return df[["Date", "City", "Product", "Price"]], rep
