"""Feature Engineering: lag, rolling, күнтізбелік және категориялық белгілер.

МАҢЫЗДЫ (data leakage): барлық lag/rolling белгілер ТЕК өткен апталардан есептеледі.
Rolling_Mean_4 = lag_1..lag_4 орташасы, яғни қазіргі аптаның бағасы белгіге кірмейді.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C

LAG_COLS = [f"lag_{k}" for k in C.LAGS]
CITY_COLS = [f"city_{c}" for c in C.CITIES]
PRODUCT_COLS = [f"product_{p}" for p in C.PRODUCTS]
NUM_COLS = ["year", "month", "week"] + LAG_COLS + ["rolling_mean_4", "rolling_std_4", "price_change"]
FEATURES = CITY_COLS + PRODUCT_COLS + NUM_COLS

# түсіндіру үшін белгілер топтары (one-hot бағандар бір топқа біріктіріледі)
GROUPS = {
    "City": CITY_COLS,
    "Product": PRODUCT_COLS,
    "Year": ["year"],
    "Month": ["month"],
    "Week": ["week"],
    "Lag_1": ["lag_1"],
    "Lag_2": ["lag_2"],
    "Lag_3": ["lag_3"],
    "Lag_4": ["lag_4"],
    "Rolling_Mean_4": ["rolling_mean_4"],
    "Rolling_Std_4": ["rolling_std_4"],
    "Price_Change": ["price_change"],
}
GROUP_KZ = {
    "City": "Қала",
    "Product": "Өнім түрі",
    "Year": "Жыл",
    "Month": "Ай (маусым)",
    "Week": "Жыл аптасы (маусым)",
    "Lag_1": "1 апта бұрынғы баға",
    "Lag_2": "2 апта бұрынғы баға",
    "Lag_3": "3 апта бұрынғы баға",
    "Lag_4": "4 апта бұрынғы баға",
    "Rolling_Mean_4": "Соңғы 4 аптаның орташа бағасы",
    "Rolling_Std_4": "Бағаның өзгергіштігі (4 апта)",
    "Price_Change": "Соңғы аптадағы баға өзгерісі",
}


def _calendar(dates: pd.Series) -> pd.DataFrame:
    iso = dates.dt.isocalendar()
    return pd.DataFrame(
        {"year": dates.dt.year, "month": dates.dt.month, "week": iso.week.astype(int)},
        index=dates.index,
    )


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Train/eval үшін толық feature кестесі (Date, City, Product, Price + FEATURES)."""
    df = df.sort_values(["City", "Product", "Date"]).reset_index(drop=True)
    g = df.groupby(["City", "Product"])["Price"]
    for k in C.LAGS:
        df[f"lag_{k}"] = g.shift(k)
    df["rolling_mean_4"] = df[LAG_COLS].mean(axis=1)
    df["rolling_std_4"] = df[LAG_COLS].std(axis=1, ddof=1)
    df["price_change"] = df["lag_1"] - df["lag_2"]
    df = pd.concat([df, _calendar(df["Date"])], axis=1)
    for c in C.CITIES:
        df[f"city_{c}"] = (df["City"] == c).astype(int)
    for p in C.PRODUCTS:
        df[f"product_{p}"] = (df["Product"] == p).astype(int)
    df = df.dropna(subset=LAG_COLS).reset_index(drop=True)
    return df[["Date", "City", "Product", "Price"] + FEATURES]


def row_features(last_prices: list[float], date: pd.Timestamp, city: str, product: str) -> pd.DataFrame:
    """Бір болжам үшін feature жолы. last_prices — соңғы 4 апта (ескіден жаңаға)."""
    if len(last_prices) < len(C.LAGS):
        raise ValueError("Кемінде 4 апталық тарих қажет.")
    p = [float(x) for x in last_prices[-4:]]
    lag = {f"lag_{k}": p[-k] for k in C.LAGS}
    iso = date.isocalendar()
    row = {
        **{f"city_{c}": int(c == city) for c in C.CITIES},
        **{f"product_{x}": int(x == product) for x in C.PRODUCTS},
        "year": date.year,
        "month": date.month,
        "week": int(iso.week),
        **lag,
        "rolling_mean_4": float(np.mean(p)),
        "rolling_std_4": float(np.std(p, ddof=1)),
        "price_change": lag["lag_1"] - lag["lag_2"],
    }
    return pd.DataFrame([row])[FEATURES]
