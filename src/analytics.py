"""Market Analytics: қалалар/өнімдер салыстыруы, маусымдық индекс, жылдық өзгеріс."""
from __future__ import annotations

import pandas as pd

from . import config as C


def market_analytics(df: pd.DataFrame) -> dict:
    last = df["Date"].max()
    latest = df[df["Date"] == last].pivot(index="Product", columns="City", values="Price")
    avg = df.pivot_table(index="Product", columns="City", values="Price", aggfunc="mean")

    yoy, seasonality, trend = {}, {}, {}
    for p in C.PRODUCTS:
        s = df[df["Product"] == p].groupby("Date")["Price"].mean().sort_index()
        trend[p] = [{"date": d.date().isoformat(), "price": round(float(v), 1)} for d, v in s.items()]
        if len(s) >= 56:
            now, prev = s.tail(4).mean(), s.iloc[-56:-52].mean()
            yoy[p] = round(float((now / prev - 1) * 100), 1)
        else:
            yoy[p] = None
        idx = s / s.rolling(52, center=True, min_periods=26).mean()
        m = idx.groupby(idx.index.month).mean()
        seasonality[p] = [round(float(m.get(i, float("nan"))), 3) for i in range(1, 13)]

    return {
        "last_date": last.date().isoformat(),
        "latest": {p: {c: float(latest.loc[p, c]) for c in C.CITIES} for p in C.PRODUCTS},
        "avg_price": {p: {c: round(float(avg.loc[p, c]), 1) for c in C.CITIES} for p in C.PRODUCTS},
        "yoy_pct": yoy,
        "seasonality": seasonality,
        "trend": trend,
    }
