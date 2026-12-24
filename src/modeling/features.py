"""Leakage-free macro, commodity, spatial, seasonality & price-history feature engineering.

All external macro indicators (BNS CPI, NBK USD/KZT, World Bank Pink Sheet) are aligned
with a 2-month publication lag: week `t` sees macro month `month(t) - 2`.
Historical annual national growth rates use December prices from `year(t) - 2`.
Horizon-specific seasonal returns strictly aggregate completed pairs with `end < week`.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATA_DIR = Path("data")
HISTORY_DIR = DATA_DIR / "history"
OFFICIAL_DIR = DATA_DIR / "official"
WB_PATH = DATA_DIR / "processed" / "external" / "worldbank_pinksheet_monthly_wide.csv"

WB_COMMODITIES = [
    "Crude oil, Brent",
    "Sugar, world",
    "Wheat, US HRW",
    "Sunflower oil",
    "Rice, Thai 5%",
    "Urea",
]

CAT_FEATURES = ["city", "product"]

FEATURE_GROUPS: dict[str, list[str]] = {
    "price_history": [
        "price",
        "d1",
        "d4",
        "d12",
        "d52",
    ],
    "spatial_regional": [
        "city_spread",
        "reg_d1",
        "reg_d4",
    ],
    "seasonality": [
        "sin_1",
        "cos_1",
        "target_sin_1",
        "target_cos_1",
    ],
    "macro_fx": [
        "prior_growth",
        "fx_trend",
        "food",
        "cpi",
        "usd",
        "usd_pct_3m",
        "expected_change_pp",
    ],
    "world_bank": [
        "brent",
        "matched_commodity_3m",
    ],
}

ALL_MODEL_FEATURES: list[str] = CAT_FEATURES + [
    col for cols in FEATURE_GROUPS.values() for col in cols
]

# Domain mapping of each BNS food product to its primary global cost driver(s)
PRODUCT_COMMODITY_MAP: dict[str, tuple[str, ...]] = {
    "Нан": ("wheat",),
    "Ұн": ("wheat",),
    "Макарон": ("wheat",),
    "Қант": ("sugar",),
    "Күнбағыс майы": ("sunflower",),
    "Күріш": ("rice",),
    "Қарақұмық": ("urea", "brent"),
    "Картоп": ("urea", "brent"),
    "Пияз": ("urea", "brent"),
    "Сәбіз": ("urea", "brent"),
    "Қырыққабат": ("urea", "brent"),
    "Айран": ("wheat", "brent"),
    "Сүзбе": ("wheat", "brent"),
    "Сары май": ("wheat", "brent"),
    "Жұмыртқа": ("wheat", "brent"),
}

# Clean English labels for charts / MODEL_CARD / notebooks
PRODUCT_EN: dict[str, str] = {
    "Айран": "Kefir",
    "Жұмыртқа": "Eggs (10 pcs)",
    "Картоп": "Potato",
    "Күнбағыс майы": "Sunflower oil",
    "Күріш": "Rice",
    "Макарон": "Pasta",
    "Нан": "Bread",
    "Пияз": "Onion",
    "Сары май": "Butter",
    "Сүзбе": "Cottage cheese",
    "Сәбіз": "Carrot",
    "Қант": "Sugar",
    "Қарақұмық": "Buckwheat",
    "Қырыққабат": "Cabbage",
    "Ұн": "Flour",
}

CITY_EN: dict[str, str] = {
    "Алматы": "Almaty",
    "Астана": "Astana",
    "Атырау": "Atyrau",
    "Ақтау": "Aktau",
    "Ақтөбе": "Aktobe",
    "Жезқазған": "Zhezkazgan",
    "Көкшетау": "Kokshetau",
    "Орал": "Oral",
    "Павлодар": "Pavlodar",
    "Петропавл": "Petropavl",
    "Семей": "Semey",
    "Талдықорған": "Taldykorgan",
    "Тараз": "Taraz",
    "Түркістан": "Turkistan",
    "Шымкент": "Shymkent",
    "Қарағанды": "Karaganda",
    "Қонаев": "Konaev",
    "Қостанай": "Kostanay",
    "Қызылорда": "Kyzylorda",
    "Өскемен": "Oskemen",
}


def build_macro_panel() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build monthly macro + World Bank panel (2010-01 to 2026-11) and long-run growth medians."""
    fao = pd.read_csv(HISTORY_DIR / "fao.csv")
    fao["date"] = pd.to_datetime(
        dict(year=fao["Year"], month=fao["Months Code"] - 7000, day=1)
    )
    idx = fao.pivot(index="date", columns="Item Code", values="Value")[[23012, 23013]]
    idx.columns = ["cpi", "food"]
    yoy = idx.pct_change(12, fill_method=None) * 100.0

    local = pd.read_csv(OFFICIAL_DIR / "economy.csv")
    local.index = pd.to_datetime(local["month"])
    panel = local[["food", "cpi"]].combine_first(yoy).sort_index().loc["2010-01":].copy()
    panel["usd"] = local["usd"]
    panel["source"] = np.where(panel.index.year >= 2023, "BNS", "FAOSTAT")

    wb = pd.read_csv(WB_PATH, index_col=0, parse_dates=True)
    panel = panel.join(wb[WB_COMMODITIES])

    expected_idx = pd.date_range("2010-01", "2026-11", freq="MS")
    assert panel.index.equals(expected_idx), f"Unexpected macro calendar: {panel.index.min()}..{panel.index.max()}"
    assert panel[["food", "cpi"] + WB_COMMODITIES].notna().all().all(), "Missing values in core macro series"

    # Past-only expanding Ridge estimate of next-month food inflation change (pp)
    x = panel[["food", "cpi"]].copy()
    x["change"] = panel["food"].diff()
    x["season"] = panel["food"].shift(11)
    x = x.join(panel[WB_COMMODITIES].pct_change(3, fill_method=None))
    y_next = panel["food"].shift(-1) - panel["food"]
    complete = x.notna().all(axis=1)
    preds: dict[pd.Timestamp, float] = {}
    for dt in x.index[x.index.year >= 2015]:
        # Require realized target date strictly before prediction month
        use = complete & (x.index < dt) & y_next.notna()
        reg = make_pipeline(StandardScaler(), Ridge(alpha=48.0)).fit(x.loc[use], y_next.loc[use])
        preds[dt] = float(reg.predict(x.loc[[dt]])[0])

    panel["expected_change_pp"] = pd.Series(preds)
    panel["next_food_yoy"] = panel["food"] + panel["expected_change_pp"]

    # Derived inflation & FX momentum features
    panel["food_vs_cpi"] = panel["food"] - panel["cpi"]
    panel["food_diff_3m"] = panel["food"].diff(3)
    panel["usd_pct_3m"] = panel["usd"].pct_change(3, fill_method=None)
    panel["usd_pct_6m"] = panel["usd"].pct_change(6, fill_method=None)

    # World Bank commodity levels & 3m/6m percentage changes
    short_names = {
        "Crude oil, Brent": "brent",
        "Wheat, US HRW": "wheat",
        "Sugar, world": "sugar",
        "Sunflower oil": "sunflower",
        "Rice, Thai 5%": "rice",
        "Urea": "urea",
    }
    panel["brent"] = panel["Crude oil, Brent"]
    for wb_col, short in short_names.items():
        panel[f"{short}_pct_3m"] = panel[wb_col].pct_change(3, fill_method=None)
        panel[f"{short}_pct_6m"] = panel[wb_col].pct_change(6, fill_method=None)

    panel.index.name = "date"

    # Historical national December-to-December product growth rates (lagged 2 years in panel)
    ann = pd.read_csv(HISTORY_DIR / "annual.csv").sort_values(["product", "year"])
    prior = ann[ann["month"] == "December"].pivot(index="year", columns="product", values="kzt")
    growth = prior.pct_change(fill_method=None).expanding().median()

    fx_raw = json.loads((HISTORY_DIR / "fx.json").read_text(encoding="utf-8"))[1]
    fx = pd.Series({int(v["date"]): v["value"] for v in fx_raw if v["value"] is not None}).sort_index()
    growth["fx_trend"] = fx.pct_change(fill_method=None).reindex(growth.index).expanding().median()
    return panel, growth, ann


def _compute_hist_seasonal_ret(
    df: pd.DataFrame, target_ret: np.ndarray, end_dates: pd.Series
) -> np.ndarray:
    """Strictly past-only expanding mean of realized h-week returns by (product, origin_month).

    Only observations whose target date `end < current_week` are included.
    """
    out = np.full(len(df), np.nan, dtype=np.float64)
    tmp = pd.DataFrame(
        {
            "product": df["product"].astype(str).to_numpy(),
            "month": df["week"].dt.month.to_numpy(),
            "week": df["week"].to_numpy(),
            "end": end_dates.to_numpy(),
            "ret": target_ret,
            "idx": np.arange(len(df)),
        }
    )
    # Collapse to cross-city mean per (product, month, end) for clean O(N log N) prefix sums
    valid = tmp.dropna(subset=["ret"])
    if valid.empty:
        return out

    agg = (
        valid.groupby(["product", "month", "end"], sort=True)["ret"]
        .agg(["sum", "count"])
        .reset_index()
    )
    agg_groups = {k: g for k, g in agg.groupby(["product", "month"], sort=False)}

    for key, g_query in tmp.groupby(["product", "month"], sort=False):
        hist = agg_groups.get(key)
        if hist is None:
            continue
        hist_ends = hist["end"].to_numpy()
        cum_sum = np.concatenate([[0.0], np.cumsum(hist["sum"].to_numpy())])
        cum_cnt = np.concatenate([[0], np.cumsum(hist["count"].to_numpy())])
        # strict `<` current week => searchsorted(side='left')
        pos = np.searchsorted(hist_ends, g_query["week"].to_numpy(), side="left")
        cnt = cum_cnt[pos]
        s = cum_sum[pos]
        vals = np.where(cnt > 0, s / np.maximum(cnt, 1), np.nan)
        out[g_query["idx"].to_numpy()] = vals
    return out


def compute_macro_drift_return(df: pd.DataFrame, h: int) -> np.ndarray:
    """Econometric macro-inflation anchor return compounded over h weeks.

    Uses strictly past-only 2-year-lagged historical product growth (`prior_growth`)
    and 2-month-lagged Ridge-projected food YoY inflation (`next_food_yoy`).
    """
    pg = df["prior_growth"].fillna(df["prior_growth"].median()).clip(-0.05, 0.25)
    nf = (df["next_food_yoy"] / 100.0).clip(0.0, 0.30)
    mu = 0.5 * pg + 0.5 * nf
    return (np.power(1.0 + mu, h / 52.0) - 1.0).to_numpy(dtype=np.float64)


def add_horizon_features(
    df: pd.DataFrame, h: int, price_pivot: pd.DataFrame
) -> tuple[pd.DataFrame, np.ndarray, pd.Series, np.ndarray]:
    """Attach horizon-specific target seasonality features, target return y, end date, and target price.

    Returns (df_with_h_features, y_return, end_dates, target_price).
    """
    out = df.copy()
    end_dates = out["week"] + pd.Timedelta(weeks=h)
    target_doy = end_dates.dt.dayofyear.to_numpy(dtype=np.float64)
    out["target_sin_1"] = np.sin(2.0 * np.pi * target_doy / 365.25)
    out["target_cos_1"] = np.cos(2.0 * np.pi * target_doy / 365.25)

    shifted = price_pivot.shift(-h).stack([0, 1], future_stack=True)
    # Match using raw string keys for categorical safety
    mi = pd.MultiIndex.from_arrays(
        [out["week"], out["city"].astype(str), out["product"].astype(str)]
    )
    target_price = shifted.reindex(mi).to_numpy(dtype=np.float64)
    y_ret = target_price / out["price"].to_numpy(dtype=np.float64) - 1.0
    return out, y_ret, end_dates, target_price


def build_feature_panel() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build full leakage-free weekly feature panel across 20 cities and 15 products.

    Returns (panel_df, price_pivot, raw_prices_df, annual_df, macro_df).
    """
    macro, growth, ann = build_macro_panel()
    raw = pd.read_csv(OFFICIAL_DIR / "prices.csv", parse_dates=["date"])
    assert raw["price"].gt(0).all(), "Non-positive prices detected"
    raw["week"] = raw["date"].dt.to_period("W-SUN").dt.start_time + pd.Timedelta(days=1)

    price_pivot = raw.pivot(index="week", columns=["city", "product"], values="price").asfreq("W-TUE")
    assert price_pivot.shape == (207, 300), f"Unexpected pivot shape: {price_pivot.shape}"
    assert price_pivot.iloc[-1].notna().all(), "Latest week has missing city-product cells"

    def flat(tab: pd.DataFrame) -> pd.Series:
        return tab.stack([0, 1], future_stack=True)

    ret_pivot = price_pivot.pct_change(1, fill_method=None)
    feats: dict[str, pd.Series] = {
        "price": flat(price_pivot),
        "log_price": flat(np.log(price_pivot)),
    }

    # Returns across multiple lookbacks
    for k in (1, 2, 4, 8, 12, 26, 52):
        feats[f"d{k}"] = flat(price_pivot.pct_change(k, fill_method=None))

    # Volatility (rolling std of weekly returns, strictly past-including-current)
    for w in (4, 12, 26):
        feats[f"vol_{w}"] = flat(ret_pivot.rolling(w, min_periods=max(2, w // 2)).std())

    # Mean-reversion ratios to moving averages
    for w in (4, 12, 52):
        ma = price_pivot.rolling(w, min_periods=max(2, w // 2)).mean()
        feats[f"ratio_ma{w}"] = flat(price_pivot / ma - 1.0)

    # Position inside 52-week range
    min52 = price_pivot.rolling(52, min_periods=12).min()
    max52 = price_pivot.rolling(52, min_periods=12).max()
    feats["pos_52w"] = flat((price_pivot - min52) / (max52 - min52 + 1e-6))

    df = pd.DataFrame(feats).reset_index().dropna(subset=["price"]).copy()
    df["mom_1_4"] = df["d1"] - df["d4"] / 4.0
    df["mom_4_12"] = df["d4"] - df["d12"] / 3.0

    # Spatial / cross-city features (computed strictly within the same week)
    df["nat_price"] = df.groupby(["week", "product"])["price"].transform("median")
    df["city_spread"] = df["price"] / df["nat_price"] - 1.0
    df["reg_d1"] = df.groupby(["week", "product"])["d1"].transform("median")
    df["reg_d4"] = df.groupby(["week", "product"])["d4"].transform("median")
    df["reg_d12"] = df.groupby(["week", "product"])["d12"].transform("median")
    df["reg_std_d4"] = df.groupby(["week", "product"])["d4"].transform("std")

    # Origin seasonality harmonics
    doy = df["week"].dt.dayofyear.to_numpy(dtype=np.float64)
    df["sin_1"] = np.sin(2.0 * np.pi * doy / 365.25)
    df["cos_1"] = np.cos(2.0 * np.pi * doy / 365.25)
    df["sin_2"] = np.sin(4.0 * np.pi * doy / 365.25)
    df["cos_2"] = np.cos(4.0 * np.pi * doy / 365.25)

    # Historical annual growth rates (lagged 2 years)
    df["lag_year"] = df["week"].dt.year - 2
    df["prior_growth"] = [
        growth.loc[y, p] if (y in growth.index and p in growth.columns) else np.nan
        for y, p in zip(df["lag_year"], df["product"])
    ]
    df["fx_trend"] = df["lag_year"].map(growth["fx_trend"])

    # Macro & World Bank features with 2-month publication lag
    df["macro_month"] = (df["week"].dt.to_period("M") - 2).dt.to_timestamp()
    macro_join_cols = [
        "cpi",
        "food",
        "food_vs_cpi",
        "food_diff_3m",
        "usd",
        "usd_pct_3m",
        "usd_pct_6m",
        "expected_change_pp",
        "next_food_yoy",
        "brent",
        "brent_pct_3m",
        "brent_pct_6m",
        "wheat_pct_3m",
        "wheat_pct_6m",
        "sugar_pct_3m",
        "sugar_pct_6m",
        "sunflower_pct_3m",
        "sunflower_pct_6m",
        "rice_pct_3m",
        "rice_pct_6m",
        "urea_pct_3m",
        "urea_pct_6m",
    ]
    df = df.join(macro[macro_join_cols], on="macro_month")
    assert df["expected_change_pp"].notna().all(), "Missing expected_change_pp after 2-month lag join"

    # Domain-matched commodity price momentum per product
    prod_str = df["product"].astype(str)
    m3 = np.zeros(len(df), dtype=np.float64)
    m6 = np.zeros(len(df), dtype=np.float64)
    for prod, keys in PRODUCT_COMMODITY_MAP.items():
        mask = (prod_str == prod).to_numpy()
        if not mask.any():
            continue
        m3[mask] = df.loc[mask, [f"{k}_pct_3m" for k in keys]].mean(axis=1).to_numpy()
        m6[mask] = df.loc[mask, [f"{k}_pct_6m" for k in keys]].mean(axis=1).to_numpy()
    df["matched_commodity_3m"] = m3
    df["matched_commodity_6m"] = m6

    # Clean up helper columns used only to build matched features
    df = df.drop(columns=["wheat_pct_6m", "sugar_pct_6m", "sunflower_pct_6m", "rice_pct_6m", "urea_pct_6m"])

    # Assign unit for downstream reporting
    unit_map = raw.groupby("product")["unit"].first().to_dict()
    df["unit"] = df["product"].map(unit_map)

    # Fixed sorted categorical dtypes for consistent encoding across splits & GBDTs
    city_dtype = pd.CategoricalDtype(categories=sorted(df["city"].unique().tolist()))
    prod_dtype = pd.CategoricalDtype(categories=sorted(df["product"].unique().tolist()))
    df["city"] = df["city"].astype(city_dtype)
    df["product"] = df["product"].astype(prod_dtype)

    return df, price_pivot, raw, ann, macro
