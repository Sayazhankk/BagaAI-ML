"""Official panel for training. Synthetic generator for unit tests only."""
from __future__ import annotations

import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from . import config as C

BASE_PRICE = {"Potato": 200, "Onion": 170, "Carrot": 210, "Sugar": 430, "Cabbage": 180}
# (маусымдық амплитуда, фаза — апта нөмірі)
SEASONALITY = {
    "Potato": (0.12, 20),
    "Onion": (0.10, 30),
    "Carrot": (0.14, 25),
    "Sugar": (0.02, 5),
    "Cabbage": (0.18, 32),
}
CITY_FACTOR = {"Almaty": 1.00, "Astana": 1.07, "Shymkent": 0.94}
ANNUAL_INFLATION = 0.09


def _ar1(rng: np.random.Generator, n: int, phi: float, sigma: float) -> np.ndarray:
    x = np.zeros(n)
    for i in range(1, n):
        x[i] = phi * x[i - 1] + rng.normal(0, sigma)
    return x


def generate_synthetic(seed: int = C.SEED) -> pd.DataFrame:
    """Нақты құрылымға ұқсас синтетикалық апталық баға деректері."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range(C.START_DATE, periods=C.N_WEEKS, freq="7D")
    t = np.arange(len(dates))
    woy = dates.isocalendar().week.to_numpy().astype(float)
    trend = (1 + ANNUAL_INFLATION) ** (t / 52)

    rows = []
    for product in C.PRODUCTS:
        amp, phase = SEASONALITY[product]
        seasonal = 1 + amp * np.sin(2 * np.pi * (woy - phase) / 52)
        national = _ar1(rng, len(t), 0.85, 0.022)  # бүкіл ел бойынша ортақ ауытқу
        for city in C.CITIES:
            local = _ar1(rng, len(t), 0.7, 0.012)
            shocks = (rng.random(len(t)) < 0.02) * rng.normal(0, 0.08, len(t))
            price = (
                BASE_PRICE[product] * CITY_FACTOR[city] * trend * seasonal
                * (1 + national + local + shocks)
            )
            rows.append(
                pd.DataFrame(
                    {"Date": dates, "City": city, "Product": product, "Price": np.round(price)}
                )
            )
    return pd.concat(rows, ignore_index=True)


def load_raw_directory(raw_dir=C.RAW_DIR) -> pd.DataFrame | None:
    """data/raw ішіндегі csv/xlsx файлдарды біріктіреді. Файл жоқ болса None."""
    files = sorted(list(raw_dir.glob("*.csv")) + list(raw_dir.glob("*.xlsx")))
    if not files:
        return None
    frames = []
    unsupported = []
    for f in files:
        # World Bank Pink Sheet — айлық әлемдік тауар бағалары; оның жеке парсері бар.
        # Оны Қазақстанның қала/өнім/апталық retail бағаларымен біріктіруге болмайды.
        if f.name.startswith("CMO-"):
            continue
        df = pd.read_csv(f) if f.suffix.lower() == ".csv" else pd.read_excel(f)
        df = df.rename(columns=lambda c: str(c).strip().lower())
        need = {"date", "city", "product", "price"}
        if not need <= set(df.columns):
            unsupported.append(f"{f.name}: {list(df.columns)}")
            continue
        frames.append(df[["date", "city", "product", "price"]])
    if not frames:
        if unsupported:
            raise ValueError(
                "data/raw ішінен Date, City, Product, Price құрылымындағы файл табылмады. "
                "Арнайы форматтарды тиісті collector арқылы өңдеңіз. "
                + "; ".join(unsupported)
            )
        return None
    out = pd.concat(frames, ignore_index=True)
    out.columns = ["Date", "City", "Product", "Price"]
    out.attrs["n_files"] = len(files)
    return out


def get_dataset(force_synthetic: bool = False) -> pd.DataFrame:
    """Use the verified weekly panel. No implicit demo fallback."""
    if force_synthetic:
        return generate_synthetic()
    source=C.DATA_DIR/'official'/'prices.csv'
    raw=pd.read_csv(source)
    city={v:k for k,v in C.CITY_KZ.items()}
    prod={v:k for k,v in C.PRODUCT_KZ.items()}
    use=raw[raw.city.isin(city)&raw['product'].isin(prod)].copy()
    use['City']=use.city.map(city)
    use['Product']=use['product'].map(prod)
    df=use.rename(columns={'date':'Date','price':'Price'})[['Date','City','Product','Price']]
    if df.duplicated(['Date','City','Product']).any() or len(df)!=15*df.Date.nunique() or len(df)<3105 or not df.Price.gt(0).all():
        raise ValueError('Invalid weekly panel')
    info=dict(type='stat.gov.kz',is_synthetic=False,n_files=int(use.source_id.nunique()),note='Ұлттық статистика бюросы, қалалардағы апталық орташа баға.')
    info["generated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    info["n_rows_raw"] = int(len(df))

    C.DATA_DIR.mkdir(exist_ok=True, parents=True)
    df.to_csv(C.DATASET_CSV, index=False)
    C.SOURCE_JSON.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    return df


def read_source_info() -> dict:
    if C.SOURCE_JSON.exists():
        return json.loads(C.SOURCE_JSON.read_text(encoding="utf-8"))
    return {"type": "unknown", "is_synthetic": None, "note": ""}


if __name__ == "__main__":
    d = get_dataset()
    print(d.shape, read_source_info()["type"])
