"""Болжам жасау: recursive multi-step forecast, интервал, түсіндіру."""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd

from . import config as C
from .explain import local_contributions
from .features import GROUP_KZ, GROUPS, row_features

MAX_HORIZON = 26


class Forecaster:
    def __init__(self):
        if not (C.CLEAN_CSV.exists() and C.META_JSON.exists()):
            raise FileNotFoundError(
                "Модель табылмады. Алдымен іске қосыңыз:  python -m src.train"
            )
        self.df = pd.read_csv(C.CLEAN_CSV, parse_dates=["Date"])
        self.meta = json.loads(C.META_JSON.read_text(encoding="utf-8"))
        self.metrics = json.loads(C.METRICS_JSON.read_text(encoding="utf-8"))
        self.best = "Direct"
        self.direct = json.loads((C.MODELS_DIR/"direct.json").read_text())
        self.models = {n: joblib.load(C.MODELS_DIR / f) for n, f in self.meta["models"].items()}
        self.last_date = self.df["Date"].max()

    # ---------------------------------------------------------- көмекші
    def check(self, city: str, product: str, model: str | None = None):
        if city not in C.CITIES:
            raise ValueError(f"Белгісіз қала: {city}. Мүмкін: {C.CITIES}")
        if product not in C.PRODUCTS:
            raise ValueError(f"Белгісіз өнім: {product}. Мүмкін: {C.PRODUCTS}")
        if model not in (None, "Direct") and model not in self.models:
            raise ValueError(f"Белгісіз модель: {model}. Мүмкін: {list(self.models)}")

    def group(self, city: str, product: str) -> pd.DataFrame:
        g = self.df[(self.df["City"] == city) & (self.df["Product"] == product)]
        return g.sort_values("Date").reset_index(drop=True)

    def latest_price(self, city: str, product: str) -> float:
        return float(self.group(city, product)["Price"].iloc[-1])

    # ---------------------------------------------------------- болжам
    def forecast(self, city: str, product: str, horizon: int = 4, model: str | None = None) -> dict:
        self.check(city, product, model)
        if not 1 <= horizon <= MAX_HORIZON:
            raise ValueError(f"horizon 1..{MAX_HORIZON} аралығында болуы керек.")
        name = model or self.best
        if name == "Direct":
            points=self.direct["paths"][city+"_"+product][:horizon]
            return dict(city=city,product=product,model=name,horizon=horizon,
                last_date=self.last_date.date().isoformat(),last_price=self.latest_price(city,product),
                forecast=points, interval_note="Аралық өнім мен мерзім бойынша валидациядағы абсолют қатенің 80-процентилінен есептелді. Нақты қамту үлесі ML зертханасында көрсетілген.")
        mdl = self.models[name]
        hist = self.group(city, product)
        prices = [float(x) for x in hist["Price"].tail(4)]
        last_date = hist["Date"].iloc[-1]
        q10, q90 = -self.meta["bands"][name], self.meta["bands"][name]

        out = []
        for h in range(1, horizon + 1):
            d = last_date + pd.Timedelta(days=7 * h)
            y = float(mdl.predict(row_features(prices, d, city, product))[0])
            prices.append(y)
            w = np.sqrt(h)  # белгісіздік горизонтпен өседі (шамамен)
            out.append({
                "date": d.date().isoformat(),
                "horizon": h,
                "price": round(y, 1),
                "low": round(y * (1 + q10 * w), 1),
                "high": round(y * (1 + q90 * w), 1),
            })
        return {
            "city": city, "product": product, "model": name, "horizon": horizon,
            "last_date": last_date.date().isoformat(),
            "last_price": float(hist["Price"].iloc[-1]),
            "forecast": out,
            "interval_note": (
                "Интервал — валидациядағы салыстырмалы қатенің 80-процентилі мен √h арқылы "
                "шамамен алынған; ұзақ горизонтта сенімділік төмендейді."
            ),
        }

    # ---------------------------------------------------------- түсіндіру
    def explain(self, city: str, product: str, model: str | None = None, horizon: int = 1) -> dict:
        self.check(city, product, model)
        name = model or self.best
        if name == "Direct":
            paths=self.direct["paths"]
            pt=paths[city+"_"+product][horizon-1]
            labels=dict(price="Қазіргі баға",regional="Үш қаладағы апталық медиана өзгерісі",
                city="Қала",product="Өнім",base="Модельдің орташа түзетуі",year_sin="Жыл мезгілі (sin)",
                year_cos="Жыл мезгілі (cos)",cpi="Тұтыну бағалары",food="Азық-түлік индексі",usd="Доллар бағамы",
                brent="Brent",persistence="Соңғы баға",**{"d"+str(n):f"{n} аптадағы өзгеріс" for n in (1,3,8,12)})
            rows=[dict(group=k,label_kz=labels[k],value=round(v,4)) for k,v in pt["effects"].items()]
            imp=[dict(group=k,label_kz=labels[k],importance=float(np.mean([abs(path[horizon-1]["effects"][k]) for path in paths.values()]))) for k in pt["effects"]]
            method=self.direct["scores"][horizon-1]["method"]
            return dict(city=city,product=product,model=name,method="CatBoost TreeSHAP" if method in ("local","macro") else method,
                base_value=self.latest_price(city,product),prediction=pt["price"],
                contributions=sorted(rows,key=lambda x:-abs(x["value"])),global_importance=sorted(imp,key=lambda x:-x["importance"]),
                summary_kz=[f"{horizon} аптадан кейінгі баға — {pt['price']} ₸/кг.",f"Соңғы баға {self.latest_price(city,product)} ₸. Төмендегі үлестер осы бағаға қосылады."],
                disclaimer_kz="Оң жақта соңғы 15 қатардағы орташа абсолют үлес көрсетілген. Үлес экономикалық себепті дәлелдемейді.")
        if horizon != 1:
            raise ValueError("Бұл модель тек бір аптаны түсіндіреді")
        mdl = self.models[name]
        hist = self.group(city, product)
        prices = [float(x) for x in hist["Price"].tail(4)]
        next_date = hist["Date"].iloc[-1] + pd.Timedelta(days=7)
        x = row_features(prices, next_date, city, product)
        pred = float(mdl.predict(x)[0])
        base, contrib, method = local_contributions(mdl, x)

        rows = []
        for g, v in contrib.items():
            col = GROUPS[g][0]
            fv = None if g in ("City", "Product") else float(x[col].iloc[0])
            rows.append({"group": g, "label_kz": GROUP_KZ[g], "value": round(v, 2),
                         "feature_value": None if fv is None else round(fv, 2)})
        rows.sort(key=lambda r: abs(r["value"]), reverse=True)

        summary = [
            f"Келесі аптаға болжам: {pred:,.0f} ₸ (базалық орташа {base:,.0f} ₸).".replace(",", " ")
        ]
        for r in rows[:3]:
            sign = "көтерді" if r["value"] > 0 else "төмендетті"
            summary.append(f"«{r['label_kz']}» болжамды {abs(r['value']):.1f} ₸ {sign}.")

        imp = self.metrics.get("feature_importance", {}) if name == self.meta["best_model"] else {}
        glob = sorted(
            [{"group": g, "label_kz": GROUP_KZ[g], "importance": round(v, 3)} for g, v in imp.items()],
            key=lambda r: r["importance"], reverse=True,
        )
        return {
            "city": city, "product": product, "model": name, "method": method,
            "base_value": round(base, 2), "prediction": round(pred, 2),
            "contributions": rows, "summary_kz": summary, "global_importance": glob,
            "disclaimer_kz": (
                "Бұл түсіндіру модельдің болжамы қандай белгілерге сүйенгенін көрсетеді; "
                "нақты экономикалық себепті дәлелдемейді."
            ),
        }
