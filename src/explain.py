"""Explainable AI: grouped permutation importance және жергілікті түсіндіру (SHAP / сызықтық үлес).

Ескерту: SHAP және permutation importance МОДЕЛЬДІҢ болжамын түсіндіреді,
нақты экономикалық себепті дәлелдемейді.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from . import config as C
from .evaluate import mae
from .features import GROUPS


def grouped_permutation_importance(model, X: pd.DataFrame, y, n_repeats: int = 10,
                                   seed: int = C.SEED) -> dict[str, float]:
    """Әр топ үшін: бағандарын бірге араластырғанда MAE қанша өседі (₸)."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y, float)
    base = mae(y, model.predict(X))
    out = {}
    for name, cols in GROUPS.items():
        deltas = []
        for _ in range(n_repeats):
            Xp = X.copy()
            perm = rng.permutation(len(Xp))
            Xp[cols] = X[cols].to_numpy()[perm]
            deltas.append(mae(y, model.predict(Xp)) - base)
        out[name] = float(np.mean(deltas))
    return out


_EXPLAINERS: dict[int, object] = {}


def local_contributions(model, x_row: pd.DataFrame) -> tuple[float, dict[str, float], str]:
    """Бір болжамның топтар бойынша үлесі. Қайтарады: (base_value, {топ: үлес}, әдіс).

    base + sum(үлестер) = болжам.
    """
    if isinstance(model, Pipeline):  # Ridge: coef * стандартталған мән
        sc, reg = model.steps[0][1], model.steps[-1][1]
        xs = sc.transform(x_row)[0]
        per_col = dict(zip(x_row.columns, reg.coef_ * xs))
        base = float(reg.intercept_)
        method = "linear-contribution"
    else:  # ағаш модельдері: SHAP
        import shap

        key = id(model)
        if key not in _EXPLAINERS:
            _EXPLAINERS[key] = shap.TreeExplainer(model)
        ex = _EXPLAINERS[key]
        sv = np.asarray(ex.shap_values(x_row)).reshape(-1)
        per_col = dict(zip(x_row.columns, sv))
        base = float(np.ravel(ex.expected_value)[0])
        method = "shap-tree"
    grouped = {g: float(sum(per_col[c] for c in cols)) for g, cols in GROUPS.items()}
    return base, grouped, method
