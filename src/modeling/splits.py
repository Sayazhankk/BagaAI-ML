"""Strict zero-leakage chronological train / validation / test split definitions."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

HORIZONS: tuple[int, ...] = (1, 4, 12, 26, 39, 52)


@dataclass(frozen=True)
class HorizonSplit:
    horizon: int
    test_cutoff: pd.Timestamp
    val_start: pd.Timestamp
    tr_inner_end: pd.Timestamp
    tr_inner: np.ndarray
    val: np.ndarray
    train_full: np.ndarray
    test: np.ndarray


def get_horizon_splits(
    weeks: pd.Series, end_dates: pd.Series, y: np.ndarray, h: int
) -> HorizonSplit:
    """Create strict chronological splits where train target dates never overlap test origins
    and inner-train target dates never overlap validation target dates.
    """
    finite = np.isfinite(y)
    w = pd.to_datetime(weeks)
    e = pd.to_datetime(end_dates)

    if h in (1, 4, 12):
        test_cutoff = pd.Timestamp("2026-01-01")
        val_cutoff = test_cutoff - pd.Timedelta(weeks=max(20, h + 12))
        train_full = ((e < test_cutoff) & finite).to_numpy()
        test = ((w >= test_cutoff) & finite).to_numpy()
        tr_inner = ((e < val_cutoff) & finite).to_numpy()
        val = ((w >= val_cutoff) & (e < test_cutoff) & finite).to_numpy()
        tr_inner_end = val_cutoff
        val_start = val_cutoff
    elif h == 26:
        test_cutoff = pd.Timestamp("2026-01-01")
        tr_inner_end = pd.Timestamp("2025-07-01")
        train_full = ((e < test_cutoff) & finite).to_numpy()
        test = ((w >= test_cutoff) & finite).to_numpy()
        tr_inner = ((e < tr_inner_end) & finite).to_numpy()
        val = ((e >= tr_inner_end) & (e < test_cutoff) & finite).to_numpy()
        val_start = tr_inner_end
    elif h == 39:
        test_cutoff = pd.Timestamp("2025-09-01")
        tr_inner_end = pd.Timestamp("2025-04-01")
        train_full = ((e < test_cutoff) & finite).to_numpy()
        test = ((w >= test_cutoff) & finite).to_numpy()
        tr_inner = ((e < tr_inner_end) & finite).to_numpy()
        val = ((e >= tr_inner_end) & (e < test_cutoff) & finite).to_numpy()
        val_start = tr_inner_end
    elif h == 52:
        test_cutoff = pd.Timestamp("2025-06-01")
        tr_inner_end = pd.Timestamp("2025-01-01")
        train_full = ((e < test_cutoff) & finite).to_numpy()
        test = ((w >= test_cutoff) & finite).to_numpy()
        tr_inner = ((e < tr_inner_end) & finite).to_numpy()
        val = ((e >= tr_inner_end) & (e < test_cutoff) & finite).to_numpy()
        val_start = tr_inner_end
    else:
        raise ValueError(f"Unsupported horizon: {h}. Expected one of {HORIZONS}")

    assert train_full.sum() > 0, f"Empty train_full for h={h}"
    assert test.sum() > 0, f"Empty test for h={h}"
    assert tr_inner.sum() > 0, f"Empty tr_inner for h={h}"
    assert val.sum() > 0, f"Empty val for h={h}"

    assert e.iloc[train_full].max() < w.iloc[test].min(), (
        f"Leakage detected for h={h}: train max end {e.iloc[train_full].max()} >= test min week {w.iloc[test].min()}"
    )
    assert e.iloc[tr_inner].max() < e.iloc[val].min(), (
        f"Inner leakage detected for h={h}: tr_inner max end {e.iloc[tr_inner].max()} >= val min end {e.iloc[val].min()}"
    )

    return HorizonSplit(
        horizon=h,
        test_cutoff=test_cutoff,
        val_start=val_start,
        tr_inner_end=tr_inner_end,
        tr_inner=tr_inner,
        val=val,
        train_full=train_full,
        test=test,
    )
