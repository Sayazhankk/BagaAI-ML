import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import config as C  # noqa: E402


@pytest.fixture(scope="session", autouse=True)
def trained():
    """Модель жоқ болса, бір рет оқытады."""
    if not (C.META_JSON.exists() and C.CLEAN_CSV.exists() and C.METRICS_JSON.exists()):
        from src import train
        train.main(verbose=False)
