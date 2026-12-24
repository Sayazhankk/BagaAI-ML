"""Baga AI — жоба конфигурациясы (жолдар, қалалар, өнімдер, параметрлер)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROC_DIR = DATA_DIR / "processed"
DATASET_CSV = DATA_DIR / "dataset.csv"
CLEAN_CSV = PROC_DIR / "clean.csv"
SOURCE_JSON = DATA_DIR / "DATA_SOURCE.json"
MODELS_DIR = ROOT / "models"
META_JSON = MODELS_DIR / "meta.json"
REPORTS_DIR = ROOT / "reports"
FIG_DIR = REPORTS_DIR / "figures"
METRICS_JSON = REPORTS_DIR / "metrics.json"
FRONTEND_DIR = ROOT / "frontend"

CITIES = ["Almaty", "Astana", "Shymkent"]
PRODUCTS = ["Potato", "Onion", "Carrot", "Sugar", "Cabbage"]
CITY_KZ = {"Almaty": "Алматы", "Astana": "Астана", "Shymkent": "Шымкент"}
PRODUCT_KZ = {
    "Potato": "Картоп",
    "Onion": "Пияз",
    "Carrot": "Сәбіз",
    "Sugar": "Қант",
    "Cabbage": "Қырыққабат",
}

# stat.gov.kz файлдарындағы атаулар (қазақша / орысша / ағылшынша) -> бірыңғай атау
ALIASES = {
    # қалалар
    "алматы": "Almaty", "г. алматы": "Almaty", "almaty": "Almaty",
    "астана": "Astana", "г. астана": "Astana", "нур-султан": "Astana", "astana": "Astana",
    "шымкент": "Shymkent", "г. шымкент": "Shymkent", "shymkent": "Shymkent",
    # өнімдер
    "картоп": "Potato", "картофель": "Potato", "potato": "Potato",
    "пияз": "Onion", "лук репчатый": "Onion", "лук": "Onion", "onion": "Onion",
    "сәбіз": "Carrot", "морковь": "Carrot", "carrot": "Carrot",
    "қант": "Sugar", "сахар": "Sugar", "сахар-песок": "Sugar", "sugar": "Sugar",
    "қырыққабат": "Cabbage", "капуста": "Cabbage", "капуста белокочанная": "Cabbage",
    "cabbage": "Cabbage",
}

START_DATE = "2023-01-04"
N_WEEKS = 207
SEED = 42

LAGS = [1, 2, 3, 4]
TRAIN_FRAC = 0.70
VAL_FRAC = 0.15  # қалғаны (15%) — test
