"""Provenance тіркеуі: sources.csv, dataset_manifest.json, coverage_report.csv.

Ереже: `status="collected"` ТЕК файл шынымен жүктеліп, оқылғанда қойылады.
Жүктелмесе — `failed` + нақты себеп; әрекет жасалмаса — `not_attempted` + қолмен алу рәсімі.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import pandas as pd

from .. import config as C

FIELDS = [
    "dataset_name", "publisher", "source_url", "download_url", "downloaded_at", "publication_date",
    "earliest_observation", "latest_observation", "frequency", "n_rows", "n_columns", "license",
    "units", "sha256", "status", "reason", "acquisition_procedure", "known_limitations",
]
SOURCES_CSV = C.DATA_DIR / "sources.csv"
MANIFEST_JSON = C.DATA_DIR / "dataset_manifest.json"
COVERAGE_CSV = C.DATA_DIR / "coverage_report.csv"
CANONICAL = C.DATA_DIR / "processed" / "external"


def make_record(dataset_name: str, publisher: str, source_url: str, *, frequency: str, license: str,
                units: str, status: str, reason: str = "", download_url: str = "", fetch=None,
                df: pd.DataFrame | None = None, date_col: str = "date",
                procedure: str = "", limitations: str = "") -> dict:
    rec = {k: "" for k in FIELDS}
    rec.update(dataset_name=dataset_name, publisher=publisher, source_url=source_url,
               download_url=download_url, frequency=frequency, license=license, units=units,
               status=status, reason=reason, acquisition_procedure=procedure,
               known_limitations=limitations)
    if fetch is not None:
        rec.update(download_url=fetch.actual_url, downloaded_at=fetch.downloaded_at, sha256=fetch.sha256)
    if df is not None and len(df):
        d = pd.to_datetime(df[date_col])
        rec.update(earliest_observation=str(d.min().date()), latest_observation=str(d.max().date()),
                   n_rows=len(df), n_columns=df.shape[1])
    return rec


def save_processed(df: pd.DataFrame, name: str):
    CANONICAL.mkdir(parents=True, exist_ok=True)
    df.to_csv(CANONICAL / f"{name}.csv", index=False)


def write_registry(records: list[dict]):
    """Бұрынғы жазбаларды сақтап, аттары бойынша жаңартады."""
    existing = {}
    if SOURCES_CSV.exists():
        for r in pd.read_csv(SOURCES_CSV, dtype=str).fillna("").to_dict("records"):
            existing[r["dataset_name"]] = r
    for r in records:
        old = existing.get(r["dataset_name"])
        # бұрын сәтті жиналған дерек қайта сәтсіз әрекетпен жойылмасын
        if old and old["status"] == "collected" and r["status"] != "collected":
            r = {**old, "reason": f"Соңғы жаңарту сәтсіз: {r['reason']}"}
        existing[r["dataset_name"]] = r
    rows = [existing[k] for k in sorted(existing)]
    C.DATA_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=FIELDS).to_csv(SOURCES_CSV, index=False)
    MANIFEST_JSON.write_text(json.dumps({
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "datasets": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    cov = pd.DataFrame(rows)[["dataset_name", "status", "frequency", "earliest_observation",
                              "latest_observation", "n_rows"]]
    cov.to_csv(COVERAGE_CSV, index=False)
    return rows
