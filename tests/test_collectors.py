"""Collector логикасы: желіссіз, httpx.MockTransport және үлгі жауаптармен."""
import json

import httpx
import pandas as pd
import pytest

from src import config as C
from src.collectors import base, public_apis, registry
from src.collectors.base import FetchError, fetch


@pytest.fixture(autouse=True)
def tmp_dirs(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "RAW_DIR", tmp_path / "raw")
    monkeypatch.setattr(C, "DATA_DIR", tmp_path)
    monkeypatch.setattr(registry, "CANONICAL", tmp_path / "processed" / "external")
    monkeypatch.setattr(registry, "SOURCES_CSV", tmp_path / "sources.csv")
    monkeypatch.setattr(registry, "MANIFEST_JSON", tmp_path / "dataset_manifest.json")
    monkeypatch.setattr(registry, "COVERAGE_CSV", tmp_path / "coverage_report.csv")
    monkeypatch.setattr(base.time, "sleep", lambda s: None)


def client(handler):
    return httpx.Client(transport=httpx.MockTransport(handler))


WB = json.dumps([{"page": 1}, [{"date": "2012", "value": 5.1}, {"date": "2011", "value": None},
                                {"date": "2010", "value": 7.1}]]).encode()
FRED = b"observation_date,DCOILBRENTEU\n2010-01-04,80.1\n2010-01-05,.\n2010-01-06,81.0\n"
NASA = json.dumps({"properties": {"parameter": {"T2M": {"201001": -8.2, "201002": -999, "201013": 5.0}}}}).encode()


def test_fetch_writes_raw_unchanged_with_checksum_and_uses_cache():
    calls = []

    def h(req):
        calls.append(1)
        return httpx.Response(200, content=b"raw-bytes")

    r1 = fetch("https://x.test/a", source="s", filename="a.bin", client=client(h))
    r2 = fetch("https://x.test/a", source="s", filename="a.bin", client=client(h))
    assert (C.RAW_DIR / "s" / "a.bin").read_bytes() == b"raw-bytes"
    assert r1.sha256 == r2.sha256 and not r1.from_cache and r2.from_cache and len(calls) == 1


def test_fetch_retries_then_succeeds_and_fails_with_reason():
    n = {"i": 0}

    def flaky(req):
        n["i"] += 1
        return httpx.Response(503) if n["i"] < 3 else httpx.Response(200, content=b"ok")

    assert fetch("https://x.test/b", source="s", filename="b", client=client(flaky)).content == b"ok"
    with pytest.raises(FetchError, match="HTTP 403"):
        fetch("https://x.test/c", source="s", filename="c", client=client(lambda r: httpx.Response(403)))
    with pytest.raises(FetchError, match="әрекеттен кейін"):
        fetch("https://x.test/d", source="s", filename="d", client=client(lambda r: httpx.Response(500)))


def test_parsers():
    wb = public_apis.parse_worldbank(WB)
    assert list(wb["year"]) == [2010, 2012] and wb["value"].notna().all()  # None түсіріліп, реттелген
    fr = public_apis.parse_fred(FRED)
    assert len(fr) == 3 and fr["value"].isna().sum() == 1  # '.' толтырылмайды
    na = public_apis.parse_nasa_power(NASA, "Almaty")
    assert len(na) == 2 and na["value"].isna().sum() == 1 and (na["series"] == "Almaty_T2M").all()
    with pytest.raises(ValueError):
        public_apis.parse_worldbank(b'[{"message": "error"}]')


def test_collect_marks_collected_only_when_downloaded():
    ok = client(lambda r: httpx.Response(200, content=FRED))
    recs = public_apis.collect_fred(client=ok)
    assert all(r["status"] == "collected" and r["sha256"] and r["n_rows"] == 3 for r in recs)
    blocked = client(lambda r: httpx.Response(403))
    recs = public_apis.collect_worldbank(force=True, client=blocked)
    assert all(r["status"] == "failed" and "403" in r["reason"] and r["sha256"] == "" for r in recs)


def test_registry_does_not_overwrite_collected_with_failure():
    good = public_apis.collect_fred(client=client(lambda r: httpx.Response(200, content=FRED)))
    registry.write_registry(good)
    bad = public_apis.collect_fred(force=True, client=client(lambda r: httpx.Response(403)))
    rows = registry.write_registry(bad)
    assert all(r["status"] == "collected" and "сәтсіз" in r["reason"] for r in rows)
    df = pd.read_csv(registry.SOURCES_CSV)
    assert list(df.columns) == registry.FIELDS and (tmp := registry.MANIFEST_JSON).exists()


def test_manual_sources_are_never_marked_collected():
    from src.collectors.manual import manual_records
    recs = manual_records()
    assert len(recs) >= 10 and all(r["status"] == "not_attempted" and r["acquisition_procedure"] for r in recs)


def test_pinksheet_collector_reads_nested_manual_excel(tmp_path, monkeypatch):
    from src.collectors import pinksheet
    # Parser integration is tested against the real project fixture in the repository test run.
    raw = tmp_path / "raw"
    raw.mkdir()
    fixture = C.ROOT / "data" / "raw" / "CMO-Historical-Data-Monthly.xlsx"
    if not fixture.exists():
        pytest.skip("Project Pink Sheet fixture is not present")
    target = raw / "CMO-Historical-Data-Monthly.xlsx"
    target.write_bytes(fixture.read_bytes())
    monkeypatch.setattr(C, "RAW_DIR", raw)
    records = pinksheet.collect_pinksheet(raw)
    assert records[0]["status"] == "collected"
    assert records[0]["n_rows"] > 0
    assert (registry.CANONICAL / "worldbank_pinksheet_monthly_wide.csv").exists()
