"""Жалпы жүктеу құралдары: retry, rate limit, кэш, шикі файлды өзгертпей сақтау, checksum.

Шикі жауап `data/raw/<source>/<file>` ішіне ӨЗГЕРТІЛМЕЙ жазылады; жанында `<file>.meta.json`
(URL, уақыт, sha256) болады. Бар файл қайта жүктелмейді (кэш), `force=True` болмаса.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from datetime import datetime, timezone

import httpx

from .. import config as C

_last_call: dict[str, float] = {}


class FetchError(RuntimeError):
    """Жүктеу сәтсіз болды. Хабарламада нақты себеп болады."""


@dataclass
class FetchResult:
    path: str
    content: bytes
    actual_url: str
    sha256: str
    downloaded_at: str
    from_cache: bool


def fetch(url: str, params: dict | None = None, *, source: str, filename: str,
          force: bool = False, retries: int = 3, min_interval: float = 1.0,
          timeout: float = 60.0, client: httpx.Client | None = None,
          headers: dict | None = None) -> FetchResult:
    folder = C.RAW_DIR / source
    path = folder / filename
    meta_path = folder / (filename + ".meta.json")

    if path.exists() and meta_path.exists() and not force:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        return FetchResult(str(path), path.read_bytes(), meta["actual_url"], meta["sha256"],
                           meta["downloaded_at"], True)

    own = client is None
    client = client or httpx.Client(follow_redirects=True, timeout=timeout,
                                    headers={"User-Agent": "BagaAI-research/2.0", **(headers or {})})
    last_err = "unknown"
    try:
        for attempt in range(1, retries + 1):
            wait = min_interval - (time.monotonic() - _last_call.get(source, 0.0))
            if wait > 0:
                time.sleep(wait)
            _last_call[source] = time.monotonic()
            try:
                r = client.get(url, params=params)
                r.raise_for_status()
                content, actual = r.content, str(r.request.url)
                break
            except httpx.HTTPStatusError as e:
                last_err = f"HTTP {e.response.status_code}"
                if e.response.status_code in (400, 401, 403, 404):  # қайталаудың мәні жоқ
                    raise FetchError(f"{url}: {last_err}") from e
            except httpx.HTTPError as e:
                last_err = f"{type(e).__name__}: {e}"
            time.sleep(min(2 ** attempt, 10))
        else:
            raise FetchError(f"{url}: {retries} әрекеттен кейін сәтсіз ({last_err})")
    finally:
        if own:
            client.close()

    folder.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    sha = hashlib.sha256(content).hexdigest()
    ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
    meta_path.write_text(json.dumps({"actual_url": actual, "sha256": sha, "downloaded_at": ts,
                                     "bytes": len(content)}, indent=2), encoding="utf-8")
    return FetchResult(str(path), content, actual, sha, ts, False)
