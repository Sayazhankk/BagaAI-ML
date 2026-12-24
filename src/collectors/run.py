"""Collector-лерді іске қосу."""
from __future__ import annotations

import argparse

from .manual import manual_records
from .pinksheet import collect_pinksheet
from .public_apis import (
    collect_fred,
    collect_nasa_power,
    collect_worldbank,
)
from .registry import write_registry

COLLECTORS = {
    "worldbank": collect_worldbank,
    "fred": collect_fred,
    "nasa": collect_nasa_power,
}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--source",
        nargs="*",
        choices=[*COLLECTORS, "pinksheet"],
        default=[*COLLECTORS, "pinksheet"],
    )
    ap.add_argument(
        "--force",
        action="store_true",
        help="Кэшті елемей қайта жүктеу",
    )

    args = ap.parse_args(argv)
    records = []

    for source in args.source:
        print(f"[{source}] жүктеу...")
        if source == "pinksheet":
            result = collect_pinksheet()
        else:
            result = COLLECTORS[source](force=args.force)

        for record in result:
            if record["status"] == "collected":
                tail = (
                    f"{record['n_rows']} жол, "
                    f"{record['earliest_observation']}..."
                    f"{record['latest_observation']}"
                )
            else:
                tail = record["reason"]

            print(
                f"  {record['dataset_name']}: "
                f"{record['status']} | {tail}"
            )

        records.extend(result)

    records.extend(manual_records())
    rows = write_registry(records)

    ok = sum(
        record["status"] == "collected"
        for record in rows
    )

    print(
        f"\nЖиналған: {ok} / {len(rows)}. "
        "Тізілім: data/sources.csv"
    )

    return rows


if __name__ == "__main__":
    main()
