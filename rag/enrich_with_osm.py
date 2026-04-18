"""
data/enrich_with_osm.py
Re-enriches the delivery dataset with real OSM road quality and toll data.
"""

import sys
import os
import csv
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from config.settings import DATASET_PATH
from rag.road_attributes import RoadAttributeFetcher


def enrich_with_road_attributes(
    csv_path: str = None,
    output_path: str = None,
) -> str:
    """
    Updates road_quality_score and toll_cost_inr columns using OSM Overpass.
    All unique (origin, dest) pairs are fetched (with 0.5s rate limiting).
    """
    if csv_path is None:
        csv_path = DATASET_PATH
    if output_path is None:
        output_path = csv_path

    print(f"Loading {csv_path} for OSM road enrichment ...")
    rows = []
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        for row in reader:
            rows.append(row)

    print(f"  {len(rows):,} rows loaded")

    pairs = sorted(set(
        (r["current_location"], r["dest_location"]) for r in rows
    ))
    print(f"  {len(pairs)} unique (origin, dest) pairs to process ...")

    fetcher = RoadAttributeFetcher()
    attr_cache: dict = {}

    for i, (orig, dest) in enumerate(pairs):
        attr = fetcher.get_attributes(orig, dest)
        attr_cache[(orig, dest)] = attr
        if (i + 1) % 50 == 0:
            print(f"    {i+1}/{len(pairs)} pairs processed")

    # Update rows
    enriched = 0
    for row in rows:
        key = (row["current_location"], row["dest_location"])
        attr = attr_cache.get(key)
        if attr:
            row["road_quality_score"] = attr["road_quality_score"]
            row["toll_cost_inr"]      = attr["toll_cost_inr"]
            enriched += 1

    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nOSM enrichment complete:")
    print(f"   Rows updated : {enriched:,}")
    print(f"   Saved to     : {output_path}")
    return output_path


if __name__ == "__main__":
    enrich_with_road_attributes(DATASET_PATH)
