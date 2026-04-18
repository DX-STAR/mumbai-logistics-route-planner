"""
rag/enricher.py
Re-enriches the synthetic dataset with real OSRM road distances/durations.
Unique (origin, dest) pairs are fetched; rows sharing the same pair are
updated together. API calls are rate-limited (0.5s sleep).
"""

import sys
import os
import csv
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from config.settings import DATASET_PATH
from rag.router import Router


def enrich_dataset_with_osrm(
    csv_path: str = None,
    output_path: str = None,
    max_api_calls: int = 500,
) -> str:
    """
    Updates road_distance_km and road_duration_min columns with real OSRM data
    for up to max_api_calls unique (origin, dest) pairs.
    Returns the output path.
    """
    if csv_path is None:
        csv_path = DATASET_PATH
    if output_path is None:
        output_path = csv_path  # overwrite in-place

    print(f"Loading {csv_path} for OSRM enrichment ...")
    rows = []
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        for row in reader:
            rows.append(row)

    print(f"  {len(rows):,} rows loaded")

    # Find unique pairs
    pairs = sorted(set(
        (r["current_location"], r["dest_location"]) for r in rows
    ))
    pairs_to_fetch = pairs[:max_api_calls]
    print(f"  {len(pairs)} unique pairs; fetching {len(pairs_to_fetch)} via OSRM ...")

    router  = Router()
    segment_cache: dict = {}
    osrm_count = 0

    for i, (orig, dest) in enumerate(pairs_to_fetch):
        seg = router.get_segment(orig, dest)
        segment_cache[(orig, dest)] = seg
        if seg.get("source") == "osrm":
            osrm_count += 1
        if (i + 1) % 50 == 0:
            print(f"    {i+1}/{len(pairs_to_fetch)} pairs fetched "
                  f"({osrm_count} real OSRM)")
        time.sleep(0.5)   # be polite to public OSRM

    # Update rows
    enriched = 0
    for row in rows:
        key = (row["current_location"], row["dest_location"])
        seg = segment_cache.get(key)
        if seg:
            row["road_distance_km"]  = round(seg["distance_km"], 3)
            row["road_duration_min"] = round(seg["duration_min"], 2)
            if seg.get("live_congestion_factor"):
                row["live_congestion_factor"] = seg["live_congestion_factor"]
            if seg.get("live_delay_min") is not None:
                row["live_delay_min"] = seg["live_delay_min"]
            enriched += 1

    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    sim_count = len(pairs_to_fetch) - osrm_count
    print(f"\nOSRM enrichment complete:")
    print(f"   Rows updated        : {enriched:,}")
    print(f"   Real OSRM segments  : {osrm_count}")
    print(f"   Simulation segments : {sim_count}")
    print(f"   Saved to            : {output_path}")
    return output_path


if __name__ == "__main__":
    enrich_dataset_with_osrm(DATASET_PATH, max_api_calls=200)
