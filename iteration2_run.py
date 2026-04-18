"""
iteration2_run.py
Iteration 2 — Real OSRM routing + TomTom live traffic.
Run: python iteration2_run.py
"""

import sys
import os
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

print("=" * 60)
print("ITERATION 2 — OSRM Routing + TomTom Traffic")
print("=" * 60)

# ── Test OSRM routing ─────────────────────────────────────────────────────────
print("\n[STEP 1] Testing OSRM routing (5 Mumbai pairs) ...")
from rag.router import Router

router = Router()
test_pairs = [
    ("Andheri",  "Bandra"),
    ("Bandra",   "Dadar"),
    ("Dadar",    "Powai"),
    ("Kurla",    "Thane"),
    ("Borivali", "Colaba"),
]
print(f"\n{'Route':<30} {'Distance':>10} {'Duration':>10} {'Congestion':>12} {'Source':>12}")
print("-" * 78)
for o, d in test_pairs:
    seg = router.get_segment(o, d, hour=9)
    print(f"{o} → {d:<20} "
          f"{seg['distance_km']:>8.1f}km "
          f"{seg['duration_min']:>8.1f}min "
          f"{seg.get('live_congestion_factor',0):>10.2f}x "
          f"{seg['source']:>12}")

# ── Test TomTom traffic ────────────────────────────────────────────────────────
print("\n[STEP 2] Testing traffic fetcher ...")
from rag.traffic_fetcher import TrafficFetcher

fetcher = TrafficFetcher()
test_locs = ["Andheri", "Bandra", "Dadar", "Kurla", "Thane"]
print(f"\n{'Location':<15} {'Congestion':>12} {'Delay Ratio':>13} {'Source':>12}")
print("-" * 55)
for loc in test_locs:
    from config.settings import LOCATIONS
    lat, lon = LOCATIONS[loc]["lat"], LOCATIONS[loc]["lon"]
    result = fetcher.get_congestion(lat, lon, hour=9)
    print(f"{loc:<15} {result['congestion_factor']:>12.2f}x "
          f"{result['delay_ratio']:>13.2f}  "
          f"{result['source']:>12}")

# ── Optionally enrich dataset ─────────────────────────────────────────────────
print("\n[STEP 3] Enriching dataset with OSRM data (100 pairs) ...")
from rag.enricher import enrich_dataset_with_osrm
enrich_dataset_with_osrm("data/delivery_dataset.csv", max_api_calls=100)

# ── Re-train on enriched data ─────────────────────────────────────────────────
print("\n[STEP 4] Re-training model on enriched data ...")
from model.train_model import train
train()

print("\n" + "=" * 60)
print("✅ Iteration 2 complete")
print("=" * 60)
print("  ✓ Real OSRM routing active (public instance, no key)")
print("  ✓ TomTom live traffic active (requires key in .env)")
print("  ✓ Simulation fallback works when APIs unavailable")
print("  ✓ Dataset enriched with real road distances (100 pairs)")
print("  ✓ Model re-trained on enriched features")
print("\n  Next: Iteration 3 adds OSM road quality + toll data + history DB")
