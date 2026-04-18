"""
iteration3_run.py
Iteration 3 — OSM road quality + toll data + delivery history DB.
Run: python iteration3_run.py
"""

import sys
import os
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

print("=" * 60)
print("ITERATION 3 — OSM Road Attributes + History DB")
print("=" * 60)

# ── Test road attributes ──────────────────────────────────────────────────────
print("\n[STEP 1] Fetching OSM road attributes ...")
from rag.road_attributes import RoadAttributeFetcher

fetcher = RoadAttributeFetcher()
test_pairs = [
    ("Andheri",  "Bandra"),
    ("Bandra",   "Dadar"),
    ("Powai",    "Thane"),
    ("Borivali", "Churchgate"),
    ("Kurla",    "Ghatkopar"),
]
print(f"\n{'Segment':<30} {'Quality':>8} {'Toll':>10} {'Highway':>14} {'Source':>10}")
print("-" * 76)
for o, d in test_pairs:
    attr = fetcher.get_attributes(o, d)
    print(f"{o}→{d:<22} "
          f"{attr['road_quality_score']:>8.2f} "
          f"₹{attr['toll_cost_inr']:>8.1f} "
          f"{attr['highway_type']:>14} "
          f"{attr['source']:>10}")

# ── Setup history DB ──────────────────────────────────────────────────────────
print("\n[STEP 2] Setting up delivery history DB ...")
from rag.delivery_history_db import DeliveryHistoryDB

db = DeliveryHistoryDB("rag/delivery_history.db")
db.seed_history(2000)
db.summary()

print("\nLocation context samples:")
for loc in ["Andheri", "Bandra", "Thane", "Colaba"]:
    stats = db.get_location_context(loc)
    print(f"  {loc:<12}: avg_delay={stats['avg_delay_min']:.1f}min, "
          f"on_time={stats['on_time_rate']:.0%}, "
          f"deliveries={stats['total_deliveries']}")

# ── Enrich dataset with OSM road data ─────────────────────────────────────────
print("\n[STEP 3] Enriching dataset with OSM road attributes ...")
from data.enrich_with_osm import enrich_with_road_attributes
enrich_with_road_attributes("data/delivery_dataset.csv")

# ── Re-train ──────────────────────────────────────────────────────────────────
print("\n[STEP 4] Re-training model on enriched data ...")
from model.train_model import train
train()

print("\n" + "=" * 60)
print("✅ Iteration 3 complete")
print("=" * 60)
print("  ✓ OSM road quality data integrated (Overpass API + fallback)")
print("  ✓ Mumbai toll booth locations from OSM")
print("  ✓ RAG delivery history DB created (2,000 records)")
print("  ✓ Dataset enriched with real road quality + toll features")
print("  ✓ Model re-trained with enriched features")
print("\n  Next: Iteration 4 adds route generation engine")
