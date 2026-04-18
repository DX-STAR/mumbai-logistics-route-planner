"""
config/settings.py
Central settings module - loads Mumbai locations from JSON config.
All location data originates here; logic files import from this module.
"""

import json
import math
import os
import random

# ── Load locations from JSON ──────────────────────────────────────────────────
_CONFIG_DIR = os.path.dirname(os.path.abspath(__file__))
_LOCATIONS_PATH = os.path.join(_CONFIG_DIR, "mumbai_locations.json")

with open(_LOCATIONS_PATH) as _f:
    _raw = json.load(_f)

LOCATIONS: dict = _raw["locations"]  # name → {"lat": float, "lon": float}
LOCATION_NAMES: list = sorted(LOCATIONS.keys())
LOCATION_TO_IDX: dict = {name: i for i, name in enumerate(LOCATION_NAMES)}
IDX_TO_LOCATION: dict = {i: name for i, name in enumerate(LOCATION_NAMES)}
NUM_LOCATIONS: int = len(LOCATION_NAMES)  # 20

# ── Feature column order ──────────────────────────────────────────────────────
FEATURE_COLS = [
    "origin_lat", "origin_lon",
    "dest_lat", "dest_lon",
    "road_distance_km", "road_duration_min",
    "live_congestion_factor", "live_delay_min",
    "road_quality_score", "toll_cost_inr",
    "time_window_urgency", "vehicle_remaining_cap",
    "hour_of_day", "is_peak_hour",
]
NUM_FEATURES = 14

# ── Operational constants ─────────────────────────────────────────────────────
PEAK_HOURS = {8, 9, 10, 17, 18, 19}
BASE_SPEED_KMPH = 25.0

# ── File paths ────────────────────────────────────────────────────────────────
_ROOT = os.path.dirname(_CONFIG_DIR)
MODEL_PATH   = os.path.join(_ROOT, "model", "micro_llm_trained.npz")
SCALER_PATH  = os.path.join(_ROOT, "model", "scaler.json")
DATASET_PATH = os.path.join(_ROOT, "data", "delivery_dataset.csv")

# ── Road quality and toll rate maps (used by road_attributes module) ──────────
ROAD_QUALITY_MAP: dict = {
    "motorway":     1.00,
    "trunk":        0.95,
    "primary":      0.85,
    "secondary":    0.75,
    "tertiary":     0.60,
    "unclassified": 0.45,
    "residential":  0.40,
    "service":      0.35,
}
TOLL_RATE_PER_KM = {
    "motorway": 2.5,
    "trunk":    2.0,
    "primary":  1.2,
    "secondary": 0.5,
}

# ── Helper functions ──────────────────────────────────────────────────────────

def haversine(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in kilometres between two lat/lon points."""
    R = 6371.0
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = math.sin(dlat / 2) ** 2 + math.cos(math.radians(lat1)) * math.cos(
        math.radians(lat2)
    ) * math.sin(dlon / 2) ** 2
    return R * 2 * math.asin(math.sqrt(a))


def is_peak(hour: int) -> bool:
    """True if the given hour falls in Mumbai peak-hour window."""
    return hour in PEAK_HOURS


def simulated_congestion(lat: float, lon: float, hour: int) -> float:
    """
    Returns a congestion multiplier 1.0-2.5 based on known Mumbai zones.
    Uses coordinates from mumbai_locations.json - NOT hardcoded elsewhere.

    Zone definitions (approximate bounding boxes):
      Western Express Highway corridor  - high congestion
      Eastern Express Highway corridor  - high congestion
      Bandra-Kurla Complex              - very high during peak
      South Mumbai CBD                  - moderate-high
      Suburban north (Borivali/Malad)   - moderate
    """
    peak = hour in PEAK_HOURS

    # Western Express Highway corridor: lat 19.05-19.25, lon 72.83-72.87
    in_weh = 19.05 <= lat <= 19.25 and 72.83 <= lon <= 72.87
    # Eastern Express Highway: lat 19.05-19.22, lon 72.89-72.96
    in_eeh = 19.05 <= lat <= 19.22 and 72.89 <= lon <= 72.96
    # BKC / Kurla: lat 19.05-19.09, lon 72.86-72.90
    in_bkc = 19.05 <= lat <= 19.09 and 72.86 <= lon <= 72.90
    # South Mumbai: lat < 19.02
    in_south = lat < 19.02
    # Suburban north: lat > 19.18
    in_north = lat > 19.18

    base = 1.0
    if peak:
        if in_bkc:    base = 2.3
        elif in_weh:  base = 2.0
        elif in_eeh:  base = 1.9
        elif in_south: base = 1.6
        elif in_north: base = 1.5
        else:          base = 1.4
    else:
        if in_bkc:    base = 1.4
        elif in_weh:  base = 1.3
        elif in_eeh:  base = 1.2
        elif in_south: base = 1.2
        else:          base = 1.1

    # Small midnight/early-morning bonus
    if 0 <= hour <= 5:
        base = max(1.0, base - 0.3)

    return min(2.5, base)


def simulated_road_quality(origin_name: str, dest_name: str) -> float:
    """
    Returns road quality 0.4-1.0.
    Proxy: use haversine distance between the two named locations.
      > 5 km  -> likely NH/SH   -> 0.85
      2-5 km  -> mixed          -> 0.65
      < 2 km  -> local roads    -> 0.45
    """
    o = LOCATIONS[origin_name]
    d = LOCATIONS[dest_name]
    dist = haversine(o["lat"], o["lon"], d["lat"], d["lon"])
    if dist > 5.0:
        return 0.85
    elif dist >= 2.0:
        return 0.65
    else:
        return 0.45


def simulated_toll(distance_km: float, hour: int) -> float:
    """
    Estimated toll in INR.
      > 8 km  -> highway-length -> distance * 1.8
      4-8 km  -> medium         -> distance * 0.5
      < 4 km  -> short          -> 0.0
    Peak-hour surcharge: +20 %
    """
    if distance_km > 8.0:
        toll = distance_km * 1.8
    elif distance_km >= 4.0:
        toll = distance_km * 0.5
    else:
        toll = 0.0
    if hour in PEAK_HOURS:
        toll *= 1.20
    return round(toll, 2)


# ── Smoke test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print(f"NUM_LOCATIONS : {NUM_LOCATIONS}")
    print(f"LOCATION_NAMES: {LOCATION_NAMES[:5]} ...")
    print(f"FEATURE_COLS  : {FEATURE_COLS}")
    d = haversine(
        LOCATIONS["Andheri"]["lat"], LOCATIONS["Andheri"]["lon"],
        LOCATIONS["Bandra"]["lat"],  LOCATIONS["Bandra"]["lon"],
    )
    print(f"Andheri->Bandra haversine: {d:.2f} km")
    print(f"Peak hour 9: {is_peak(9)}, hour 14: {is_peak(14)}")
    print(f"Congestion Andheri 9h: {simulated_congestion(19.1136, 72.8697, 9):.2f}")
    print(f"Road quality Andheri->Bandra: {simulated_road_quality('Andheri','Bandra'):.2f}")
    print(f"Toll 12km peak: {simulated_toll(12, 9):.2f} INR")
