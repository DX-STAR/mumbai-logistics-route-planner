"""
data/generate_dataset.py
Generate 5,000 realistic synthetic delivery scenarios for Mumbai.
No external API calls — all simulation using config/settings.py helpers.
"""

import sys
import os
import csv
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from config.settings import (
    LOCATIONS, LOCATION_NAMES, LOCATION_TO_IDX,
    DATASET_PATH, BASE_SPEED_KMPH, PEAK_HOURS,
    haversine, simulated_congestion, simulated_road_quality, simulated_toll,
    NUM_FEATURES, FEATURE_COLS,
)

# ── Hour probability distribution (weighted toward peak hours) ────────────────
_HOURS = list(range(7, 21))  # 7 AM – 8 PM
_HOUR_WEIGHTS = [
    0.04, 0.09, 0.10, 0.07,   # 7,8,9,10
    0.06, 0.05, 0.05, 0.05,   # 11,12,13,14
    0.06, 0.08, 0.10, 0.08,   # 15,16,17,18
    0.09, 0.08,               # 19,20
]
_HOUR_WEIGHTS = [w / sum(_HOUR_WEIGHTS) for w in _HOUR_WEIGHTS]


def load_locations() -> dict:
    """Return the LOCATIONS dict from settings."""
    return LOCATIONS


def simulate_osrm_duration(distance_km: float, congestion: float, rng: np.random.RandomState) -> float:
    """
    Simulated road duration in minutes.
    duration = (distance / (speed / congestion)) * 60 + noise
    """
    speed = BASE_SPEED_KMPH / congestion
    duration = (distance_km / speed) * 60
    duration *= rng.uniform(0.92, 1.08)
    return max(1.0, round(duration, 2))


def simulate_delay(duration_min: float, congestion: float) -> float:
    """Estimated delay relative to free-flow travel time."""
    delay = duration_min * (1.0 - 1.0 / congestion)
    return max(0.0, round(delay, 2))


def _greedy_next(current: str, remaining: list) -> str:
    """Pick nearest unvisited stop (straight-line) as temporary ordering."""
    c = LOCATIONS[current]
    best = min(
        remaining,
        key=lambda s: haversine(c["lat"], c["lon"],
                                LOCATIONS[s]["lat"], LOCATIONS[s]["lon"])
    )
    return best


def generate_single_scenario(scenario_id: int, rng: np.random.RandomState) -> list:
    """
    Generate all data rows for one delivery scenario.
    Returns list of dicts; label columns are empty (filled by labeler).
    """
    warehouse = rng.choice(LOCATION_NAMES)

    # Number of stops — realistic Mumbai delivery distribution
    n_stops_choices = [2, 3, 3, 4, 4, 4, 5, 5, 6]
    n_stops = rng.choice(n_stops_choices)

    candidates = [l for l in LOCATION_NAMES if l != warehouse]
    stops = list(rng.choice(candidates, size=min(n_stops, len(candidates)), replace=False))

    hour = int(rng.choice(_HOURS, p=_HOUR_WEIGHTS))
    vehicle_cap = rng.choice([20, 30, 40, 50, 60, 80])
    packages = rng.randint(n_stops, max(n_stops + 1, vehicle_cap))

    rows = []
    current = warehouse
    remaining = list(stops)
    step_num = 0
    steps_done = 0

    while len(remaining) > 0:
        for dest in remaining:
            o = LOCATIONS[current]
            d = LOCATIONS[dest]
            straight_dist = haversine(o["lat"], o["lon"], d["lat"], d["lon"])
            road_dist = straight_dist * rng.uniform(1.10, 1.25)

            cong = simulated_congestion(d["lat"], d["lon"], hour)
            cong *= rng.uniform(0.85, 1.15)
            cong = min(2.5, max(1.0, cong))

            duration = simulate_osrm_duration(road_dist, cong, rng)
            delay = simulate_delay(duration, cong)
            quality = simulated_road_quality(current, dest)
            toll = simulated_toll(road_dist, hour)

            deadline = hour + rng.choice([1, 2, 2, 3, 3, 4])
            urgency = max(0.0, min(1.0, (hour - (deadline - 2)) / 2.0))

            remaining_cap_ratio = max(0.0, (packages - steps_done) / vehicle_cap)
            is_peak = int(hour in PEAK_HOURS)

            row = {
                "scenario_id": scenario_id,
                "step": step_num,
                "current_location": current,
                "dest_location": dest,
                "origin_lat": o["lat"],
                "origin_lon": o["lon"],
                "dest_lat": d["lat"],
                "dest_lon": d["lon"],
                "road_distance_km": round(road_dist, 3),
                "road_duration_min": duration,
                "live_congestion_factor": round(cong, 4),
                "live_delay_min": delay,
                "road_quality_score": quality,
                "toll_cost_inr": toll,
                "time_window_urgency": round(urgency, 4),
                "vehicle_remaining_cap": round(remaining_cap_ratio, 4),
                "hour_of_day": hour,
                "is_peak_hour": is_peak,
                "label_next_stop": "",
                "label_idx": -1,
            }
            rows.append(row)

        # Advance current using greedy ordering (label overwritten by OR-Tools)
        if remaining:
            next_stop = _greedy_next(current, remaining)
            current = next_stop
            remaining.remove(next_stop)
            step_num += 1
            steps_done += 1

    return rows


def generate_dataset(n_scenarios: int = 5000, output_path: str = None) -> str:
    """
    Generate n_scenarios synthetic delivery scenarios and save to CSV.
    Returns path to saved CSV.
    """
    if output_path is None:
        output_path = DATASET_PATH

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    all_rows = []
    t0 = time.time()

    for sid in range(n_scenarios):
        rng = np.random.RandomState(sid)
        rows = generate_single_scenario(sid, rng)
        all_rows.extend(rows)

        if (sid + 1) % 1000 == 0:
            elapsed = time.time() - t0
            print(f"  Generated {sid+1}/{n_scenarios} scenarios "
                  f"({len(all_rows)} rows, {elapsed:.1f}s)")

    # Write CSV
    if all_rows:
        fieldnames = list(all_rows[0].keys())
        with open(output_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(all_rows)

    total_steps = sum(1 for r in all_rows if r["label_next_stop"] == "")
    avg_steps = len(all_rows) / n_scenarios if n_scenarios else 0

    print(f"\n✅ Dataset generated:")
    print(f"   Total rows     : {len(all_rows):,}")
    print(f"   Scenarios       : {n_scenarios:,}")
    print(f"   Avg rows/scen   : {avg_steps:.1f}")
    print(f"   Saved to        : {output_path}")
    return output_path


if __name__ == "__main__":
    generate_dataset(5000)
