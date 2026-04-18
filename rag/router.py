"""
rag/router.py
Road routing via OSRM (free public instance) with full simulation fallback.

OSRMClient   — calls router.project-osrm.org
SimulatedRouter — pure-maths fallback (haversine + config helpers)
Router          — unified API: tries real, falls back automatically
"""

import sys
import os
import math
import time
import json
import random

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from config.settings import (
    LOCATIONS, LOCATION_NAMES,
    BASE_SPEED_KMPH, PEAK_HOURS,
    haversine, simulated_congestion, simulated_road_quality, simulated_toll,
)

# We need simulate_osrm_duration as a plain function — import from settings
# but settings doesn't export it directly; define it here using settings helpers.
import numpy as _np

def _sim_duration(distance_km: float, congestion: float) -> float:
    speed = BASE_SPEED_KMPH / congestion
    duration = (distance_km / speed) * 60
    duration *= _np.random.uniform(0.92, 1.08)
    return max(1.0, round(duration, 2))

def _sim_delay(duration_min: float, congestion: float) -> float:
    delay = duration_min * (1.0 - 1.0 / congestion)
    return max(0.0, round(delay, 2))

# ── OSRM Client ───────────────────────────────────────────────────────────────
class OSRMClient:
    """
    Fetches road routes from the free public OSRM instance.
    Returns distance_km, duration_min, and polyline_coords (for Leaflet).
    """

    def __init__(self):
        self.base_url = "http://router.project-osrm.org"
        self._cache: dict = {}
        try:
            import requests as _r
            self._session = _r.Session()
            self._session.headers["User-Agent"] = "MumbaiLogisticsPlanner/1.0"
            self._requests_available = True
        except ImportError:
            self._requests_available = False

    def _cache_key(self, lat1, lon1, lat2, lon2):
        return (round(lat1, 4), round(lon1, 4), round(lat2, 4), round(lon2, 4))

    def get_route(self, lat1: float, lon1: float, lat2: float, lon2: float) -> dict:
        """
        Returns {distance_km, duration_min, polyline_coords: [[lat,lon]], source}
        or None on failure.
        OSRM uses lon,lat order in the URL.
        """
        key = self._cache_key(lat1, lon1, lat2, lon2)
        if key in self._cache:
            return self._cache[key]

        if not self._requests_available:
            return None

        url = (
            f"{self.base_url}/route/v1/driving/"
            f"{lon1},{lat1};{lon2},{lat2}"
            "?overview=full&geometries=geojson&steps=false"
        )
        try:
            resp = self._session.get(url, timeout=8)
            resp.raise_for_status()
            data = resp.json()
            route = data["routes"][0]
            coords_lonlat = route["geometry"]["coordinates"]
            # Convert from [lon,lat] to [lat,lon] for Leaflet
            polyline = [[c[1], c[0]] for c in coords_lonlat]
            result = {
                "distance_km":    round(route["distance"] / 1000, 3),
                "duration_min":   round(route["duration"] / 60, 2),
                "polyline_coords": polyline,
                "source":         "osrm",
            }
            self._cache[key] = result
            return result
        except Exception:
            return None

    def get_table(self, locations_dict: dict) -> dict:
        """
        locations_dict: {name: (lat, lon)}
        Returns {durations: {(ni,nj): float_min}, distances: {(ni,nj): float_km},
                 source: "osrm"}  or None on failure.
        """
        if not self._requests_available:
            return None

        names = list(locations_dict.keys())
        coords_str = ";".join(
            f"{lon},{lat}" for lat, lon in locations_dict.values()
        )
        url = (
            f"{self.base_url}/table/v1/driving/{coords_str}"
            "?annotations=duration,distance"
        )
        try:
            resp = self._session.get(url, timeout=12)
            resp.raise_for_status()
            data = resp.json()
            dur_matrix  = data["durations"]   # seconds
            dist_matrix = data["distances"]    # metres
            durations, distances = {}, {}
            for i, ni in enumerate(names):
                for j, nj in enumerate(names):
                    if i != j:
                        durations[(ni, nj)]  = round(dur_matrix[i][j] / 60, 2)
                        distances[(ni, nj)]  = round(dist_matrix[i][j] / 1000, 3)
            return {"durations": durations, "distances": distances, "source": "osrm"}
        except Exception:
            return None


# ── Simulated Router ──────────────────────────────────────────────────────────
class SimulatedRouter:
    """
    Fully offline routing using haversine + congestion helpers from settings.
    Produces polylines via linear interpolation (10 points).
    """

    def get_route(self, lat1: float, lon1: float, lat2: float, lon2: float,
                  origin_name: str = None, dest_name: str = None,
                  hour: int = None) -> dict:
        dist = haversine(lat1, lon1, lat2, lon2)
        road_dist = dist * _np.random.uniform(1.10, 1.25)

        cong = 1.3
        if hour is not None:
            cong = simulated_congestion((lat1 + lat2) / 2, (lon1 + lon2) / 2, hour)
        duration = _sim_duration(road_dist, cong)
        delay    = _sim_delay(duration, cong)

        # Linear interpolation polyline (10 pts)
        polyline = [
            [lat1 + (lat2 - lat1) * t / 9, lon1 + (lon2 - lon1) * t / 9]
            for t in range(10)
        ]
        quality = 0.65
        if origin_name and dest_name:
            quality = simulated_road_quality(origin_name, dest_name)
        toll = simulated_toll(road_dist, hour or 12)

        return {
            "distance_km":    round(road_dist, 3),
            "duration_min":   duration,
            "polyline_coords": polyline,
            "live_congestion_factor": round(cong, 4),
            "live_delay_min": delay,
            "road_quality_score": quality,
            "toll_cost_inr":  toll,
            "source":         "simulation",
        }


# ── Unified Router ────────────────────────────────────────────────────────────
class Router:
    """
    Unified routing API.
    Tries OSRM first; transparently falls back to simulation.
    """

    def __init__(self):
        self.osrm = OSRMClient()
        self.sim  = SimulatedRouter()

    def get_segment(self, origin_name: str, dest_name: str,
                    hour: int = None) -> dict:
        """Returns a complete segment dict for origin → dest."""
        o = LOCATIONS[origin_name]
        d = LOCATIONS[dest_name]
        lat1, lon1 = o["lat"], o["lon"]
        lat2, lon2 = d["lat"], d["lon"]

        result = self.osrm.get_route(lat1, lon1, lat2, lon2)

        if result is None:
            result = self.sim.get_route(lat1, lon1, lat2, lon2,
                                        origin_name, dest_name, hour)
        else:
            # Augment OSRM result with simulated traffic & road data
            cong = simulated_congestion((lat1 + lat2) / 2, (lon1 + lon2) / 2,
                                         hour or 12)
            result["live_congestion_factor"] = round(cong, 4)
            result["live_delay_min"] = round(
                result["duration_min"] * (cong - 1), 2
            )
            result["road_quality_score"] = simulated_road_quality(origin_name, dest_name)
            result["toll_cost_inr"]      = simulated_toll(result["distance_km"], hour or 12)

        result["origin"]      = origin_name
        result["destination"] = dest_name
        return result

    def get_full_matrix(self, location_names: list,
                        hour: int = None) -> dict:
        """
        Returns {(origin, dest): segment_dict} for all pairs.
        Always uses individual route calls to get polylines.
        """
        matrix = {}
        
        for ni in location_names:
            for nj in location_names:
                if ni != nj:
                    matrix[(ni, nj)] = self.get_segment(ni, nj, hour)
        
        source = "osrm" if any(seg.get("source") == "osrm" for seg in matrix.values()) else "simulation"
        print(f"  Matrix fetched: {len(matrix)} segments via {source}")
        return matrix


# ── Smoke test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    router = Router()
    test_pairs = [
        ("Andheri",  "Bandra"),
        ("Bandra",   "Dadar"),
        ("Dadar",    "Powai"),
        ("Kurla",    "Thane"),
        ("Borivali", "Colaba"),
    ]
    print("\nReal OSRM Routing Results (fallback to simulation if offline):")
    print(f"{'Route':<30} {'Distance':>10} {'Duration':>10} {'Source':>12}")
    print("-" * 65)
    for o, d in test_pairs:
        seg = router.get_segment(o, d)
        print(f"{o} → {d:<20} "
              f"{seg['distance_km']:>8.1f}km "
              f"{seg['duration_min']:>8.1f}min "
              f"{seg['source']:>12}")
