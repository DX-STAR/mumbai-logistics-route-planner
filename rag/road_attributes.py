"""
rag/road_attributes.py
Fetches real road type, surface, and toll data from OSM Overpass API.
Results are cached in data/osm_cache.json for offline/replay use.

OverpassClient      — raw Overpass API calls + file cache
RoadAttributeFetcher — high-level API returning road quality score & toll cost
"""

import sys
import os
import json
import math
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from config.settings import (
    LOCATIONS, haversine,
    ROAD_QUALITY_MAP, TOLL_RATE_PER_KM,
    simulated_road_quality, simulated_toll,
)

_CACHE_PATH = os.path.join(
    os.path.dirname(__file__), "..", "data", "osm_cache.json"
)


# ── Overpass Client ───────────────────────────────────────────────────────────
class OverpassClient:
    """Queries OpenStreetMap Overpass API with persistent JSON cache."""

    # Highway priority (lower index = higher priority)
    HIGHWAY_PRIORITY = [
        "motorway", "trunk", "primary", "secondary",
        "tertiary", "unclassified", "residential", "service",
    ]

    def __init__(self):
        self.base_url   = "https://overpass-api.de/api/interpreter"
        self._new_entries = 0
        self._cache: dict = {}
        self._load_cache()

        try:
            import requests as _r
            self._session = _r.Session()
            self._requests_available = True
        except ImportError:
            self._requests_available = False

    def _load_cache(self):
        os.makedirs(os.path.dirname(_CACHE_PATH), exist_ok=True)
        if os.path.exists(_CACHE_PATH):
            try:
                with open(_CACHE_PATH) as f:
                    self._cache = json.load(f)
            except Exception:
                self._cache = {}

    def _save_cache(self):
        with open(_CACHE_PATH, "w") as f:
            json.dump(self._cache, f)

    def query(self, ql_string: str) -> dict:
        if not self._requests_available:
            return None
        try:
            resp = self._session.post(
                self.base_url,
                data={"data": ql_string},
                headers={"Content-Type": "application/x-www-form-urlencoded"},
                timeout=15,
            )
            resp.raise_for_status()
            return resp.json()
        except Exception:
            return None

    def get_way_tags_near_segment(
        self, lat1: float, lon1: float, lat2: float, lon2: float
    ) -> dict:
        """
        Returns dominant highway tags for the bounding box around a segment.
        Falls back to distance-based estimates if Overpass unavailable.
        """
        pad = 0.008
        min_lat, max_lat = min(lat1, lat2) - pad, max(lat1, lat2) + pad
        min_lon, max_lon = min(lon1, lon2) - pad, max(lon1, lon2) + pad

        cache_key = f"{round(lat1,3)},{round(lon1,3)},{round(lat2,3)},{round(lon2,3)}"
        if cache_key in self._cache:
            return self._cache[cache_key]

        ql = (
            f"[out:json][timeout:10];"
            f'way["highway"]({min_lat},{min_lon},{max_lat},{max_lon});'
            f"out tags;"
        )
        data = self.query(ql)

        result = {"highway_type": None, "surface": None,
                  "maxspeed_kmph": None, "maxweight_tonnes": None,
                  "access_restriction": None, "source": "osm"}

        if data and data.get("elements"):
            # Pick highest-priority highway type
            best_priority = len(self.HIGHWAY_PRIORITY)
            best_tags = {}
            for el in data["elements"]:
                tags = el.get("tags", {})
                hw = tags.get("highway", "")
                prio = (self.HIGHWAY_PRIORITY.index(hw)
                        if hw in self.HIGHWAY_PRIORITY else best_priority)
                if prio < best_priority:
                    best_priority = prio
                    best_tags = tags

            result["highway_type"]       = best_tags.get("highway")
            result["surface"]            = best_tags.get("surface")
            ms = best_tags.get("maxspeed", "")
            result["maxspeed_kmph"]      = float(ms) if ms.isdigit() else None
            mw = best_tags.get("maxweight", "")
            result["maxweight_tonnes"]   = float(mw) if mw.replace(".", "").isdigit() else None
            result["access_restriction"] = best_tags.get("access")

        self._cache[cache_key] = result
        self._new_entries += 1
        if self._new_entries % 10 == 0:
            self._save_cache()
        return result

    def get_toll_booths_in_bbox(
        self,
        min_lat: float, min_lon: float,
        max_lat: float, max_lon: float,
    ) -> list:
        """Returns list of {lat, lon, name} dicts for toll booths in bbox."""
        cache_key = f"toll_{round(min_lat,2)},{round(min_lon,2)},{round(max_lat,2)},{round(max_lon,2)}"
        if cache_key in self._cache:
            return self._cache[cache_key]

        ql = (
            f"[out:json][timeout:10];"
            f'node["barrier"="toll_booth"]({min_lat},{min_lon},{max_lat},{max_lon});'
            f"out body;"
        )
        data = self.query(ql)
        booths = []
        if data and data.get("elements"):
            for el in data["elements"]:
                booths.append({
                    "lat":  el["lat"],
                    "lon":  el["lon"],
                    "name": el.get("tags", {}).get("name", "Toll Booth"),
                })

        self._cache[cache_key] = booths
        self._save_cache()
        return booths


# ── Road Attribute Fetcher ────────────────────────────────────────────────────
class RoadAttributeFetcher:
    """
    High-level road attribute API.
    Combines OSM Overpass data with distance-based fallbacks.
    """

    def __init__(self):
        self.overpass = OverpassClient()
        self.mumbai_toll_booths: list = []
        self._pre_fetch_mumbai_tolls()

    def _pre_fetch_mumbai_tolls(self):
        """Pre-fetch all Mumbai toll booth locations and cache them."""
        booths = self.overpass.get_toll_booths_in_bbox(
            18.85, 72.75, 19.35, 73.05
        )
        self.mumbai_toll_booths = booths
        print(f"  Loaded {len(booths)} toll booths in Mumbai "
              f"({'OSM' if booths else 'cache/simulation'})")

    def _point_on_segment(self, lat1, lon1, lat2, lon2,
                          plat, plon, threshold_km=1.0) -> bool:
        """True if point (plat,plon) is within threshold_km of segment midpoint."""
        mid_lat = (lat1 + lat2) / 2
        mid_lon = (lon1 + lon2) / 2
        return haversine(mid_lat, mid_lon, plat, plon) <= threshold_km

    def _distance_based_quality(self, dist_km: float) -> tuple:
        """Fallback road quality + highway type from haversine distance."""
        if dist_km > 5.0:
            return 0.85, "primary"
        elif dist_km >= 2.0:
            return 0.65, "secondary"
        else:
            return 0.45, "residential"

    def get_attributes(self, origin_name: str, dest_name: str) -> dict:
        """
        Returns {road_quality_score, toll_cost_inr, has_toll,
                 has_weight_restriction, highway_type, source}.
        """
        o = LOCATIONS[origin_name]
        d = LOCATIONS[dest_name]
        lat1, lon1 = o["lat"], o["lon"]
        lat2, lon2 = d["lat"], d["lon"]
        dist_km = haversine(lat1, lon1, lat2, lon2) * 1.15  # road factor

        osm_tags = self.overpass.get_way_tags_near_segment(lat1, lon1, lat2, lon2)
        highway  = osm_tags.get("highway_type")
        surface  = osm_tags.get("surface", "")
        source   = osm_tags.get("source", "osm")

        # Road quality score
        if highway and highway in ROAD_QUALITY_MAP:
            quality = ROAD_QUALITY_MAP[highway]
            source  = "osm"
        else:
            quality, highway = self._distance_based_quality(dist_km)
            source = "estimated"

        # Surface penalty
        if surface in {"unpaved", "dirt", "gravel", "grass", "ground"}:
            quality = max(0.1, quality - 0.2)

        quality = max(0.1, min(1.0, quality))

        # Toll check
        has_toll = any(
            self._point_on_segment(lat1, lon1, lat2, lon2,
                                   b["lat"], b["lon"], threshold_km=1.0)
            for b in self.mumbai_toll_booths
        )
        toll = 0.0
        if has_toll:
            rate = TOLL_RATE_PER_KM.get(highway, 0.5)
            toll = round(dist_km * rate, 2)
        else:
            # Fallback simulation for likely highway routes
            toll = simulated_toll(dist_km, 12)
            if toll > 0:
                has_toll = True

        # Weight restriction
        mw = osm_tags.get("maxweight_tonnes")
        has_weight_restriction = (mw is not None and mw < 3.5)

        return {
            "road_quality_score":     round(quality, 3),
            "toll_cost_inr":          round(toll, 2),
            "has_toll":               has_toll,
            "has_weight_restriction": has_weight_restriction,
            "highway_type":           highway or "unknown",
            "source":                 source,
        }

    def get_attributes_batch(self, location_pairs: list) -> dict:
        """
        location_pairs: list of (origin_name, dest_name)
        Returns {(orig, dest): attributes_dict}
        """
        result = {}
        for orig, dest in location_pairs:
            result[(orig, dest)] = self.get_attributes(orig, dest)
            time.sleep(0.5)  # be polite to Overpass
        return result


# ── Smoke test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    fetcher = RoadAttributeFetcher()
    test_pairs = [
        ("Andheri",  "Bandra"),
        ("Bandra",   "Dadar"),
        ("Powai",    "Thane"),
        ("Borivali", "Churchgate"),
        ("Kurla",    "Ghatkopar"),
    ]
    print("\nRoad Attributes for Mumbai Segments:")
    print(f"{'Segment':<30} {'Quality':>8} {'Toll':>10} {'Highway':>14} {'Source':>10}")
    print("-" * 76)
    for o, d in test_pairs:
        attr = fetcher.get_attributes(o, d)
        print(f"{o}→{d:<22} "
              f"{attr['road_quality_score']:>8.2f} "
              f"INR {attr['toll_cost_inr']:>8.1f} "
              f"{attr['highway_type']:>14} "
              f"{attr['source']:>10}")
