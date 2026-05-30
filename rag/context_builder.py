"""
rag/context_builder.py
Assembles a complete RAG context dict for a set of Mumbai locations.
The context is consumed by RouteGenerator to build feature vectors.
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from config.settings import (
    LOCATIONS, LOCATION_NAMES, FEATURE_COLS,
    NUM_FEATURES, PEAK_HOURS,
)
from rag.router           import Router
from rag.traffic_fetcher  import TrafficFetcher
from rag.road_attributes  import RoadAttributeFetcher
from rag.delivery_history_db import DeliveryHistoryDB


class ContextBuilder:
    """
    Builds a unified RAG context dict by calling all data sources:
      - OSRM / simulated routing matrix
      - TomTom / simulated traffic enrichment
      - OSM / estimated road attributes
      - SQLite delivery history
    """

    def __init__(self, db_path: str = None):
        self.router      = Router()
        self.traffic     = TrafficFetcher()
        self.road_attr   = RoadAttributeFetcher()
        self.history_db  = DeliveryHistoryDB(db_path or "rag/delivery_history.db")

    def build_context(
        self,
        warehouse: str,
        delivery_stops: list,
        hour: int,
    ) -> dict:
        """
        Returns {
          "routing":   {(orig,dest): enriched segment dict},
          "historical": {location: context dict},
          "hour": int,
          "warehouse": str,
          "delivery_stops": list,
        }
        """
        # Validate
        for name in [warehouse] + delivery_stops:
            if name not in LOCATIONS:
                raise ValueError(
                    f"Unknown location '{name}'. "
                    f"Valid: {sorted(LOCATIONS.keys())}"
                )

        all_locs = [warehouse] + delivery_stops

        # 1. Routing matrix (OSRM or simulation)
        routing_matrix = self.router.get_full_matrix(all_locs, hour)

        # 2. Enrich each segment with traffic + road attributes
        sources_used = set()
        for key, seg in routing_matrix.items():
            orig, dest = key
            # Traffic
            o  = LOCATIONS[orig]
            d  = LOCATIONS[dest]
            mid_lat = (o["lat"] + d["lat"]) / 2
            mid_lon = (o["lon"] + d["lon"]) / 2
            traffic = self.traffic.get_congestion(mid_lat, mid_lon, hour)
            seg["live_congestion_factor"] = traffic["congestion_factor"]
            seg["live_delay_min"] = round(
                seg["duration_min"] * max(0.0, traffic["congestion_factor"] - 1.0), 2
            )
            sources_used.add(traffic["source"])

            # Road attributes
            road = self.road_attr.get_attributes(orig, dest)
            seg["road_quality_score"] = road["road_quality_score"]
            seg["toll_cost_inr"]      = road["toll_cost_inr"]
            seg["has_toll"]           = road["has_toll"]
            seg["has_weight_restriction"] = road["has_weight_restriction"]
            seg["highway_type"]       = road["highway_type"]
            sources_used.add(road["source"])

            seg["source"] = seg.get("source", "simulation")
            sources_used.add(seg["source"])

        # 3. Historical context per delivery stop
        historical = {
            loc: self.history_db.get_location_context(loc)
            for loc in delivery_stops
        }

        print(f"  RAG context built: {len(routing_matrix)} segments, "
              f"sources: {sources_used}")

        return {
            "routing":        routing_matrix,
            "historical":     historical,
            "hour":           hour,
            "warehouse":      warehouse,
            "delivery_stops": delivery_stops,
        }

    def build_feature_vector(
        self,
        current: str,
        dest: str,
        context: dict,
        vehicle_remaining_cap: float,
        hour: int,
        stop_configs: dict = None,
    ) -> np.ndarray:
        """
        Builds a (14,) float32 feature vector in exact FEATURE_COLS order.

        stop_configs : optional dict {location_name: {time_window_start, time_window_end}}
                       used to compute feature 10 (time_window_urgency) accurately.
        """
        seg = context["routing"].get((current, dest), {})

        # Feature 10: time_window_urgency — how urgent is this delivery?
        urgency = 0.0
        if stop_configs and dest in stop_configs:
            cfg = stop_configs[dest]
            end_str   = cfg.get("time_window_end",   "18:00")
            start_str = cfg.get("time_window_start", "09:00")
            try:
                def _to_h(s):
                    h, m = s.split(":")
                    return int(h) + int(m) / 60
                window_h  = max(0.5, _to_h(end_str) - _to_h(start_str))
                elapsed   = hour - (_to_h(end_str) - window_h)
                urgency   = max(0.0, min(1.0, elapsed / window_h))
            except Exception:
                urgency = 0.0

        vec = np.array([
            LOCATIONS[current]["lat"],                          # 0  origin_lat
            LOCATIONS[current]["lon"],                          # 1  origin_lon
            LOCATIONS[dest]["lat"],                             # 2  dest_lat
            LOCATIONS[dest]["lon"],                             # 3  dest_lon
            float(seg.get("distance_km",  5.0)),               # 4  road_distance_km
            float(seg.get("duration_min", 20.0)),              # 5  road_duration_min
            float(seg.get("live_congestion_factor", 1.3)),     # 6  live_congestion_factor
            float(seg.get("live_delay_min", 2.0)),             # 7  live_delay_min
            float(seg.get("road_quality_score", 0.65)),        # 8  road_quality_score
            float(seg.get("toll_cost_inr", 0.0)),              # 9  toll_cost_inr
            float(urgency),                                     # 10 time_window_urgency
            float(vehicle_remaining_cap),                       # 11 vehicle_remaining_cap
            float(hour),                                        # 12 hour_of_day
            float(int(hour in PEAK_HOURS)),                    # 13 is_peak_hour
        ], dtype=np.float32)

        return vec

    def build_candidate_matrix(
        self,
        current: str,
        remaining: list,
        context: dict,
        vehicle_remaining_cap: float,
        hour: int,
        stop_configs: dict = None,
    ) -> np.ndarray:
        """
        Returns (N, 14) array - one feature vector per remaining stop.

        stop_configs : optional dict {location_name: config_dict} for urgency feature.
        """
        rows = [
            self.build_feature_vector(current, dest, context,
                                       vehicle_remaining_cap, hour, stop_configs)
            for dest in remaining
        ]
        return np.stack(rows, axis=0)
