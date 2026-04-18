"""
rag/traffic_fetcher.py
Live traffic congestion via TomTom Flow API (free tier).
Falls back to simulated_congestion from settings if key not set or API fails.
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from config.settings import (
    LOCATIONS, simulated_congestion, PEAK_HOURS,
)

# Load .env if present
try:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))
except ImportError:
    pass


class TomTomClient:
    """Fetches live flow data from TomTom Traffic Flow API."""

    def __init__(self):
        self.api_key  = os.getenv("TOMTOM_API_KEY", "")
        self.base_url = "https://api.tomtom.com/traffic/services/4"
        self.active   = bool(self.api_key and self.api_key != "your_tomtom_key_here")

        if not self.active:
            print("WARNING: TomTom key not set - using simulation fallback")

    def get_flow(self, lat: float, lon: float) -> dict:
        """
        Returns {current_speed_kmph, free_flow_speed_kmph,
                 congestion_factor, delay_ratio, source: 'tomtom'}
        or None on failure.
        """
        if not self.active:
            return None

        url = (
            f"{self.base_url}/flowSegmentData/absolute/10/json"
            f"?point={lat},{lon}&key={self.api_key}"
        )
        try:
            import requests
            resp = requests.get(url, timeout=5)
            resp.raise_for_status()
            data = resp.json()["flowSegmentData"]

            current    = float(data["currentSpeed"])
            free_flow  = float(data["freeFlowSpeed"])
            cong       = free_flow / max(current, 1.0)
            delay_ratio = max(0.0, (free_flow - current) / free_flow)

            return {
                "current_speed_kmph":   round(current, 2),
                "free_flow_speed_kmph": round(free_flow, 2),
                "congestion_factor":    round(cong, 4),
                "delay_ratio":          round(delay_ratio, 4),
                "source":               "tomtom",
            }
        except Exception:
            return None


class TrafficFetcher:
    """
    Unified traffic API.
    Uses TomTom when available; falls back to simulated_congestion.
    """

    def __init__(self):
        self.tomtom = TomTomClient()

    def get_congestion(self, lat: float, lon: float,
                       hour: int = None) -> dict:
        """
        Returns {congestion_factor, delay_ratio, source}.
        Always succeeds (falls back to simulation).
        """
        result = self.tomtom.get_flow(lat, lon)
        if result:
            return result

        # Simulation fallback
        cong = simulated_congestion(lat, lon, hour or 12)
        return {
            "congestion_factor": round(cong, 4),
            "delay_ratio":       round(max(0.0, 1.0 - 1.0 / cong), 4),
            "source":            "simulation",
        }

    def enrich_segment(self, segment_dict: dict,
                       hour: int = None,
                       origin_name: str = None,
                       dest_name: str = None) -> dict:
        """
        Adds live_congestion_factor and live_delay_min to a segment dict.
        Computes midpoint between origin and destination for the flow query.
        """
        if origin_name and dest_name:
            o = LOCATIONS[origin_name]
            d = LOCATIONS[dest_name]
            mid_lat = (o["lat"] + d["lat"]) / 2
            mid_lon = (o["lon"] + d["lon"]) / 2
        else:
            # Use the segment's stored coords if available
            mid_lat = segment_dict.get("mid_lat", 19.08)
            mid_lon = segment_dict.get("mid_lon", 72.88)

        traffic = self.get_congestion(mid_lat, mid_lon, hour)
        cong = traffic["congestion_factor"]
        dur  = segment_dict.get("duration_min", 0.0)

        segment_dict["live_congestion_factor"] = cong
        segment_dict["live_delay_min"] = round(dur * max(0.0, cong - 1.0), 2)
        segment_dict["traffic_source"] = traffic["source"]
        return segment_dict


# ── Smoke test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    fetcher = TrafficFetcher()
    print("\nLive Traffic Data for Mumbai Locations:")
    test_locations = ["Andheri", "Bandra", "Dadar", "Kurla", "Thane"]
    for loc in test_locations:
        lat, lon = LOCATIONS[loc]["lat"], LOCATIONS[loc]["lon"]
        result = fetcher.get_congestion(lat, lon, hour=9)
        print(f"  {loc:<12}: congestion={result['congestion_factor']:.2f}x  "
              f"delay_ratio={result['delay_ratio']:.2f}  "
              f"source={result['source']}")
