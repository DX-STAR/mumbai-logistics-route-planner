"""
api/schemas.py
Pydantic request/response models for the Mumbai Route Planner API.
Compatible with Pydantic v1 and v2.
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

try:
    from pydantic import BaseModel, Field
    from typing import Optional, List, Dict, Any
    _PYDANTIC = True
except ImportError:
    _PYDANTIC = False

from typing import Optional, List, Dict, Any


# ── If pydantic not available, use simple dataclass fallback ──────────────────
if not _PYDANTIC:
    from dataclasses import dataclass, field
    BaseModel = object

    def _dc(*args, **kwargs):
        return dataclass(*args, **kwargs)
else:
    def _dc(cls):
        return cls


# ────────────────────────────────────────────────────────────────────────────
# Request models
# ────────────────────────────────────────────────────────────────────────────

if _PYDANTIC:
    class VehicleConfig(BaseModel):
        type: str                  = "LCV"      # 2-wheeler|3-wheeler|LCV|truck
        weight_kg: float           = 1500.0
        capacity_kg: float         = 500.0
        capacity_m3: float         = 3.0
        fuel_type: str             = "diesel"   # petrol|diesel|CNG|electric
        efficiency_kmpl: float     = 12.0
        fuel_price_inr: Optional[float] = None  # loaded from config if None

    class DriverConfig(BaseModel):
        shift_start: str   = "08:00"
        shift_end: str     = "20:00"
        break_after_hr: float = 4.0

    class StopConfig(BaseModel):
        address: str                           # Mumbai location name
        package_weight_kg: float  = 5.0
        package_volume_m3: float  = 0.05
        time_window_start: str    = "09:00"
        time_window_end: str      = "18:00"
        priority: int             = 2           # 1=low, 2=medium, 3=high

    class RouteConstraints(BaseModel):
        avoid_tolls: bool               = False
        max_route_distance_km: Optional[float] = None
        max_route_duration_hr: Optional[float] = None
        allow_night_delivery: bool      = False

    class RouteRequest(BaseModel):
        warehouse: str
        stops: List[StopConfig]
        departure_time: str         = "now"   # HH:MM or "now"
        vehicle: VehicleConfig      = VehicleConfig()
        driver: DriverConfig        = DriverConfig()
        constraints: RouteConstraints = RouteConstraints()

    # Response models -----------------------------------------------------------

    class StepResult(BaseModel):
        step: int
        from_location: str
        to_location: str
        distance_km: float
        duration_min: float
        congestion: float
        delay_min: float
        road_quality: float
        toll_inr: float
        fuel_inr: float
        arrival_hour: float
        method: str
        data_source: str
        model_scores: Dict[str, float] = {}
        historical_delay: float        = 0.0
        historical_success: float      = 1.0
        polyline: List[List[float]]    = []

    class RouteResponse(BaseModel):
        route: List[str]
        total_distance_km: float
        total_duration_min: float
        total_toll_inr: float
        total_fuel_cost_inr: float
        estimated_completion_hour: float
        steps: List[StepResult]
        method: str
        param_count: int
        data_sources: List[str]
        hour: int
        time_windows_met: int          = 0
        total_cost_inr: float          = 0.0

    class CompareResponse(BaseModel):
        microllm: RouteResponse
        greedy: RouteResponse
        comparison: Dict[str, Any]     = {}

else:
    # Minimal plain-Python fallback (used when FastAPI not installed)
    VehicleConfig  = dict
    DriverConfig   = dict
    StopConfig     = dict
    RouteConstraints = dict
    RouteRequest   = dict
    StepResult     = dict
    RouteResponse  = dict
    CompareResponse = dict


# Default vehicle configs (returned by /config/defaults) -------------------
VEHICLE_DEFAULTS = {
    "2-wheeler": {
        "weight_kg": 200, "capacity_kg": 50, "capacity_m3": 0.3,
        "efficiency_kmpl": 40, "fuel_type": "petrol",
    },
    "3-wheeler": {
        "weight_kg": 600, "capacity_kg": 200, "capacity_m3": 1.5,
        "efficiency_kmpl": 25, "fuel_type": "CNG",
    },
    "LCV": {
        "weight_kg": 1500, "capacity_kg": 500, "capacity_m3": 3.0,
        "efficiency_kmpl": 12, "fuel_type": "diesel",
    },
    "truck": {
        "weight_kg": 5000, "capacity_kg": 2000, "capacity_m3": 15.0,
        "efficiency_kmpl": 6, "fuel_type": "diesel",
    },
}

FUEL_PRICES_INR = {
    "petrol":   105.0,
    "diesel":   95.0,
    "CNG":      75.0,
    "electric": 12.0,  # per kWh equivalent
}
