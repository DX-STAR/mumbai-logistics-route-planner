"""
api/server.py
FastAPI backend for Mumbai Logistics Route Planner.

Endpoints:
  GET  /health              — system status
  GET  /locations           — all 20 Mumbai locations
  GET  /config/defaults     — vehicle defaults and fuel prices
  POST /route/generate      — generate optimised route
  POST /route/compare       — MicroLLM vs Greedy comparison
  WS   /ws/reroute/{id}     — live re-routing WebSocket

Run:
  uvicorn api.server:app --host 0.0.0.0 --port 8000 --reload
"""

import sys
import os
import json
import uuid
import time
import logging
from datetime import datetime

# ── Logging setup ─────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("mumbai_logistics")

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

# ── Try FastAPI imports, provide fallback stub ────────────────────────────────
try:
    from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import JSONResponse, HTMLResponse, FileResponse
    from fastapi.staticfiles import StaticFiles
    import uvicorn
    _FASTAPI = True
except ImportError:
    _FASTAPI = False
    print("WARNING: FastAPI not installed. Install with: pip install fastapi uvicorn")
    print("   Running in stub mode - all logic still importable and testable.")

from config.settings import LOCATIONS, LOCATION_NAMES, NUM_LOCATIONS
from api.schemas import (
    RouteRequest, RouteResponse, CompareResponse,
    VehicleConfig, VEHICLE_DEFAULTS, FUEL_PRICES_INR, _PYDANTIC,
)
from routing.route_generator import RouteGenerator
from rag.delivery_history_db import DeliveryHistoryDB

# ── Shared singletons (loaded once at startup) ────────────────────────────────
_generator_llm    = None
_generator_greedy = None
_history_db       = None


def _get_generators():
    global _generator_llm, _generator_greedy, _history_db
    if _generator_llm is None:
        print("Loading MicroLLM route generator ...")
        _generator_llm    = RouteGenerator(vehicle_capacity=50, use_model=True)
        _generator_greedy = RouteGenerator(vehicle_capacity=50, use_model=False)
        _history_db       = DeliveryHistoryDB("rag/delivery_history.db")
    return _generator_llm, _generator_greedy, _history_db


# ── Helper: parse departure time ─────────────────────────────────────────────
def _parse_hour(departure_time: str) -> int:
    if departure_time == "now" or not departure_time:
        return datetime.now().hour
    try:
        return int(departure_time.split(":")[0])
    except Exception:
        return datetime.now().hour


def _parse_minutes(time_str: str) -> float:
    """HH:MM -> float minutes from midnight."""
    try:
        h, m = time_str.split(":")
        return int(h) * 60 + int(m)
    except Exception:
        return 0.0


def _compute_urgency(hour: int, stop_cfg) -> float:
    """Compute time_window_urgency [0,1] for a stop given current hour."""
    if isinstance(stop_cfg, dict):
        end_str = stop_cfg.get("time_window_end", "18:00")
        start_str = stop_cfg.get("time_window_start", "09:00")
    else:
        end_str   = getattr(stop_cfg, "time_window_end",   "18:00")
        start_str = getattr(stop_cfg, "time_window_start", "09:00")

    deadline_h = _parse_minutes(end_str) / 60
    window_h   = (_parse_minutes(end_str) - _parse_minutes(start_str)) / 60
    if window_h <= 0:
        window_h = 2.0
    elapsed = hour - (deadline_h - window_h)
    return max(0.0, min(1.0, elapsed / window_h))


def _build_route_request_args(req) -> dict:
    """Convert RouteRequest (pydantic or dict) to generate_route kwargs."""
    if isinstance(req, dict):
        warehouse = req["warehouse"]
        stops_raw = req.get("stops", [])
        departure = req.get("departure_time", "now")
        vc_raw    = req.get("vehicle", {})
        dc_raw    = req.get("driver", {})
        cs_raw    = req.get("constraints", {})
    else:
        warehouse = req.warehouse
        stops_raw = req.stops
        departure = req.departure_time
        vc_raw    = req.vehicle
        dc_raw    = req.driver
        cs_raw    = req.constraints

    logger.debug("warehouse='%s', stops count=%d", warehouse, len(stops_raw))

    hour = _parse_hour(departure)

    # Validate warehouse
    if warehouse not in LOCATIONS:
        raise ValueError(f"Unknown warehouse location: '{warehouse}'. Available: {list(LOCATIONS.keys())}")

    # Resolve stop addresses to location names
    delivery_stops = []
    stop_configs_out = []
    for s in stops_raw:
        # Handle both dict and Pydantic model cases
        if isinstance(s, dict):
            addr = s.get("address")
            stop_configs_out.append(s)
        else:
            # Pydantic model - use attribute access
            addr = getattr(s, 'address', None)
            # Convert to dict for consistency
            stop_configs_out.append(s.dict() if hasattr(s, 'dict') else s)
        
        if not addr:
            raise ValueError(f"Stop missing address field: {s}")
        
        if addr not in LOCATIONS:
            raise ValueError(f"Unknown stop location: '{addr}'. Available: {list(LOCATIONS.keys())}")
        delivery_stops.append(addr)

    # Vehicle config
    vc_dict = vc_raw if isinstance(vc_raw, dict) else vc_raw.dict()
    # Fill fuel price from defaults if not set
    if not vc_dict.get("fuel_price_inr"):
        fuel_type = vc_dict.get("fuel_type", "diesel")
        vc_dict["fuel_price_inr"] = FUEL_PRICES_INR.get(fuel_type, 95.0)

    # Scale vehicle capacity
    cap_kg = float(vc_dict.get("capacity_kg", 500))

    # Constraints
    cs_dict = cs_raw if isinstance(cs_raw, dict) else cs_raw.dict()

    return {
        "warehouse":      warehouse,
        "delivery_stops": delivery_stops,
        "hour":           hour,
        "packages_loaded": int(cap_kg / 10),  # normalise to abstract units
        "vehicle_config": vc_dict,
        "driver_config":  dc_raw if isinstance(dc_raw, dict) else dc_raw.dict(),
        "stop_configs":   stop_configs_out,
        "constraints":    cs_dict,
    }


def _post_process_result(result: dict, stop_configs: list, hour: int) -> dict:
    """Add time_window_met, total_cost, enrich step 'from' field."""
    tw_met = 0
    for i, step in enumerate(result["steps"]):
        step["from_location"] = step.pop("from", step.get("from_location", ""))
        step["to_location"]   = step.pop("to",   step.get("to_location", ""))
        # Check time window
        to_loc = step["to_location"]
        cfg = next(
            (s for s in stop_configs if
             (s.get("address") if isinstance(s, dict) else getattr(s, 'address', None)) == to_loc),
            None,
        )
        if cfg:
            if isinstance(cfg, dict):
                end_str = cfg.get("time_window_end", "18:00")
            else:
                end_str = getattr(cfg, 'time_window_end', "18:00")
            deadline_h = _parse_minutes(end_str) / 60
            if step["arrival_hour"] <= deadline_h:
                tw_met += 1

    result["time_windows_met"] = tw_met
    result["total_cost_inr"]   = round(
        result["total_toll_inr"] + result["total_fuel_cost_inr"], 2
    )
    return result


# Project root directory (one level up from api/)
_PROJECT_ROOT = os.path.join(os.path.dirname(__file__), "..")

# ── FastAPI app ───────────────────────────────────────────────────────────────
if _FASTAPI:
    app = FastAPI(
        title="Mumbai Logistics Route Planner",
        description=(
            "AI-powered delivery route optimisation for Mumbai. "
            "Uses MicroRouteLLM (1,100 params) + OSRM + TomTom + OSM."
        ),
        version="1.0.0",
        default_response_class=JSONResponse,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:8000", "http://127.0.0.1:8000"],
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "Accept"],
        allow_credentials=False,
    )

    # ── Serve static HTML files from project root ─────────────────────────────
    app.mount("/static", StaticFiles(directory=_PROJECT_ROOT), name="static")

    # ── Active WebSocket sessions ─────────────────────────────────────────────
    _ws_sessions: dict = {}

    @app.on_event("startup")
    async def startup():
        _get_generators()

    # ── / (root) — serve main HTML frontend ───────────────────────────────────
    @app.get("/", response_class=HTMLResponse)
    async def root():
        frontend = os.path.join(_PROJECT_ROOT, "map_visualization.html")
        return FileResponse(frontend)

    # ── /health ───────────────────────────────────────────────────────────────
    @app.get("/health")
    async def health():
        gen, _, db = _get_generators()
        with db._conn() as conn:
            n_del = conn.execute("SELECT COUNT(*) FROM deliveries").fetchone()[0]
        return {
            "status":      "ok",
            "model_loaded": gen.use_model,
            "model_params": 1100,
            "db_records":  n_del,
            "apis": {
                "osrm":   True,   # always available (simulation fallback)
                "tomtom": bool(os.getenv("TOMTOM_API_KEY", "")),
                "osm":    True,
            },
            "locations": NUM_LOCATIONS,
            "timestamp": datetime.now().isoformat(),
        }

    # ── /locations ────────────────────────────────────────────────────────────
    @app.get("/locations")
    async def get_locations():
        return {
            "locations": {
                name: {"lat": v["lat"], "lon": v["lon"], "index": i}
                for i, (name, v) in enumerate(
                    sorted(LOCATIONS.items())
                )
            },
            "count": NUM_LOCATIONS,
        }

    # ── /config/defaults ─────────────────────────────────────────────────────
    @app.get("/config/defaults")
    async def config_defaults():
        return {
            "vehicle_types":  VEHICLE_DEFAULTS,
            "fuel_prices_inr": FUEL_PRICES_INR,
            "driver_defaults": {
                "shift_start":    "08:00",
                "shift_end":      "20:00",
                "break_after_hr": 4.0,
            },
            "peak_hours": [8, 9, 10, 17, 18, 19],
        }

    # ── /route/generate ───────────────────────────────────────────────────────
    @app.post("/route/generate")
    async def generate_route(req: RouteRequest):
        try:
            logger.info("POST /route/generate — building route")
            gen, _, _ = _get_generators()
            kwargs    = _build_route_request_args(req)
            result    = gen.generate_route(**kwargs)
            result    = _post_process_result(result, kwargs["stop_configs"], kwargs["hour"])
            logger.info("Route generated: %s (%.1f km)",
                        " -> ".join(result["route"]), result["total_distance_km"])
            return result
        except ValueError as e:
            error_msg = str(e).encode('utf-8', errors='replace').decode('utf-8')
            logger.warning("Validation error in /route/generate: %s", error_msg)
            import traceback
            logger.debug(traceback.format_exc())
            raise HTTPException(status_code=422, detail=error_msg)
        except Exception as e:
            error_msg = str(e).encode('utf-8', errors='replace').decode('utf-8')
            logger.error("Unexpected error in /route/generate: %s", error_msg, exc_info=True)
            raise HTTPException(status_code=500, detail=error_msg)

    # ── /route/compare ────────────────────────────────────────────────────────
    @app.post("/route/compare")
    async def compare_routes(req: RouteRequest):
        try:
            logger.info("POST /route/compare — comparing MicroLLM vs Greedy")
            gen_llm, gen_greedy, _ = _get_generators()
            kwargs = _build_route_request_args(req)

            # Build RAG context ONCE so both routes see identical data (Priority 4)
            shared_ctx = gen_llm.context_builder.build_context(
                kwargs["warehouse"], kwargs["delivery_stops"], kwargs["hour"]
            )

            result_llm    = gen_llm.generate_route(**kwargs, _shared_context=shared_ctx)
            result_greedy = gen_greedy.generate_route(**kwargs, _shared_context=shared_ctx)

            result_llm    = _post_process_result(result_llm,    kwargs["stop_configs"], kwargs["hour"])
            result_greedy = _post_process_result(result_greedy, kwargs["stop_configs"], kwargs["hour"])

            comparison = {
                "distance_diff_km":  round(
                    result_greedy["total_distance_km"] - result_llm["total_distance_km"], 2
                ),
                "time_diff_min": round(
                    result_greedy["total_duration_min"] - result_llm["total_duration_min"], 1
                ),
                "toll_diff_inr": round(
                    result_greedy["total_toll_inr"] - result_llm["total_toll_inr"], 1
                ),
                "fuel_diff_inr": round(
                    result_greedy["total_fuel_cost_inr"] - result_llm["total_fuel_cost_inr"], 2
                ),
                "routes_identical": (result_llm["route"] == result_greedy["route"]),
                "llm_truncated":    result_llm.get("truncated", False),
                "greedy_truncated": result_greedy.get("truncated", False),
            }
            logger.info("Comparison complete — distance diff: %.1f km",
                        comparison["distance_diff_km"])
            return {
                "microllm":   result_llm,
                "greedy":     result_greedy,
                "comparison": comparison,
            }
        except ValueError as e:
            error_msg = str(e).encode('utf-8', errors='replace').decode('utf-8')
            logger.warning("Validation error in /route/compare: %s", error_msg)
            raise HTTPException(status_code=422, detail=error_msg)
        except Exception as e:
            error_msg = str(e).encode('utf-8', errors='replace').decode('utf-8')
            logger.error("Unexpected error in /route/compare: %s", error_msg, exc_info=True)
            raise HTTPException(status_code=500, detail=error_msg)

    # ── WebSocket /ws/reroute/{session_id} ────────────────────────────────────
    @app.websocket("/ws/reroute/{session_id}")
    async def ws_reroute(websocket: WebSocket, session_id: str):
        await websocket.accept()
        _ws_sessions[session_id] = websocket
        try:
            while True:
                raw = await websocket.receive_text()
                try:
                    msg = json.loads(raw)
                    action = msg.get("action", "")

                    if action == "reroute":
                        gen, _, _ = _get_generators()
                        kwargs = {
                            "warehouse":      msg["warehouse"],
                            "delivery_stops": msg["remaining_stops"],
                            "hour":           msg.get("hour", datetime.now().hour),
                        }
                        result = gen.generate_route(**kwargs)
                        result["event"] = "rerouted"
                        await websocket.send_text(json.dumps(result, default=str))

                    elif action == "ping":
                        await websocket.send_text(
                            json.dumps({"event": "pong", "ts": time.time()})
                        )
                    else:
                        await websocket.send_text(
                            json.dumps({"event": "error", "detail": f"Unknown action: {action}"})
                        )
                except json.JSONDecodeError:
                    await websocket.send_text(
                        json.dumps({"event": "error", "detail": "Invalid JSON"})
                    )
        except WebSocketDisconnect:
            _ws_sessions.pop(session_id, None)


# ── Standalone run ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    if _FASTAPI:
        uvicorn.run("api.server:app", host="0.0.0.0", port=8000, reload=False)
    else:
        print("FastAPI not available. Install with: pip install fastapi uvicorn")
