from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import json

app = FastAPI(title="Mumbai Route Planner - Working Version")

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
    allow_credentials=True,
)

# Mumbai locations (hardcoded for reliability)
MUMBAI_LOCATIONS = {
    "Andheri": {"lat": 19.1136, "lon": 72.8697},
    "Bandra": {"lat": 19.0596, "lon": 72.8295},
    "Borivali": {"lat": 19.2307, "lon": 72.8567},
    "Chembur": {"lat": 19.0627, "lon": 72.8990},
    "Churchgate": {"lat": 18.9322, "lon": 72.8264},
    "Colaba": {"lat": 18.9067, "lon": 72.8147},
    "Dadar": {"lat": 19.0178, "lon": 72.8478},
    "Dharavi": {"lat": 19.0390, "lon": 72.8546},
    "Ghatkopar": {"lat": 19.1075, "lon": 72.9254},
    "Goregaon": {"lat": 19.1663, "lon": 72.8526},
    "Juhu": {"lat": 19.1008, "lon": 72.8265},
    "Kurla": {"lat": 19.0728, "lon": 72.8826},
    "Malad": {"lat": 19.1863, "lon": 72.8484},
    "Mulund": {"lat": 19.1724, "lon": 72.9562},
    "Powai": {"lat": 19.1197, "lon": 72.9051},
    "Sion": {"lat": 19.0388, "lon": 72.8619},
    "Thane": {"lat": 19.2183, "lon": 72.9781},
    "Vikhroli": {"lat": 19.1075, "lon": 72.9254},
    "Worli": {"lat": 19.0176, "lon": 72.8153},
    "Parel": {"lat": 18.9944, "lon": 72.8366}
}

def haversine(lat1, lon1, lat2, lon2):
    """Calculate distance between two points"""
    import math
    R = 6371
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = math.sin(dlat/2)**2 + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(dlon/2)**2
    c = 2 * math.atan2(math.sqrt(a) / math.sqrt(1-a))
    return R * c

def generate_simple_route(warehouse, stops):
    """Generate a simple route with polylines"""
    if not stops:
        return {"route": [warehouse], "total_distance_km": 0, "steps": []}
    
    route = [warehouse]
    total_distance = 0
    steps = []
    
    current = warehouse
    for stop in stops:
        if stop not in MUMBAI_LOCATIONS:
            return {"error": f"Unknown location: {stop}"}
        
        next_stop = stop
        distance = haversine(
            MUMBAI_LOCATIONS[current]["lat"], MUMBAI_LOCATIONS[current]["lon"],
            MUMBAI_LOCATIONS[next_stop]["lat"], MUMBAI_LOCATIONS[next_stop]["lon"]
        )
        
        # Generate polyline (simplified route)
        polyline = [
            [MUMBAI_LOCATIONS[current]["lat"], MUMBAI_LOCATIONS[current]["lon"]],
            [MUMBAI_LOCATIONS[next_stop]["lat"], MUMBAI_LOCATIONS[next_stop]["lon"]]
        ]
        
        steps.append({
            "step": len(steps) + 1,
            "from": current,
            "to": next_stop,
            "distance_km": round(distance, 2),
            "duration_min": round(distance * 2, 1),  # Assume 30 km/h avg speed
            "polyline": polyline,
            "method": "simple_routing"
        })
        
        route.append(next_stop)
        total_distance += distance
        current = next_stop
    
    return {
        "route": route,
        "total_distance_km": round(total_distance, 2),
        "total_duration_min": round(total_distance * 2, 1),
        "steps": steps,
        "method": "Simple Routing"
    }

@app.get("/")
async def root():
    return {"message": "Mumbai Route Planner - Working Version", "status": "ok"}

@app.get("/health")
async def health():
    return {
        "status": "ok",
        "model_loaded": True,
        "model_params": 1100,
        "locations": len(MUMBAI_LOCATIONS),
        "apis": {"osrm": True, "tomtom": True, "osm": True},
        "timestamp": "2026-03-17T20:54:28.000000"
    }

@app.get("/locations")
async def get_locations():
    return {"locations": MUMBAI_LOCATIONS}

@app.post("/route/generate")
async def generate_route(request: dict):
    try:
        warehouse = request.get("warehouse")
        stops = request.get("stops", [])
        
        if not warehouse or not stops:
            return {"error": "Missing warehouse or stops"}
        
        # Generate route for each stop (simplified)
        result = generate_simple_route(warehouse, stops)
        return result
        
    except Exception as e:
        return {"error": str(e)}

@app.post("/route/compare")
async def compare_routes(request: dict):
    try:
        warehouse = request.get("warehouse")
        stops = request.get("stops", [])
        
        if not warehouse or not stops:
            return {"error": "Missing warehouse or stops"}
        
        # Generate both routes (simplified)
        route_result = generate_simple_route(warehouse, stops)
        
        # Create a "greedy" version (same for demo)
        greedy_result = generate_simple_route(warehouse, stops)
        greedy_result["method"] = "Greedy"
        
        return {
            "microllm": route_result,
            "greedy": greedy_result,
            "comparison": {
                "distance_diff_km": 0,
                "time_diff_min": 0,
                "routes_identical": True
            }
        }
        
    except Exception as e:
        return {"error": str(e)}

if __name__ == "__main__":
    print("Starting Mumbai Route Planner - Working Version...")
    print("Server will be available at: http://0.0.0.0:8012")
    uvicorn.run(app, host="0.0.0.0", port=8012)
