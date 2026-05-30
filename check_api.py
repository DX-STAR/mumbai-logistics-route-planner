"""
Diagnostic script — checks TomTom key, OSRM, OSM, and a route generation end-to-end.
Run from project root:  python check_api.py
"""
import os, sys, json
sys.path.insert(0, ".")

# 1. Load .env
try:
    from dotenv import load_dotenv
    load_dotenv(".env")
    print("[OK] python-dotenv loaded")
except ImportError:
    print("[WARN] python-dotenv not installed")

# 2. TomTom key
key = os.getenv("TOMTOM_API_KEY", "")
print(f"\n--- TomTom API Key ---")
if not key or key == "your_tomtom_key_here":
    print("[FAIL] TOMTOM_API_KEY not set or still placeholder")
else:
    print(f"[OK] Key found: {key[:6]}...{key[-4:]}")
    # Live call
    import requests
    url = (
        f"https://api.tomtom.com/traffic/services/4"
        f"/flowSegmentData/absolute/10/json"
        f"?point=19.1136,72.8697&key={key}"
    )
    try:
        r = requests.get(url, timeout=8)
        print(f"[OK] TomTom HTTP {r.status_code}")
        if r.status_code == 200:
            seg = r.json().get("flowSegmentData", {})
            print(f"     currentSpeed={seg.get('currentSpeed')} kmph, "
                  f"freeFlowSpeed={seg.get('freeFlowSpeed')} kmph")
        elif r.status_code == 403:
            print("[FAIL] 403 Forbidden — key is invalid or expired")
        elif r.status_code == 429:
            print("[WARN] 429 Rate limit hit")
        else:
            print(f"[FAIL] Unexpected status: {r.text[:200]}")
    except Exception as e:
        print(f"[FAIL] TomTom request error: {e}")

# 3. OSRM check
print(f"\n--- OSRM (public) ---")
try:
    import requests
    r = requests.get(
        "https://router.project-osrm.org/route/v1/driving/"
        "72.8697,19.1136;72.8295,19.0596"
        "?overview=false",
        timeout=10,
        headers={"User-Agent": "MumbaiLogisticsPlanner/1.0 (test)"}
    )
    print(f"[OK] OSRM HTTP {r.status_code}")
    if r.status_code == 200:
        data = r.json()
        route = data.get("routes", [{}])[0]
        print(f"     distance={round(route.get('distance',0)/1000,2)}km, "
              f"duration={round(route.get('duration',0)/60,1)}min")
    else:
        print(f"[FAIL] OSRM error: {r.text[:150]}")
except Exception as e:
    print(f"[FAIL] OSRM request error: {e}")

# 4. OSM Overpass check
print(f"\n--- OSM Overpass ---")
try:
    import requests
    ql = '[out:json][timeout:5];way["highway"](19.10,72.86,19.12,72.88);out tags;'
    r = requests.post("https://overpass-api.de/api/interpreter",
                      data={"data": ql}, timeout=10)
    print(f"[OK] Overpass HTTP {r.status_code}")
    if r.status_code == 200:
        els = r.json().get("elements", [])
        print(f"     {len(els)} highway elements returned near Andheri")
    else:
        print(f"[FAIL] Overpass error: {r.text[:150]}")
except Exception as e:
    print(f"[FAIL] Overpass error: {e}")

# 5. Model & Scaler files
print(f"\n--- Model Files ---")
model_path  = "model/micro_llm_trained.npz"
scaler_path = "model/scaler.json"
print(f"[{'OK' if os.path.exists(model_path)  else 'FAIL'}] {model_path}")
print(f"[{'OK' if os.path.exists(scaler_path) else 'FAIL'}] {scaler_path}")

# 6. Database
print(f"\n--- Delivery History DB ---")
import sqlite3
for db_path in ["rag/delivery_history.db", "delivery_history.db"]:
    if os.path.exists(db_path):
        try:
            conn = sqlite3.connect(db_path)
            n = conn.execute("SELECT COUNT(*) FROM deliveries").fetchone()[0]
            print(f"[OK] {db_path} — {n} delivery records")
            conn.close()
        except Exception as e:
            print(f"[FAIL] {db_path} error: {e}")
        break
else:
    print("[FAIL] No delivery_history.db found")

# 7. End-to-end route generation
print(f"\n--- End-to-End Route Generation ---")
try:
    from routing.route_generator import RouteGenerator
    gen = RouteGenerator(vehicle_capacity=50, use_model=True)
    result = gen.generate_route(
        warehouse="Andheri",
        delivery_stops=["Bandra", "Dadar"],
        hour=10,
    )
    print(f"[OK] Route: {' -> '.join(result['route'])}")
    print(f"     Distance: {result['total_distance_km']} km")
    print(f"     Duration: {result['total_duration_min']} min")
    print(f"     Method:  {result['method']}")
    print(f"     Sources: {result['data_sources']}")
except Exception as e:
    import traceback
    print(f"[FAIL] Route generation error: {e}")
    traceback.print_exc()

print("\n=== Diagnostic complete ===")
