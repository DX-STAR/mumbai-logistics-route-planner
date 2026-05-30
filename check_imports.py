"""
Quick verification script — checks all modules import correctly after fixes.
Run: python check_imports.py
"""
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

errors = []

def check(label, fn):
    try:
        fn()
        print(f"  [OK] {label}")
    except Exception as e:
        print(f"  [FAIL] {label}: {e}")
        errors.append((label, str(e)))

print("=" * 55)
print("  Mumbai Logistics Route Planner — Import Check")
print("=" * 55)

check("config.settings (locations + features)", lambda: (
    __import__("config.settings", fromlist=["LOCATIONS", "NUM_LOCATIONS", "FEATURE_COLS"])
))

check("model.micro_llm (MicroRouteLLM 1100 params)", lambda: (
    __import__("model.micro_llm", fromlist=["MicroRouteLLM"])
))

check("model.train_model (StandardScaler, Adam)", lambda: (
    __import__("model.train_model", fromlist=["StandardScaler", "Adam"])
))

check("rag.context_builder (ContextBuilder)", lambda: (
    __import__("rag.context_builder", fromlist=["ContextBuilder"])
))

check("rag.delivery_history_db (DeliveryHistoryDB)", lambda: (
    __import__("rag.delivery_history_db", fromlist=["DeliveryHistoryDB"])
))

check("rag.router (Router)", lambda: (
    __import__("rag.router", fromlist=["Router"])
))

check("rag.traffic_fetcher (TrafficFetcher)", lambda: (
    __import__("rag.traffic_fetcher", fromlist=["TrafficFetcher"])
))

check("rag.road_attributes (RoadAttributeFetcher)", lambda: (
    __import__("rag.road_attributes", fromlist=["RoadAttributeFetcher"])
))

check("routing.route_generator (RouteGenerator)", lambda: (
    __import__("routing.route_generator", fromlist=["RouteGenerator"])
))

check("api.schemas (RouteRequest, RouteResponse)", lambda: (
    __import__("api.schemas", fromlist=["RouteRequest", "RouteResponse"])
))

check("api.server (FastAPI app)", lambda: (
    __import__("api.server", fromlist=["app"])
))

check("ortools (constraint solver)", lambda: (
    __import__("ortools.constraint_solver.pywrapcp", fromlist=["RoutingModel"])
))

check("data.label_with_ortools (OR-Tools labeler)", lambda: (
    m := __import__("data.label_with_ortools", fromlist=["_ORTOOLS_AVAILABLE"]),
    print(f"       OR-Tools available: {m._ORTOOLS_AVAILABLE}")
))

print()
if errors:
    print(f"  {len(errors)} FAILURE(S):")
    for label, err in errors:
        print(f"    - {label}: {err}")
    sys.exit(1)
else:
    print("  All checks passed! Project is ready to run.")
    print()
    print("  Start the server with:")
    print("    uvicorn api.server:app --host 0.0.0.0 --port 8000 --reload")
print("=" * 55)
