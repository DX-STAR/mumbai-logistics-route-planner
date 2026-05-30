"""
routing/route_generator.py
Generates optimised delivery routes using MicroRouteLLM + RAG context.

RouteGenerator.generate_route() is the main entry point:
  1. Builds RAG context (OSRM + TomTom + OSM + history)
  2. Iteratively selects next stop via MicroLLM (or greedy fallback)
  3. Returns a complete route dict with per-step details
"""

import sys
import os
import time
from datetime import datetime

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np

from config.settings import (
    LOCATIONS, LOCATION_NAMES, LOCATION_TO_IDX, IDX_TO_LOCATION,
    NUM_LOCATIONS, PEAK_HOURS, MODEL_PATH, SCALER_PATH,
)
from model.micro_llm    import MicroRouteLLM, softmax
from model.train_model  import StandardScaler
from rag.context_builder  import ContextBuilder
from rag.delivery_history_db import DeliveryHistoryDB


class RouteGenerator:
    """
    Generates optimised delivery routes for Mumbai.

    Parameters
    ----------
    vehicle_capacity : float
        Max packages the vehicle can carry (used as denominator for cap ratio).
    use_model : bool
        If True, use MicroLLM for next-stop selection.
        If False (or model unavailable), fall back to greedy nearest-neighbour.
    db_path : str | None
        Path to delivery history SQLite DB.
    """

    def __init__(
        self,
        vehicle_capacity: float = 50,
        use_model: bool = True,
        db_path: str = None,
    ):
        self.vehicle_capacity = vehicle_capacity
        self.use_model = use_model

        # ── Load model + scaler ───────────────────────────────────────────────
        self.model  = MicroRouteLLM()
        self.scaler = StandardScaler()

        model_ok  = self.model.load(MODEL_PATH)
        scaler_ok = False
        if os.path.exists(SCALER_PATH):
            self.scaler.load(SCALER_PATH)
            scaler_ok = True

        if not model_ok or not scaler_ok:
            print("WARNING: Model/scaler not found - switching to greedy mode")
            self.use_model = False
        else:
            self.model.eval()

        # ── Sub-systems ───────────────────────────────────────────────────────
        self.context_builder = ContextBuilder(db_path)
        self.history_db      = DeliveryHistoryDB(db_path or "rag/delivery_history.db")

    # ── Helpers ───────────────────────────────────────────────────────────────
    def _greedy_next(self, current: str, remaining: list, context: dict,
                     hour: int = None, sc_lookup: dict = None,
                     avoid_tolls: bool = False,
                     vehicle_weight: float = 1500) -> str:
        """Multi-criteria greedy: weighted score of time + distance + toll
        + priority + urgency + weight restriction."""
        best, best_score = None, float('inf')
        for s in remaining:
            seg = context["routing"].get((current, s), {})
            dur  = float(seg.get("duration_min", 20))
            dist = float(seg.get("distance_km", 5))
            toll = float(seg.get("toll_cost_inr", 0))
            cong = float(seg.get("live_congestion_factor", 1.3))

            # Priority bonus (lower score = better)
            priority = 2
            if sc_lookup and s in sc_lookup:
                cfg = sc_lookup[s]
                priority = int(cfg.get("priority", 2) if isinstance(cfg, dict)
                               else getattr(cfg, "priority", 2))
            priority_penalty = {3: 0.0, 2: 5.0, 1: 10.0}.get(priority, 5.0)

            # Time-window urgency (closer to deadline → more urgent → lower penalty)
            urgency_penalty = 0.0
            if sc_lookup and s in sc_lookup:
                cfg = sc_lookup[s]
                try:
                    end_str = (cfg.get("time_window_end", "18:00")
                               if isinstance(cfg, dict)
                               else getattr(cfg, "time_window_end", "18:00"))
                    end_h = int(end_str.split(":")[0])
                    if hour is not None and hour >= end_h - 1:
                        urgency_penalty = -15.0  # bonus for urgent stops
                except Exception:
                    pass

            # Toll avoidance
            toll_penalty = toll * (5.0 if avoid_tolls else 1.0)

            # Weight restriction penalty
            weight_penalty = 0.0
            if seg.get("has_weight_restriction") and vehicle_weight > 3500:
                weight_penalty = 50.0  # heavy penalty to avoid restricted roads

            score = (dur * cong
                     + dist * 0.3
                     + toll_penalty
                     + priority_penalty
                     + urgency_penalty
                     + weight_penalty)
            if score < best_score:
                best_score = score
                best = s
        return best

    def _build_visited_mask(self, visited_names: list) -> np.ndarray:
        """Shape (1, NUM_LOCATIONS) bool — True for already-visited indices."""
        mask = np.zeros((1, NUM_LOCATIONS), dtype=bool)
        for name in visited_names:
            idx = LOCATION_TO_IDX.get(name, -1)
            if idx >= 0:
                mask[0, idx] = True
        return mask

    # ── Core generation ───────────────────────────────────────────────────────
    def generate_route(
        self,
        warehouse: str,
        delivery_stops: list,
        hour: int = None,
        packages_loaded: int = None,
        vehicle_config: dict = None,
        driver_config: dict = None,
        stop_configs: list = None,
        constraints: dict = None,
        _shared_context: dict = None,  # pre-built context for fair comparison
    ) -> dict:
        """
        Generates a complete delivery route.

        Parameters
        ----------
        _shared_context : dict, optional
            Pre-built RAG context dict. When provided, skips building a new
            context — used by /route/compare to ensure both LLM and Greedy
            are evaluated on identical traffic/routing data.

        Returns a dict with keys:
          route, total_distance_km, total_duration_min, total_toll_inr,
          total_fuel_cost_inr, estimated_completion_hour, steps,
          method, data_sources, hour, constraints_applied
        """
        hour = hour if hour is not None else datetime.now().hour
        packages_loaded = packages_loaded or int(self.vehicle_capacity)
        remaining_cap   = packages_loaded / self.vehicle_capacity

        # Vehicle / fuel defaults
        vc = vehicle_config or {}
        efficiency_kmpl = float(vc.get("efficiency_kmpl", 12.0))
        fuel_price_inr  = float(vc.get("fuel_price_inr", 95.0))
        vehicle_weight  = float(vc.get("weight_kg", 1500))
        vehicle_type    = vc.get("type", "LCV")

        # Constraints
        cs = constraints or {}
        avoid_tolls       = bool(cs.get("avoid_tolls", False))
        max_route_dist    = cs.get("max_route_distance_km")
        max_route_dur_hr  = cs.get("max_route_duration_hr")
        allow_night       = bool(cs.get("allow_night_delivery", False))
        cap_kg            = float(vc.get("capacity_kg", 500))

        print(f"\n{'-'*60}")
        print(f"Generating route: {warehouse} -> {delivery_stops}")
        print(f"Hour: {hour}:00  |  Packages: {packages_loaded}  |  "
              f"Method: {'MicroLLM' if self.use_model else 'Greedy'}")

        # -- STEP 1: RAG context --------------------------------------------------
        if _shared_context is not None:
            context = _shared_context
        else:
            context = self.context_builder.build_context(
                warehouse, delivery_stops, hour
            )

        # -- STEP 1b: Build stop_configs lookup once (Priority 5) ----------------
        sc_lookup = {}
        if stop_configs:
            for sc in stop_configs:
                addr = (sc.get("address") if isinstance(sc, dict)
                        else getattr(sc, "address", None))
                if addr:
                    sc_lookup[addr] = (sc if isinstance(sc, dict)
                                       else (sc.dict() if hasattr(sc, "dict")
                                             else sc))

        # -- STEP 2: Generative loop ----------------------------------------------
        route        = [warehouse]
        visited      = [warehouse]
        remaining    = list(delivery_stops)
        steps        = []
        total_dist   = 0.0
        total_time   = 0.0
        total_toll   = 0.0
        total_fuel   = 0.0
        current_hour = float(hour)
        truncated    = False       # set True if hard constraint stops the route

        while remaining:
            current = route[-1]

            # -- Next-stop selection ----------------------------------------------
            if len(remaining) == 1:
                next_stop = remaining[0]
                scores    = {next_stop: 1.0}
                method    = "forced"

            elif self.use_model:
                try:
                    # Build candidate feature matrix (N, 14)
                    cand_mat = self.context_builder.build_candidate_matrix(
                        current, remaining, context,
                        remaining_cap, int(current_hour),
                        stop_configs=sc_lookup,
                    )
                    X_scaled = self.scaler.transform(cand_mat)  # (N, 14)

                    # Shared visited mask expanded to (N, 20)
                    v_mask = self._build_visited_mask(visited)          # (1, 20)
                    v_mask_expanded = np.repeat(v_mask, len(remaining), axis=0)  # (N, 20)

                    self.model.eval()
                    logits = self.model(X_scaled, v_mask_expanded)      # (N, 20)

                    # For each row i, extract probability of candidate i's location
                    candidate_scores = []
                    for i, stop in enumerate(remaining):
                        idx = LOCATION_TO_IDX.get(stop, -1)
                        if idx < 0:
                            candidate_scores.append((stop, 0.0))
                            continue
                        probs = softmax(logits[i:i+1])[0]
                        candidate_scores.append((stop, float(probs[idx])))

                    # Apply toll penalty if avoid_tolls
                    if avoid_tolls:
                        candidate_scores_adj = []
                        for stop, prob in candidate_scores:
                            seg = context["routing"].get((current, stop), {})
                            if seg.get("has_toll"):
                                prob = max(1e-6, prob * 0.1)
                            candidate_scores_adj.append((stop, prob))
                        candidate_scores = candidate_scores_adj

                    # Apply weight restriction penalty (Priority 6)
                    if vehicle_weight > 3500:
                        candidate_scores_adj = []
                        for stop, prob in candidate_scores:
                            seg = context["routing"].get((current, stop), {})
                            if seg.get("has_weight_restriction"):
                                prob = max(1e-6, prob * 0.05)
                            candidate_scores_adj.append((stop, prob))
                        candidate_scores = candidate_scores_adj

                    next_stop = max(candidate_scores, key=lambda x: x[1])[0]
                    scores    = {s: round(p, 5) for s, p in candidate_scores}
                    method    = "microllm"

                    # Safety fallback
                    if next_stop not in remaining:
                        next_stop = self._greedy_next(
                            current, remaining, context,
                            hour=int(current_hour), sc_lookup=sc_lookup,
                            avoid_tolls=avoid_tolls, vehicle_weight=vehicle_weight)
                        method    = "greedy_fallback"

                except Exception as e:
                    print(f"  WARNING: Model error ({e}), using greedy")
                    next_stop = self._greedy_next(
                        current, remaining, context,
                        hour=int(current_hour), sc_lookup=sc_lookup,
                        avoid_tolls=avoid_tolls, vehicle_weight=vehicle_weight)
                    scores    = {}
                    method    = "greedy_fallback"
            else:
                next_stop = self._greedy_next(
                    current, remaining, context,
                    hour=int(current_hour), sc_lookup=sc_lookup,
                    avoid_tolls=avoid_tolls, vehicle_weight=vehicle_weight)
                scores    = {}
                method    = "greedy"

            # -- Build step record ------------------------------------------------
            seg  = context["routing"].get((current, next_stop), {})
            hist = context["historical"].get(next_stop, {})

            step_dist  = float(seg.get("distance_km",  5.0))
            step_time  = float(seg.get("duration_min", 20.0))
            step_toll  = float(seg.get("toll_cost_inr", 0.0))
            step_fuel  = round(step_dist / efficiency_kmpl * fuel_price_inr, 2)
            cong       = float(seg.get("live_congestion_factor", 1.3))
            delay      = float(seg.get("live_delay_min", 0.0))
            quality    = float(seg.get("road_quality_score", 0.65))

            # Check weight restriction
            weight_ok = True
            if seg.get("has_weight_restriction") and vehicle_weight > 3500:
                weight_ok = False

            total_dist  += step_dist
            total_time  += step_time
            total_toll  += step_toll
            total_fuel  += step_fuel
            current_hour += step_time / 60.0

            # Priority 3: weight-based capacity drain
            pkg_weight = 5.0  # default
            if sc_lookup and next_stop in sc_lookup:
                sc_entry = sc_lookup[next_stop]
                pkg_weight = float(
                    sc_entry.get("package_weight_kg", 5.0)
                    if isinstance(sc_entry, dict)
                    else getattr(sc_entry, "package_weight_kg", 5.0)
                )
            remaining_cap = max(0.0, remaining_cap - pkg_weight / cap_kg)

            step = {
                "step":               len(steps) + 1,
                "from":               current,
                "to":                 next_stop,
                "distance_km":        round(step_dist, 2),
                "duration_min":       round(step_time, 1),
                "congestion":         round(cong, 2),
                "delay_min":          round(delay, 1),
                "road_quality":       round(quality, 2),
                "toll_inr":           round(step_toll, 1),
                "fuel_inr":           round(step_fuel, 2),
                "polyline":           seg.get("polyline_coords", []),
                "historical_delay":   round(hist.get("avg_delay_min", 0), 1),
                "historical_success": round(hist.get("on_time_rate", 1.0), 2),
                "model_scores":       scores,
                "method":             method,
                "arrival_hour":       round(current_hour, 2),
                "data_source":        seg.get("source", "simulation"),
                "weight_ok":          weight_ok,
            }
            steps.append(step)

            print(f"  Step {step['step']:>2}: {current:<15} -> {next_stop:<15} "
                  f"({step['distance_km']:.1f}km, {step['duration_min']:.0f}min, "
                  f"cong={cong:.2f}x, {method})")

            route.append(next_stop)
            visited.append(next_stop)
            remaining.remove(next_stop)

            # -- Priority 2: Hard constraint enforcement --------------------------
            if remaining:  # only check if more stops to deliver
                if max_route_dist and total_dist > max_route_dist:
                    print(f"  ⚠ Route truncated: distance {total_dist:.1f}km "
                          f"exceeds limit {max_route_dist}km")
                    truncated = True
                    break
                if max_route_dur_hr and total_time > max_route_dur_hr * 60:
                    print(f"  ⚠ Route truncated: duration {total_time:.1f}min "
                          f"exceeds limit {max_route_dur_hr}h")
                    truncated = True
                    break
                if not allow_night and current_hour >= 22:
                    print(f"  ⚠ Route truncated: arrival {current_hour:.1f}h "
                          f"exceeds night delivery cutoff (22:00)")
                    truncated = True
                    break

        # -- STEP 3: Post-process -------------------------------------------------
        self.history_db.add_route(route, total_dist, total_time, hour)

        data_sources = list(set(s["data_source"] for s in steps))
        overall_method = "MicroLLM" if any(
            s["method"] == "microllm" for s in steps
        ) else "Greedy"

        result = {
            "route":                  route,
            "total_distance_km":      round(total_dist, 2),
            "total_duration_min":     round(total_time, 1),
            "total_toll_inr":         round(total_toll, 1),
            "total_fuel_cost_inr":    round(total_fuel, 2),
            "estimated_completion_hour": round(current_hour, 2),
            "steps":                  steps,
            "method":                 overall_method,
            "param_count":            1100,
            "data_sources":           data_sources,
            "hour":                   hour,
            "truncated":              truncated,
            "undelivered_stops":      remaining if truncated else [],
            "constraints_applied":    {
                "avoid_tolls":       avoid_tolls,
                "max_distance_km":   max_route_dist,
                "max_duration_hr":   max_route_dur_hr,
                "allow_night":       allow_night,
            },
        }

        # Summary
        print(f"\n  {'-'*50}")
        print(f"  Route    : {' -> '.join(route)}")
        print(f"  Distance : {result['total_distance_km']} km")
        print(f"  Time     : {result['total_duration_min']} min")
        print(f"  Toll     : INR {result['total_toll_inr']}")
        print(f"  Fuel     : INR {result['total_fuel_cost_inr']}")
        print(f"  Method   : {overall_method} (1,100 params)")
        print(f"  Sources  : {data_sources}")

        return result


# ── Smoke test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    gen = RouteGenerator(vehicle_capacity=50, use_model=True)
    result = gen.generate_route(
        warehouse="Andheri",
        delivery_stops=["Bandra", "Dadar", "Powai", "Kurla"],
        hour=9,
    )
    print(f"\nFinal Route: {' -> '.join(result['route'])}")
    print(f"Total: {result['total_distance_km']}km, "
          f"{result['total_duration_min']}min, "
          f"INR {result['total_toll_inr']} toll")
