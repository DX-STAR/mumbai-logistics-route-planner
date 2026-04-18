"""
rag/delivery_history_db.py
SQLite-backed delivery history store.
Provides historical context (avg delay, on-time rate) for RAG enrichment.
"""

import sys
import os
import sqlite3
import json
import time
import random
import math

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from config.settings import (
    LOCATIONS, LOCATION_NAMES, LOCATION_TO_IDX, PEAK_HOURS,
)

_DEFAULT_DB = os.path.join(os.path.dirname(__file__), "delivery_history.db")

CREATE_DELIVERIES = """
CREATE TABLE IF NOT EXISTS deliveries (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    origin          TEXT NOT NULL,
    destination     TEXT NOT NULL,
    hour_of_day     INTEGER NOT NULL,
    is_peak         INTEGER NOT NULL,
    distance_km     REAL,
    planned_min     REAL,
    actual_min      REAL,
    delay_min       REAL,
    on_time         INTEGER,
    vehicle_type    TEXT,
    timestamp       TEXT
);
"""

CREATE_ROUTES = """
CREATE TABLE IF NOT EXISTS routes (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    route_json      TEXT NOT NULL,
    total_km        REAL,
    total_min       REAL,
    hour_start      INTEGER,
    num_stops       INTEGER,
    timestamp       TEXT
);
"""

CREATE_LOCATION_STATS = """
CREATE TABLE IF NOT EXISTS location_stats (
    location        TEXT PRIMARY KEY,
    total_deliveries INTEGER DEFAULT 0,
    total_delay_min  REAL    DEFAULT 0.0,
    on_time_count    INTEGER DEFAULT 0,
    last_updated     TEXT
);
"""

# High-traffic route pairs (get proportionally more records)
_HIGH_TRAFFIC = {
    ("Andheri",  "Bandra"),   ("Bandra",   "Dadar"),
    ("Dadar",    "Kurla"),    ("Kurla",    "Ghatkopar"),
    ("Thane",    "Mulund"),   ("Borivali", "Malad"),
    ("Malad",    "Goregaon"), ("Goregaon", "Andheri"),
    ("Andheri",  "Juhu"),     ("Worli",    "Parel"),
}


class DeliveryHistoryDB:
    """
    Persistent delivery history database.
    Used by ContextBuilder to inject historical performance into route planning.
    """

    def __init__(self, db_path: str = None):
        self.db_path = db_path or _DEFAULT_DB
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        self._init_schema()

    def _conn(self):
        return sqlite3.connect(self.db_path)

    def _init_schema(self):
        with self._conn() as conn:
            conn.execute(CREATE_DELIVERIES)
            conn.execute(CREATE_ROUTES)
            conn.execute(CREATE_LOCATION_STATS)
            conn.commit()

    # ── Seeding ───────────────────────────────────────────────────────────────
    def seed_history(self, n: int = 2000):
        """
        Seed realistic delivery history records.
        High-traffic routes get proportionally more records.
        Peak-hour delays ~ N(8,3), off-peak ~ N(2,1).
        """
        # Check if already seeded
        with self._conn() as conn:
            count = conn.execute("SELECT COUNT(*) FROM deliveries").fetchone()[0]
        if count >= n:
            print(f"  History DB already has {count} records — skipping seed")
            return

        rng = random.Random(42)
        all_pairs = [
            (o, d) for o in LOCATION_NAMES for d in LOCATION_NAMES if o != d
        ]

        # Assign weights
        weights = []
        for pair in all_pairs:
            w = 3.0 if pair in _HIGH_TRAFFIC else 1.0
            weights.append(w)
        total_w = sum(weights)
        weights = [w / total_w for w in weights]

        # Sample pairs
        import random as _r
        pair_sample = _r.choices(all_pairs, weights=weights, k=n)

        rows = []
        loc_stats: dict = {}  # dest → {total, delay_sum, on_time}

        for orig, dest in pair_sample:
            from config.settings import haversine
            o = LOCATIONS[orig]; d = LOCATIONS[dest]
            dist = haversine(o["lat"], o["lon"], d["lat"], d["lon"]) * 1.15

            hour     = rng.choice(list(range(7, 21)))
            is_peak  = int(hour in PEAK_HOURS)
            vehicle  = rng.choice(["2-wheeler", "3-wheeler", "LCV"])

            # Free-flow time
            from config.settings import BASE_SPEED_KMPH
            planned = (dist / BASE_SPEED_KMPH) * 60

            # Delay
            if is_peak:
                delay = max(0.0, rng.gauss(8.0, 3.0))
                on_time = int(rng.random() < 0.88)
            else:
                delay = max(0.0, rng.gauss(2.0, 1.0))
                on_time = int(rng.random() < 0.97)

            actual = planned + delay

            rows.append((
                orig, dest, hour, is_peak,
                round(dist, 3), round(planned, 2), round(actual, 2),
                round(delay, 2), on_time, vehicle,
                "2024-01-01",
            ))

            # Accumulate stats
            for loc in (orig, dest):
                if loc not in loc_stats:
                    loc_stats[loc] = {"total": 0, "delay": 0.0, "on_time": 0}
                loc_stats[loc]["total"]   += 1
                loc_stats[loc]["delay"]   += delay
                loc_stats[loc]["on_time"] += on_time

        with self._conn() as conn:
            conn.executemany(
                "INSERT INTO deliveries "
                "(origin,destination,hour_of_day,is_peak,distance_km,"
                "planned_min,actual_min,delay_min,on_time,vehicle_type,timestamp) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                rows,
            )
            # Upsert location_stats
            for loc, s in loc_stats.items():
                conn.execute(
                    "INSERT INTO location_stats "
                    "(location,total_deliveries,total_delay_min,on_time_count,last_updated) "
                    "VALUES (?,?,?,?,?) "
                    "ON CONFLICT(location) DO UPDATE SET "
                    "total_deliveries=total_deliveries+excluded.total_deliveries, "
                    "total_delay_min=total_delay_min+excluded.total_delay_min, "
                    "on_time_count=on_time_count+excluded.on_time_count, "
                    "last_updated=excluded.last_updated",
                    (loc, s["total"], s["delay"], s["on_time"], "2024-01-01"),
                )
            conn.commit()

        print(f"  Seeded {n} delivery records into history DB")

    # ── Queries ───────────────────────────────────────────────────────────────
    def get_location_context(self, location: str) -> dict:
        """
        Returns {avg_delay_min, on_time_rate, total_deliveries,
                 peak_avg_delay_min, off_peak_avg_delay_min}.
        """
        with self._conn() as conn:
            row = conn.execute(
                "SELECT total_deliveries, total_delay_min, on_time_count "
                "FROM location_stats WHERE location=?",
                (location,),
            ).fetchone()

        if not row or row[0] == 0:
            return {
                "avg_delay_min":       2.0,
                "on_time_rate":        0.95,
                "total_deliveries":    0,
                "peak_avg_delay_min":  8.0,
                "off_peak_avg_delay":  2.0,
            }

        total, delay_sum, on_time = row
        return {
            "avg_delay_min":       round(delay_sum / total, 2),
            "on_time_rate":        round(on_time / total, 4),
            "total_deliveries":    total,
            "peak_avg_delay_min":  round(delay_sum / total * 1.5, 2),
            "off_peak_avg_delay":  round(delay_sum / total * 0.5, 2),
        }

    def get_segment_context(self, origin: str, destination: str) -> dict:
        """Historical stats for a specific origin→destination pair."""
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT delay_min, on_time FROM deliveries "
                "WHERE origin=? AND destination=?",
                (origin, destination),
            ).fetchall()

        if not rows:
            return {"avg_delay_min": 3.0, "on_time_rate": 0.93, "samples": 0}

        delays   = [r[0] for r in rows]
        on_times = [r[1] for r in rows]
        return {
            "avg_delay_min": round(sum(delays) / len(delays), 2),
            "on_time_rate":  round(sum(on_times) / len(on_times), 4),
            "samples":       len(rows),
        }

    def add_delivery(self, origin: str, destination: str,
                     planned_min: float, actual_min: float,
                     hour: int, vehicle_type: str = "LCV"):
        """Record a completed delivery for future RAG context."""
        delay   = max(0.0, actual_min - planned_min)
        on_time = int(delay <= 5.0)
        from config.settings import haversine
        o = LOCATIONS[origin]; d = LOCATIONS[destination]
        dist = haversine(o["lat"], o["lon"], d["lat"], d["lon"]) * 1.15

        with self._conn() as conn:
            conn.execute(
                "INSERT INTO deliveries "
                "(origin,destination,hour_of_day,is_peak,distance_km,"
                "planned_min,actual_min,delay_min,on_time,vehicle_type,timestamp) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,datetime('now'))",
                (origin, destination, hour, int(hour in PEAK_HOURS),
                 round(dist, 3), round(planned_min, 2), round(actual_min, 2),
                 round(delay, 2), on_time, vehicle_type),
            )
            conn.execute(
                "INSERT INTO location_stats "
                "(location,total_deliveries,total_delay_min,on_time_count,last_updated) "
                "VALUES (?,1,?,?,datetime('now')) "
                "ON CONFLICT(location) DO UPDATE SET "
                "total_deliveries=total_deliveries+1, "
                "total_delay_min=total_delay_min+excluded.total_delay_min, "
                "on_time_count=on_time_count+excluded.on_time_count, "
                "last_updated=excluded.last_updated",
                (destination, round(delay, 2), on_time),
            )
            conn.commit()

    def add_route(self, route: list, total_km: float,
                  total_min: float, hour: int):
        """Record a generated route for analytics."""
        with self._conn() as conn:
            conn.execute(
                "INSERT INTO routes "
                "(route_json,total_km,total_min,hour_start,num_stops,timestamp) "
                "VALUES (?,?,?,?,?,datetime('now'))",
                (json.dumps(route), round(total_km, 2),
                 round(total_min, 1), hour, len(route) - 1),
            )
            conn.commit()

    def summary(self):
        """Print a summary of the history database."""
        with self._conn() as conn:
            n_del = conn.execute("SELECT COUNT(*) FROM deliveries").fetchone()[0]
            n_rt  = conn.execute("SELECT COUNT(*) FROM routes").fetchone()[0]
            avg_d = conn.execute(
                "SELECT AVG(delay_min) FROM deliveries"
            ).fetchone()[0] or 0
            ot    = conn.execute(
                "SELECT AVG(on_time) FROM deliveries"
            ).fetchone()[0] or 0

        print(f"\nDelivery History DB: {self.db_path}")
        print(f"  Deliveries  : {n_del:,}")
        print(f"  Routes      : {n_rt:,}")
        print(f"  Avg delay   : {avg_d:.1f} min")
        print(f"  On-time rate: {ot:.1%}")


# ── Smoke test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    db = DeliveryHistoryDB()
    db.seed_history(2000)
    db.summary()

    print("\nLocation context samples:")
    for loc in ["Andheri", "Bandra", "Thane", "Colaba"]:
        stats = db.get_location_context(loc)
        print(f"  {loc:<12}: avg_delay={stats['avg_delay_min']:.1f}min, "
              f"on_time={stats['on_time_rate']:.0%}, "
              f"deliveries={stats['total_deliveries']}")
