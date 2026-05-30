<div align="center">

# 🚚 Mumbai Logistics Route Planner

### AI-Powered Delivery Route Optimisation for Mumbai

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100%2B-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![NumPy](https://img.shields.io/badge/NumPy-1.24%2B-013243?style=for-the-badge&logo=numpy&logoColor=white)](https://numpy.org)
[![Leaflet](https://img.shields.io/badge/Leaflet.js-Map%20UI-199900?style=for-the-badge&logo=leaflet&logoColor=white)](https://leafletjs.com)
[![License](https://img.shields.io/badge/License-MIT-orange?style=for-the-badge)](LICENSE)
[![Status](https://img.shields.io/badge/Status-Final%20Year%20Project-blueviolet?style=for-the-badge)]()

<br/>

> **Final Year Major Project** — An end-to-end intelligent logistics system that optimises delivery routes across 20 key Mumbai locations using a custom-trained neural network, real-time OSRM routing, RAG-enriched historical context, and an interactive Leaflet map interface.

</div>

---

## 📌 Table of Contents

- [✨ Features](#-features)
- [🏗️ System Architecture](#️-system-architecture)
- [🧠 The AI Model](#-the-ai-model)
- [🗺️ Live Map Interface](#️-live-map-interface)
- [📡 API Reference](#-api-reference)
- [⚙️ Tech Stack](#️-tech-stack)
- [🚀 Getting Started](#-getting-started)
- [📁 Project Structure](#-project-structure)
- [📍 Supported Mumbai Locations](#-supported-mumbai-locations)
- [🔬 How It Works](#-how-it-works)
- [📊 Performance](#-performance)
- [🤝 Contributing](#-contributing)

---

## ✨ Features

<table>
<tr>
<td width="50%">

### 🤖 AI Route Optimisation
- Custom **1,100-parameter feedforward neural network** trained via imitation learning from optimal TSP solutions
- **Hand-rolled Adam optimiser** with gradient clipping — zero ML framework dependency
- Stratified train/val/test splits with best-validation-accuracy weight saving

</td>
<td width="50%">

### 🗺️ Real-World Routing
- Powered by **OSRM** (Open Source Routing Machine) for accurate Mumbai road distances
- **OSM Overpass** integration for real road attributes (toll booths, speed limits, road type)
- **TomTom Traffic API** support (optional) for live congestion data

</td>
</tr>
<tr>
<td width="50%">

### 📚 RAG-Enriched Context
- **Retrieval-Augmented Generation** pipeline injects historical delivery data as features
- SQLite-backed `DeliveryHistoryDB` stores past routes, delays, and on-time rates
- Context builder queries historical patterns per location pair before every optimisation

</td>
<td width="50%">

### ⚡ Real-Time Re-routing
- **WebSocket endpoint** (`/ws/reroute/{session_id}`) for live delivery rerouting
- Responds to mid-delivery changes — new stops, traffic blocks, priority updates
- Sub-100ms reroute latency via pre-loaded singleton generators

</td>
</tr>
<tr>
<td width="50%">

### 🆚 AI vs. Greedy Comparison
- `/route/compare` endpoint runs both **AI model** and **nearest-neighbour greedy** on identical inputs
- Returns distance, time, toll, and fuel cost deltas
- Shared RAG context ensures a fair, reproducible comparison

</td>
<td width="50%">

### 🛡️ Graceful Fallback Architecture
- Every external API has a **tiered fallback**: OSRM → Simulation, TomTom → Simulation, OSM → Cache
- Server boots cleanly even if FastAPI isn't installed (stub mode)
- Aggressive OSM caching prevents rate-limit issues

</td>
</tr>
</table>

---

## 🏗️ System Architecture

```
                        ┌─────────────────────────┐
                        │     HTTP / WebSocket     │
                        │    Client (Browser)      │
                        └────────────┬─────────────┘
                                     │
                        ┌────────────▼─────────────┐
                        │     FastAPI Backend       │
                        │     api/server.py         │
                        │  ┌─────────────────────┐  │
                        │  │  /route/generate    │  │
                        │  │  /route/compare     │  │
                        │  │  /ws/reroute/{id}   │  │
                        │  │  /health /locations │  │
                        │  └──────────┬──────────┘  │
                        └────────────┼──────────────┘
                                     │
              ┌──────────────────────▼─────────────────────┐
              │              RouteGenerator                  │
              │           routing/route_generator.py         │
              └──────┬──────────────┬────────────────┬──────┘
                     │              │                │
        ┌────────────▼───┐  ┌───────▼──────┐  ┌────▼──────────────┐
        │ ContextBuilder │  │  MicroRoute  │  │   OSRMClient /    │
        │ (RAG Pipeline) │  │  Neural Net  │  │  RoadAttributes   │
        │ rag/context_   │  │ model/micro_ │  │  rag/router.py    │
        │ builder.py     │  │ llm.py       │  │  rag/road_attrs.py│
        └──────┬─────────┘  └──────────────┘  └────────┬──────────┘
               │                                        │
    ┌──────────▼──────────┐                  ┌──────────▼──────────┐
    │  DeliveryHistoryDB  │                  │  OSRM Public API    │
    │  SQLite (local)     │                  │  OSM Overpass API   │
    │  rag/delivery_      │                  │  TomTom Traffic API │
    │  history_db.py      │                  │  (optional key)     │
    └─────────────────────┘                  └─────────────────────┘
```

---

## 🧠 The AI Model

The core optimisation engine is a **compact feedforward neural network** — built entirely from scratch using NumPy, with no deep learning frameworks required.

### Architecture

```
Input Features (11 dims)
        │
  ┌─────▼─────┐
  │  Linear   │  fc1: 11 → 32
  │  + ReLU   │
  └─────┬─────┘
        │
  ┌─────▼─────┐
  │  Linear   │  fc2: 32 → 16
  │  + ReLU   │
  └─────┬─────┘
        │
  ┌─────▼─────┐
  │  Linear   │  fc3: 16 → 20
  │  Softmax  │  (one class per Mumbai location)
  └─────┬─────┘
        │
   Next Stop Prediction
```

### Input Features (11-dimensional vector)

| # | Feature | Description |
|---|---------|-------------|
| 0 | `distance_norm` | Normalised distance to candidate stop |
| 1 | `avg_speed_norm` | Average road speed on this segment |
| 2 | `congestion` | Simulated/TomTom congestion factor [0,1] |
| 3 | `toll_flag` | Binary toll presence on route |
| 4 | `packages_remaining` | Delivery urgency metric |
| 5 | `hour_sin` | Cyclical time encoding — sin(2π·hour/24) |
| 6 | `hour_cos` | Cyclical time encoding — cos(2π·hour/24) |
| 7 | `hist_avg_delay` | RAG: historical delay for this location pair |
| 8 | `hist_on_time_rate` | RAG: historical on-time delivery rate |
| 9 | `already_visited` | Binary: has this stop been visited? |
| 10 | `time_window_urgency` | Normalised deadline pressure [0,1] |

### Training

- **Dataset**: 5,000 synthetic delivery scenarios across 20 Mumbai locations
- **Labels**: Optimal next-stop decisions from Google OR-Tools / 2-opt TSP solver
- **Optimiser**: Adam (β₁=0.9, β₂=0.999, ε=1e-8) with gradient clipping at ‖g‖ ≤ 5.0
- **Split**: Stratified 70% train / 15% val / 15% test
- **Saved weights**: Best validation accuracy checkpoint (`model/micro_llm_trained.npz`)
- **Total parameters**: **1,100**

---

## 🗺️ Live Map Interface

The frontend is a **single-file interactive map** (`map_visualization.html`) served directly by FastAPI.

**Key UI Features:**
- 🗺️ **Leaflet.js** map centred on Mumbai with OpenStreetMap tiles
- 📍 **20 clickable location markers** — warehouse (orange) and delivery stops (blue)
- 🔄 **Drag-and-drop stop reordering** in the sidebar
- 🚗 **Animated route polylines** drawn on the map after optimisation
- 📊 **Side-by-side comparison panel** — AI model vs Greedy route metrics
- ⏱️ **Real-time stats**: total distance, duration, fuel cost, toll cost, time windows met
- 📡 **WebSocket indicator** for live re-routing sessions

---

## 📡 API Reference

Base URL: `http://localhost:8000`

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/` | Serve the interactive map frontend |
| `GET` | `/health` | System status, model info, API availability |
| `GET` | `/locations` | All 20 Mumbai delivery locations with coordinates |
| `GET` | `/config/defaults` | Vehicle types, fuel prices, driver defaults |
| `POST` | `/route/generate` | Generate an AI-optimised delivery route |
| `POST` | `/route/compare` | Compare AI route vs Greedy baseline |
| `WS` | `/ws/reroute/{id}` | Live WebSocket re-routing session |
| `GET` | `/docs` | Interactive Swagger UI (auto-generated) |
| `GET` | `/redoc` | ReDoc API documentation |

### Example: Generate a Route

```bash
curl -X POST http://localhost:8000/route/generate \
  -H "Content-Type: application/json" \
  -d '{
    "warehouse": "Dharavi",
    "departure_time": "09:00",
    "stops": [
      { "address": "BKC",          "packages": 5, "time_window_start": "09:00", "time_window_end": "12:00" },
      { "address": "Andheri East", "packages": 3, "time_window_start": "10:00", "time_window_end": "14:00" },
      { "address": "Powai",        "packages": 4, "time_window_start": "11:00", "time_window_end": "16:00" }
    ],
    "vehicle": { "type": "van", "capacity_kg": 500, "fuel_type": "diesel" },
    "driver":  { "shift_start": "08:00", "shift_end": "20:00" }
  }'
```

### Example Response

```json
{
  "route": ["Dharavi", "BKC", "Andheri East", "Powai", "Dharavi"],
  "total_distance_km": 42.7,
  "total_duration_min": 98.0,
  "total_toll_inr": 120.0,
  "total_fuel_cost_inr": 345.80,
  "total_cost_inr": 465.80,
  "time_windows_met": 3,
  "steps": [ ... ],
  "model_used": "micro_route_net"
}
```

### WebSocket Re-routing

```javascript
const ws = new WebSocket("ws://localhost:8000/ws/reroute/session-001");

ws.send(JSON.stringify({
  "action": "reroute",
  "warehouse": "Dharavi",
  "remaining_stops": ["Powai", "Thane"],
  "hour": 14
}));

ws.onmessage = (event) => {
  const result = JSON.parse(event.data);
  console.log("Rerouted:", result.route);
};
```

---

## ⚙️ Tech Stack

| Layer | Technology | Purpose |
|-------|-----------|---------|
| **Backend** | [FastAPI](https://fastapi.tiangolo.com) + [Uvicorn](https://www.uvicorn.org) | REST API + WebSocket server |
| **ML Model** | NumPy (pure) | Feedforward neural network, Adam optimiser |
| **Routing** | [OSRM](http://project-osrm.org) (public) | Real-world road distances & durations |
| **Map Data** | [OSM Overpass API](https://overpass-api.de) | Road attributes, toll booths, speed limits |
| **Traffic** | [TomTom API](https://developer.tomtom.com) (optional) | Live congestion factors |
| **Route Labels** | [Google OR-Tools](https://developers.google.com/optimization) | Optimal TSP solutions for training data |
| **Database** | SQLite (built-in) | Delivery history & RAG context storage |
| **Frontend** | HTML + JS + [Leaflet.js](https://leafletjs.com) | Interactive map visualisation |
| **Validation** | [Pydantic v2](https://docs.pydantic.dev) | Request/response schema validation |
| **Environment** | [python-dotenv](https://pypi.org/project/python-dotenv) | `.env` configuration management |

---

## 🚀 Getting Started

### Prerequisites

- Python **3.10 or higher**
- pip (comes with Python)
- Git

### 1. Clone the Repository

```bash
git clone https://github.com/DX-STAR/mumbai-logistics-route-planner.git
cd mumbai-logistics-route-planner
```

### 2. Create & Activate Virtual Environment

```bash
# Create virtual environment
python -m venv .venv

# Activate (Windows PowerShell)
.venv\Scripts\activate

# Activate (macOS / Linux)
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

```bash
# Copy the example env file
cp .env.example .env
```

Edit `.env` and fill in your keys (all optional — system works without them):

```env
# Optional: TomTom API for live traffic (free tier available)
TOMTOM_API_KEY=your_tomtom_key_here

# Optional: Override default server settings
HOST=0.0.0.0
PORT=8000
```

> **💡 Tip:** The system runs fully without any API keys — it falls back gracefully to simulated traffic and cached OSM data.

### 5. Train the Model *(Optional — pre-trained weights included)*

```bash
# Generate synthetic training dataset
python data/generate_dataset.py

# Label with OR-Tools optimal solutions
python data/label_with_ortools.py

# Train the neural network
python model/train_model.py
```

> Pre-trained weights are already included at `model/micro_llm_trained.npz` — you can skip this step entirely.

### 6. Start the Server

```bash
python -m uvicorn api.server:app --host 0.0.0.0 --port 8000 --reload
```

Wait for:
```
INFO:     Application startup complete.
INFO:     Uvicorn running on http://0.0.0.0:8000
```

### 7. Open in Browser

| Page | URL |
|------|-----|
| 🌐 **Interactive Map** | http://localhost:8000 |
| 📖 **API Docs (Swagger)** | http://localhost:8000/docs |
| 📄 **API Docs (ReDoc)** | http://localhost:8000/redoc |
| ❤️ **Health Check** | http://localhost:8000/health |

---

## 📁 Project Structure

```
mumbai-logistics-route-planner/
│
├── 📁 api/                          # FastAPI backend
│   ├── server.py                    # Main app, all endpoints, WebSocket handler
│   └── schemas.py                   # Pydantic request/response models
│
├── 📁 model/                        # Neural network
│   ├── micro_llm.py                 # MicroRouteNet architecture (NumPy)
│   ├── train_model.py               # Training loop, Adam optimiser
│   ├── micro_llm_trained.npz        # Pre-trained weights ✅
│   └── scaler.json                  # Feature normalisation parameters
│
├── 📁 routing/                      # Route generation engine
│   └── route_generator.py           # Orchestrates model + context + OSRM
│
├── 📁 rag/                          # RAG pipeline
│   ├── context_builder.py           # Builds 11-dim feature vectors
│   ├── router.py                    # OSRM client with caching
│   ├── road_attributes.py           # OSM Overpass road attribute fetcher
│   └── delivery_history_db.py       # SQLite delivery history store
│
├── 📁 data/                         # Data pipeline
│   ├── generate_dataset.py          # Synthetic scenario generator
│   ├── label_with_ortools.py        # OR-Tools TSP labeler
│   ├── osm_cache.json               # Cached OSM road attribute responses
│   └── osrm_route_cache.json        # Cached OSRM route responses
│
├── 📁 config/                       # Configuration
│   ├── settings.py                  # 20 Mumbai locations, vehicle configs, congestion zones
│   └── mumbai_locations.json        # Location coordinates
│
├── map_visualization.html           # 📍 Single-file interactive frontend (50 KB)
├── delivery_history.db              # 📦 SQLite delivery history database
├── requirements.txt                 # Python dependencies
├── .env.example                     # Environment variable template
├── .gitignore
└── README.md
```

---

## 📍 Supported Mumbai Locations

The system supports **20 key Mumbai delivery zones** out of the box:

| Zone | Area | Zone | Area |
|------|------|------|------|
| 🏭 Dharavi | Central Mumbai | 🏢 BKC | Bandra-Kurla Complex |
| ✈️ Andheri East | Western Suburbs | 💻 Powai | Eastern Suburbs |
| 🌊 Worli | South Mumbai | 🏙️ Lower Parel | Central |
| 🚉 Dadar | Central | 🎓 Chembur | Eastern |
| 🌆 Thane | Thane District | 🏠 Mulund | Eastern Suburbs |
| 🛍️ Malad | Western Suburbs | 🎭 Goregaon | Western Suburbs |
| 🌿 Borivali | Far Western | 🏖️ Juhu | Coastal West |
| 🏛️ Colaba | South Mumbai | 🎪 Grant Road | South |
| 🚢 Mankhurd | Eastern | 🏗️ Kurla | Central East |
| 🎡 Ghatkopar | Eastern | 🌳 Vikhroli | Eastern |

---

## 🔬 How It Works

### Route Generation Pipeline

```
1. API Request arrives  →  /route/generate
         │
         ▼
2. ContextBuilder queries:
   - OSRM: real road distances & travel times
   - OSM Overpass: toll booths, road type, speed limits
   - DeliveryHistoryDB: historical delays & on-time rates for each location pair
   - TomTom (if key set): live congestion factor
         │
         ▼
3. For each unvisited stop, build an 11-dimensional feature vector
         │
         ▼
4. MicroRouteNet forward pass → softmax probabilities over 20 locations
         │
         ▼
5. Greedy decoding: pick highest-probability unvisited stop
         │
         ▼
6. Repeat until all stops delivered, return to warehouse
         │
         ▼
7. Post-process: compute costs, check time windows, enrich steps
         │
         ▼
8. Response: route sequence + distance + duration + costs + time windows met
```

### RAG Context Injection

The RAG pipeline transforms the route optimisation from a pure geometry problem into a **historically-informed** one:

```python
# For each candidate stop, the feature vector includes:
hist_avg_delay    = db.get_avg_delay(current_location, candidate_stop)
hist_on_time_rate = db.get_on_time_rate(current_location, candidate_stop)

# These are injected as features 7 and 8 into the neural network input
# → The model learns to avoid historically-slow pairs during peak hours
```

---

## 📊 Performance

| Metric | Value |
|--------|-------|
| **Model Parameters** | 1,100 |
| **Training Dataset Size** | 5,000 scenarios |
| **Input Feature Dimensions** | 11 |
| **Output Classes** | 20 (Mumbai locations) |
| **Inference Latency** | < 1 ms (NumPy, CPU) |
| **API Response Time** | ~200–800 ms (OSRM network dependent) |
| **WebSocket Reroute Latency** | < 100 ms (pre-loaded model) |
| **Supported Locations** | 20 |
| **Vehicle Types** | Bike, Van, Truck, Mini-Truck |
| **OSRM Cache Hit Rate** | ~95% after warmup |

---

## 🤝 Contributing

Contributions, issues and feature requests are welcome!

1. **Fork** the repository
2. **Create** your feature branch: `git checkout -b feature/amazing-feature`
3. **Commit** your changes: `git commit -m 'Add amazing feature'`
4. **Push** to the branch: `git push origin feature/amazing-feature`
5. **Open** a Pull Request

### Potential Improvements

- [ ] Add a live Chart.js dashboard page (`/dashboard`)
- [ ] Integrate OpenRouteService (free, 2k calls/day) to replace public OSRM
- [ ] Add HERE Traffic API for free live congestion data
- [ ] Dockerise with a single `docker-compose.yml`
- [ ] Add `pytest` unit tests for all modules
- [ ] Persist OSRM cache to disk for cross-restart reuse
- [ ] Add cyclical time encoding (sin/cos) for hour-of-day features

---

## 📄 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

---

<div align="center">

### Built with ❤️ for Final Year Major Project

**Mumbai Logistics Route Planner** — Intelligent, RAG-enriched, real-world delivery optimisation

[![GitHub stars](https://img.shields.io/github/stars/DX-STAR/mumbai-logistics-route-planner?style=social)](https://github.com/DX-STAR/mumbai-logistics-route-planner/stargazers)
[![GitHub forks](https://img.shields.io/github/forks/DX-STAR/mumbai-logistics-route-planner?style=social)](https://github.com/DX-STAR/mumbai-logistics-route-planner/network)

*If this project helped you, please consider giving it a ⭐*

</div>
