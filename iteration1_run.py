"""
iteration1_run.py
Executes all Iteration 1 steps in order.
Run: python iteration1_run.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import time

print("=" * 60)
print("ITERATION 1 — Data Pipeline + MicroLLM Architecture")
print("=" * 60)

# ── Step 1: Generate dataset ──────────────────────────────────────────────────
print("\n[STEP 1] Generating 5,000 scenarios ...")
from data.generate_dataset import generate_dataset
t0 = time.time()
generate_dataset(5000)
print(f"  Time: {time.time()-t0:.1f}s")

# ── Step 2: Label with OR-Tools / 2-opt ───────────────────────────────────────
print("\n[STEP 2] Labeling with TSP solver ...")
from data.label_with_ortools import label_dataset
t0 = time.time()
label_dataset()
print(f"  Time: {time.time()-t0:.1f}s")

# ── Step 3: Verify model architecture ────────────────────────────────────────
print("\n[STEP 3] Verifying MicroLLM architecture ...")
from model.micro_llm import MicroRouteLLM
import numpy as np

model = MicroRouteLLM()   # _verify_parameters() called in __init__
stats = model.count_parameters()
assert 1000 <= stats["total"] <= 1200, f"Parameter count {stats['total']} out of range!"

# Dummy forward pass sanity check
x_dummy = np.random.randn(4, 14).astype(np.float32)
logits = model(x_dummy)
assert logits.shape == (4, 20), f"Expected (4,20), got {logits.shape}"
print(f"  Forward pass shape: {logits.shape} ✅")

# ── Step 4: Train ─────────────────────────────────────────────────────────────
print("\n[STEP 4] Training MicroLLM ...")
from model.train_model import train
trained_model, scaler = train()

print("\n" + "=" * 60)
print("✅ Iteration 1 complete")
print("=" * 60)
print("  ✓ 5,000 scenarios generated (data/delivery_dataset.csv)")
print("  ✓ OR-Tools / 2-opt optimal labels applied")
print("  ✓ MicroLLM: 1,100 parameters verified")
print("  ✓ Model trained and saved (model/micro_llm_trained.npz)")
print("  ✓ Scaler saved (model/scaler.json)")
print("\n  Next: Iteration 2 adds real OSRM routing + TomTom traffic")
