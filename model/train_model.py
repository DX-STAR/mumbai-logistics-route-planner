"""
model/train_model.py
Train MicroRouteLLM on the labeled delivery dataset.
Uses pure NumPy — no PyTorch required.

Adam optimiser + StepLR learning-rate schedule + StandardScaler.
Saves best weights (by val accuracy) and scaler.
"""

import sys
import os
import csv
import json
import time
import math
import random
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from config.settings import (
    FEATURE_COLS, NUM_FEATURES, NUM_LOCATIONS,
    LOCATION_TO_IDX, DATASET_PATH, MODEL_PATH, SCALER_PATH,
)
from model.micro_llm import MicroRouteLLM, cross_entropy, softmax

# ── Hyper-parameters (edit freely) ───────────────────────────────────────────
BATCH_SIZE   = 128
EPOCHS       = 30
LR           = 0.001
WEIGHT_DECAY = 1e-4
VAL_SPLIT    = 0.15
TEST_SPLIT   = 0.10
SEED         = 42


# ── Standard Scaler (pure NumPy) ─────────────────────────────────────────────
class StandardScaler:
    def __init__(self):
        self.mean_ = None
        self.std_  = None

    def fit(self, X: np.ndarray):
        self.mean_ = X.mean(axis=0).astype(np.float32)
        self.std_  = X.std(axis=0).astype(np.float32)
        self.std_[self.std_ < 1e-8] = 1.0   # avoid divide-by-zero
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return ((X - self.mean_) / self.std_).astype(np.float32)

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)

    def save(self, path: str):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            json.dump({"mean": self.mean_.tolist(),
                       "std":  self.std_.tolist()}, f)
        print(f"Scaler saved  → {path}")

    def load(self, path: str):
        with open(path) as f:
            d = json.load(f)
        self.mean_ = np.array(d["mean"], dtype=np.float32)
        self.std_  = np.array(d["std"],  dtype=np.float32)
        return self


# ── Adam optimiser ────────────────────────────────────────────────────────────
class Adam:
    def __init__(self, model: MicroRouteLLM, lr=0.001, beta1=0.9,
                 beta2=0.999, eps=1e-8, weight_decay=1e-4):
        self.model  = model
        self.lr     = lr
        self.beta1  = beta1
        self.beta2  = beta2
        self.eps    = eps
        self.wd     = weight_decay
        self.t      = 0
        # Moment buffers for each (W, b) pair
        self.m = []
        self.v = []
        for layer in (model.fc1, model.fc2, model.fc3):
            self.m.append([np.zeros_like(layer.W), np.zeros_like(layer.b)])
            self.v.append([np.zeros_like(layer.W), np.zeros_like(layer.b)])

    def step(self):
        self.t += 1
        bc1 = 1 - self.beta1 ** self.t
        bc2 = 1 - self.beta2 ** self.t
        lr_t = self.lr * math.sqrt(bc2) / bc1

        layers = [self.model.fc1, self.model.fc2, self.model.fc3]
        for i, layer in enumerate(layers):
            for j, (param, grad) in enumerate(
                [(layer.W, layer.dW), (layer.b, layer.db)]
            ):
                g = grad + self.wd * param if j == 0 else grad  # L2 on W only
                self.m[i][j] = self.beta1 * self.m[i][j] + (1 - self.beta1) * g
                self.v[i][j] = self.beta2 * self.v[i][j] + (1 - self.beta2) * g**2
                param -= lr_t * self.m[i][j] / (np.sqrt(self.v[i][j]) + self.eps)

    def set_lr(self, lr: float):
        self.lr = lr


# ── Data loading ──────────────────────────────────────────────────────────────
def _build_visited_mask(scenario_id: str, step: int,
                        scenario_groups: dict) -> np.ndarray:
    """
    Bool array (NUM_LOCATIONS,) — True for stops already visited
    in the same scenario at steps < current step.
    """
    mask = np.zeros(NUM_LOCATIONS, dtype=bool)
    for row in scenario_groups.get(scenario_id, []):
        if int(row["step"]) < step:
            dest = row.get("dest_location", "")
            idx = LOCATION_TO_IDX.get(dest, -1)
            if idx >= 0:
                mask[idx] = True
    return mask


def load_data(csv_path: str = None):
    """
    Returns X (float32 array), y (int64 array), visited_masks (bool array).
    """
    if csv_path is None:
        csv_path = DATASET_PATH

    rows = []
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if int(row.get("label_idx", -1)) >= 0:
                rows.append(row)

    print(f"  Loaded {len(rows):,} labeled rows")

    # Group by scenario_id for mask building
    from collections import defaultdict
    groups = defaultdict(list)
    for row in rows:
        groups[row["scenario_id"]].append(row)

    X, y, masks = [], [], []
    for row in rows:
        feat = [float(row[c]) for c in FEATURE_COLS]
        X.append(feat)
        y.append(int(row["label_idx"]))
        step = int(row["step"])
        mask = _build_visited_mask(row["scenario_id"], step, groups)
        masks.append(mask)

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.int64)
    masks = np.array(masks, dtype=bool)
    return X, y, masks


# ── Stratified split ──────────────────────────────────────────────────────────
def stratified_split(X, y, masks, val_frac, test_frac, seed):
    """
    Splits indices into train/val/test with approximate class balance.
    """
    rng = np.random.RandomState(seed)
    classes = np.unique(y)
    tr_idx, va_idx, te_idx = [], [], []
    for c in classes:
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        n = len(idx)
        n_te = max(1, int(n * test_frac))
        n_va = max(1, int(n * val_frac))
        te_idx.extend(idx[:n_te])
        va_idx.extend(idx[n_te:n_te + n_va])
        tr_idx.extend(idx[n_te + n_va:])
    return (np.array(tr_idx), np.array(va_idx), np.array(te_idx))


# ── Batch accuracy ─────────────────────────────────────────────────────────────
def accuracy(logits: np.ndarray, labels: np.ndarray) -> float:
    return (logits.argmax(axis=1) == labels).mean()


# ── Evaluation loop ────────────────────────────────────────────────────────────
def evaluate(model, X, y, masks, batch_size=512):
    model.eval()
    total_loss, total_acc, n = 0.0, 0.0, 0
    for start in range(0, len(X), batch_size):
        xb = X[start:start + batch_size]
        yb = y[start:start + batch_size]
        mb = masks[start:start + batch_size]
        logits = model(xb, mb)
        loss, _ = cross_entropy(logits, yb)
        total_loss += loss * len(xb)
        total_acc  += accuracy(logits, yb) * len(xb)
        n += len(xb)
    model.train()
    return total_loss / n, total_acc / n


# ── Main training function ────────────────────────────────────────────────────
def train(csv_path: str = None):
    np.random.seed(SEED)
    random.seed(SEED)

    print("=" * 60)
    print("MicroRouteLLM Training")
    print("=" * 60)

    # 1. Load data
    print("\n[1/5] Loading data ...")
    X_raw, y, masks = load_data(csv_path or DATASET_PATH)
    print(f"  X shape: {X_raw.shape}, y shape: {y.shape}")
    print(f"  Classes: {np.unique(y).tolist()}")

    # 2. Split
    print("\n[2/5] Splitting train/val/test ...")
    tr_idx, va_idx, te_idx = stratified_split(
        X_raw, y, masks, VAL_SPLIT, TEST_SPLIT, SEED
    )
    print(f"  Train: {len(tr_idx):,}  Val: {len(va_idx):,}  Test: {len(te_idx):,}")

    # 3. Scale
    print("\n[3/5] Fitting scaler ...")
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_raw[tr_idx])
    X_val   = scaler.transform(X_raw[va_idx])
    X_test  = scaler.transform(X_raw[te_idx])
    scaler.save(SCALER_PATH)

    y_train, y_val, y_test = y[tr_idx], y[va_idx], y[te_idx]
    m_train, m_val, m_test = masks[tr_idx], masks[va_idx], masks[te_idx]

    # 4. Model
    print("\n[4/5] Instantiating MicroRouteLLM ...")
    model = MicroRouteLLM()
    stats = model.count_parameters()
    print(f"  Params: fc1={stats['per_layer']['fc1']}, "
          f"fc2={stats['per_layer']['fc2']}, "
          f"fc3={stats['per_layer']['fc3']}, "
          f"TOTAL={stats['total']}")
    assert 1000 <= stats["total"] <= 1200, "Parameter count out of range!"

    optimizer = Adam(model, lr=LR, weight_decay=WEIGHT_DECAY)
    n_train = len(X_train)

    # 5. Training loop
    print("\n[5/5] Training ...")
    print(f"\n{'Epoch':>5} {'Train Loss':>10} {'Val Loss':>10} "
          f"{'Train Acc':>10} {'Val Acc':>10} {'LR':>8}")
    print("-" * 58)

    best_val_acc = 0.0
    best_weights = None
    rng = np.random.RandomState(SEED)

    for epoch in range(1, EPOCHS + 1):
        model.train()
        t0 = time.time()

        # Shuffle training data
        perm = rng.permutation(n_train)
        X_tr_shuf = X_train[perm]
        y_tr_shuf = y_train[perm]
        m_tr_shuf = m_train[perm]

        epoch_loss, epoch_acc, n_seen = 0.0, 0.0, 0

        for start in range(0, n_train, BATCH_SIZE):
            xb = X_tr_shuf[start:start + BATCH_SIZE]
            yb = y_tr_shuf[start:start + BATCH_SIZE]
            mb = m_tr_shuf[start:start + BATCH_SIZE]

            model.zero_grad()
            logits = model(xb, mb)
            loss, grad = cross_entropy(logits, yb)
            model.backward(grad)
            model.clip_gradients(max_norm=1.0)
            optimizer.step()

            bsz = len(xb)
            epoch_loss += loss * bsz
            epoch_acc  += accuracy(logits, yb) * bsz
            n_seen     += bsz

        train_loss = epoch_loss / n_seen
        train_acc  = epoch_acc  / n_seen
        val_loss, val_acc = evaluate(model, X_val, y_val, m_val)

        # StepLR: halve LR every 10 epochs
        if epoch % 10 == 0:
            optimizer.set_lr(optimizer.lr * 0.5)

        print(f"{epoch:>5} {train_loss:>10.4f} {val_loss:>10.4f} "
              f"{train_acc:>10.3%} {val_acc:>10.3%} {optimizer.lr:>8.5f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            # Deep-copy weights
            best_weights = {
                "fc1_W": self_copy(model.fc1.W),
                "fc1_b": self_copy(model.fc1.b),
                "fc2_W": self_copy(model.fc2.W),
                "fc2_b": self_copy(model.fc2.b),
                "fc3_W": self_copy(model.fc3.W),
                "fc3_b": self_copy(model.fc3.b),
            }

    # 6. Load best weights and test
    if best_weights:
        model.fc1.W[:] = best_weights["fc1_W"]
        model.fc1.b[:] = best_weights["fc1_b"]
        model.fc2.W[:] = best_weights["fc2_W"]
        model.fc2.b[:] = best_weights["fc2_b"]
        model.fc3.W[:] = best_weights["fc3_W"]
        model.fc3.b[:] = best_weights["fc3_b"]

    test_loss, test_acc = evaluate(model, X_test, y_test, m_test)
    print(f"\n{'─'*58}")
    print(f"Best Val Acc : {best_val_acc:.3%}")
    print(f"Test Acc     : {test_acc:.3%}")
    print(f"Test Loss    : {test_loss:.4f}")

    # Greedy baseline for comparison
    from collections import Counter
    most_common = Counter(y_train.tolist()).most_common(1)[0][0]
    greedy_acc = (y_test == most_common).mean()
    print(f"Greedy (mode): {greedy_acc:.3%}  {'✅ model wins' if test_acc > greedy_acc else '⚠️ check data'}")

    model.save(MODEL_PATH)
    print("\n✅ Training complete")
    return model, scaler


def self_copy(arr: np.ndarray) -> np.ndarray:
    return arr.copy()


if __name__ == "__main__":
    train()
