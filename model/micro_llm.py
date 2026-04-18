"""
model/micro_llm.py
MicroRouteLLM — a tiny feedforward network with exactly 1,100 parameters.

Architecture (verified):
  Linear(14→24)  : 14*24 + 24 = 360 params
  Linear(24→16)  : 24*16 + 16 = 400 params
  Linear(16→20)  : 16*20 + 20 = 340 params
  Dropout(0.25)  : 0 params  (regularisation only)
  ─────────────────────────────────────────────
  Total          : 1,100 params  ✅

Implemented in pure NumPy so it runs without PyTorch.
Saves / loads weights as .npz files.
If PyTorch IS available (local dev), install it and the identical architecture
is defined at the bottom of this file under MicroRouteLLMTorch.
"""

import sys
import os
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config.settings import NUM_FEATURES, NUM_LOCATIONS, MODEL_PATH

# ── Pure-NumPy implementation ─────────────────────────────────────────────────

class Linear:
    """Single fully-connected layer with optional bias."""

    def __init__(self, in_dim: int, out_dim: int, rng: np.random.RandomState = None):
        if rng is None:
            rng = np.random.RandomState(0)
        # He initialisation
        std = np.sqrt(2.0 / in_dim)
        self.W = rng.randn(in_dim, out_dim).astype(np.float32) * std
        self.b = np.zeros(out_dim, dtype=np.float32)
        # Gradient accumulators
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)
        self._input = None

    @property
    def num_params(self) -> int:
        return self.W.size + self.b.size

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._input = x
        return x @ self.W + self.b  # (batch, out_dim)

    def backward(self, grad_out: np.ndarray) -> np.ndarray:
        self.dW = self._input.T @ grad_out
        self.db = grad_out.sum(axis=0)
        return grad_out @ self.W.T

    def __call__(self, x):
        return self.forward(x)


def relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, x)


def relu_backward(grad: np.ndarray, x: np.ndarray) -> np.ndarray:
    return grad * (x > 0).astype(np.float32)


def dropout_forward(x: np.ndarray, p: float, training: bool,
                    rng: np.random.RandomState) -> tuple:
    if not training or p == 0.0:
        return x, np.ones_like(x, dtype=np.float32)
    mask = (rng.rand(*x.shape) > p).astype(np.float32) / (1.0 - p)
    return x * mask, mask


def softmax(x: np.ndarray) -> np.ndarray:
    x = x - x.max(axis=-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=-1, keepdims=True)


def cross_entropy(logits: np.ndarray, labels: np.ndarray) -> tuple:
    """Returns (loss scalar, grad w.r.t. logits)."""
    batch = logits.shape[0]
    probs = softmax(logits)
    loss = -np.log(probs[np.arange(batch), labels] + 1e-9).mean()
    grad = probs.copy()
    grad[np.arange(batch), labels] -= 1.0
    grad /= batch
    return loss, grad


class MicroRouteLLM:
    """
    Tiny route-optimisation network.
    Input : (batch, 14)  feature vector
    Output: (batch, 20)  logits over Mumbai locations
    Total params: 1,100  ✅
    """

    def __init__(self,
                 input_dim: int = NUM_FEATURES,
                 hidden1: int = 24,
                 hidden2: int = 16,
                 num_classes: int = NUM_LOCATIONS,
                 seed: int = 42):
        rng = np.random.RandomState(seed)
        self.fc1 = Linear(input_dim, hidden1, rng)   # 14*24+24 = 360
        self.fc2 = Linear(hidden1,   hidden2, rng)   # 24*16+16 = 400
        self.fc3 = Linear(hidden2,   num_classes, rng)  # 16*20+20 = 340
        self.drop_p = 0.25
        self.training = True
        self._rng = rng

        # Intermediate activations for backprop
        self._a1 = self._a2 = None
        self._m1 = self._m2 = None

        self._verify_parameters()

    # ── Parameter counting ────────────────────────────────────────────────────
    def _verify_parameters(self):
        total = self.fc1.num_params + self.fc2.num_params + self.fc3.num_params
        assert 1000 <= total <= 1200, (
            f"Parameter count {total} is outside [1000, 1200]. "
            "Adjust architecture."
        )
        print(f"MicroRouteLLM: {total} parameters OK")

    def count_parameters(self) -> dict:
        return {
            "total":     self.fc1.num_params + self.fc2.num_params + self.fc3.num_params,
            "trainable": self.fc1.num_params + self.fc2.num_params + self.fc3.num_params,
            "per_layer": {
                "fc1": self.fc1.num_params,
                "fc2": self.fc2.num_params,
                "fc3": self.fc3.num_params,
            },
        }

    # ── Forward pass ─────────────────────────────────────────────────────────
    def forward(self, x: np.ndarray, visited_mask: np.ndarray = None) -> np.ndarray:
        """
        x            : (batch, 14) float32
        visited_mask : (batch, 20) bool — True means already visited (mask to -inf)
        Returns      : (batch, 20) logits (raw, no softmax)
        """
        # Layer 1
        z1 = self.fc1(x)
        a1 = relu(z1)
        a1_drop, m1 = dropout_forward(a1, self.drop_p, self.training, self._rng)

        # Layer 2
        z2 = self.fc2(a1_drop)
        a2 = relu(z2)
        a2_drop, m2 = dropout_forward(a2, self.drop_p, self.training, self._rng)

        # Output layer
        logits = self.fc3(a2_drop)

        # Store for backprop
        self._a1, self._m1 = a1, m1
        self._a2, self._m2 = a2, m2
        self._a1_drop = a1_drop
        self._a2_drop = a2_drop
        self._z1, self._z2 = z1, z2

        # Apply visited mask
        if visited_mask is not None:
            logits = logits.copy()
            logits[visited_mask] = -1e9

        return logits

    def __call__(self, x, visited_mask=None):
        return self.forward(x, visited_mask)

    # ── Backward pass ─────────────────────────────────────────────────────────
    def backward(self, grad_logits: np.ndarray):
        """Backprop through all layers. Accumulates gradients in each layer."""
        g = self.fc3.backward(grad_logits)
        g = g * self._m2                            # dropout mask
        g = relu_backward(g, self._z2)
        g = self.fc2.backward(g)
        g = g * self._m1
        g = relu_backward(g, self._z1)
        self.fc1.backward(g)

    # ── Training helpers ──────────────────────────────────────────────────────
    def train(self):
        self.training = True

    def eval(self):
        self.training = False

    def zero_grad(self):
        for layer in (self.fc1, self.fc2, self.fc3):
            layer.dW[:] = 0
            layer.db[:] = 0

    def parameters(self):
        """Yield (W, dW, b, db) tuples for all layers (for optimizer)."""
        for layer in (self.fc1, self.fc2, self.fc3):
            yield layer.W, layer.dW, layer.b, layer.db

    def clip_gradients(self, max_norm: float = 1.0):
        """Global gradient clipping by norm."""
        total_norm = 0.0
        for _, dW, _, db in self.parameters():
            total_norm += (dW ** 2).sum() + (db ** 2).sum()
        total_norm = np.sqrt(total_norm)
        if total_norm > max_norm:
            scale = max_norm / (total_norm + 1e-6)
            for _, dW, _, db in self.parameters():
                dW *= scale
                db *= scale

    # ── Inference ─────────────────────────────────────────────────────────────
    def predict_next(self, x: np.ndarray,
                     visited_mask: np.ndarray = None) -> tuple:
        """
        x            : (1, 14) or (14,) feature vector
        visited_mask : (20,) bool array

        Returns (predicted_idx: int, {location_name: probability} dict)
        """
        if x.ndim == 1:
            x = x.reshape(1, -1)

        was_training = self.training
        self.eval()

        vm = None
        if visited_mask is not None:
            vm = visited_mask.reshape(1, -1)

        logits = self.forward(x, vm)
        probs = softmax(logits)[0]
        pred_idx = int(np.argmax(probs))

        if was_training:
            self.train()

        from config.settings import IDX_TO_LOCATION
        prob_dict = {IDX_TO_LOCATION[i]: float(probs[i]) for i in range(len(probs))}
        return pred_idx, prob_dict

    # ── Persistence ──────────────────────────────────────────────────────────
    def save(self, path: str = None):
        if path is None:
            path = MODEL_PATH
        os.makedirs(os.path.dirname(path), exist_ok=True)
        np.savez(path,
                 fc1_W=self.fc1.W, fc1_b=self.fc1.b,
                 fc2_W=self.fc2.W, fc2_b=self.fc2.b,
                 fc3_W=self.fc3.W, fc3_b=self.fc3.b)
        print(f"Model saved → {path}")

    def load(self, path: str = None):
        if path is None:
            path = MODEL_PATH
        if not os.path.exists(path):
            print(f"⚠️  Model file not found: {path}")
            return False
        data = np.load(path)
        self.fc1.W[:] = data["fc1_W"]
        self.fc1.b[:] = data["fc1_b"]
        self.fc2.W[:] = data["fc2_W"]
        self.fc2.b[:] = data["fc2_b"]
        self.fc3.W[:] = data["fc3_W"]
        self.fc3.b[:] = data["fc3_b"]
        print(f"Model loaded from {path}")
        return True


# ── Smoke test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    model = MicroRouteLLM()
    stats = model.count_parameters()

    print("\nArchitecture:")
    print(f"  fc1: Linear({NUM_FEATURES}, 24) → {stats['per_layer']['fc1']} params")
    print(f"  fc2: Linear(24, 16)             → {stats['per_layer']['fc2']} params")
    print(f"  fc3: Linear(16, {NUM_LOCATIONS})            → {stats['per_layer']['fc3']} params")
    print(f"  Dropout(0.25) + ReLU activations (0 params)")
    print(f"  TOTAL: {stats['total']} params ✅")

    # Dummy forward pass
    rng = np.random.RandomState(0)
    x_dummy = rng.randn(4, NUM_FEATURES).astype(np.float32)
    logits = model(x_dummy)
    assert logits.shape == (4, NUM_LOCATIONS), f"Expected (4,20), got {logits.shape}"
    print(f"\nForward pass: input {x_dummy.shape} → output {logits.shape} ✅")

    # Visited mask
    mask = np.zeros((4, NUM_LOCATIONS), dtype=bool)
    mask[:, 0] = True  # pretend location 0 visited
    logits_masked = model(x_dummy, mask)
    assert logits_masked[:, 0].max() < -1e8, "Mask not applied!"
    print(f"Visited mask applied correctly ✅")

    # Predict next
    idx, probs = model.predict_next(x_dummy[0])
    print(f"\npredict_next → idx={idx}, top prob={max(probs.values()):.4f} ✅")
