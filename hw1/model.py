from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict

import numpy as np


Array = np.ndarray


def relu(x: Array) -> Array:
    return np.maximum(x, 0.0)


def relu_grad(x: Array) -> Array:
    return (x > 0.0).astype(np.float32)


def sigmoid(x: Array) -> Array:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50.0, 50.0)))


def sigmoid_grad(x: Array) -> Array:
    sig = sigmoid(x)
    return sig * (1.0 - sig)


def tanh(x: Array) -> Array:
    return np.tanh(x)


def tanh_grad(x: Array) -> Array:
    activated = np.tanh(x)
    return 1.0 - np.square(activated)


ACTIVATIONS: Dict[str, tuple[Callable[[Array], Array], Callable[[Array], Array]]] = {
    "relu": (relu, relu_grad),
    "sigmoid": (sigmoid, sigmoid_grad),
    "tanh": (tanh, tanh_grad),
}


@dataclass
class ForwardCache:
    x: Array
    z1: Array
    a1: Array
    logits: Array


class ThreeLayerMLP:
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_classes: int,
        activation: str,
        seed: int = 42,
    ) -> None:
        if activation not in ACTIVATIONS:
            raise ValueError(f"Unsupported activation: {activation}")
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes
        self.activation_name = activation
        self.activation, self.activation_grad = ACTIVATIONS[activation]

        rng = np.random.default_rng(seed)
        if activation == "relu":
            w1_scale = np.sqrt(2.0 / input_dim)
        else:
            w1_scale = np.sqrt(1.0 / input_dim)
        w2_scale = np.sqrt(1.0 / hidden_dim)

        self.W1 = (rng.standard_normal((input_dim, hidden_dim)) * w1_scale).astype(np.float32)
        self.b1 = np.zeros(hidden_dim, dtype=np.float32)
        self.W2 = (rng.standard_normal((hidden_dim, num_classes)) * w2_scale).astype(np.float32)
        self.b2 = np.zeros(num_classes, dtype=np.float32)

    def forward(self, x: Array) -> ForwardCache:
        z1 = x @ self.W1 + self.b1
        a1 = self.activation(z1)
        logits = a1 @ self.W2 + self.b2
        return ForwardCache(x=x, z1=z1, a1=a1, logits=logits)

    def predict(self, x: Array) -> Array:
        return np.argmax(self.forward(x).logits, axis=1)

    def loss_and_gradients(
        self,
        x: Array,
        labels: Array,
        weight_decay: float,
    ) -> tuple[float, Array, dict[str, Array]]:
        cache = self.forward(x)
        logits = cache.logits
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        exp_scores = np.exp(shifted)
        probabilities = exp_scores / np.sum(exp_scores, axis=1, keepdims=True)

        sample_count = x.shape[0]
        data_loss = -np.log(probabilities[np.arange(sample_count), labels] + 1e-12).mean()
        reg_loss = 0.5 * weight_decay * (np.sum(self.W1 * self.W1) + np.sum(self.W2 * self.W2))
        loss = float(data_loss + reg_loss)

        dlogits = probabilities
        dlogits[np.arange(sample_count), labels] -= 1.0
        dlogits /= sample_count

        grads: dict[str, Array] = {}
        grads["W2"] = cache.a1.T @ dlogits + weight_decay * self.W2
        grads["b2"] = np.sum(dlogits, axis=0)

        dhidden = (dlogits @ self.W2.T) * self.activation_grad(cache.z1)
        grads["W1"] = cache.x.T @ dhidden + weight_decay * self.W1
        grads["b1"] = np.sum(dhidden, axis=0)
        return loss, logits, grads

    def compute_loss(self, x: Array, labels: Array) -> float:
        logits = self.forward(x).logits
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        exp_scores = np.exp(shifted)
        probabilities = exp_scores / np.sum(exp_scores, axis=1, keepdims=True)
        return float(-np.log(probabilities[np.arange(x.shape[0]), labels] + 1e-12).mean())

    @staticmethod
    def clip_gradients(gradients: dict[str, Array], max_norm: float) -> dict[str, Array]:
        """Clip gradients by global L2 norm to prevent explosion."""
        total_norm_sq = sum(np.sum(g * g) for g in gradients.values())
        total_norm = float(np.sqrt(total_norm_sq))
        if total_norm > max_norm:
            scale = max_norm / (total_norm + 1e-6)
            return {key: g * scale for key, g in gradients.items()}
        return gradients

    def apply_gradients(self, gradients: dict[str, Array], learning_rate: float) -> None:
        self.W1 -= learning_rate * gradients["W1"]
        self.b1 -= learning_rate * gradients["b1"]
        self.W2 -= learning_rate * gradients["W2"]
        self.b2 -= learning_rate * gradients["b2"]

    def state_dict(self) -> dict[str, Array]:
        return {
            "W1": self.W1.copy(),
            "b1": self.b1.copy(),
            "W2": self.W2.copy(),
            "b2": self.b2.copy(),
        }

    def load_state_dict(self, state: dict[str, Array]) -> None:
        self.W1 = state["W1"].copy()
        self.b1 = state["b1"].copy()
        self.W2 = state["W2"].copy()
        self.b2 = state["b2"].copy()

    @classmethod
    def load(cls, path: str, input_dim: int, hidden_dim: int, num_classes: int, activation: str) -> "ThreeLayerMLP":
        model = cls(input_dim=input_dim, hidden_dim=hidden_dim, num_classes=num_classes, activation=activation)
        data = np.load(path)
        model.load_state_dict({key: data[key] for key in ("W1", "b1", "W2", "b2")})
        return model

    def save(self, path: str) -> None:
        np.savez(path, W1=self.W1, b1=self.b1, W2=self.W2, b2=self.b2)
