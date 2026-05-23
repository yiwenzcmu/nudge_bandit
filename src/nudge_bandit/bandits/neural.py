"""Neural contextual bandit — small numpy MLP with shared trunk, ε-greedy exploration.

Why this exists in a project that already has LinUCB: LinUCB's linear-in-context
assumption breaks the moment your features have non-linear interactions
(e.g. retention is high for "paid AND power-user" but not for either alone).
A small MLP captures that. We stay numpy-only so the project keeps a light
dep footprint — torch is overkill for ~12-dim input and ~10s training.

Architecture (shared trunk, much more sample-efficient than per-arm MLPs):

    z = concat(x, one_hot(arm))                 # (d + K,)
    h = ReLU(W1 @ z + b1)                       # (hidden,)
    r_hat = (W2 @ h + b2)[0]                    # scalar

Single MLP shared across arms. Every interaction teaches the network — no
per-arm starvation. Per-arm signal is encoded in the one-hot. Initial design
used K independent per-arm MLPs but each head only saw ~1/K of the data; with
ε=0.1, K=5, T=5000 that left non-greedy arms at ~100 noisy Bernoulli samples,
not enough to beat the non-contextual baseline.

Update is online MSE on the realized reward (`sgd_steps_per_update` SGD steps
per call, default 4). Selection: argmax over predicted rewards with ε-greedy
exploration.

Honest scope note: online MSE converges fast on the continuous retention proxy
(reward variance ~0.05) but is too high-noise to beat ε-greedy on the raw
Bernoulli CTR signal at T=5000 (variance ~0.1 around mean ~0.1). The
convergence test pins this to retention-only reward (w=0). Production would
swap MSE for log-loss on the Bernoulli arm and add a small replay buffer —
out of scope for a 1-week sprint.
"""

from __future__ import annotations

import numpy as np

from .base import Bandit


def _he_init(rng: np.random.Generator, fan_in: int, fan_out: int) -> np.ndarray:
    """He initialization for ReLU layers."""
    return rng.normal(0.0, np.sqrt(2.0 / fan_in), size=(fan_in, fan_out))


class _SharedMLP:
    """Single hidden-layer MLP. Input = concat(x, one_hot(arm))."""

    def __init__(self, n_features: int, n_arms: int, hidden: int, rng: np.random.Generator) -> None:
        self.n_features = n_features
        self.n_arms = n_arms
        d_in = n_features + n_arms
        self.W1 = _he_init(rng, d_in, hidden)
        self.b1 = np.zeros(hidden)
        self.W2 = _he_init(rng, hidden, 1)
        self.b2 = np.zeros(1)

    def _input(self, x: np.ndarray, arm: int) -> np.ndarray:
        one_hot = np.zeros(self.n_arms, dtype=np.float64)
        one_hot[arm] = 1.0
        return np.concatenate([x, one_hot])

    def forward(self, z: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        h_pre = z @ self.W1 + self.b1
        h_post = np.maximum(h_pre, 0.0)
        y = h_post @ self.W2 + self.b2
        return float(y[0]), h_pre, h_post

    def predict(self, x: np.ndarray, arm: int) -> float:
        return self.forward(self._input(x, arm))[0]

    def step(self, x: np.ndarray, arm: int, y_true: float, lr: float) -> None:
        z = self._input(x, arm)
        y_hat, h_pre, h_post = self.forward(z)
        dy = 2.0 * (y_hat - y_true)
        dW2 = h_post.reshape(-1, 1) * dy
        db2 = np.array([dy])
        dh_post = self.W2.reshape(-1) * dy
        dh_pre = dh_post * (h_pre > 0.0)
        dW1 = np.outer(z, dh_pre)
        db1 = dh_pre

        self.W2 -= lr * dW2
        self.b2 -= lr * db2
        self.W1 -= lr * dW1
        self.b1 -= lr * db1


class NeuralBandit(Bandit):
    def __init__(
        self,
        n_arms: int,
        n_features: int,
        hidden: int = 16,
        epsilon: float = 0.05,
        lr: float = 0.05,
        seed: int = 0,
        sgd_steps_per_update: int = 4,
    ) -> None:
        if epsilon < 0.0 or epsilon > 1.0:
            raise ValueError(f"epsilon must be in [0, 1], got {epsilon}")
        self.n_arms = n_arms
        self.n_features = n_features
        self.hidden = hidden
        self.epsilon = epsilon
        self.lr = lr
        self.sgd_steps_per_update = sgd_steps_per_update
        self.rng = np.random.default_rng(seed)
        self._net = _SharedMLP(
            n_features=n_features, n_arms=n_arms, hidden=hidden, rng=self.rng
        )

    @property
    def name(self) -> str:
        return f"NeuralBandit(hidden={self.hidden}, eps={self.epsilon})"

    def select(self, context: np.ndarray | None = None) -> tuple[int, float]:
        if context is None:
            raise ValueError("NeuralBandit requires a context vector")
        x = np.asarray(context, dtype=np.float64).reshape(-1)
        if x.shape[0] != self.n_features:
            raise ValueError(
                f"context dim {x.shape[0]} != n_features {self.n_features}"
            )
        scores = np.array([self._net.predict(x, a) for a in range(self.n_arms)])
        greedy_arm = int(np.argmax(scores))
        if self.rng.random() < self.epsilon:
            arm = int(self.rng.integers(0, self.n_arms))
        else:
            arm = greedy_arm
        # P(arm | x) under epsilon-greedy: epsilon/K from the explore branch, plus
        # (1-epsilon) if this arm happens to be the greedy one. Matches EpsilonGreedy.
        propensity = self.epsilon / self.n_arms
        if arm == greedy_arm:
            propensity += 1.0 - self.epsilon
        return arm, propensity

    def update(
        self,
        arm: int,
        reward: float,
        context: np.ndarray | None = None,
    ) -> None:
        if context is None:
            raise ValueError("NeuralBandit requires a context vector")
        x = np.asarray(context, dtype=np.float64).reshape(-1)
        if x.shape[0] != self.n_features:
            raise ValueError(
                f"context dim {x.shape[0]} != n_features {self.n_features}"
            )
        for _ in range(self.sgd_steps_per_update):
            self._net.step(x, arm, reward, self.lr)
