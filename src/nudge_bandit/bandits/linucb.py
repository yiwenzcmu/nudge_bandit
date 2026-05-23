"""LinUCB (Li et al., 2010): linear contextual bandit with per-arm models.

Per arm a we maintain a disjoint ridge-regression model on context vectors:

    A_a = I_d + sum_{t: a_t=a} x_t x_t^T            (d x d)
    b_a = sum_{t: a_t=a} r_t x_t                    (d,)
    theta_a = A_a^{-1} b_a                          (d,)   ridge MLE
    score_a(x) = theta_a^T x + alpha * sqrt(x^T A_a^{-1} x)

The first term is the predicted mean reward for arm a in context x; the second
is the upper confidence bonus that shrinks as A_a accumulates information in
the direction of x. We pick argmax_a score_a(x) — deterministic given (state, x).

alpha controls the explore/exploit tradeoff. Li et al. show alpha = 1 + sqrt(ln(2/delta)/2)
gives a regret bound; in practice alpha in [0.5, 2.0] is the usual range.

We store A_a^{-1} directly and apply Sherman-Morrison on update so each step is
O(d^2) (the cost of one outer product) instead of an O(d^3) inversion. With
d = FEATURE_DIM = 7 this is overkill but it's the standard form.
"""

from __future__ import annotations

import numpy as np

from .base import Bandit


class LinUCB(Bandit):
    def __init__(self, n_arms: int, n_features: int, alpha: float = 1.0) -> None:
        if alpha < 0:
            raise ValueError(f"alpha must be >= 0, got {alpha}")
        self.n_arms = n_arms
        self.n_features = n_features
        self.alpha = alpha
        self.A_inv = np.stack([np.eye(n_features) for _ in range(n_arms)])
        self.b = np.zeros((n_arms, n_features))

    @property
    def name(self) -> str:
        return f"LinUCB(alpha={self.alpha})"

    def select(self, context: np.ndarray | None = None) -> tuple[int, float]:
        if context is None:
            raise ValueError("LinUCB requires a context vector")
        x = np.asarray(context, dtype=np.float64).reshape(-1)
        if x.shape[0] != self.n_features:
            raise ValueError(
                f"context dim {x.shape[0]} != n_features {self.n_features}"
            )

        scores = np.empty(self.n_arms, dtype=np.float64)
        for a in range(self.n_arms):
            A_inv = self.A_inv[a]
            theta = A_inv @ self.b[a]
            mean = float(theta @ x)
            ucb = self.alpha * float(np.sqrt(max(x @ A_inv @ x, 0.0)))
            scores[a] = mean + ucb

        arm = int(np.argmax(scores))
        # Deterministic policy: propensity is 1.0 for the picked arm. Day 4
        # offline-eval estimators that need IPS will use the e-greedy or
        # Thompson logs (where propensity is meaningful), not LinUCB's.
        return arm, 1.0

    def update(
        self,
        arm: int,
        reward: float,
        context: np.ndarray | None = None,
    ) -> None:
        if context is None:
            raise ValueError("LinUCB requires a context vector")
        x = np.asarray(context, dtype=np.float64).reshape(-1)
        if x.shape[0] != self.n_features:
            raise ValueError(
                f"context dim {x.shape[0]} != n_features {self.n_features}"
            )

        # Sherman-Morrison rank-1 update of A_inv with the rank-1 outer product x x^T.
        A_inv = self.A_inv[arm]
        A_inv_x = A_inv @ x
        denom = 1.0 + float(x @ A_inv_x)
        self.A_inv[arm] = A_inv - np.outer(A_inv_x, A_inv_x) / denom
        self.b[arm] += reward * x
