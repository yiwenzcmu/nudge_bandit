"""ε-greedy: non-contextual baseline.

With probability ε, explore uniformly; otherwise exploit the best empirical-mean arm.
Implementation lands Day 1.
"""

from __future__ import annotations

import numpy as np

from .base import Bandit


class EpsilonGreedy(Bandit):
    def __init__(self, n_arms: int, epsilon: float = 0.1, seed: int = 0) -> None:
        self.n_arms = n_arms
        self.epsilon = epsilon
        self.rng = np.random.default_rng(seed)
        self.counts = np.zeros(n_arms, dtype=np.int64)
        self.sums = np.zeros(n_arms, dtype=np.float64)

    @property
    def name(self) -> str:
        return f"EpsilonGreedy(eps={self.epsilon})"

    def select(self, context: np.ndarray | None = None) -> tuple[int, float]:
        explore_mass = self.epsilon / self.n_arms
        greedy_arm = self._greedy_arm()
        if self.rng.random() < self.epsilon:
            arm = int(self.rng.integers(0, self.n_arms))
            propensity = explore_mass + ((1.0 - self.epsilon) if arm == greedy_arm else 0.0)
        else:
            arm = greedy_arm
            propensity = (1.0 - self.epsilon) + explore_mass
        return arm, float(propensity)

    def update(
        self,
        arm: int,
        reward: float,
        context: np.ndarray | None = None,
    ) -> None:
        self.counts[arm] += 1
        self.sums[arm] += reward

    def _greedy_arm(self) -> int:
        # Untried arms get +inf so they are picked first.
        means = np.where(
            self.counts > 0,
            np.divide(self.sums, np.maximum(self.counts, 1)),
            np.inf,
        )
        return int(np.argmax(means))
