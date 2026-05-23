"""Thompson Sampling (Beta-Bernoulli): non-contextual Bayesian baseline.

Per arm: posterior Beta(alpha, beta). Sample a value from each, pick the max.
Update is fractional: works for continuous reward in [0, 1] as well as binary.
"""

from __future__ import annotations

import numpy as np

from .base import Bandit


class ThompsonSampling(Bandit):
    def __init__(self, n_arms: int, prior_alpha: float = 1.0, prior_beta: float = 1.0, seed: int = 0) -> None:
        self.n_arms = n_arms
        self.rng = np.random.default_rng(seed)
        self.alpha = np.full(n_arms, prior_alpha, dtype=np.float64)
        self.beta = np.full(n_arms, prior_beta, dtype=np.float64)

    @property
    def name(self) -> str:
        return "ThompsonSampling"

    def select(self, context: np.ndarray | None = None) -> tuple[int, float]:
        samples = self.rng.beta(self.alpha, self.beta)
        arm = int(np.argmax(samples))
        # Exact propensity for Thompson requires integrating over the posterior;
        # a 1.0 sentinel is fine here because Thompson is never used as the behavior
        # policy in this project (epsilon-greedy is — see scripts/04_offline_policy_eval.py).
        return arm, 1.0

    def update(
        self,
        arm: int,
        reward: float,
        context: np.ndarray | None = None,
    ) -> None:
        # Fractional Beta update: works for reward in [0, 1] (binary or continuous).
        reward = float(np.clip(reward, 0.0, 1.0))
        self.alpha[arm] += reward
        self.beta[arm] += 1.0 - reward
