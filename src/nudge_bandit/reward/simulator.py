"""UserSimulator: synthetic ground-truth environment.

The simulator holds a hidden affinity matrix A[user_type, arm] in [0, 1] that maps
to CTR, plus a separate retention[user_type, arm] matrix. The bandit sees only
the realized samples — never A or retention directly.

This gives us:
- ground-truth optimal policy (per user_type, argmax over arms of scalar_reward)
- exact regret = oracle_reward - achieved_reward per step
- reproducibility via seeded numpy RNG

Implementation lands Day 1.
"""

from __future__ import annotations

import numpy as np

from ..types import USER_TYPES, Reward, UserContext, UserType


class UserSimulator:
    """Synthetic env with a hidden affinity matrix per (user_type, arm).

    The bandit only ever sees Bernoulli-sampled clicks and Gaussian-perturbed
    retention proxies — never the underlying matrices. Seeded for full reproducibility.
    """

    def __init__(self, n_arms: int, n_user_types: int = 4, seed: int = 0) -> None:
        if not 1 <= n_user_types <= len(USER_TYPES):
            raise ValueError(f"n_user_types must be in [1, {len(USER_TYPES)}]")
        self.n_arms = n_arms
        self.n_user_types = n_user_types
        self.rng = np.random.default_rng(seed)
        # Hidden CTR per (user_type, arm). Range 2-30% (realistic notification CTRs).
        self.ctr_matrix = self.rng.uniform(0.02, 0.30, size=(n_user_types, n_arms))
        # Hidden retention propensity per (user_type, arm). Range 40-90%.
        self.retention_matrix = self.rng.uniform(0.40, 0.90, size=(n_user_types, n_arms))
        self._step_count = 0

    def sample_context(self) -> UserContext:
        ut_idx = int(self.rng.integers(0, self.n_user_types))
        user_type: UserType = USER_TYPES[ut_idx]  # type: ignore[assignment]
        self._step_count += 1
        return UserContext(
            user_id=f"u{self._step_count}",
            user_type=user_type,
            days_since_signup=int(self.rng.integers(0, 365)),
            sessions_last_7d=int(self.rng.integers(0, 14)),
            is_paid=bool(self.rng.random() < 0.2),
        )

    def step(self, context: UserContext, arm: int) -> Reward:
        if not 0 <= arm < self.n_arms:
            raise ValueError(f"arm {arm} out of range [0, {self.n_arms})")
        ut_idx = context.user_type_idx
        click = bool(self.rng.random() < self.ctr_matrix[ut_idx, arm])
        # Retention proxy: noisy observation around the hidden retention mean.
        ret_mean = self.retention_matrix[ut_idx, arm]
        retention = float(np.clip(self.rng.normal(ret_mean, 0.05), 0.0, 1.0))
        return Reward(click=click, retention_proxy=retention)

    def oracle_reward(self, context: UserContext, weight: float) -> float:
        """Expected reward of the oracle (best arm in expectation) for this context."""
        ut_idx = context.user_type_idx
        per_arm = (
            weight * self.ctr_matrix[ut_idx]
            + (1.0 - weight) * self.retention_matrix[ut_idx]
        )
        return float(per_arm.max())

    def expected_reward(self, context: UserContext, arm: int, weight: float) -> float:
        """Expected reward for a given (context, arm) under weight w. For exact regret."""
        ut_idx = context.user_type_idx
        return float(
            weight * self.ctr_matrix[ut_idx, arm]
            + (1.0 - weight) * self.retention_matrix[ut_idx, arm]
        )
