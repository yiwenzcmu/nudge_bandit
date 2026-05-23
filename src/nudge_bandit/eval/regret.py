"""Cumulative regret tracking + plotting.

cumulative_regret[t] = sum over steps <= t of (oracle_reward - achieved_reward)

Sub-linear growth ⇒ the bandit is learning. Linear growth ⇒ it's stuck exploring.
"""

from __future__ import annotations

import numpy as np


def cumulative_regret(oracle_rewards: np.ndarray, achieved_rewards: np.ndarray) -> np.ndarray:
    if oracle_rewards.shape != achieved_rewards.shape:
        raise ValueError("shape mismatch")
    return np.cumsum(oracle_rewards - achieved_rewards)
