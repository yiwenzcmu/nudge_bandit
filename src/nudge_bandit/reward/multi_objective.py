"""Multi-objective reward shaping.

scalar_reward = w * CTR + (1 - w) * retention_proxy

The Pareto sweep over w surfaces the explicit revenue-vs-retention tradeoff.
"""

from __future__ import annotations

from ..types import Reward


def scalar_reward(reward: Reward, weight: float) -> float:
    """Combine click and retention_proxy into a single scalar via weight w in [0, 1]."""
    if not 0.0 <= weight <= 1.0:
        raise ValueError(f"weight must be in [0, 1], got {weight}")
    return weight * float(reward.click) + (1.0 - weight) * reward.retention_proxy
