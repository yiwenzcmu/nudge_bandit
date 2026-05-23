"""Synthetic environment + multi-objective reward shaping."""

from .multi_objective import scalar_reward
from .simulator import UserSimulator

__all__ = ["UserSimulator", "scalar_reward"]
