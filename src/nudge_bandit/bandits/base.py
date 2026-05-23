"""Abstract base class for all bandit algorithms.

Contract:
    select(context) -> (arm_idx, propensity)
        propensity = P(arm chosen | context); needed for IPS-style offline eval.
    update(arm_idx, reward, context) -> None
        called with the realized scalar reward after acting.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class Bandit(ABC):
    n_arms: int

    @abstractmethod
    def select(self, context: np.ndarray | None = None) -> tuple[int, float]:
        """Return (arm_idx, propensity)."""

    @abstractmethod
    def update(
        self,
        arm: int,
        reward: float,
        context: np.ndarray | None = None,
    ) -> None:
        """Online update given realized reward."""

    @property
    @abstractmethod
    def name(self) -> str:
        ...
