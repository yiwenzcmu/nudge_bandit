"""Core typed objects shared across the project.

UserContext is the engineered feature vector fed to contextual bandits.
CopyVariant is one piece of LLM-generated copy (a bandit arm).
Action is what the bandit emits per step. Reward is what comes back.
LogEntry is one row of the offline policy-eval log.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

USER_TYPES: tuple[str, ...] = ("new", "casual", "power", "lapsing")
COPY_STYLES: tuple[str, ...] = ("urgency", "social_proof", "discount", "value_prop", "curiosity")

UserType = Literal["new", "casual", "power", "lapsing"]
CopyStyle = Literal["urgency", "social_proof", "discount", "value_prop", "curiosity"]

# Normalization constants for numeric features. Chosen so typical values land near 1.
_DAYS_NORM = 30.0
_SESSIONS_NORM = 7.0
FEATURE_DIM = len(USER_TYPES) + 3  # one-hot user_type + (days, sessions, is_paid)


class UserContext(BaseModel):
    """Engineered feature vector for a single user-decision."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    user_id: str
    user_type: UserType
    days_since_signup: int
    sessions_last_7d: int
    is_paid: bool

    @property
    def user_type_idx(self) -> int:
        return USER_TYPES.index(self.user_type)

    def to_features(self) -> np.ndarray:
        """One-hot user_type concat normalized numerics. Length = FEATURE_DIM."""
        one_hot = np.zeros(len(USER_TYPES), dtype=np.float64)
        one_hot[self.user_type_idx] = 1.0
        nums = np.array(
            [
                self.days_since_signup / _DAYS_NORM,
                self.sessions_last_7d / _SESSIONS_NORM,
                1.0 if self.is_paid else 0.0,
            ],
            dtype=np.float64,
        )
        return np.concatenate([one_hot, nums])


class CopyVariant(BaseModel):
    """One bandit arm: an LLM-generated piece of copy with a style label."""

    arm_id: int
    style: CopyStyle
    headline: str
    body: str
    brief_name: str | None = None


class Action(BaseModel):
    """Bandit's output for one step."""

    arm_id: int
    propensity: float = Field(..., ge=0.0, le=1.0, description="P(arm | context) for IPS")


class Reward(BaseModel):
    """Outcome of one bandit step. Multi-objective; the scalar is computed downstream."""

    click: bool
    retention_proxy: float = Field(..., ge=0.0, le=1.0)


class LogEntry(BaseModel):
    """One row of the bandit interaction log — used by offline policy estimators."""

    step: int
    context: UserContext
    action: Action
    reward: Reward
    scalar_reward: float
